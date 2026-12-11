"""Command-line interface for the QuantFunc Python SDK."""

from __future__ import annotations

import argparse
import getpass
import importlib
import json
import math
import os
import platform
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from quantfunc import __version__
from quantfunc.core.config import (
    OFFLOAD_MODES,
    redact_api_key,
    resolve_auth,
    save_api_key,
    validate_api_key,
)
from quantfunc.core.lora import convert_lora_file
from quantfunc.core.registry import list_registered_models
from quantfunc.native.errors import console_safe
from quantfunc.native.handle import estimate_vram, make_create_params
from quantfunc.native.installer import (
    check_engine_update,
    default_engine_dir,
    engine_install_status,
    install_engine,
    resolve_so_path,
)
from quantfunc.native.loader import load_lib

_RAW_KEY_PATTERN = re.compile(r"qf_[0-9a-fA-F]{8,}")
_OPTIONAL_PACKAGES = (
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "huggingface_hub",
    "modelscope",
)


def _sanitize_text(text: str, raw_secret: str | None = None) -> str:
    cleaned = str(text)
    if raw_secret:
        cleaned = cleaned.replace(raw_secret, redact_api_key(raw_secret))
    cleaned = _RAW_KEY_PATTERN.sub(lambda m: redact_api_key(m.group(0)), cleaned)
    return console_safe(cleaned)


def _serialize_update_info(info: Any) -> dict[str, Any]:
    if is_dataclass(info):
        return asdict(info)
    if hasattr(info, "_asdict"):
        return dict(info._asdict())
    if isinstance(info, dict):
        return dict(info)
    return {
        key: getattr(info, key)
        for key in (
            "installed_version",
            "latest_version",
            "update_available",
            "up_to_date",
            "status",
            "message",
            "error",
            "engine_dir",
            "pair_name",
        )
        if hasattr(info, key)
    }


def _probe_optional_packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in _OPTIONAL_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            versions[pkg] = None
    return versions


def _cmd_doctor(args: argparse.Namespace) -> int:
    torch_version = "unavailable"
    torch_cuda = None
    try:
        torch_mod = importlib.import_module("torch")
        torch_version = str(getattr(torch_mod, "__version__", "unknown"))
        torch_cuda = getattr(getattr(torch_mod, "version", None), "cuda", None)
    except Exception:
        pass

    engine_dir = str(default_engine_dir())
    install_state = engine_install_status()
    auth_status = "unconfigured"
    auth_source = "none"
    auth_preview = None
    try:
        auth = resolve_auth(required=False)
        if auth is not None and getattr(auth, "api_key", None):
            auth_status = "configured"
            auth_source = str(getattr(auth, "source", "configured"))
            auth_preview = redact_api_key(auth.api_key)
    except Exception:
        auth_status = "invalid"

    update_payload: dict[str, Any] | None = None
    if args.check_update:
        try:
            update_payload = _serialize_update_info(check_engine_update())
        except Exception as exc:
            update_payload = {"error": _sanitize_text(str(exc))}

    try:
        importlib.import_module("quantfunc.models")
    except Exception:
        pass

    report: dict[str, Any] = {
        "sdk_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch_version,
        "torch_cuda_runtime": torch_cuda,
        "engine_dir": engine_dir,
        "engine_status": list(install_state) if isinstance(install_state, tuple) else install_state,
        "auth": {
            "status": auth_status,
            "source": auth_source,
            "key": auth_preview,
        },
        "registered_models": sorted(list_registered_models()),
        "optional_packages": _probe_optional_packages(),
    }
    if update_payload is not None:
        report["engine_update"] = update_payload

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"QuantFunc Python SDK {report['sdk_version']}")
        print(f"  Python:        {report['python']} ({report['platform']})")
        print(f"  PyTorch:       {report['torch']} (CUDA runtime: {report['torch_cuda_runtime'] or 'none'})")
        print(f"  Engine dir:    {report['engine_dir']}")
        print(f"  Engine status: {report['engine_status']}")
        print(
            f"  Auth:          {auth_status} (source={auth_source}, key={auth_preview or 'none'})"
        )
        print(f"  Models:        {', '.join(report['registered_models']) or 'none'}")
        if update_payload is not None:
            if "error" in update_payload and update_payload["error"]:
                print(f"  Engine update: error ({update_payload['error']})")
            else:
                inst = update_payload.get("installed_version", "unknown")
                latest = update_payload.get("latest_version", "unknown")
                avail = update_payload.get("update_available", False)
                print(
                    f"  Engine update: installed={inst}, latest={latest}, "
                    f"update_available={avail}"
                )
    return 0


def _resolve_installed_host_path(
    marker: Mapping[str, Any],
    *,
    device_idx: int | None,
    engine_dir: str | None,
) -> str | None:
    version = marker.get("version")
    gpu_set = marker.get("set")
    cuda = marker.get("cuda")
    host = marker.get("host")
    if version and gpu_set and cuda is not None and host:
        plat_sys = platform.system()
        subdir = "windows" if plat_sys == "Windows" else ("darwin" if plat_sys == "Darwin" else "linux")
        base = str(default_engine_dir(engine_dir) if engine_dir is not None else default_engine_dir())
        candidate = os.path.join(base, subdir, f"{version}-{gpu_set}-cu{cuda}", str(host))
        return os.path.realpath(candidate) if os.path.exists(candidate) else candidate
    try:
        return resolve_so_path(
            device_id=device_idx,
            engine_dir=engine_dir,
            trigger_self_heal=False,
        )
    except Exception:
        return str(host) if host else None


def _emit_install_result(
    res: Any,
    *,
    verb: str,
    as_json: bool,
    device_idx: int | None,
    engine_dir: str | None,
    force: bool | None = None,
) -> None:
    if res is None:
        raw_status = engine_install_status()
        if isinstance(raw_status, tuple) and len(raw_status) >= 2:
            state, detail = str(raw_status[0]), str(raw_status[1])
        else:
            state, detail = "skipped", str(raw_status)
        reason = _sanitize_text(detail or state or "local engine override active")
        payload: dict[str, Any] = {
            "status": "skipped",
            "installed": None,
            "version": None,
            "state": state,
            "reason": reason,
        }
        if force is not None:
            payload["force"] = bool(force)
        if as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"Engine {verb} skipped ({state}): {reason}")
        return

    if isinstance(res, Mapping):
        marker = dict(res)
        version = marker.get("version")
        gpu_set = marker.get("set")
        cuda = marker.get("cuda")
        host_path = _resolve_installed_host_path(
            marker,
            device_idx=device_idx,
            engine_dir=engine_dir,
        )
        payload = {
            "status": "installed",
            "installed": marker,
            "version": version,
            "gpu_set": gpu_set,
            "cuda": cuda,
            "installed_path": host_path,
        }
        if force is not None:
            payload["force"] = bool(force)
        if as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            label = "Engine ready" if verb == "install" else "Engine updated"
            parts = []
            if version is not None:
                parts.append(f"version={version}")
            if gpu_set is not None:
                parts.append(f"set={gpu_set}")
            if cuda is not None:
                parts.append(f"cuda={cuda}")
            if host_path is not None:
                parts.append(f"path={host_path}")
            detail_str = ", ".join(parts) if parts else str(marker)
            print(f"{label}: {detail_str}")
        return

    path_str = os.fspath(res) if isinstance(res, str | os.PathLike) else str(res)
    payload = {
        "status": "installed",
        "installed": path_str,
        "version": None,
        "installed_path": path_str,
    }
    if force is not None:
        payload["force"] = bool(force)
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        label = "Engine ready at" if verb == "install" else "Engine updated at"
        print(f"{label}: {path_str}")


def _cmd_install_engine(args: argparse.Namespace) -> int:
    try:
        installed = install_engine(
            device_idx=args.device_idx,
            force=args.force,
            engine_dir=args.engine_dir,
            base_url=args.base_url,
        )
    except Exception as exc:
        print(f"Failed to install engine: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 1
    _emit_install_result(
        installed,
        verb="install",
        as_json=bool(getattr(args, "json", False)),
        device_idx=args.device_idx,
        engine_dir=args.engine_dir,
    )
    return 0


def _cmd_update_engine(args: argparse.Namespace) -> int:
    if args.check:
        try:
            info = check_engine_update(
                device_idx=args.device,
                engine_dir=args.engine_dir,
                base_url=args.base_url,
            )
        except Exception as exc:
            print(f"Failed to check engine update: {_sanitize_text(str(exc))}", file=sys.stderr)
            return 1
        payload = _serialize_update_info(info)
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            installed = payload.get("installed_version", "none")
            latest = payload.get("latest_version", "unknown")
            avail = payload.get("update_available", False)
            status = "update available" if avail else "up to date"
            print(f"Engine version check: {status} (installed={installed}, latest={latest})")
        return 0

    try:
        installed_res = install_engine(
            device_idx=args.device,
            force=args.force,
            engine_dir=args.engine_dir,
            base_url=args.base_url,
        )
    except Exception as exc:
        print(f"Failed to update engine: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 1

    _emit_install_result(
        installed_res,
        verb="update",
        as_json=bool(args.json),
        device_idx=args.device,
        engine_dir=args.engine_dir,
        force=bool(args.force),
    )
    return 0


def _cmd_convert_lora(args: argparse.Namespace) -> int:
    in_path = Path(args.in_path)
    if not in_path.is_file():
        print(f"Input LoRA file not found: {in_path}", file=sys.stderr)
        return 1
    try:
        result = convert_lora_file(
            str(in_path),
            str(args.out_path),
            model_path=args.model_path,
        )
    except Exception as exc:
        print(f"LoRA conversion failed: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 1
    print(f"Converted LoRA written to: {result or args.out_path}")
    return 0


def _cmd_convert_checkpoint(args: argparse.Namespace) -> int:
    from quantfunc.core.checkpoint_convert import run_parsed_args

    return int(run_parsed_args(args))


def _cmd_estimate_vram(args: argparse.Namespace) -> int:
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Weights path not found: {weights_path}", file=sys.stderr)
        return 1
    try:
        lib = load_lib(device_id=args.device_id, auto_install=False)
        arch_val = str(args.arch or "auto").strip()
        if arch_val.lower() != "auto":
            arch_val = _CLI_MODEL_ALIASES.get(arch_val.lower(), arch_val)
        params = make_create_params(
            weights_path=str(weights_path),
            device_id=args.device_id,
            config_json={
                "model_arch": arch_val,
                "offload_mode": args.offload_mode,
                "vram_budget_mb": args.vram_budget_mb,
            },
        )
        est = estimate_vram(lib, params)
    except Exception as exc:
        print(
            f"VRAM estimation failed: {_sanitize_text(str(exc))}. "
            "Run `quantfunc install-engine` if the native engine is not yet installed.",
            file=sys.stderr,
        )
        return 1

    if hasattr(est, "_asdict"):
        data = dict(est._asdict())
    elif is_dataclass(est):
        data = asdict(est)
    elif isinstance(est, dict):
        data = dict(est)
    else:
        data = {
            k: getattr(est, k)
            for k in (
                "model_bytes",
                "resident_bytes",
                "scratch_bytes",
                "total_bytes",
                "effective_model_bytes",
            )
            if hasattr(est, k)
        }

    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        print(f"VRAM estimate for {weights_path}:")
        for key, val in sorted(data.items()):
            if isinstance(val, int | float) and not isinstance(val, bool) and (key == "bytes" or key.endswith("_bytes")):
                mb = val / (1024 * 1024)
                print(f"  {key}: {val} bytes ({mb:.1f} MiB)")
            else:
                print(f"  {key}: {val}")
    return 0


def _cmd_auth_set_key(args: argparse.Namespace) -> int:
    raw_key = ""
    try:
        if args.stdin:
            raw_key = sys.stdin.readline().strip()
        else:
            raw_key = getpass.getpass("QuantFunc API key: ").strip()

        validate_api_key(raw_key)
        saved_path = save_api_key(raw_key, keyfile=args.keyfile)
    except Exception as exc:
        print(
            f"Failed to save API key: {_sanitize_text(str(exc), raw_secret=raw_key)}",
            file=sys.stderr,
        )
        return 1

    print(f"Saved API key ({redact_api_key(raw_key)}) to {saved_path}")
    return 0


def _cmd_auth_status(args: argparse.Namespace) -> int:
    keyfile = args.keyfile
    try:
        auth = resolve_auth(keyfile=keyfile, required=False)
    except Exception as exc:
        print(f"Auth status error: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 1

    has_key = bool(auth is not None and getattr(auth, "api_key", None))
    payload = {
        "configured": has_key,
        "source": str(getattr(auth, "source", "none")) if has_key else "none",
        "key": redact_api_key(auth.api_key) if has_key else None,
        "server_url": getattr(auth, "server_url", None) if auth is not None else None,
        "env_var_set": bool(os.environ.get("QUANTFUNC_API_KEY")),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        status_text = "configured" if has_key else "not configured"
        print(f"Auth status: {status_text}")
        print(f"  Source: {payload['source']}")
        print(f"  Key:    {payload['key'] or 'none'}")
    return 0


def _cmd_auth_clear_key(args: argparse.Namespace) -> int:
    from quantfunc.core.config import clear_api_key, default_config_path

    keyfile = args.keyfile
    try:
        target_path = os.path.abspath(os.path.expanduser(os.fspath(keyfile))) if keyfile else default_config_path()
        cleared = bool(clear_api_key(keyfile=keyfile))
    except Exception as exc:
        print(f"Failed to clear API key: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 1

    env_var_set = bool(os.environ.get("QUANTFUNC_API_KEY"))
    payload = {
        "cleared": cleared,
        "keyfile": target_path,
        "env_var_set": env_var_set,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        if cleared:
            print(f"Cleared stored API key from {target_path}")
        else:
            print(f"No stored API key found in {target_path}")
        if env_var_set:
            print("Warning: QUANTFUNC_API_KEY environment variable is still set and remains active.")
    return 0


_SUPPORTED_CLI_MODELS: tuple[str, ...] = (
    "minimax_h3",
    "minimax_h3_image",
    "moss_image",
    "ltx25",
    "krea2",
    "qwenimage21",
)
_CLI_MODEL_ALIASES: dict[str, str] = {
    "minimax_h3": "minimax_h3",
    "minimax-h3": "minimax_h3",
    "h3": "minimax_h3",
    "minimax_h3_image": "minimax_h3_image",
    "minimax-h3-image": "minimax_h3_image",
    "h3-image": "minimax_h3_image",
    "h3img": "minimax_h3_image",
    "moss_image": "moss_image",
    "moss-image": "moss_image",
    "moss": "moss_image",
    "moss-img": "moss_image",
    "ltx25": "ltx25",
    "ltx-2.5": "ltx25",
    "ltx2.5": "ltx25",
    "krea2": "krea2",
    "krea-2": "krea2",
    "qwenimage21": "qwenimage21",
    "qwen-image-2.1": "qwenimage21",
    "qwen21": "qwenimage21",
}
_VAE_PATH_SUPPORTED_MODELS: frozenset[str] = frozenset(
    {"minimax_h3", "minimax_h3_image", "moss_image"}
)
_REFS_SPEEDUP_SUPPORTED_MODELS: frozenset[str] = frozenset(
    {"minimax_h3", "minimax_h3_image", "moss_image", "qwenimage21"}
)
_SHARPNESS_MIN: int = 1
_SHARPNESS_MAX: int = 6
_MAX_TCP_PORT: int = 65535


def _resolve_h3_two_stage_split_step(
    total_steps: int,
    split_step_override: int | None = None,
) -> int:
    """Resolve MiniMax-H3 two-stage split_step (default 1 for 2..5 steps, 3 for 6..10, 60% for >10)."""
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 2:
        raise ValueError(
            f"MiniMax-H3 two-stage rendering requires total steps >= 2, got {total_steps!r}."
        )
    if split_step_override is not None:
        if isinstance(split_step_override, bool) or not isinstance(split_step_override, int):
            raise ValueError(f"--split-step must be a positive integer, got {split_step_override!r}.")
        if split_step_override <= 0 or split_step_override >= total_steps:
            raise ValueError(
                f"--split-step must satisfy 0 < split_step < total_steps ({total_steps}), "
                f"got {split_step_override!r}."
            )
        return int(split_step_override)
    if total_steps <= 5:
        return 1
    if total_steps <= 10:
        return 3
    return max(1, (total_steps * 3) // 5)


def _is_cond_select_active_for_cli(xfm: Any, refs_speedup_flag: bool) -> bool:
    if xfm is not None:
        eff_fn = getattr(xfm, "effective_condition_select", None)
        if callable(eff_fn):
            eff_cfg = eff_fn()
            return bool(eff_cfg is not None and eff_cfg.enabled)
        cs_cfg = getattr(xfm, "condition_select", None)
        if cs_cfg is not None:
            return bool(getattr(cs_cfg, "enabled", False))
        if getattr(xfm, "refs_speedup", False):
            return True
    return bool(refs_speedup_flag)


def _normalize_cli_model(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Unsupported model {raw!r}; expected one of {_SUPPORTED_CLI_MODELS}")
    key = raw.strip().lower()
    canonical = _CLI_MODEL_ALIASES.get(key)
    if canonical is None:
        raise ValueError(f"Unsupported model {raw!r}; expected one of {_SUPPORTED_CLI_MODELS}")
    return canonical


def _validate_cli_model_options(
    arch: str,
    *,
    connectors_path: str | None = None,
    vae_path: str | None = None,
    ref_latents_method: str | None = None,
    rope_scale_x: float | None = None,
    rope_scale_y: float | None = None,
    audio_cond_noise_aug: float | None = None,
    refs_speedup: bool = False,
    split_step: int | None = None,
    use_two_stage: bool = False,
) -> dict[str, float] | None:
    from quantfunc.native.errors import InvalidArgError
    from quantfunc.native.handle import REF_LATENTS_METHODS, validate_session_options

    if not isinstance(refs_speedup, bool):
        raise ValueError(f"--refs-speedup must be bool, got {refs_speedup!r}")
    if refs_speedup and arch not in _REFS_SPEEDUP_SUPPORTED_MODELS:
        raise ValueError(
            "--refs-speedup is only supported for --model minimax_h3, minimax_h3_image, moss_image, or qwenimage21."
        )
    if split_step is not None:
        if arch != "minimax_h3":
            raise ValueError("--split-step is only supported for --model minimax_h3.")
        if not use_two_stage:
            raise ValueError(
                "--split-step requires --two-stage (or --two-stage-sharp / --upscaler neural / --upscaler-path)."
            )
        if isinstance(split_step, bool) or not isinstance(split_step, int) or split_step <= 0:
            raise ValueError(f"--split-step must be a positive integer, got {split_step!r}.")
    if connectors_path is not None and arch != "ltx25":
        raise ValueError("--connectors is only supported for --model ltx25.")
    if vae_path is not None and arch not in _VAE_PATH_SUPPORTED_MODELS:
        raise ValueError(
            "--vae-path is only supported for --model minimax_h3, minimax_h3_image, or moss_image."
        )
    if (
        ref_latents_method is not None or rope_scale_x is not None or rope_scale_y is not None
    ) and arch != "moss_image":
        raise ValueError(
            "--ref-latents-method, --rope-scale-x, and --rope-scale-y are only supported for --model moss_image."
        )
    if ref_latents_method is not None:
        if not isinstance(ref_latents_method, str) or ref_latents_method not in REF_LATENTS_METHODS:
            raise ValueError(
                f"--ref-latents-method must be one of {sorted(REF_LATENTS_METHODS)}, got {ref_latents_method!r}."
            )
    rope_opts: dict[str, float] | None = None
    if rope_scale_x is not None or rope_scale_y is not None:
        rope_opts = {}
        if rope_scale_x is not None:
            rope_opts["scale_x"] = float(rope_scale_x)
        if rope_scale_y is not None:
            rope_opts["scale_y"] = float(rope_scale_y)
        try:
            validate_session_options({"rope_options": rope_opts})
        except InvalidArgError as exc:
            raise ValueError(f"Invalid --rope-scale-x/--rope-scale-y option: {exc}") from exc
    if audio_cond_noise_aug is not None:
        if arch != "minimax_h3":
            raise ValueError("--audio-cond-noise-aug is only supported for --model minimax_h3.")
        if not math.isfinite(audio_cond_noise_aug) or not (0.0 <= audio_cond_noise_aug <= 1.0):
            raise ValueError(
                f"--audio-cond-noise-aug must be in [0.0, 1.0], got {audio_cond_noise_aug!r}"
            )
    return rope_opts


def _apply_moss_persistent_defaults(
    pipe: Any,
    *,
    ref_latents_method: str | None,
    rope_opts: Mapping[str, float] | None,
) -> None:
    xfm = getattr(pipe, "transformer", None)
    if xfm is None:
        return
    if ref_latents_method is not None and callable(getattr(xfm, "set_ref_latents_method", None)):
        try:
            xfm.set_ref_latents_method(ref_latents_method, persistent=True)
        except TypeError:
            xfm.set_ref_latents_method(ref_latents_method)
    if rope_opts is not None and callable(getattr(xfm, "set_rope_options", None)):
        try:
            xfm.set_rope_options(dict(rope_opts), persistent=True)
        except TypeError:
            xfm.set_rope_options(dict(rope_opts))


def _open_cli_ref_images(paths: Sequence[str]) -> Any:
    from PIL import Image

    opened_refs: list[Any] = []
    for p in paths:
        with Image.open(os.path.expanduser(p)) as im:
            opened_refs.append(im.convert("RGB"))
    return opened_refs[0] if len(opened_refs) == 1 else opened_refs


def _resolve_cli_dtype(dtype_name: str) -> Any:
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of {tuple(mapping)}")
    return mapping[dtype_name]


def _load_cli_pipeline(
    arch: str,
    *,
    model_id: str,
    transformer_path: str | None,
    connectors_path: str | None,
    attention_backend: str,
    offload: str,
    dtype_name: str,
    sampler: str,
    sol_profile: str | None,
    variant: str | None = None,
    vae_path: str | None = None,
    ref_latents_method: str | None = None,
    rope_scale_x: float | None = None,
    rope_scale_y: float | None = None,
    refs_speedup: bool = False,
) -> Any:
    from quantfunc.accelerate.hooks import apply_sol_on_pipe
    from quantfunc.core.config import normalize_attention_backend
    from quantfunc.core.sol import SolConfig

    eff_attn = normalize_attention_backend(attention_backend)
    eff_offload = None if offload == "none" else offload
    torch_dtype = _resolve_cli_dtype(dtype_name)
    sol_cfg = SolConfig.from_profile(sol_profile) if sol_profile is not None else None

    rope_opts = _validate_cli_model_options(
        arch,
        connectors_path=connectors_path,
        vae_path=vae_path,
        ref_latents_method=ref_latents_method,
        rope_scale_x=rope_scale_x,
        rope_scale_y=rope_scale_y,
        refs_speedup=refs_speedup,
    )

    if arch == "minimax_h3":
        from quantfunc.pipelines.minimax_h3 import load_minimax_h3_pipeline

        h3_kw: dict[str, Any] = {
            "transformer_path": transformer_path,
            "torch_dtype": torch_dtype,
            "attention_backend": eff_attn,
            "offload_mode": eff_offload,
            "scheduler": sampler,
            "attach_hooks": True,
        }
        if vae_path is not None:
            h3_kw["vae_path"] = vae_path
        if refs_speedup:
            h3_kw["refs_speedup"] = True
        pipe = load_minimax_h3_pipeline(model_id, **h3_kw)
    elif arch == "minimax_h3_image":
        from quantfunc.pipelines.minimax_h3_image import load_minimax_h3_image_pipeline

        h3i_kw: dict[str, Any] = {
            "transformer_path": transformer_path,
            "torch_dtype": torch_dtype,
            "attention_backend": eff_attn,
            "offload_mode": eff_offload,
            "scheduler": sampler,
            "attach_hooks": True,
        }
        if vae_path is not None:
            h3i_kw["vae_path"] = vae_path
        if refs_speedup:
            h3i_kw["refs_speedup"] = True
        pipe = load_minimax_h3_image_pipeline(model_id, **h3i_kw)
    elif arch == "moss_image":
        from quantfunc.pipelines.moss_image import load_moss_image_pipeline

        moss_kw: dict[str, Any] = {
            "transformer_path": transformer_path,
            "torch_dtype": torch_dtype,
            "attention_backend": eff_attn,
            "offload_mode": eff_offload,
            "scheduler": sampler,
            "attach_hooks": True,
        }
        if vae_path is not None:
            moss_kw["vae_path"] = vae_path
        if refs_speedup:
            moss_kw["refs_speedup"] = True
        pipe = load_moss_image_pipeline(model_id, **moss_kw)
        _apply_moss_persistent_defaults(
            pipe,
            ref_latents_method=ref_latents_method,
            rope_opts=rope_opts,
        )
    elif arch == "ltx25":
        from quantfunc.pipelines.ltx25 import load_ltx25_pipeline

        pipe = load_ltx25_pipeline(
            model_id,
            transformer_path=transformer_path,
            connectors_path=connectors_path,
            torch_dtype=torch_dtype,
            attention_backend=eff_attn,
            offload_mode=eff_offload,
            scheduler=sampler,
            deterministic_scheduler=True,
            attach_hooks=True,
        )
    elif arch == "krea2":
        from quantfunc.pipelines.krea2 import load_krea2_pipeline

        pipe = load_krea2_pipeline(
            model_id,
            transformer_path=transformer_path,
            torch_dtype=torch_dtype,
            attention_backend=eff_attn,
            offload_mode=eff_offload,
            scheduler=sampler,
            attach_hooks=True,
        )
    elif arch == "qwenimage21":
        from quantfunc.pipelines.qwenimage21 import load_qwenimage21_pipeline

        qwen_kw: dict[str, Any] = {
            "transformer_path": transformer_path,
            "torch_dtype": torch_dtype,
            "attention_backend": eff_attn,
            "offload_mode": eff_offload,
            "variant": variant or "t2i",
            "scheduler": sampler,
            "attach_hooks": True,
        }
        if refs_speedup:
            qwen_kw["refs_speedup"] = True
        pipe = load_qwenimage21_pipeline(model_id, **qwen_kw)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported model architecture {arch!r}")

    if sol_cfg is not None:
        apply_sol_on_pipe(pipe, sol_cfg)
    return pipe


def _resolve_serve_lora_policy(
    args: argparse.Namespace,
) -> tuple[dict[str, str] | None, list[str] | None, bool]:
    lora_dir = getattr(args, "lora_dir", None)
    lora_reg_path = getattr(args, "lora_registry", None)
    strict_flag = bool(getattr(args, "strict_lora_registry", False))

    if lora_reg_path is not None:
        reg_file = Path(os.path.expanduser(lora_reg_path))
        if not reg_file.is_file():
            raise FileNotFoundError(f"LoRA registry file not found: {reg_file}")
        raw = json.loads(reg_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"LoRA registry file {reg_file} must contain a JSON object.")
        registry = {str(k): str(v) for k, v in raw.items()}
        roots = [str(Path(os.path.expanduser(lora_dir)))] if lora_dir else None
        strict = bool(strict_flag or roots is None)
        return registry, roots, strict

    if lora_dir is not None:
        lora_path = Path(os.path.expanduser(lora_dir))
        if not lora_path.is_dir():
            raise FileNotFoundError(f"LoRA directory not found: {lora_path}")
        roots = [str(lora_path)]
        if strict_flag:
            registry = {
                p.stem: str(p)
                for p in sorted(lora_path.glob("*.safetensors"))
                if p.is_file()
            }
            return registry, roots, True
        return None, roots, False

    # Default-closed LoRA sandbox when neither --lora-dir nor --lora-registry is configured.
    return {}, None, True


def _build_serving_pipeline_from_args(args: argparse.Namespace) -> tuple[str, Any]:
    from quantfunc.core.config import normalize_attention_backend
    from quantfunc.core.sol import SolConfig
    from quantfunc.pipelines.serving import ServingPipeline

    arch = _normalize_cli_model(args.model)
    vae_path = getattr(args, "vae_path", None)
    ref_latents_method = getattr(args, "ref_latents_method", None)
    rope_scale_x = getattr(args, "rope_scale_x", None)
    rope_scale_y = getattr(args, "rope_scale_y", None)
    refs_speedup = bool(getattr(args, "refs_speedup", False))
    _validate_cli_model_options(
        arch,
        connectors_path=args.connectors,
        vae_path=vae_path,
        ref_latents_method=ref_latents_method,
        rope_scale_x=rope_scale_x,
        rope_scale_y=rope_scale_y,
        refs_speedup=refs_speedup,
    )
    if isinstance(args.port, bool) or not isinstance(args.port, int) or not (0 <= args.port <= _MAX_TCP_PORT):
        raise ValueError(f"--port must be an integer in [0, {_MAX_TCP_PORT}], got {args.port!r}")
    if args.busy_timeout is not None and (
        isinstance(args.busy_timeout, bool)
        or not isinstance(args.busy_timeout, int | float)
        or not math.isfinite(float(args.busy_timeout))
        or float(args.busy_timeout) < 0.0
    ):
        raise ValueError(f"--busy-timeout must be a non-negative finite number, got {args.busy_timeout!r}")
    normalize_attention_backend(args.attention_backend)
    if args.sol_profile is not None:
        SolConfig.from_profile(args.sol_profile)

    eff_sampler = args.sampler or ("euler" if arch == "minimax_h3_image" else "res_multistep")
    lora_registry, allowed_lora_roots, strict_lora_registry = _resolve_serve_lora_policy(args)
    load_kw: dict[str, Any] = {
        "model_id": args.model_id,
        "transformer_path": args.transformer_path,
        "connectors_path": args.connectors,
        "attention_backend": args.attention_backend,
        "offload": args.offload,
        "dtype_name": args.dtype,
        "sampler": eff_sampler,
        "sol_profile": args.sol_profile,
        "variant": args.variant,
    }
    if vae_path is not None:
        load_kw["vae_path"] = vae_path
    if ref_latents_method is not None:
        load_kw["ref_latents_method"] = ref_latents_method
    if rope_scale_x is not None:
        load_kw["rope_scale_x"] = rope_scale_x
    if rope_scale_y is not None:
        load_kw["rope_scale_y"] = rope_scale_y
    if refs_speedup:
        load_kw["refs_speedup"] = True

    pipe = _load_cli_pipeline(arch, **load_kw)
    server = ServingPipeline(
        pipe,
        lora_registry=lora_registry,
        allowed_lora_roots=allowed_lora_roots,
        strict_lora_registry=strict_lora_registry,
        busy_timeout=args.busy_timeout,
    )
    return arch, server


def _cmd_serve(args: argparse.Namespace) -> int:
    from quantfunc.pipelines.http_server import _has_fastapi, build_app, build_stdlib_server

    try:
        arch, server = _build_serving_pipeline_from_args(args)
    except Exception as exc:
        print(f"Failed to start serve runtime: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 1

    allowed_media_roots = getattr(args, "media_dir", None)
    use_stdlib = bool(getattr(args, "stdlib", False))
    uvicorn_mod: Any = None
    if not use_stdlib:
        if not _has_fastapi():
            print(
                "FastAPI/Pydantic not available; falling back to stdlib ThreadingHTTPServer.",
                file=sys.stderr,
            )
            use_stdlib = True
        else:
            try:
                uvicorn_mod = importlib.import_module("uvicorn")
            except ImportError:
                print(
                    "uvicorn is not installed; falling back to stdlib ThreadingHTTPServer.",
                    file=sys.stderr,
                )
                use_stdlib = True
            else:
                if not callable(getattr(uvicorn_mod, "run", None)):
                    print(
                        "uvicorn.run is unavailable; falling back to stdlib ThreadingHTTPServer.",
                        file=sys.stderr,
                    )
                    use_stdlib = True

    if use_stdlib:
        httpd = build_stdlib_server(
            server,
            host=args.host,
            port=args.port,
            allowed_media_roots=allowed_media_roots,
        )
        print(
            f"Serving QuantFunc ({arch}) via stdlib HTTP at http://{args.host}:{httpd.server_address[1]}"
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            server.close()
        return 0

    app = build_app(server, allowed_media_roots=allowed_media_roots)
    print(f"Serving QuantFunc ({arch}) via FastAPI/uvicorn at http://{args.host}:{args.port}")
    try:
        uvicorn_mod.run(app, host=args.host, port=args.port)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


def _parse_lora_cli_specs(specs: Sequence[str]) -> list[tuple[str, float]]:
    parsed: list[tuple[str, float]] = []
    for raw in specs:
        if ":" in raw:
            head, tail = raw.rsplit(":", 1)
            if head and not (len(head) == 1 and raw[1:3] in (":\\", ":/")):
                try:
                    parsed.append((head, float(tail)))
                    continue
                except ValueError:
                    pass
        parsed.append((raw, 1.0))
    return parsed


def _extract_media_frames(result: Any) -> Any:
    if isinstance(result, Mapping):
        for key in ("frames", "videos", "images"):
            if result.get(key) is not None:
                return result[key]
    for attr in ("frames", "videos", "images"):
        val = getattr(result, attr, None)
        if val is not None:
            return val
    if isinstance(result, tuple) and result:
        first = result[0]
        if (
            not isinstance(first, str | bytes)
            and (isinstance(first, Sequence) or hasattr(first, "shape"))
        ):
            return first
    return result


def _extract_media_audio(result: Any) -> Any:
    if isinstance(result, Mapping):
        return result.get("audio")
    audio = getattr(result, "audio", None)
    if audio is not None:
        return audio
    if isinstance(result, tuple) and len(result) >= 2:
        first = result[0]
        if (
            not isinstance(first, str | bytes)
            and (isinstance(first, Sequence) or hasattr(first, "shape"))
        ):
            return result[1]
    return None


def _cmd_render(args: argparse.Namespace) -> int:
    import torch

    from quantfunc.core.config import normalize_attention_backend
    from quantfunc.core.sol import SolConfig
    from quantfunc.pipelines.media import export_av_mp4, resolve_video_resolution

    try:
        arch = _normalize_cli_model(args.model)
        normalize_attention_backend(args.attention_backend)
        if args.sol_profile is not None:
            SolConfig.from_profile(args.sol_profile)
        vae_path = getattr(args, "vae_path", None)
        ref_latents_method = getattr(args, "ref_latents_method", None)
        rope_scale_x = getattr(args, "rope_scale_x", None)
        rope_scale_y = getattr(args, "rope_scale_y", None)
        refs_speedup = bool(getattr(args, "refs_speedup", False))
        split_step_arg = getattr(args, "split_step", None)
        use_two_stage_flag = bool(
            args.two_stage or args.two_stage_sharp or args.upscaler == "neural" or args.upscaler_path
        )
        rope_opts = _validate_cli_model_options(
            arch,
            connectors_path=args.connectors,
            vae_path=vae_path,
            ref_latents_method=ref_latents_method,
            rope_scale_x=rope_scale_x,
            rope_scale_y=rope_scale_y,
            audio_cond_noise_aug=args.audio_cond_noise_aug,
            refs_speedup=refs_speedup,
            split_step=split_step_arg,
            use_two_stage=use_two_stage_flag,
        )
        if (args.width is None) != (args.height is None):
            raise ValueError("Pass both --width and --height, or omit both.")
        if args.width is not None and (args.width <= 0 or args.height <= 0):
            raise ValueError("--width and --height must be positive integers.")
        if args.steps is not None and args.steps < 1:
            raise ValueError(f"--steps must be a positive integer (>= 1), got {args.steps!r}")
        h3_two_stage_total_steps: int | None = None
        h3_two_stage_split_step: int | None = None
        if arch == "minimax_h3" and use_two_stage_flag:
            h3_two_stage_total_steps = (
                int(args.steps) if args.steps is not None else (6 if args.flex_6step else 8)
            )
            h3_two_stage_split_step = _resolve_h3_two_stage_split_step(
                h3_two_stage_total_steps,
                split_step_arg,
            )
        if args.stage2_steps is not None and args.stage2_steps < 1:
            raise ValueError(f"--stage2-steps must be a positive integer (>= 1), got {args.stage2_steps!r}")
        if args.num_frames is not None and args.num_frames < 1:
            raise ValueError(f"--num-frames must be a positive integer (>= 1), got {args.num_frames!r}")
        if not (_SHARPNESS_MIN <= args.upscaler_sharpness <= _SHARPNESS_MAX):
            raise ValueError(
                f"--upscaler-sharpness must be in [{_SHARPNESS_MIN}, {_SHARPNESS_MAX}], "
                f"got {args.upscaler_sharpness!r}"
            )
        if args.cas_strength is not None and (not math.isfinite(args.cas_strength) or not (0.0 <= args.cas_strength <= 1.0)):
            raise ValueError(f"--cas-strength must be in [0.0, 1.0], got {args.cas_strength!r}")
        if not math.isfinite(args.fps) or args.fps <= 0.0:
            raise ValueError(f"--fps must be a positive finite number, got {args.fps!r}")

        for img_flag, img_val in (
            ("--first-frame", args.first_frame),
            ("--last-frame", args.last_frame),
        ):
            if img_val is not None and not Path(os.path.expanduser(img_val)).is_file():
                raise FileNotFoundError(f"{img_flag} image not found: {img_val}")
        for ref_val in args.ref_image:
            if not Path(os.path.expanduser(ref_val)).is_file():
                raise FileNotFoundError(f"--ref-image file not found: {ref_val}")

        if args.resolution is not None:
            default_scale = 1.5 if (args.variant == "ref2va" or (args.ref_image and not args.first_frame)) else 2.0
            eff_scale = args.scale if args.scale is not None else default_scale
            resolved_vr = resolve_video_resolution(
                args.resolution,
                args.aspect_ratio,
                upscale_factor=eff_scale,
            )
        else:
            resolved_vr = None

        eff_sampler = args.sampler
        if eff_sampler is None:
            if arch == "minimax_h3" and (args.flex_6step or args.two_stage_sharp):
                eff_sampler = "lcm"
            elif arch == "minimax_h3_image":
                eff_sampler = "euler"
            else:
                eff_sampler = "res_multistep"

        eff_variant = args.variant
        if arch == "qwenimage21" and eff_variant is None:
            eff_variant = "edit" if args.ref_image else "t2i"

        render_load_kw: dict[str, Any] = {
            "model_id": args.model_id,
            "transformer_path": args.transformer_path,
            "connectors_path": args.connectors,
            "attention_backend": args.attention_backend,
            "offload": args.offload,
            "dtype_name": args.dtype,
            "sampler": eff_sampler,
            "sol_profile": args.sol_profile,
            "variant": eff_variant,
        }
        if vae_path is not None:
            render_load_kw["vae_path"] = vae_path
        if ref_latents_method is not None:
            render_load_kw["ref_latents_method"] = ref_latents_method
        if rope_scale_x is not None:
            render_load_kw["rope_scale_x"] = rope_scale_x
        if rope_scale_y is not None:
            render_load_kw["rope_scale_y"] = rope_scale_y
        if refs_speedup:
            render_load_kw["refs_speedup"] = True

        pipe = _load_cli_pipeline(arch, **render_load_kw)

        lora_specs = _parse_lora_cli_specs(args.lora)
        if lora_specs and hasattr(pipe, "transformer") and callable(getattr(pipe.transformer, "set_loras", None)):
            pipe.transformer.set_loras(lora_specs)
        if (
            arch == "minimax_h3"
            and args.audio_cond_noise_aug is not None
            and hasattr(pipe, "transformer")
            and callable(getattr(pipe.transformer, "set_audio_cond_noise_aug", None))
        ):
            pipe.transformer.set_audio_cond_noise_aug(args.audio_cond_noise_aug)

        generator = torch.Generator(device="cpu").manual_seed(int(args.seed))
        default_out = "output.mp4" if arch in ("minimax_h3", "ltx25") else "output.png"
        out_path = Path(args.output or default_out)

        if arch == "minimax_h3":
            from quantfunc.pipelines.minimax_h3 import (
                build_h3_flex_sigmas,
                encode_h3_image_latent,
                make_minimax_h3_two_stage_stages,
            )
            from quantfunc.sampling.runner import MultiStageRunner

            h3_variant = (
                eff_variant
                if eff_variant in ("fl2va", "ref2va")
                else ("ref2va" if args.ref_image and not args.first_frame else "fl2va")
            )
            eff_scale = float(args.scale) if args.scale is not None else (1.5 if h3_variant == "ref2va" else 2.0)
            if args.width is not None and args.height is not None:
                stage1_w, stage1_h = int(args.width), int(args.height)
            else:
                vr = resolved_vr or resolve_video_resolution(
                    "768p",
                    args.aspect_ratio,
                    upscale_factor=eff_scale,
                )
                stage1_w, stage1_h = vr.stage1_width, vr.stage1_height
            num_frames = int(args.num_frames) if args.num_frames is not None else 124

            def _bind_h3_conditions(active_pipe: Any, w: int, h: int) -> None:
                xfm = getattr(active_pipe, "transformer", None)
                if xfm is None or not callable(getattr(xfm, "set_av_conditions", None)):
                    return
                want_pixels = _is_cond_select_active_for_cli(xfm, refs_speedup)
                if want_pixels:
                    from quantfunc.pipelines.media import pil_to_tensor
                if args.first_frame or args.last_frame:
                    kfs: list[dict[str, Any]] = []
                    if args.first_frame:
                        kf_first: dict[str, Any] = {
                            "frame_index": 0,
                            "latent": encode_h3_image_latent(active_pipe, args.first_frame, w, h),
                        }
                        if want_pixels:
                            kf_first["pixels"] = pil_to_tensor(
                                args.first_frame, size=(w, h), dtype=torch.float32, normalize="0_1"
                            )
                        kfs.append(kf_first)
                    if args.last_frame:
                        kf_last: dict[str, Any] = {
                            "frame_index": num_frames - 1,
                            "latent": encode_h3_image_latent(active_pipe, args.last_frame, w, h),
                        }
                        if want_pixels:
                            kf_last["pixels"] = pil_to_tensor(
                                args.last_frame, size=(w, h), dtype=torch.float32, normalize="0_1"
                            )
                        kfs.append(kf_last)
                    xfm.set_av_conditions(keyframes=kfs)
                elif args.ref_image:
                    refs: list[dict[str, Any]] = []
                    for p in args.ref_image:
                        ref_rec: dict[str, Any] = {
                            "kind": "image",
                            "latent": encode_h3_image_latent(active_pipe, p, w, h),
                        }
                        if want_pixels:
                            ref_rec["pixels"] = pil_to_tensor(
                                p, size=(w, h), dtype=torch.float32, normalize="0_1"
                            )
                        refs.append(ref_rec)
                    xfm.set_av_conditions(refs=refs)

            _bind_h3_conditions(pipe, stage1_w, stage1_h)

            use_two_stage = use_two_stage_flag
            if use_two_stage:
                assert h3_two_stage_total_steps is not None and h3_two_stage_split_step is not None
                total_steps = h3_two_stage_total_steps
                split_step = h3_two_stage_split_step
                schedule = "two_stage_sharp" if args.two_stage_sharp else ("standard" if args.flex_6step else None)
                upscaler_kind = "neural" if (args.upscaler == "neural" or args.upscaler_path) else "interp"

                def _rebuild_stage2(active_pipe: Any, stage: Any, _bundle: Any, call_kw: dict[str, Any]) -> dict[str, Any]:
                    sw = stage.width or int(round(stage1_w * eff_scale))
                    sh = stage.height or int(round(stage1_h * eff_scale))
                    _bind_h3_conditions(active_pipe, sw, sh)
                    return call_kw

                stages = make_minimax_h3_two_stage_stages(
                    variant=h3_variant,
                    width=stage1_w,
                    height=stage1_h,
                    num_frames=num_frames,
                    scale_by=eff_scale,
                    total_steps=total_steps,
                    split_step=split_step,
                    schedule=schedule,
                    guidance_scale=args.guidance_scale,
                    upscaler=upscaler_kind,
                    upscaler_model_path=args.upscaler_path,
                    upscaler_sharpness=args.upscaler_sharpness,
                    cas_strength=args.cas_strength,
                    stage2_conditioning_builder=_rebuild_stage2,
                    output_type="pil",
                )
                run_kw: dict[str, Any] = {"prompt": args.prompt, "generator": generator}
                if args.negative_prompt is not None:
                    run_kw["negative_prompt"] = args.negative_prompt
                result = MultiStageRunner(stages).run(pipe, **run_kw)
            else:
                call_kw = {
                    "prompt": args.prompt,
                    "width": stage1_w,
                    "height": stage1_h,
                    "num_frames": num_frames,
                    "num_inference_steps": int(args.steps) if args.steps is not None else (6 if args.flex_6step else 20),
                    "generator": generator,
                }
                if args.negative_prompt is not None:
                    call_kw["negative_prompt"] = args.negative_prompt
                if args.guidance_scale is not None:
                    call_kw["guidance_scale"] = args.guidance_scale
                if args.flex_6step:
                    call_kw["sigmas"] = build_h3_flex_sigmas(
                        call_kw["num_inference_steps"],
                        schedule="standard",
                    )[:-1]
                if "sigmas" in call_kw:
                    from quantfunc.sampling.res_multistep import bypass_explicit_sigma_shift

                    with bypass_explicit_sigma_shift(getattr(pipe, "scheduler", None)):
                        result = pipe(**call_kw)
                else:
                    result = pipe(**call_kw)
                from quantfunc.sampling.postprocess import apply_image_cas, resolve_cas_strength

                eff_cas = resolve_cas_strength(args.cas_strength, neural_upscaled=False)
                frames_raw = _extract_media_frames(result)
                sharpened = apply_image_cas(frames_raw, strength=eff_cas)
                if eff_cas > 0.0:
                    if hasattr(result, "frames"):
                        result.frames = sharpened
                    elif isinstance(result, list):
                        result = sharpened
                    elif isinstance(result, tuple):
                        if (
                            result
                            and not isinstance(result[0], str | bytes)
                            and (isinstance(result[0], Sequence) or hasattr(result[0], "shape"))
                        ):
                            result = (sharpened, *result[1:])
                        else:
                            result = tuple(sharpened)
                    elif isinstance(result, Mapping):
                        updated = dict(result)
                        for k in ("frames", "videos", "images"):
                            if updated.get(k) is not None:
                                updated[k] = sharpened
                                break
                        else:
                            updated["frames"] = sharpened
                        result = updated
                    elif hasattr(result, "videos"):
                        result.videos = sharpened
                    elif hasattr(result, "images"):
                        result.images = sharpened
                    else:
                        result = sharpened

            audio_vae = getattr(pipe, "audio_vae", None)
            audio_sr = int(
                getattr(audio_vae, "sample_rate", None)
                or getattr(getattr(audio_vae, "config", None), "sampling_rate", None)
                or 32000
            )
            export_av_mp4(
                _extract_media_frames(result),
                audio=_extract_media_audio(result),
                output_path=out_path,
                fps=args.fps,
                audio_sample_rate=audio_sr,
            )
            print(f"Rendered MiniMax-H3 video to {out_path}")
            return 0

        if arch == "ltx25":
            from quantfunc.pipelines.ltx25 import LTX2NeuralLatentUpscaler, make_ltx25_two_stage_stages
            from quantfunc.sampling.runner import MultiStageRunner
            from quantfunc.sampling.upscalers import InterpolateLatentUpscaler

            if args.width is not None and args.height is not None:
                width, height = int(args.width), int(args.height)
            elif resolved_vr is not None:
                width, height = resolved_vr.stage1_width, resolved_vr.stage1_height
            else:
                width, height = 768, 512
            num_frames = int(args.num_frames) if args.num_frames is not None else 121

            use_two_stage = bool(args.two_stage or args.upscaler == "neural" or args.upscaler_path)
            if use_two_stage:
                if args.upscaler == "neural" or args.upscaler_path:
                    if not args.upscaler_path:
                        raise ValueError("LTX-2.5 neural upscaling requires --upscaler-path.")
                    from diffusers import LTX2LatentUpsamplePipeline

                    up_pipe = LTX2LatentUpsamplePipeline.from_pretrained(
                        args.upscaler_path,
                        vae=getattr(pipe, "vae", None),
                        torch_dtype=_resolve_cli_dtype(args.dtype),
                    )
                    upscaler: Any = LTX2NeuralLatentUpscaler(up_pipe, vae=getattr(pipe, "vae", None))
                else:
                    upscaler = InterpolateLatentUpscaler(scale_by=float(args.scale or 2.0), canvas_multiple=32)
                stages = make_ltx25_two_stage_stages(
                    upscaler=upscaler,
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    stage1_steps=args.steps,
                    stage2_steps=args.stage2_steps,
                    guidance_scale=args.guidance_scale,
                    output_type="pil",
                )
                run_kw = {"prompt": args.prompt, "generator": generator}
                if args.negative_prompt is not None:
                    run_kw["negative_prompt"] = args.negative_prompt
                result = MultiStageRunner(stages).run(pipe, **run_kw)
            else:
                call_kw = {
                    "prompt": args.prompt,
                    "width": width,
                    "height": height,
                    "num_frames": num_frames,
                    "num_inference_steps": int(args.steps) if args.steps is not None else 20,
                    "generator": generator,
                }
                if args.negative_prompt is not None:
                    call_kw["negative_prompt"] = args.negative_prompt
                if args.guidance_scale is not None:
                    call_kw["guidance_scale"] = args.guidance_scale
                result = pipe(**call_kw)

            vocoder = getattr(pipe, "vocoder", None)
            audio_sr = int(getattr(vocoder, "output_sampling_rate", None) or 24000)
            export_av_mp4(
                _extract_media_frames(result),
                audio=getattr(result, "audio", None),
                output_path=out_path,
                fps=args.fps,
                audio_sample_rate=audio_sr,
            )
            print(f"Rendered LTX-2.5 video to {out_path}")
            return 0

        if arch == "krea2":
            from quantfunc.pipelines.krea2 import make_krea2_two_stage_stages
            from quantfunc.sampling.runner import MultiStageRunner

            width = int(args.width) if args.width is not None else 1024
            height = int(args.height) if args.height is not None else 1024
            if args.two_stage:
                stages = make_krea2_two_stage_stages(
                    width=width,
                    height=height,
                    scale_by=float(args.scale if args.scale is not None else 1.5),
                    stage1_steps=int(args.steps) if args.steps is not None else 8,
                    stage2_steps=int(args.stage2_steps) if args.stage2_steps is not None else 3,
                    denoise=float(args.denoise) if args.denoise is not None else 0.3,
                    guidance_scale=args.guidance_scale,
                    output_type="pil",
                )
                run_kw = {"prompt": args.prompt, "generator": generator}
                if args.negative_prompt is not None:
                    run_kw["negative_prompt"] = args.negative_prompt
                result = MultiStageRunner(stages).run(pipe, **run_kw)
            else:
                call_kw = {
                    "prompt": args.prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": int(args.steps) if args.steps is not None else 8,
                    "generator": generator,
                }
                if args.negative_prompt is not None:
                    call_kw["negative_prompt"] = args.negative_prompt
                if args.guidance_scale is not None:
                    call_kw["guidance_scale"] = args.guidance_scale
                result = pipe(**call_kw)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result.images[0].save(out_path)
            print(f"Rendered Krea-2 image to {out_path}")
            return 0

        if arch == "minimax_h3_image":
            call_kw = {
                "prompt": args.prompt,
                "width": int(args.width) if args.width is not None else 1024,
                "height": int(args.height) if args.height is not None else 1024,
                "generator": generator,
            }
            if args.steps is not None:
                call_kw["num_inference_steps"] = int(args.steps)
            if args.negative_prompt is not None:
                call_kw["negative_prompt"] = args.negative_prompt
            if args.guidance_scale is not None:
                call_kw["guidance_scale"] = args.guidance_scale
            if args.ref_image:
                call_kw["image"] = _open_cli_ref_images(args.ref_image)
            result = pipe(**call_kw)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result.images[0].save(out_path)
            print(f"Rendered MiniMax-H3-Image image to {out_path}")
            return 0

        if arch == "moss_image":
            call_kw = {
                "prompt": args.prompt,
                "width": int(args.width) if args.width is not None else 1024,
                "height": int(args.height) if args.height is not None else 1024,
                "generator": generator,
            }
            if args.steps is not None:
                call_kw["num_inference_steps"] = int(args.steps)
            if args.negative_prompt is not None:
                call_kw["negative_prompt"] = args.negative_prompt
            if args.guidance_scale is not None:
                call_kw["guidance_scale"] = args.guidance_scale
            if args.ref_image:
                call_kw["image"] = _open_cli_ref_images(args.ref_image)
            if ref_latents_method is not None:
                call_kw["ref_latents_method"] = ref_latents_method
            if rope_opts is not None:
                call_kw["rope_options"] = rope_opts
            result = pipe(**call_kw)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result.images[0].save(out_path)
            print(f"Rendered MOSS-Image image to {out_path}")
            return 0

        # qwenimage21
        default_qwen_steps = 25 if eff_variant == "transparent" else (8 if eff_variant == "edit" else 6)
        call_kw = {
            "prompt": args.prompt,
            "num_inference_steps": int(args.steps) if args.steps is not None else default_qwen_steps,
            "generator": generator,
        }
        if args.width is not None and args.height is not None:
            call_kw["width"] = int(args.width)
            call_kw["height"] = int(args.height)
        elif eff_variant != "edit":
            call_kw["width"] = 1024
            call_kw["height"] = 1024
        if args.negative_prompt is not None:
            call_kw["negative_prompt"] = args.negative_prompt
        if args.guidance_scale is not None:
            call_kw["guidance_scale"] = args.guidance_scale
        if args.ref_image:
            call_kw["image"] = _open_cli_ref_images(args.ref_image)
        xfm_qwen = getattr(pipe, "transformer", None)
        bound_qwen_pixels = False
        if (
            args.ref_image
            and _is_cond_select_active_for_cli(xfm_qwen, refs_speedup)
            and xfm_qwen is not None
            and callable(getattr(xfm_qwen, "set_ref_pixels", None))
        ):
            from quantfunc.pipelines.media import pil_to_tensor

            xfm_qwen.set_ref_pixels(
                [pil_to_tensor(p, dtype=torch.float32, normalize="0_1") for p in args.ref_image]
            )
            bound_qwen_pixels = True
        try:
            result = pipe(**call_kw)
        finally:
            if bound_qwen_pixels and xfm_qwen is not None:
                xfm_qwen.set_ref_pixels(None)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result.images[0].save(out_path)
        print(f"Rendered Qwen-Image-2.1 image to {out_path}")
        return 0
    except Exception as exc:
        print(f"Render failed: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``quantfunc`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="quantfunc",
        description="QuantFunc Python SDK command-line utilities.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doctor = subparsers.add_parser(
        "doctor",
        help="Inspect SDK environment, native engine status, and authentication.",
    )
    p_doctor.add_argument(
        "--check-update",
        action="store_true",
        default=False,
        help="Query remote release metadata for a newer native engine version.",
    )
    p_doctor.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_doctor.set_defaults(func=_cmd_doctor)

    # install-engine
    p_install = subparsers.add_parser(
        "install-engine",
        help="Download and verify native engine binaries into the user cache.",
    )
    p_install.add_argument("--device-idx", type=int, default=None, help="Target CUDA device index.")
    p_install.add_argument("--force", action="store_true", help="Re-download even if already installed.")
    p_install.add_argument("--engine-dir", default=None, help="Override engine cache directory.")
    p_install.add_argument("--base-url", default=None, help="Override HTTPS release base URL.")
    p_install.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_install.set_defaults(func=_cmd_install_engine)

    # update-engine
    p_update = subparsers.add_parser(
        "update-engine",
        help="Check for or apply native engine updates in the user cache.",
    )
    p_update.add_argument(
        "--check",
        action="store_true",
        default=False,
        help="Check for available engine updates without installing.",
    )
    p_update.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force reinstall of the latest engine release.",
    )
    p_update.add_argument(
        "--device",
        type=int,
        default=0,
        help="Target CUDA device index for engine selection (default: 0).",
    )
    p_update.add_argument("--engine-dir", default=None, help="Override engine cache directory.")
    p_update.add_argument("--base-url", default=None, help="Override HTTPS release base URL.")
    p_update.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_update.set_defaults(func=_cmd_update_engine)

    # convert-lora
    p_lora = subparsers.add_parser(
        "convert-lora",
        help="Convert a LoRA checkpoint into QuantFunc runtime format.",
    )
    p_lora.add_argument("--in", dest="in_path", required=True, help="Input LoRA .safetensors path.")
    p_lora.add_argument("--out", dest="out_path", required=True, help="Output .safetensors path.")
    p_lora.add_argument(
        "--model",
        dest="model_path",
        default=None,
        help="Optional base model checkpoint path for key mapping.",
    )
    p_lora.set_defaults(func=_cmd_convert_lora)

    # convert-checkpoint (alias: convert-int8)
    from quantfunc.core.checkpoint_convert import add_convert_arguments

    p_ckpt = subparsers.add_parser(
        "convert-checkpoint",
        aliases=["convert-int8"],
        help="Inspect or convert a checkpoint into canonical QuantFunc INT8 ConvRot format.",
    )
    add_convert_arguments(p_ckpt)
    p_ckpt.set_defaults(func=_cmd_convert_checkpoint)

    # estimate-vram
    p_vram = subparsers.add_parser(
        "estimate-vram",
        help="Estimate VRAM requirements for a QuantFunc checkpoint.",
    )
    p_vram.add_argument("weights", help="Path to checkpoint file or model directory.")
    p_vram.add_argument("--arch", default="auto", help="Model architecture override (default: auto).")
    p_vram.add_argument(
        "--vram-budget-mb",
        type=int,
        default=0,
        help="Optional VRAM budget cap in MiB (0 = automatic).",
    )
    p_vram.add_argument(
        "--offload-mode",
        choices=OFFLOAD_MODES,
        default="auto",
        help="Engine offload mode (default: auto).",
    )
    p_vram.add_argument("--device-id", type=int, default=0, help="Target device ID (default: 0).")
    p_vram.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_vram.set_defaults(func=_cmd_estimate_vram)

    # auth
    p_auth = subparsers.add_parser(
        "auth",
        help="Manage QuantFunc API key storage without exposing secrets in argv.",
    )
    auth_sub = p_auth.add_subparsers(dest="auth_command", required=True)

    p_auth_set = auth_sub.add_parser(
        "set-key",
        help="Store an API key securely from interactive prompt or --stdin.",
    )
    p_auth_set.add_argument(
        "--stdin",
        action="store_true",
        default=False,
        help="Read the API key from standard input instead of interactive prompt.",
    )
    p_auth_set.add_argument(
        "--keyfile",
        default=None,
        help="Optional path to config.json (defaults to ~/.config/quantfunc/config.json).",
    )
    p_auth_set.set_defaults(func=_cmd_auth_set_key)

    p_auth_status = auth_sub.add_parser(
        "status",
        help="Display current authentication status (key is always redacted).",
    )
    p_auth_status.add_argument(
        "--keyfile",
        default=None,
        help="Optional path to config.json.",
    )
    p_auth_status.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_auth_status.set_defaults(func=_cmd_auth_status)

    p_auth_clear = auth_sub.add_parser(
        "clear-key",
        help="Remove stored API key from config.json while preserving server_url and other settings.",
    )
    p_auth_clear.add_argument(
        "--keyfile",
        default=None,
        help="Optional path to config.json (defaults to ~/.config/quantfunc/config.json).",
    )
    p_auth_clear.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_auth_clear.set_defaults(func=_cmd_auth_clear_key)

    # serve
    p_serve = subparsers.add_parser(
        "serve",
        help="Start a local HTTP serving endpoint backed by ServingPipeline.",
    )
    p_serve.add_argument(
        "--model",
        required=True,
        help="Model architecture (minimax_h3, minimax_h3_image, moss_image, ltx25, krea2, qwenimage21).",
    )
    p_serve.add_argument("--model-id", required=True, help="Diffusers model ID or local model directory.")
    p_serve.add_argument("--transformer-path", "--transformer", dest="transformer_path", default=None, help="QuantFunc transformer weights path.")
    p_serve.add_argument("--vae-path", default=None, help="Optional QuantFunc VAE path (minimax_h3, minimax_h3_image, moss_image).")
    p_serve.add_argument("--connectors", default=None, help="Optional LTX-2.5 connectors .safetensors path.")
    p_serve.add_argument("--variant", default=None, help="Optional pipeline variant (e.g. 't2i' or 'edit').")
    p_serve.add_argument("--ref-latents-method", default=None, help="Default MOSS-Image ref_latents placement method (moss_image only).")
    p_serve.add_argument("--rope-scale-x", type=float, default=None, help="Default MOSS-Image RoPE X scale (moss_image only).")
    p_serve.add_argument("--rope-scale-y", type=float, default=None, help="Default MOSS-Image RoPE Y scale (moss_image only).")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host address (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind TCP port (default: 8000).")
    p_serve.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16", help="Model dtype.")
    p_serve.add_argument("--offload", choices=("none", "model", "low_vram"), default="none", help="CPU offload mode.")
    p_serve.add_argument("--attention-backend", default="auto", help="Attention backend (auto, int8, i4xi8, int4, fp16).")
    p_serve.add_argument("--sol-profile", default=None, help="Optional Sol sparse attention profile (off, balanced, quality, fast).")
    p_serve.add_argument(
        "--refs-speedup",
        action="store_true",
        default=False,
        help="Enable reference token selection speedup (minimax_h3, minimax_h3_image, moss_image, qwenimage21).",
    )
    p_serve.add_argument("--sampler", choices=("res_multistep", "euler", "lcm"), default=None, help="Initial sampler mode (auto per model if omitted).")
    p_serve.add_argument("--lora-dir", default=None, help="Authorized LoRA root directory (default: deny all LoRA paths).")
    p_serve.add_argument("--lora-registry", default=None, help="Optional JSON file mapping LoRA alias -> path.")
    p_serve.add_argument("--strict-lora-registry", action="store_true", default=False, help="Require LoRA requests to use registered aliases.")
    p_serve.add_argument("--media-dir", action="append", default=None, help="Authorized root directory for local media inputs.")
    p_serve.add_argument("--busy-timeout", type=float, default=30.0, help="Lock acquisition timeout in seconds (default: 30.0).")
    p_serve.add_argument("--stdlib", action="store_true", default=False, help="Force stdlib ThreadingHTTPServer instead of FastAPI/uvicorn.")
    p_serve.set_defaults(func=_cmd_serve)

    # render
    p_render = subparsers.add_parser(
        "render",
        help="Run a single-shot image or audio-video generation from the command line.",
    )
    p_render.add_argument(
        "--model",
        required=True,
        help="Model architecture (minimax_h3, minimax_h3_image, moss_image, ltx25, krea2, qwenimage21).",
    )
    p_render.add_argument("--model-id", required=True, help="Diffusers model ID or local model directory.")
    p_render.add_argument("--transformer-path", "--transformer", dest="transformer_path", default=None, help="QuantFunc transformer weights path.")
    p_render.add_argument("--vae-path", default=None, help="Optional QuantFunc VAE path (minimax_h3, minimax_h3_image, moss_image).")
    p_render.add_argument("--connectors", default=None, help="Optional LTX-2.5 connectors .safetensors path.")
    p_render.add_argument("--ref-latents-method", default=None, help="MOSS-Image ref_latents placement method (moss_image only).")
    p_render.add_argument("--rope-scale-x", type=float, default=None, help="MOSS-Image RoPE X scale (moss_image only).")
    p_render.add_argument("--rope-scale-y", type=float, default=None, help="MOSS-Image RoPE Y scale (moss_image only).")
    p_render.add_argument("--prompt", required=True, help="Text prompt.")
    p_render.add_argument("--negative-prompt", default=None, help="Optional negative prompt.")
    p_render.add_argument("--output", default=None, help="Output file path (.mp4 for video, .png for image).")
    p_render.add_argument("--resolution", default=None, help="Target resolution tier (320p, 480p, 720p, 768p, 1080p).")
    p_render.add_argument("--aspect-ratio", default="16:9", help="Target aspect ratio (default: 16:9).")
    p_render.add_argument("--width", type=int, default=None, help="Explicit width in pixels (pairs with --height).")
    p_render.add_argument("--height", type=int, default=None, help="Explicit height in pixels (pairs with --width).")
    p_render.add_argument("--num-frames", type=int, default=None, help="Number of video frames.")
    p_render.add_argument("--steps", type=int, default=None, help="Inference steps (or total steps for two-stage).")
    p_render.add_argument(
        "--split-step",
        type=int,
        default=None,
        help="Override MiniMax-H3 two-stage split step (0 < split_step < steps; default 1 for <=5 steps, 3 for 6..10).",
    )
    p_render.add_argument("--stage2-steps", type=int, default=None, help="Optional Stage-2 step count.")
    p_render.add_argument("--guidance-scale", type=float, default=None, help="Classifier-free guidance scale.")
    p_render.add_argument("--denoise", type=float, default=None, help="Stage-2 denoise fraction.")
    p_render.add_argument("--scale", type=float, default=None, help="Two-stage spatial upscale factor.")
    p_render.add_argument("--fps", type=float, default=24.0, help="Output video frame rate (default: 24.0).")
    p_render.add_argument("--two-stage", action="store_true", default=False, help="Enable two-stage upscaled refinement.")
    p_render.add_argument("--upscaler", choices=("interp", "neural"), default="interp", help="Latent upscaler backend.")
    p_render.add_argument("--upscaler-path", default=None, help="Path or repo ID for neural latent upscaler.")
    p_render.add_argument("--upscaler-sharpness", type=int, default=3, help="Neural upscaler sharpness tier (1..6).")
    p_render.add_argument("--flex-6step", action="store_true", default=False, help="Use Flex 6-step schedule (defaults sampler to lcm).")
    p_render.add_argument("--two-stage-sharp", action="store_true", default=False, help="Use Flex two_stage_sharp curve (defaults sampler to lcm).")
    p_render.add_argument(
        "--cas-strength",
        type=float,
        default=None,
        help="Post-decode sharpening strength in [0, 1].",
    )
    p_render.add_argument(
        "--audio-cond-noise-aug",
        type=float,
        default=None,
        help="MiniMax-H3 reference audio conditioning blend weight in [0, 1] (default: 1.0).",
    )
    p_render.add_argument("--sol-profile", default=None, help="Optional Sol sparse attention profile.")
    p_render.add_argument(
        "--refs-speedup",
        action="store_true",
        default=False,
        help="Enable reference token selection speedup (minimax_h3, minimax_h3_image, moss_image, qwenimage21).",
    )
    p_render.add_argument("--sampler", choices=("res_multistep", "euler", "lcm"), default=None, help="Sampling algorithm.")
    p_render.add_argument("--attention-backend", default="auto", help="Attention backend.")
    p_render.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16", help="Model dtype.")
    p_render.add_argument("--offload", choices=("none", "model", "low_vram"), default="model", help="CPU offload mode.")
    p_render.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_render.add_argument("--first-frame", default=None, help="Opening keyframe image path.")
    p_render.add_argument("--last-frame", default=None, help="Optional closing keyframe image path.")
    p_render.add_argument("--ref-image", action="append", default=[], help="Reference image path (repeatable).")
    p_render.add_argument("--variant", default=None, help="Optional pipeline variant.")
    p_render.add_argument("--lora", action="append", default=[], help="Optional LoRA spec (path or path:scale).")
    p_render.set_defaults(func=_cmd_render)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer process exit code."""
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if raw_argv and raw_argv[0] in ("convert-checkpoint", "convert-int8"):
        from quantfunc.core.checkpoint_convert import main as convert_checkpoint_main

        return int(convert_checkpoint_main(raw_argv[1:], prog=f"quantfunc {raw_argv[0]}"))
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
