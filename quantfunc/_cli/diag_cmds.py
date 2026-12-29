"""CLI diagnostics, doctor, auth, and license subcommands."""

from __future__ import annotations

import argparse
import getpass
import importlib
import inspect
import json
import math
import os
import platform
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from quantfunc import __version__
from quantfunc.core.config import (
    DEFAULT_SERVER_URL,
    OFFLOAD_MODES,
    PARALLEL_STRATEGIES,
    REFINE_STEP_ANCHORS,
    _atomic_write_config_json,
    _normalize_plugin_promo_code,
    default_config_path,
    redact_api_key,
    resolve_auth,
    save_api_key,
    validate_api_key,
)
from quantfunc.core.registry import list_registered_models
from quantfunc.native.errors import (
    _CODE_METADATA,
    _DEFAULT_ACCOUNT_URL,
    _DEFAULT_UPGRADE_URL,
    _INVALID_API_KEY_DEFAULT_MSG,
    _INVALID_API_KEY_PURCHASE_PHRASE,
    AuthError,
    console_safe,
    is_allowed_guidance_url,
    normalize_guidance_code,
    redact_auth_secrets,
    sanitize_guidance_text,
)

from quantfunc.native.handle import (
    estimate_vram,
    get_license_tier_info,
    make_create_params,
)
from quantfunc.native.loader import (
    _DEVICE_ID_UUID_RE as _UUID_CANON_RE,
    _normalize_gpu_uuid,
    compute_machine_gpu_uuid as compute_machine_gpu_uuid,
    device_supports_native_bf16,
    has_native_license_tier_api,
    has_native_vae_api,
    has_native_vae_encode_api,
    load_lib,
    probe_machine_gpu_uuid as _loader_probe_machine_gpu_uuid,
    resolve_effective_engine_version,
    sanitize_device_id,
)
from . import engine_cmds as _eng


def _sanitize_text(text: str, raw_secret: str | None = None) -> str:
    cleaned = str(text)
    if raw_secret:
        cleaned = cleaned.replace(raw_secret, redact_api_key(raw_secret))
    cleaned = _eng._RAW_KEY_PATTERN.sub(lambda m: redact_api_key(m.group(0)), cleaned)
    return console_safe(cleaned)

def _probe_machine_gpu_uuid(device_id: int = 0) -> dict[str, Any]:
    """Probe whole-machine anonymous Device ID via L0 native ABI 17 or offline nvidia-smi fallback."""
    return _loader_probe_machine_gpu_uuid(device_id=device_id, allow_load=True)

def _safe_local_device_id() -> str | None:
    try:
        hw = _probe_machine_gpu_uuid()
        return sanitize_device_id(hw.get("machine_gpu_uuid") if isinstance(hw, Mapping) else None)
    except Exception:
        return None

def _probe_optional_packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in _eng._OPTIONAL_PACKAGES:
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

    engine_dir = str(_eng.default_engine_dir())
    install_state = _eng.engine_install_status()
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
            update_payload = _eng._serialize_update_info(_eng.check_engine_update())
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
    try:
        from quantfunc.native import loader as _loader

        loaded_lib = getattr(_loader, "_LIB", None)
        if loaded_lib is not None:
            eff_ver = resolve_effective_engine_version(loaded_lib)
            report["engine_capabilities"] = {
                "version": ".".join(str(x) for x in eff_ver) if eff_ver is not None else None,
                "vae_api": bool(has_native_vae_api(loaded_lib)),
                "vae_encode_api": bool(has_native_vae_encode_api(loaded_lib)),
                "native_bf16": bool(device_supports_native_bf16("cuda:0", lib=loaded_lib)),
            }
    except Exception:
        pass
    if update_payload is not None:
        report["engine_update"] = update_payload
    try:
        raw_hw = _probe_machine_gpu_uuid()
        hw_payload: dict[str, Any] = dict(raw_hw) if isinstance(raw_hw, Mapping) else {}
    except Exception:
        hw_payload = {}
    clean_dev_id = sanitize_device_id(hw_payload.get("machine_gpu_uuid"))
    hw_payload = {
        "machine_gpu_uuid": clean_dev_id,
        "machine_fingerprint_sha256": hw_payload.get("machine_fingerprint_sha256") if clean_dev_id else None,
        "physical_gpu_count": int(hw_payload.get("physical_gpu_count") or 0) if clean_dev_id else 0,
        "visible_gpu_count": int(hw_payload.get("visible_gpu_count") or 0) if clean_dev_id else 0,
        "used_nvml": bool(hw_payload.get("used_nvml", False)) if clean_dev_id else False,
        "source": str(hw_payload.get("source") or "unavailable") if clean_dev_id else "unavailable",
    }
    report["hardware_id"] = hw_payload
    report["machine_gpu_uuid"] = clean_dev_id
    report["device_id"] = clean_dev_id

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
        print(
            f"  Device ID:     {clean_dev_id or 'unavailable'} "
            f"(gpus={hw_payload.get('physical_gpu_count', 0)}, source={hw_payload.get('source')})"
        )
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

def _cmd_estimate_vram(args: argparse.Namespace) -> int:
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Weights path not found: {weights_path}", file=sys.stderr)
        return 1
    try:
        lib = load_lib(device_id=args.device_id, auto_install=False)
        arch_val = str(args.arch or "auto").strip()
        if arch_val.lower() != "auto":
            from . import serve_cmds as _srv

            arch_val = _srv._CLI_MODEL_ALIASES.get(arch_val.lower(), arch_val)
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
            "Run `quantfunc update` (or `quantfunc install-engine`) if the native engine is not yet installed.",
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
    from quantfunc.core.config import clear_api_key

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

def _default_license_file_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit is not None and str(explicit).strip():
        return Path(os.path.abspath(os.path.expanduser(os.fspath(explicit))))
    env_lic = os.environ.get("QF_LICENSE_PATH", "").strip()
    if env_lic:
        return Path(os.path.abspath(os.path.expanduser(env_lic)))
    if platform.system() == "Windows":
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata) / "quantfunc" / ".qf_license"
    return Path(default_config_path()).parent / ".qf_license"

def _post_license_json(
    server_url: str,
    endpoint: str,
    payload: Mapping[str, Any],
    *,
    api_key: str = "",
    plugin_promo_code: str = "",
) -> tuple[int, dict[str, Any]]:
    base = _eng.validate_https_url(server_url.rstrip("/")).rstrip("/")
    url = _eng.validate_https_url(f"{base}{endpoint}")
    body_bytes = json.dumps(dict(payload), allow_nan=False, separators=(",", ":")).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": f"quantfunc-sdk/{__version__}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    norm_promo = _normalize_plugin_promo_code(plugin_promo_code)
    if norm_promo:
        headers["X-QF-Plugin-Code"] = norm_promo
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        status = int(err.code)
        raw = err.read().decode("utf-8", errors="replace") if err.fp is not None else ""
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except ValueError:
        parsed = {"message": raw.strip()}
    if not isinstance(parsed, dict):
        parsed = {"message": str(parsed)}
    return status, parsed

def _format_cli_auth_error(exc: AuthError) -> str:
    dev_id = _safe_local_device_id()
    dev_suffix = f" | device_id: {dev_id}" if dev_id else ""
    if exc.guidance is not None:
        msg = sanitize_guidance_text(exc.guidance.message)
        up = exc.upgrade_url or exc.guidance.upgrade_url or _DEFAULT_UPGRADE_URL
        acc = exc.account_url or exc.guidance.account_url or _DEFAULT_ACCOUNT_URL
        return f"[{exc.guidance.error_code}] {msg} (pricing: {up} | account: {acc}{dev_suffix})"
    clean = _sanitize_text(redact_auth_secrets(str(exc)))
    if exc.error_code:
        up = exc.upgrade_url or _DEFAULT_UPGRADE_URL
        acc = exc.account_url or _DEFAULT_ACCOUNT_URL
        return f"[{exc.error_code}] {clean} (pricing: {up} | account: {acc}{dev_suffix})"
    return f"{clean} (device_id: {dev_id})" if dev_id else clean

def _format_license_http_error(status_code: int, body: Mapping[str, Any]) -> str:
    sources: list[Mapping[str, Any]] = [body]
    for nest_key in ("data", "error", "detail"):
        nested = body.get(nest_key)
        if isinstance(nested, Mapping):
            sources.append(nested)

    def _pick(keys: tuple[str, ...]) -> Any:
        for src in sources:
            for key in keys:
                val = src.get(key)
                if val not in (None, "") and not isinstance(val, Mapping):
                    return val
        return None

    def _pick_error_code() -> Any:
        fallback: Any = None
        for src in sources:
            for key in ("error_code", "code", "error"):
                val = src.get(key)
                if val in (None, "") or isinstance(val, Mapping) or isinstance(val, bool):
                    continue
                if isinstance(val, int) or (isinstance(val, str) and val.strip().isdigit()):
                    if fallback is None:
                        fallback = val
                    continue
                return val
        return fallback

    raw_code = _pick_error_code()
    norm_code = normalize_guidance_code(raw_code)
    if not norm_code:
        norm_code = {401: "API_KEY_REQUIRED", 409: "MACHINE_LIMIT_REACHED", 426: "UPGRADE_REQUIRED"}.get(
            int(status_code), ""
        )
    meta = _CODE_METADATA.get(norm_code)
    if meta is not None:
        _, _, def_upgrade, def_account, def_msg = meta
    else:
        def_upgrade, def_account, def_msg = (
            _DEFAULT_UPGRADE_URL,
            _DEFAULT_ACCOUNT_URL,
            f"Authorization notice ({status_code}).",
        )

    raw_upgrade = _pick(("upgrade_url",))
    raw_account = _pick(("account_url",))
    upgrade_url = (
        str(raw_upgrade).strip()
        if isinstance(raw_upgrade, str) and is_allowed_guidance_url(str(raw_upgrade).strip())
        else def_upgrade
    )
    account_url = (
        str(raw_account).strip()
        if isinstance(raw_account, str) and is_allowed_guidance_url(str(raw_account).strip())
        else def_account
    )

    if status_code == 409 or norm_code in ("MACHINE_LIMIT_REACHED", "TRIAL_ALREADY_USED"):
        if norm_code == "TRIAL_ALREADY_USED":
            base_msg = "Trial already activated for this account or machine GPU UUID (409 TRIAL_ALREADY_USED)."
            return f"{sanitize_guidance_text(base_msg)} (pricing: {upgrade_url} | account: {account_url})"
        tier = sanitize_guidance_text(str(_pick(("tier", "plan")) or "current")) or "current"
        used = _pick(("slots_used",))
        limit = _pick(("slots_limit", "max_machines"))
        slot_txt = f"{used}/{limit} " if (used is not None and limit is not None) else ""
        msg = (
            f"Machine limit reached for your {tier} plan ({slot_txt}device slots bound to account). "
            "Unbind a device in the Account Portal or upgrade your plan."
        )
        machines = _pick(("bound_machines", "machines"))
        if isinstance(machines, Sequence) and not isinstance(machines, str | bytes) and machines:
            labels = ", ".join(sanitize_guidance_text(str(m)) for m in machines[:5])
            msg = f"{msg} Bound devices: [{labels}]."
        return f"{sanitize_guidance_text(msg)} (pricing: {upgrade_url} | account: {account_url})"

    raw_msg = _pick(("user_message", "message", "detail"))
    clean_detail = (
        sanitize_guidance_text(str(raw_msg))
        if isinstance(raw_msg, str) and raw_msg.strip()
        else sanitize_guidance_text(def_msg)
    )
    if not clean_detail:
        clean_detail = sanitize_guidance_text(def_msg)
    if (
        (norm_code == "INVALID_API_KEY" or int(status_code) == 401)
        and clean_detail != _INVALID_API_KEY_DEFAULT_MSG
        and _INVALID_API_KEY_DEFAULT_MSG not in clean_detail
        and _INVALID_API_KEY_PURCHASE_PHRASE not in clean_detail.lower()
    ):
        clean_detail = f"{_INVALID_API_KEY_DEFAULT_MSG} ({clean_detail})"
    if norm_code:
        return f"[{norm_code}] {clean_detail} (pricing: {upgrade_url} | account: {account_url})"
    return _sanitize_text(
        f"License server error ({status_code}): {clean_detail} (pricing: {upgrade_url} | account: {account_url})"
    )

def _extract_signed_license_doc(resp_body: Mapping[str, Any]) -> dict[str, Any]:
    candidate = resp_body.get("license") if isinstance(resp_body.get("license"), Mapping) else resp_body
    if not isinstance(candidate, Mapping) or "payload" not in candidate or not isinstance(candidate.get("payload"), Mapping):
        raise ValueError("Server response did not contain a valid license document")
    return dict(candidate)

_FEATURE_WATERMARKED_FREE: int = 0x10
_FREE_WM_TIER_ID: str = "free_wm"
_FREE_WM_TIER_LABEL: str = "Perpetual Free (Watermarked)"
_FREE_WM_CAPABILITIES: tuple[str, ...] = (
    "INT4 inference",
    "Multi-GPU execution",
    "Commercial models (translucent watermark applied)",
)
_TIER_LABELS: dict[str, str] = {
    "trial": "Trial",
    "personal": "Personal",
    "vip": "VIP",
    "studio": "Studio",
    "team": "Team",
    "enterprise": "Enterprise",
}


def _format_tier_label(tier_id: str) -> str | None:
    norm = tier_id.strip().lower()
    if not norm:
        return None
    return _TIER_LABELS.get(norm, norm.upper())


def _decode_c_text(value: Any) -> str:
    if isinstance(value, bytes | bytearray):
        text = value.decode("utf-8", errors="replace")
    elif isinstance(value, str):
        text = value
    else:
        return ""
    return text.split("\x00", 1)[0]


def _parse_feature_mask(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _extract_native_license_info(info: Any) -> dict[str, Any]:
    return {
        "valid": bool(getattr(info, "valid", False)),
        "in_grace_period": bool(getattr(info, "in_grace_period", False)),
        "days_until_hard_cutoff": int(getattr(info, "days_until_hard_cutoff", 0) or 0),
        "gpu_count_bound": int(getattr(info, "gpu_count_bound", 0) or 0),
        "allow_pro_cards": bool(getattr(info, "allow_pro_cards", False)),
        "binding_epoch": int(getattr(info, "binding_epoch", 0) or 0),
        "lease_seq": int(getattr(info, "lease_seq", 0) or 0),
        "soft_refresh_at": int(getattr(info, "soft_refresh_at", 0) or 0),
        "hard_expire_at": int(getattr(info, "hard_expire_at", 0) or 0),
        "entitlement_end_at": int(getattr(info, "entitlement_end_at", 0) or 0),
        "feature_mask": _parse_feature_mask(getattr(info, "feature_mask", None)),
        "tier": _decode_c_text(getattr(info, "tier", None)),
        "mode": _decode_c_text(getattr(info, "mode", None)),
        "status_code": _decode_c_text(getattr(info, "status_code", None)),
    }


def _resolve_license_tier_display(
    native_info: Mapping[str, Any] | None,
    payload: Mapping[str, Any],
) -> tuple[bool, int | None, str | None]:
    raw_file_tier = payload.get("tier")
    file_tier = raw_file_tier.strip().lower() if isinstance(raw_file_tier, str) else ""
    file_mask = _parse_feature_mask(payload.get("feature_mask"))
    if native_info is not None:
        native_valid = bool(native_info.get("valid", False))
        native_tier = str(native_info.get("tier") or "").strip().lower()
        native_mask = _parse_feature_mask(native_info.get("feature_mask"))
        if native_valid and not native_tier and native_mask is None:
            eff_tier, eff_mask = file_tier, file_mask
        else:
            eff_tier, eff_mask = native_tier, native_mask
        is_free_wm = native_valid and (
            eff_tier == _FREE_WM_TIER_ID
            or (eff_mask is not None and bool(eff_mask & _FEATURE_WATERMARKED_FREE))
        )
        if is_free_wm:
            return True, eff_mask, _FREE_WM_TIER_LABEL
        return False, eff_mask, (_format_tier_label(eff_tier) if native_valid else None)

    is_free_wm = file_tier == _FREE_WM_TIER_ID or (
        file_mask is not None and bool(file_mask & _FEATURE_WATERMARKED_FREE)
    )
    if is_free_wm:
        return True, file_mask, _FREE_WM_TIER_LABEL
    return False, file_mask, _format_tier_label(file_tier)


def _cmd_license_status(args: argparse.Namespace) -> int:
    lic_path = _default_license_file_path(getattr(args, "license_path", None))
    file_doc: dict[str, Any] | None = None
    file_error: str | None = None
    if lic_path.is_file():
        try:
            raw = json.loads(lic_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                file_doc = raw
            else:
                file_error = "License file must contain a JSON object"
        except Exception as exc:
            file_error = _sanitize_text(str(exc))

    native_info: dict[str, Any] | None = None
    try:
        from quantfunc.native import loader as _loader

        lib = getattr(_loader, "_LIB", None)
        if lib is None:
            so_path = _eng.resolve_so_path()
            if so_path:
                lib = load_lib(so_path=so_path)
        if lib is not None and has_native_license_tier_api(lib):
            info = get_license_tier_info(lib, device_id=int(getattr(args, "device", 0)), license_path=str(lic_path))
            native_info = _extract_native_license_info(info)
    except Exception:
        native_info = None

    p_doc = file_doc.get("payload", {}) if isinstance(file_doc, dict) else {}
    p_map = p_doc if isinstance(p_doc, Mapping) else {}
    is_free_wm, eff_mask, tier_label = _resolve_license_tier_display(native_info, p_map)
    native_valid = bool(native_info is not None and native_info.get("valid"))
    native_tier = str(native_info.get("tier") or "").strip() if native_info is not None else ""
    native_mode = str(native_info.get("mode") or "").strip() if native_info is not None else ""
    raw_file_tier = p_map.get("tier")
    file_tier_norm = raw_file_tier.strip().lower() if isinstance(raw_file_tier, str) else ""
    file_mask = _parse_feature_mask(p_map.get("feature_mask"))
    file_is_free_wm = file_tier_norm == _FREE_WM_TIER_ID or (
        file_mask is not None and bool(file_mask & _FEATURE_WATERMARKED_FREE)
    )
    native_mask = _parse_feature_mask(native_info.get("feature_mask")) if native_info is not None else None
    eff_native_tier = native_tier or (_FREE_WM_TIER_ID if (native_valid and is_free_wm) else "")
    eff_native_tier_norm = eff_native_tier.lower()
    mask_conflicts_file = bool(
        native_valid and native_mask is not None and (is_free_wm != file_is_free_wm)
    )
    tier_conflicts_file = bool(
        mask_conflicts_file
        or (native_valid and eff_native_tier_norm and file_tier_norm and eff_native_tier_norm != file_tier_norm)
    )
    eff_report_tier = (
        (eff_native_tier or None)
        if (file_doc is not None and native_valid and (eff_native_tier or tier_conflicts_file))
        else raw_file_tier
    )
    eff_report_mode = (
        (native_mode or None)
        if (file_doc is not None and native_valid and (native_mode or tier_conflicts_file))
        else p_map.get("mode")
    )
    local_dev_id = _safe_local_device_id()
    bound_uuid = p_map.get("machine_gpu_uuid")
    clean_bound_uuid = sanitize_device_id(bound_uuid)
    report: dict[str, Any] = {
        "license_path": str(lic_path),
        "present": bool(file_doc is not None),
        "binding_scope": "uid",
        "device_id": local_dev_id or clean_bound_uuid,
        "tier": eff_report_tier,
        "tier_label": tier_label,
        "mode": eff_report_mode,
        "license_id": p_map.get("license_id"),
        "machine_gpu_uuid": bound_uuid,
        "gpu_count_bound": p_map.get("gpu_count_bound"),
        "binding_epoch": p_map.get("binding_epoch"),
        "lease_seq": p_map.get("lease_seq"),
        "soft_refresh_at": p_map.get("soft_refresh_at"),
        "hard_expire_at": p_map.get("hard_expire_at"),
        "entitlement_end_at": p_map.get("entitlement_end_at"),
        "feature_mask": eff_mask,
        "watermarked_free": is_free_wm,
        "capabilities": list(_FREE_WM_CAPABILITIES) if is_free_wm else [],
        "upgrade_url": None,
        "account_url": _DEFAULT_ACCOUNT_URL if is_free_wm else None,
        "file_error": file_error,
        "native_status": native_info,
    }
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        state_str = "present" if report["present"] else "not found"
        print(f"License status: {state_str} ({lic_path})")
        print(f"  Device ID:    {report['device_id'] or 'unavailable'}")
        if report["present"]:
            tier_text = (
                tier_label
                if is_free_wm
                else (
                    native_tier
                    if native_valid and native_tier
                    else (report["tier"] or "unknown")
                )
            )
            mode_text = (
                native_mode
                if (native_valid and native_mode)
                else ("unknown" if tier_conflicts_file else (report["mode"] or native_mode or "unknown"))
            )
            print(f"  Tier / Mode:  {tier_text} / {mode_text} (bound to account)")
            print(f"  Machine UUID: {report['machine_gpu_uuid'] or 'unknown'} (gpus={report['gpu_count_bound']})")
        elif is_free_wm:
            print(f"  Tier:         {tier_label}")
        if native_info is not None:
            print(
                f"  Native check: valid={native_info['valid']}, status={native_info['status_code']}, "
                f"grace={native_info['in_grace_period']}"
            )
        if is_free_wm:
            print(f"  Capabilities: {', '.join(_FREE_WM_CAPABILITIES)}")
            print(f"  Account:      {_DEFAULT_ACCOUNT_URL}")
        if file_error:
            print(f"  Warning:      {file_error}", file=sys.stderr)
    return 1 if file_error else 0

def _cmd_license_activate(args: argparse.Namespace) -> int:
    lic_path = _default_license_file_path(getattr(args, "license_path", None))
    raw_key = ""
    try:
        is_trial = bool(getattr(args, "trial", False))
        auth = resolve_auth(
            keyfile=getattr(args, "keyfile", None),
            server_url=getattr(args, "server_url", None),
            required=not is_trial,
        )
        raw_key = auth.api_key if auth is not None else ""
        server_url = auth.server_url if auth is not None else DEFAULT_SERVER_URL
        explicit_uuid = getattr(args, "machine_gpu_uuid", None)
        if explicit_uuid is not None:
            norm_uuid = _normalize_gpu_uuid(explicit_uuid)
            if not _UUID_CANON_RE.fullmatch(norm_uuid):
                raise ValueError(f"Invalid --machine-gpu-uuid {explicit_uuid!r}")
            hw = {"machine_gpu_uuid": norm_uuid, "physical_gpu_count": 1, "source": "explicit"}
        else:
            hw = _probe_machine_gpu_uuid()
            norm_uuid = hw.get("machine_gpu_uuid")
            if not norm_uuid:
                raise RuntimeError(
                    "No GPU UUID detected for machine activation. Run on a CUDA host or pass --machine-gpu-uuid."
                )

        endpoint = "/api/v1/license/trial/activate" if is_trial else "/api/v1/license/bind"
        req_body: dict[str, Any] = {
            "machine_gpu_uuid": norm_uuid,
            "gpu_count": int(hw.get("physical_gpu_count") or 1),
            "client_version": __version__,
        }
        gpu_label = getattr(args, "gpu_label", None)
        if gpu_label:
            req_body["gpu_models_summary" if is_trial else "gpu_label"] = str(gpu_label)

        promo_code = auth.plugin_promo_code if auth is not None else ""
        status, resp_body = _post_license_json(
            server_url, endpoint, req_body, api_key=raw_key, plugin_promo_code=promo_code
        )
        if status >= 400:
            print(_format_license_http_error(status, resp_body), file=sys.stderr)
            return 1
        doc = _extract_signed_license_doc(resp_body)
        _atomic_write_config_json(str(lic_path), doc)
        p = doc.get("payload", {})
        out = {
            "ok": True,
            "license_path": str(lic_path),
            "binding_scope": "uid",
            "tier": p.get("tier"),
            "mode": p.get("mode"),
            "license_id": p.get("license_id"),
            "machine_gpu_uuid": p.get("machine_gpu_uuid"),
            "binding_epoch": p.get("binding_epoch"),
            "lease_seq": p.get("lease_seq"),
        }
        if getattr(args, "json", False):
            print(json.dumps(out, indent=2, sort_keys=True))
        else:
            print(
                f"Activated {out['tier']} license {out['license_id']} for machine {out['machine_gpu_uuid']} "
                f"-> {lic_path}"
            )
        return 0
    except Exception as exc:
        print(f"License activation failed: {_sanitize_text(str(exc), raw_secret=raw_key)}", file=sys.stderr)
        return 1

def _cmd_license_refresh(args: argparse.Namespace) -> int:
    lic_path = _default_license_file_path(getattr(args, "license_path", None))
    raw_key = ""
    try:
        if not lic_path.is_file():
            raise FileNotFoundError(
                f"No license file found at {lic_path}. Run `quantfunc license activate` first."
            )
        cur_doc = json.loads(lic_path.read_text(encoding="utf-8"))
        if not isinstance(cur_doc, dict) or not isinstance(cur_doc.get("payload"), dict):
            raise ValueError(f"Invalid license JSON in {lic_path}")
        cur_payload = cur_doc["payload"]
        auth = resolve_auth(
            keyfile=getattr(args, "keyfile", None),
            server_url=getattr(args, "server_url", None),
            required=False,
        )
        raw_key = auth.api_key if auth is not None else ""
        server_url = auth.server_url if auth is not None else DEFAULT_SERVER_URL
        req_body = {
            "license_id": cur_payload.get("license_id"),
            "machine_gpu_uuid": cur_payload.get("machine_gpu_uuid"),
            "binding_epoch": cur_payload.get("binding_epoch"),
            "lease_seq": cur_payload.get("lease_seq"),
            "gpu_count": cur_payload.get("gpu_count_bound", 1),
            "client_version": __version__,
            "current_sig_ed25519": cur_doc.get("sig_ed25519", ""),
        }
        promo_code = auth.plugin_promo_code if auth is not None else ""
        status, resp_body = _post_license_json(
            server_url, "/api/v1/license/checkin", req_body, api_key=raw_key, plugin_promo_code=promo_code
        )
        if status >= 400:
            print(_format_license_http_error(status, resp_body), file=sys.stderr)
            return 1
        new_doc = _extract_signed_license_doc(resp_body)
        _atomic_write_config_json(str(lic_path), new_doc)
        p = new_doc.get("payload", {})
        out = {
            "ok": True,
            "license_path": str(lic_path),
            "binding_scope": "uid",
            "tier": p.get("tier"),
            "license_id": p.get("license_id"),
            "machine_gpu_uuid": p.get("machine_gpu_uuid"),
            "lease_seq": p.get("lease_seq"),
            "hard_expire_at": p.get("hard_expire_at"),
        }
        if getattr(args, "json", False):
            print(json.dumps(out, indent=2, sort_keys=True))
        else:
            print(f"Refreshed {out['tier']} license {out['license_id']} -> {lic_path}")
        return 0
    except Exception as exc:
        print(f"License refresh failed: {_sanitize_text(str(exc), raw_secret=raw_key)}", file=sys.stderr)
        return 1
