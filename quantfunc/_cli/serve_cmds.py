"""CLI render, HTTP serve, parser builder, and entrypoint."""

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
from collections.abc import Iterator, Mapping, Sequence, Set as AbstractSet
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
    redact_api_key,
    validate_refine_options,
)
from quantfunc.core.registry import models_with_capability
from quantfunc.native.errors import (
    _CODE_METADATA,
    _DEFAULT_ACCOUNT_URL,
    _DEFAULT_UPGRADE_URL,
    AuthError,
    console_safe,
    is_allowed_guidance_url,
    normalize_guidance_code,
    redact_auth_secrets,
    sanitize_guidance_text,
)

from . import convert_cmds as _cvt
from . import diag_cmds as _diag
from . import engine_cmds as _eng


_SUPPORTED_CLI_MODELS: tuple[str, ...] = (
    "minimax_h3",
    "minimax_h3_image",
    "moss_image",
    "ltx25",
    "krea2",
    "qwenimage21",
    "qwen_image",
    "wan",
    "flux2",
    "flux3",
    "ideogram46",
    "zimage",
    "fibo2",
    "pssr",
    "openh3_regenerate",
    "seedvr2",
    "relayvsr",
    "flashvsr",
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
    "qwen_image": "qwen_image",
    "qwen-image": "qwen_image",
    "qwen-image-edit": "qwen_image",
    "qwen_image_edit": "qwen_image",
    "wan": "wan",
    "wan22": "wan",
    "wan2.2": "wan",
    "wan-2.2": "wan",
    "wan_2.2": "wan",
    "flux2": "flux2",
    "flux-2": "flux2",
    "flux_2": "flux2",
    "flux2-klein": "flux2",
    "flux3": "flux3",
    "flux-3": "flux3",
    "flux_3": "flux3",
    "ideogram46": "ideogram46",
    "ideogram-4.6": "ideogram46",
    "ideogram_4.6": "ideogram46",
    "ideogram-46": "ideogram46",
    "zimage": "zimage",
    "z-image": "zimage",
    "z_image": "zimage",
    "fibo2": "fibo2",
    "fibo-2": "fibo2",
    "fibo-2.0": "fibo2",
    "fibo_2": "fibo2",
    "pssr": "pssr",
    "openh3_regenerate": "openh3_regenerate",
    "openh3-regenerate": "openh3_regenerate",
    "openh3_regen": "openh3_regenerate",
    "openh3-regen": "openh3_regenerate",
    "seedvr2": "seedvr2",
    "seedvr-2": "seedvr2",
    "relayvsr": "relayvsr",
    "relay-vsr": "relayvsr",
    "flashvsr": "flashvsr",
    "flash-vsr": "flashvsr",
    "flashvsr+": "flashvsr",
}

class _RegistryCapabilitySet(AbstractSet[str]):
    """Zero-heavy-import, ``frozenset``-compatible dynamic view over registered ``ModelSpec`` capabilities."""

    def __init__(self, attr: str, *, extra: Sequence[str] | AbstractSet[str] = ()) -> None:
        self._attr = attr
        self._extra: frozenset[str] = frozenset(extra)

    def _materialize(self) -> frozenset[str]:
        from quantfunc.models._capabilities import BUILTIN_MODEL_CAPABILITIES

        return models_with_capability(
            self._attr,
            builtin_capabilities=BUILTIN_MODEL_CAPABILITIES,
            extra=self._extra,
        )

    @classmethod
    def _from_iterable(cls, it: Any) -> frozenset[str]:
        return frozenset(it)

    def __contains__(self, value: object) -> bool:
        return value in self._materialize()

    def __iter__(self) -> Iterator[str]:
        return iter(self._materialize())

    def __len__(self) -> int:
        return len(self._materialize())

    # Dynamic view over mutable model registry: intentionally unhashable to uphold
    # Python's hash-immutability invariant. Call `.copy()` for a hashable frozenset snapshot.
    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return repr(self._materialize())

    def __rand__(self, other: Any) -> frozenset[str]:
        if not isinstance(other, AbstractSet):
            return NotImplemented
        return frozenset(other) & self._materialize()

    def __ror__(self, other: Any) -> frozenset[str]:
        if not isinstance(other, AbstractSet):
            return NotImplemented
        return frozenset(other) | self._materialize()

    def __rsub__(self, other: Any) -> frozenset[str]:
        if not isinstance(other, AbstractSet):
            return NotImplemented
        return frozenset(other) - self._materialize()

    def __rxor__(self, other: Any) -> frozenset[str]:
        if not isinstance(other, AbstractSet):
            return NotImplemented
        return frozenset(other) ^ self._materialize()

    def copy(self) -> frozenset[str]:
        return self._materialize()

    def issubset(self, other: Any) -> bool:
        return self._materialize().issubset(other)

    def issuperset(self, other: Any) -> bool:
        return self._materialize().issuperset(other)

    def isdisjoint(self, other: Any) -> bool:
        return self._materialize().isdisjoint(other)

    def union(self, *others: Any) -> frozenset[str]:
        return self._materialize().union(*others)

    def intersection(self, *others: Any) -> frozenset[str]:
        return self._materialize().intersection(*others)

    def difference(self, *others: Any) -> frozenset[str]:
        return self._materialize().difference(*others)

    def symmetric_difference(self, other: Any) -> frozenset[str]:
        return self._materialize().symmetric_difference(other)


# Pipeline-only upscaler (not a @register_model transformer) that also supports --vae-path.
_PIPELINE_ONLY_VAE_PATH_MODELS: frozenset[str] = frozenset({"openh3_regenerate"})

_VAE_PATH_SUPPORTED_MODELS: AbstractSet[str] = _RegistryCapabilitySet(
    "supports_vae_path", extra=_PIPELINE_ONLY_VAE_PATH_MODELS
)

_UPSCALER_CLI_MODELS: frozenset[str] = frozenset({"pssr", "openh3_regenerate", "seedvr2", "relayvsr", "flashvsr"})

_REFS_SPEEDUP_SUPPORTED_MODELS: AbstractSet[str] = _RegistryCapabilitySet("supports_refs_speedup")

_REF_LATENTS_METHOD_MODELS: AbstractSet[str] = _RegistryCapabilitySet("supports_ref_latents_method")

_ROPE_SCALE_MODELS: AbstractSet[str] = _RegistryCapabilitySet("supports_rope_scale")

_SHARPNESS_MIN: int = 1

_SHARPNESS_MAX: int = 6

_SHARPNESS_DEFAULT: int = 1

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

_SUPPORTED_CLI_MODELS_SET: frozenset[str] = frozenset(_SUPPORTED_CLI_MODELS)


def _format_cli_capability_models(cap_models: AbstractSet[str]) -> str:
    return ", ".join(sorted(cap_models & _SUPPORTED_CLI_MODELS_SET))


def _normalize_cli_model(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Unsupported model {raw!r}; expected one of {_SUPPORTED_CLI_MODELS}")
    key = raw.strip().lower()
    canonical = _CLI_MODEL_ALIASES.get(key)
    if canonical is None:
        raise ValueError(f"Unsupported model {raw!r}; expected one of {_SUPPORTED_CLI_MODELS}")
    return canonical

def _parse_cli_devices(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        raise ValueError("--devices must be a non-empty comma-separated list of GPU indices (e.g. '0,1').")
    out: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok or not tok.isdigit():
            raise ValueError(f"Invalid GPU index {part!r} in --devices={raw!r}")
        idx = int(tok)
        if idx in seen:
            raise ValueError(f"Duplicate GPU index {idx} in --devices={raw!r}")
        seen.add(idx)
        out.append(idx)
    return out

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
    devices: str | Sequence[int] | None = None,
    parallel_strategy: str | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    upscale_factor: int | None = None,
) -> dict[str, float] | None:
    from quantfunc.native.errors import InvalidArgError
    from quantfunc.native.handle import validate_session_options

    if not isinstance(refs_speedup, bool):
        raise ValueError(f"--refs-speedup must be bool, got {refs_speedup!r}")
    if refs_speedup and arch not in _REFS_SPEEDUP_SUPPORTED_MODELS:
        raise ValueError(
            f"--refs-speedup is only supported for --model {_format_cli_capability_models(_REFS_SPEEDUP_SUPPORTED_MODELS)}."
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
            f"--vae-path is only supported for --model {_format_cli_capability_models(_VAE_PATH_SUPPORTED_MODELS)}."
        )
    if ref_latents_method is not None and arch not in _REF_LATENTS_METHOD_MODELS:
        raise ValueError(
            f"--ref-latents-method is only supported for --model {_format_cli_capability_models(_REF_LATENTS_METHOD_MODELS)}."
        )
    if (rope_scale_x is not None or rope_scale_y is not None) and arch not in _ROPE_SCALE_MODELS:
        raise ValueError(
            f"--ref-latents-method, --rope-scale-x, and --rope-scale-y are only supported for "
            f"--model {_format_cli_capability_models(_ROPE_SCALE_MODELS)}."
        )
    if ref_latents_method is not None:
        try:
            validate_session_options({"ref_latents_method": ref_latents_method}, model_arch=arch)
        except InvalidArgError as exc:
            raise ValueError(f"Invalid --ref-latents-method {ref_latents_method!r} for {arch}: {exc}") from exc
    rope_opts: dict[str, float] | None = None
    if rope_scale_x is not None or rope_scale_y is not None:
        rope_opts = {}
        if rope_scale_x is not None:
            rope_opts["scale_x"] = float(rope_scale_x)
        if rope_scale_y is not None:
            rope_opts["scale_y"] = float(rope_scale_y)
        try:
            validate_session_options({"rope_options": rope_opts}, model_arch=arch)
        except InvalidArgError as exc:
            raise ValueError(f"Invalid --rope-scale-x/--rope-scale-y option: {exc}") from exc
    if audio_cond_noise_aug is not None:
        if arch != "minimax_h3":
            raise ValueError("--audio-cond-noise-aug is only supported for --model minimax_h3.")
        if not math.isfinite(audio_cond_noise_aug) or not (0.0 <= audio_cond_noise_aug <= 1.0):
            raise ValueError(
                f"--audio-cond-noise-aug must be in [0.0, 1.0], got {audio_cond_noise_aug!r}"
            )
    parsed_devs = _parse_cli_devices(devices) if isinstance(devices, str) else list(devices) if devices is not None else None
    if parsed_devs is not None or parallel_strategy is not None:
        from quantfunc.core.config import ParallelConfig

        ParallelConfig(
            devices=parsed_devs or (0,),
            strategy=parallel_strategy or "auto",
        )
    if refine_steps is not None or refine_step_pct is not None or refine_step_anchor is not None:
        validate_refine_options(
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )
    if upscale_factor is not None:
        if arch not in ("relayvsr", "flashvsr"):
            raise ValueError("--upscale-factor is only supported for --model relayvsr or flashvsr.")
        if isinstance(upscale_factor, bool) or int(upscale_factor) not in (2, 4):
            raise ValueError(f"--upscale-factor must be 2 or 4, got {upscale_factor!r}")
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

def _pipe_accepts_kwarg(pipe: Any, name: str) -> bool:
    try:
        sig = inspect.signature(pipe)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False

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
    devices: Sequence[int] | None = None,
    parallel_strategy: str | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    license_path: str | None = None,
    upscale_factor: int | None = None,
    upscaler_path: str | None = None,
    draft_path: str | None = None,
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
        devices=devices,
        parallel_strategy=parallel_strategy,
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        upscale_factor=upscale_factor,
    )
    eff_parallel: dict[str, Any] | None = None
    if devices is not None or parallel_strategy is not None:
        eff_parallel = {}
        if devices is not None:
            eff_parallel["devices"] = list(devices)
        if parallel_strategy is not None:
            eff_parallel["strategy"] = parallel_strategy

    def _inject_shared_extras(fn: Any, target_kw: dict[str, Any]) -> None:
        for opt_k, opt_v in (
            ("parallel", eff_parallel),
            ("devices", list(devices) if devices is not None else None),
            ("license_path", license_path),
            ("refine_steps", refine_steps),
            ("refine_step_pct", refine_step_pct),
            ("refine_step_anchor", refine_step_anchor),
        ):
            if opt_v is not None and _pipe_accepts_kwarg(fn, opt_k):
                target_kw[opt_k] = opt_v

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
        _inject_shared_extras(load_minimax_h3_pipeline, h3_kw)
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
        _inject_shared_extras(load_minimax_h3_image_pipeline, h3i_kw)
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
        _inject_shared_extras(load_moss_image_pipeline, moss_kw)
        pipe = load_moss_image_pipeline(model_id, **moss_kw)
        _apply_moss_persistent_defaults(
            pipe,
            ref_latents_method=ref_latents_method,
            rope_opts=rope_opts,
        )
    elif arch == "ltx25":
        from quantfunc.pipelines.ltx25 import load_ltx25_pipeline

        ltx_kw: dict[str, Any] = {
            "transformer_path": transformer_path,
            "connectors_path": connectors_path,
            "torch_dtype": torch_dtype,
            "attention_backend": eff_attn,
            "offload_mode": eff_offload,
            "scheduler": sampler,
            "deterministic_scheduler": True,
            "attach_hooks": True,
        }
        if refs_speedup:
            ltx_kw["refs_speedup"] = True
        _inject_shared_extras(load_ltx25_pipeline, ltx_kw)
        pipe = load_ltx25_pipeline(model_id, **ltx_kw)
    elif arch == "krea2":
        from quantfunc.pipelines.krea2 import load_krea2_pipeline

        krea_kw: dict[str, Any] = {
            "transformer_path": transformer_path,
            "torch_dtype": torch_dtype,
            "attention_backend": eff_attn,
            "offload_mode": eff_offload,
            "scheduler": sampler,
            "attach_hooks": True,
        }
        _inject_shared_extras(load_krea2_pipeline, krea_kw)
        pipe = load_krea2_pipeline(model_id, **krea_kw)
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
        _inject_shared_extras(load_qwenimage21_pipeline, qwen_kw)
        pipe = load_qwenimage21_pipeline(model_id, **qwen_kw)
    elif arch in ("qwen_image", "wan", "flux2", "flux3", "ideogram46", "zimage", "fibo2"):
        _loader_map = {
            "qwen_image": ("quantfunc.pipelines.qwen_image", "load_qwen_image_pipeline"),
            "wan": ("quantfunc.pipelines.wan", "load_wan_pipeline"),
            "flux2": ("quantfunc.pipelines.flux2", "load_flux2_pipeline"),
            "flux3": ("quantfunc.pipelines.flux3", "load_flux3_pipeline"),
            "ideogram46": ("quantfunc.pipelines.ideogram46", "load_ideogram46_pipeline"),
            "zimage": ("quantfunc.pipelines.zimage", "load_zimage_pipeline"),
            "fibo2": ("quantfunc.pipelines.fibo2", "load_fibo2_pipeline"),
        }
        mod_name, fn_name = _loader_map[arch]
        loader_fn = getattr(importlib.import_module(mod_name), fn_name)
        new_kw: dict[str, Any] = {
            "transformer_path": transformer_path,
            "torch_dtype": torch_dtype,
            "attention_backend": eff_attn,
            "offload_mode": eff_offload,
            "scheduler": sampler,
            "attach_hooks": True,
        }
        if vae_path is not None:
            new_kw["vae_path"] = vae_path
        if refs_speedup and arch in _REFS_SPEEDUP_SUPPORTED_MODELS:
            new_kw["refs_speedup"] = True
        if variant is not None and arch in ("fibo2", "qwen_image", "wan"):
            new_kw["variant"] = variant
        _inject_shared_extras(loader_fn, new_kw)
        primary_arg = model_id if model_id else transformer_path
        pipe = loader_fn(primary_arg, **new_kw)
        if arch in _REF_LATENTS_METHOD_MODELS or arch in _ROPE_SCALE_MODELS:
            _apply_moss_persistent_defaults(
                pipe,
                ref_latents_method=ref_latents_method,
                rope_opts=rope_opts,
            )
    elif arch == "pssr":
        from quantfunc.pipelines.pssr import load_pssr_pipeline

        pssr_kw: dict[str, Any] = {
            "draft_model_path": draft_path,
            "vae_path": vae_path,
            "attention_backend": eff_attn,
            "offload_mode": eff_offload or "auto",
            "parallel": eff_parallel,
            "devices": list(devices) if devices is not None else None,
        }
        _inject_shared_extras(load_pssr_pipeline, pssr_kw)
        pipe = load_pssr_pipeline(transformer_path or model_id, **pssr_kw)
    elif arch == "openh3_regenerate":
        from quantfunc.pipelines.openh3_regenerate import load_openh3_regenerate_pipeline

        regen_kw: dict[str, Any] = {
            "variant": variant or "regenerate_2k",
            "upscale_model_path": upscaler_path or (model_id if (transformer_path is not None and vae_path is not None) else None) or transformer_path or model_id,
            "parallel": eff_parallel,
            "devices": list(devices) if devices is not None else None,
        }
        if transformer_path is not None or vae_path is not None:
            from quantfunc.pipelines.minimax_h3 import load_minimax_h3_pipeline

            base_h3_kw: dict[str, Any] = {
                "transformer_path": transformer_path,
                "torch_dtype": torch_dtype,
                "attention_backend": eff_attn,
                "offload_mode": eff_offload,
            }
            if vae_path is not None:
                base_h3_kw["vae_path"] = vae_path
            _inject_shared_extras(load_minimax_h3_pipeline, base_h3_kw)
            base_h3 = load_minimax_h3_pipeline(model_id or transformer_path or vae_path or "", **base_h3_kw)
            regen_kw["transformer"] = getattr(base_h3, "transformer", None)
            regen_kw["vae"] = getattr(base_h3, "vae", None)
        _inject_shared_extras(load_openh3_regenerate_pipeline, regen_kw)
        pipe = load_openh3_regenerate_pipeline(**regen_kw)
    elif arch in ("seedvr2", "relayvsr", "flashvsr"):
        from quantfunc.pipelines.vsr import (
            QuantFuncFlashVSRPipeline,
            QuantFuncRelayVSRPipeline,
            QuantFuncSeedVR2Pipeline,
        )

        vsr_cls_map = {
            "seedvr2": QuantFuncSeedVR2Pipeline,
            "relayvsr": QuantFuncRelayVSRPipeline,
            "flashvsr": QuantFuncFlashVSRPipeline,
        }
        vsr_cls = vsr_cls_map[arch]
        vsr_kw: dict[str, Any] = {
            "attention_backend": eff_attn,
            "offload_mode": eff_offload or "auto",
        }
        if eff_parallel is not None:
            vsr_kw["parallel_config"] = eff_parallel
        if license_path is not None and _pipe_accepts_kwarg(vsr_cls.from_pretrained, "license_path"):
            vsr_kw["license_path"] = license_path
        if arch == "seedvr2" and variant is not None:
            vsr_kw["variant"] = variant
        if arch in ("relayvsr", "flashvsr") and upscale_factor is not None:
            vsr_kw["upscale_factor"] = int(upscale_factor)
        pipe = vsr_cls.from_pretrained(transformer_path or model_id, vae_path or model_id, **vsr_kw)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported model architecture {arch!r}")

    if refine_steps is not None or refine_step_pct is not None or refine_step_anchor is not None:
        xfm = getattr(pipe, "transformer", None)
        if xfm is not None and callable(getattr(xfm, "set_refine_options", None)):
            xfm.set_refine_options(
                refine_steps=refine_steps,
                refine_step_pct=refine_step_pct,
                refine_step_anchor=refine_step_anchor,
            )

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
    parsed_devices = _parse_cli_devices(getattr(args, "devices", None))
    parallel_strategy = getattr(args, "parallel_strategy", None)
    refine_steps = getattr(args, "refine_steps", None)
    refine_step_pct = getattr(args, "refine_step_pct", None)
    refine_step_anchor = getattr(args, "refine_step_anchor", None)
    license_path = getattr(args, "license_path", None)
    _validate_cli_model_options(
        arch,
        connectors_path=args.connectors,
        vae_path=vae_path,
        ref_latents_method=ref_latents_method,
        rope_scale_x=rope_scale_x,
        rope_scale_y=rope_scale_y,
        refs_speedup=refs_speedup,
        devices=parsed_devices,
        parallel_strategy=parallel_strategy,
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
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

    eff_sampler = args.sampler or (
        "euler"
        if arch == "minimax_h3_image"
        else ("lcm" if arch == "minimax_h3" else "res_multistep")
    )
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
    if parsed_devices is not None:
        load_kw["devices"] = parsed_devices
    if parallel_strategy is not None:
        load_kw["parallel_strategy"] = parallel_strategy
    if refine_steps is not None:
        load_kw["refine_steps"] = refine_steps
    if refine_step_pct is not None:
        load_kw["refine_step_pct"] = refine_step_pct
    if refine_step_anchor is not None:
        load_kw["refine_step_anchor"] = refine_step_anchor
    if license_path is not None:
        load_kw["license_path"] = license_path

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
    except AuthError:
        raise
    except Exception as exc:
        print(f"Failed to start serve runtime: {_diag._sanitize_text(str(exc))}", file=sys.stderr)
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
    from quantfunc.core.config import normalize_attention_backend
    from quantfunc.core.sol import SolConfig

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
        parsed_devices = _parse_cli_devices(getattr(args, "devices", None))
        parallel_strategy = getattr(args, "parallel_strategy", None)
        refine_steps = getattr(args, "refine_steps", None)
        refine_step_pct = getattr(args, "refine_step_pct", None)
        refine_step_anchor = getattr(args, "refine_step_anchor", None)
        license_path = getattr(args, "license_path", None)
        upscale_factor = getattr(args, "upscale_factor", None)
        split_step_arg = getattr(args, "split_step", None)
        if arch not in _UPSCALER_CLI_MODELS and not (getattr(args, "prompt", None) or "").strip():
            raise ValueError(f"--prompt is required for --model {arch}")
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
            devices=parsed_devices,
            parallel_strategy=parallel_strategy,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
            upscale_factor=upscale_factor,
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

        import torch

        from quantfunc.pipelines.media import export_av_mp4, resolve_video_resolution

        if args.resolution is not None:
            default_scale = 2.0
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
            if arch == "minimax_h3_image":
                eff_sampler = "euler"
            elif arch == "minimax_h3":
                eff_sampler = "lcm"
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
        if parsed_devices is not None:
            render_load_kw["devices"] = parsed_devices
        if parallel_strategy is not None:
            render_load_kw["parallel_strategy"] = parallel_strategy
        if refine_steps is not None:
            render_load_kw["refine_steps"] = refine_steps
        if refine_step_pct is not None:
            render_load_kw["refine_step_pct"] = refine_step_pct
        if refine_step_anchor is not None:
            render_load_kw["refine_step_anchor"] = refine_step_anchor
        if license_path is not None:
            render_load_kw["license_path"] = license_path
        if upscale_factor is not None:
            render_load_kw["upscale_factor"] = upscale_factor
        if args.upscaler_path is not None:
            render_load_kw["upscaler_path"] = args.upscaler_path
        if getattr(args, "draft_path", None) is not None:
            render_load_kw["draft_path"] = args.draft_path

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
        default_out = "output.mp4" if arch in ("minimax_h3", "ltx25", "wan", *_UPSCALER_CLI_MODELS) else "output.png"
        out_path = Path(args.output or default_out)

        if arch == "minimax_h3":
            from quantfunc.pipelines.minimax_h3 import (
                H3_FLEX_STEP_CHOICES,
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
            eff_scale = float(args.scale) if args.scale is not None else 2.0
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
                schedule = (
                    "two_stage_sharp"
                    if args.two_stage_sharp
                    else (
                        "standard"
                        if (args.flex_6step or h3_two_stage_total_steps in H3_FLEX_STEP_CHOICES)
                        else None
                    )
                )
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

        if arch == "wan":
            call_kw = {
                "prompt": args.prompt,
                "width": int(args.width) if args.width is not None else 832,
                "height": int(args.height) if args.height is not None else 480,
                "num_frames": int(args.num_frames) if args.num_frames is not None else 81,
                "generator": generator,
            }
            if args.steps is not None:
                call_kw["num_inference_steps"] = int(args.steps)
            if args.negative_prompt is not None:
                call_kw["negative_prompt"] = args.negative_prompt
            if args.guidance_scale is not None:
                call_kw["guidance_scale"] = args.guidance_scale
            if args.first_frame is not None:
                call_kw["image"] = _open_cli_ref_images([args.first_frame])
            if rope_opts is not None and _pipe_accepts_kwarg(pipe, "rope_options"):
                call_kw["rope_options"] = rope_opts
            result = pipe(**call_kw)
            export_av_mp4(
                _extract_media_frames(result),
                audio=None,
                output_path=out_path,
                fps=args.fps,
            )
            print(f"Rendered Wan 2.2 video to {out_path}")
            return 0

        if arch in ("qwen_image", "flux2", "flux3", "ideogram46", "zimage", "fibo2"):
            if arch == "ideogram46":
                if args.negative_prompt is not None:
                    raise ValueError("--negative-prompt is not supported for --model ideogram46 (CFG-free).")
                if args.guidance_scale is not None:
                    raise ValueError("--guidance-scale is not supported for --model ideogram46 (CFG-free).")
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
            if (
                ref_latents_method is not None
                and arch in _REF_LATENTS_METHOD_MODELS
                and _pipe_accepts_kwarg(pipe, "ref_latents_method")
            ):
                call_kw["ref_latents_method"] = ref_latents_method
            if (
                rope_opts is not None
                and arch in _ROPE_SCALE_MODELS
                and _pipe_accepts_kwarg(pipe, "rope_options")
            ):
                call_kw["rope_options"] = rope_opts
            result = pipe(**call_kw)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result.images[0].save(out_path)
            print(f"Rendered {arch} image to {out_path}")
            return 0

        if arch in _UPSCALER_CLI_MODELS:
            src_path = getattr(args, "input_path", None) or args.first_frame or (args.ref_image[0] if args.ref_image else None)
            if src_path is None:
                raise ValueError(f"--model {arch} requires --input <video_or_image_path>")
            expanded_src = Path(os.path.expanduser(src_path))
            if not expanded_src.is_file():
                raise FileNotFoundError(f"Input file not found: {src_path}")
            if arch == "openh3_regenerate":
                from quantfunc.pipelines.minimax_h3 import _encode_h3_pixels_01_to_vae_input
                from quantfunc.pipelines.vsr import _read_video_with_audio

                frames_in, src_fps, src_audio, src_sr = _read_video_with_audio(str(expanded_src), torch)
                vid_bcthw = frames_in.permute(3, 0, 1, 2).unsqueeze(0).contiguous()
                pipe_vae = getattr(pipe, "vae", None)
                if pipe_vae is not None and callable(getattr(pipe_vae, "encode_pixels_to_normalized_latents", None)):
                    lat_in = pipe_vae.encode_pixels_to_normalized_latents(vid_bcthw)
                    res = pipe(latents=lat_in, seed=int(args.seed))
                elif pipe_vae is not None and callable(getattr(pipe_vae, "encode", None)):
                    enc_in = _encode_h3_pixels_01_to_vae_input(pipe_vae, vid_bcthw)
                    enc = pipe_vae.encode(enc_in)
                    if isinstance(enc, tuple):
                        enc = enc[0]
                    if hasattr(enc, "latent_dist") and callable(getattr(enc.latent_dist, "mode", None)):
                        lat_in = enc.latent_dist.mode()
                    elif hasattr(enc, "latent_dist") and callable(getattr(enc.latent_dist, "sample", None)):
                        lat_in = enc.latent_dist.sample()
                    elif hasattr(enc, "sample"):
                        lat_in = enc.sample
                    else:
                        lat_in = enc
                    norm_lat_fn = getattr(pipe_vae, "normalize_latents", None)
                    if callable(norm_lat_fn):
                        lat_in = norm_lat_fn(lat_in)
                    res = pipe(latents=lat_in, seed=int(args.seed))
                elif _pipe_accepts_kwarg(pipe, "video_frames"):
                    res = pipe(video_frames=frames_in, seed=int(args.seed))
                else:
                    raise RuntimeError(
                        "Open-H3-Regenerate CLI requires a pipeline with vae.encode() or video_frames input; "
                        "cannot forward raw RGB frames as latents."
                    )
                frames_out: Any = None
                if isinstance(res, Mapping):
                    for _k in ("frames", "videos", "images"):
                        if res.get(_k) is not None:
                            frames_out = res[_k]
                            break
                elif hasattr(res, "frames") or hasattr(res, "videos") or hasattr(res, "images"):
                    for _k in ("frames", "videos", "images"):
                        _val = getattr(res, _k, None)
                        if _val is not None:
                            frames_out = _val
                            break
                else:
                    frames_out = _extract_media_frames(res)
                if frames_out is None:
                    raise RuntimeError(
                        "Open-H3-Regenerate pipeline did not produce decoded frames for MP4 export."
                    )
                out_audio = _extract_media_audio(res)
                if out_audio is None:
                    out_audio = src_audio
                export_av_mp4(
                    frames_out,
                    audio=out_audio,
                    output_path=out_path,
                    fps=float(src_fps or args.fps),
                    audio_sample_rate=int(src_sr or 24000),
                )
                print(f"Executed Open-H3-Regenerate pipeline -> {out_path}")
                return 0
            if arch in ("seedvr2", "relayvsr", "flashvsr"):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                pipe.upscale_video(str(expanded_src), str(out_path))
                print(f"Upscaled video via {arch} to {out_path}")
                return 0
            from quantfunc.pipelines.vsr import _read_video_with_audio

            frames_in, src_fps, src_audio, src_sr = _read_video_with_audio(str(expanded_src), torch)
            pssr_kw: dict[str, Any] = {"mode": eff_variant or "fast"}
            if args.scale is not None:
                pssr_kw["scale"] = float(args.scale)
            res = pipe(frames_in, audio=src_audio, **pssr_kw)
            export_av_mp4(
                _extract_media_frames(res),
                audio=src_audio,
                output_path=out_path,
                fps=float(src_fps or args.fps),
                audio_sample_rate=int(src_sr or 24000),
            )
            print(f"Upscaled video via PSSR to {out_path}")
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
    except AuthError:
        raise
    except Exception as exc:
        print(f"Render failed: {_diag._sanitize_text(str(exc))}", file=sys.stderr)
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
    p_doctor.add_argument(
        "--print-gpu-id",
        action="store_true",
        default=False,
        help="Include anonymous Device ID (included by default; kept for compatibility).",
    )
    p_doctor.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_doctor.set_defaults(func=_diag._cmd_doctor)

    # update (primary unified manual updater)
    p_upd = subparsers.add_parser(
        "update",
        help="Manually check or update the QuantFunc native engine (and optionally the SDK package).",
    )
    p_upd.add_argument(
        "--check",
        action="store_true",
        default=False,
        help="Check for available engine updates without installing (read-only).",
    )
    p_upd.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print resolved target platform, version, and source URLs without writing to disk.",
    )
    upd_mode_group = p_upd.add_mutually_exclusive_group()
    upd_mode_group.add_argument(
        "--engine-only",
        action="store_true",
        default=False,
        help="Update only the native engine binaries (default).",
    )
    upd_mode_group.add_argument(
        "--upgrade-pkg",
        action="store_true",
        default=False,
        help="Upgrade the quantfunc Python package via pip first, then update the native engine.",
    )
    p_upd.add_argument(
        "--pkg-spec",
        default=None,
        help="Official QuantFunc PEP 508 package spec used with --upgrade-pkg.",
    )
    p_upd.add_argument("--version", default=None, help="Pin an explicit engine release version (X.Y.Z).")
    p_upd.add_argument(
        "--source",
        default="auto",
        help="Engine release source preference: auto, r2, or cn (default: auto; github/modelscope retired).",
    )
    p_upd.add_argument(
        "--mirror",
        choices=("auto", "global", "cn"),
        default=None,
        help="Mirror routing preference: auto, global, or cn (defaults to QF_ENGINE_MIRROR, then global).",
    )
    p_upd.add_argument("--cuda", default=None, help="Override CUDA major version (e.g. 12 or 13).")
    p_upd.add_argument("--sm", default=None, help="Override target GPU SM architecture (e.g. 89 or sm89).")
    p_upd.add_argument("--device", type=int, default=0, help="Target CUDA device index (default: 0).")
    p_upd.add_argument("--engine-dir", default=None, help="Override engine cache directory.")
    p_upd.add_argument("--base-url", default=None, help="Override HTTPS release base URL.")
    p_upd.add_argument(
        "--allow-private-mirror",
        action="store_true",
        default=False,
        help="Allow private/intranet HTTPS mirrors for --base-url (bypasses external proxy).",
    )
    p_upd.add_argument("--force", action="store_true", default=False, help="Force reinstall even if up to date.")
    p_upd.add_argument("-y", "--yes", action="store_true", default=False, help="Non-interactive confirmation.")
    p_upd.add_argument("--json", action="store_true", default=False, help="Emit single-object JSON output.")
    p_upd.set_defaults(func=_eng._cmd_update)

    # install-engine
    p_install = subparsers.add_parser(
        "install-engine",
        help="Download and verify native engine binaries into the user cache.",
    )
    p_install.add_argument("--device-idx", type=int, default=None, help="Target CUDA device index.")
    p_install.add_argument("--force", action="store_true", help="Re-download even if already installed.")
    p_install.add_argument("--version", default=None, help="Pin an explicit engine release version (X.Y.Z).")
    p_install.add_argument(
        "--source",
        default="auto",
        help="Engine release source preference: auto, r2, or cn (default: auto; github/modelscope retired).",
    )
    p_install.add_argument(
        "--mirror",
        choices=("auto", "global", "cn"),
        default=None,
        help="Mirror routing preference: auto, global, or cn (defaults to QF_ENGINE_MIRROR, then global).",
    )
    p_install.add_argument("--cuda", default=None, help="Override CUDA major version (e.g. 12 or 13).")
    p_install.add_argument("--sm", default=None, help="Override target GPU SM architecture (e.g. 89).")
    p_install.add_argument("--dry-run", action="store_true", default=False, help="Show planned install without downloading.")
    p_install.add_argument("--engine-dir", default=None, help="Override engine cache directory.")
    p_install.add_argument("--base-url", default=None, help="Override HTTPS release base URL.")
    p_install.add_argument(
        "--allow-private-mirror",
        action="store_true",
        default=False,
        help="Allow private/intranet HTTPS mirrors for --base-url.",
    )
    p_install.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_install.set_defaults(func=_eng._cmd_install_engine)

    # update-engine
    p_update = subparsers.add_parser(
        "update-engine",
        help="Check for or apply native engine updates in the user cache (alias of `quantfunc update --engine-only`).",
    )
    p_update.add_argument(
        "--check",
        action="store_true",
        default=False,
        help="Check for available engine updates without installing.",
    )
    p_update.add_argument("--dry-run", action="store_true", default=False, help="Show planned update without downloading.")
    p_update.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force reinstall of the latest engine release.",
    )
    p_update.add_argument("--version", default=None, help="Pin an explicit engine release version (X.Y.Z).")
    p_update.add_argument(
        "--source",
        default="auto",
        help="Engine release source preference: auto, r2, or cn (default: auto; github/modelscope retired).",
    )
    p_update.add_argument(
        "--mirror",
        choices=("auto", "global", "cn"),
        default=None,
        help="Mirror routing preference: auto, global, or cn (defaults to QF_ENGINE_MIRROR, then global).",
    )
    p_update.add_argument("--cuda", default=None, help="Override CUDA major version (e.g. 12 or 13).")
    p_update.add_argument("--sm", default=None, help="Override target GPU SM architecture (e.g. 89).")
    p_update.add_argument(
        "--device",
        type=int,
        default=0,
        help="Target CUDA device index for engine selection (default: 0).",
    )
    p_update.add_argument("--engine-dir", default=None, help="Override engine cache directory.")
    p_update.add_argument("--base-url", default=None, help="Override HTTPS release base URL.")
    p_update.add_argument(
        "--allow-private-mirror",
        action="store_true",
        default=False,
        help="Allow private/intranet HTTPS mirrors for --base-url.",
    )
    p_update.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_update.set_defaults(func=_eng._cmd_update_engine)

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
    p_lora.set_defaults(func=_cvt._cmd_convert_lora)

    # convert-checkpoint (alias: convert-int8)
    from quantfunc.core.checkpoint_convert import add_convert_arguments

    p_ckpt = subparsers.add_parser(
        "convert-checkpoint",
        aliases=["convert-int8"],
        help="Inspect or convert a checkpoint into canonical QuantFunc INT8 ConvRot format.",
    )
    add_convert_arguments(p_ckpt)
    p_ckpt.set_defaults(func=_cvt._cmd_convert_checkpoint)

    # clip-convert
    from quantfunc.tools.clip_convert import add_clip_convert_arguments

    p_clip_conv = subparsers.add_parser(
        "clip-convert",
        help="Convert a Fast CLIP text-encoder checkpoint into int8_convrot or a8w4 format.",
    )
    add_clip_convert_arguments(p_clip_conv)
    p_clip_conv.set_defaults(func=_cvt._cmd_clip_convert)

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
    p_vram.set_defaults(func=_diag._cmd_estimate_vram)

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
    p_auth_set.set_defaults(func=_diag._cmd_auth_set_key)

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
    p_auth_status.set_defaults(func=_diag._cmd_auth_status)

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
    p_auth_clear.set_defaults(func=_diag._cmd_auth_clear_key)

    # license
    p_lic = subparsers.add_parser(
        "license",
        help="Manage local machine license files.",
    )
    lic_sub = p_lic.add_subparsers(dest="license_command", required=True)

    p_lic_status = lic_sub.add_parser(
        "status",
        help="Inspect local license metadata and optional native tier state.",
    )
    p_lic_status.add_argument("--license-path", default=None, help="Explicit license file path override.")
    p_lic_status.add_argument("--device", type=int, default=0, help="Target CUDA device index (default: 0).")
    p_lic_status.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_lic_status.set_defaults(func=_diag._cmd_license_status)

    p_lic_act = lic_sub.add_parser(
        "activate",
        help="Activate a 7-day trial (--trial) or bind this machine to your account.",
    )
    p_lic_act.add_argument("--trial", action="store_true", default=False, help="Activate 7-day free trial instead of paid bind.")
    p_lic_act.add_argument("--license-path", default=None, help="Target license file path.")
    p_lic_act.add_argument("--keyfile", default=None, help="Optional config.json path.")
    p_lic_act.add_argument("--server-url", default=None, help="Override QuantFunc HTTPS server URL.")
    p_lic_act.add_argument("--machine-gpu-uuid", default=None, help="Explicit canonical machine GPU UUID.")
    p_lic_act.add_argument("--gpu-label", default=None, help="Optional human-readable GPU label for portal.")
    p_lic_act.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_lic_act.set_defaults(func=_diag._cmd_license_activate)

    p_lic_ref = lic_sub.add_parser(
        "refresh",
        help="Renew local machine license file.",
    )
    p_lic_ref.add_argument("--license-path", default=None, help="Target license file path.")
    p_lic_ref.add_argument("--keyfile", default=None, help="Optional config.json path.")
    p_lic_ref.add_argument("--server-url", default=None, help="Override QuantFunc HTTPS server URL.")
    p_lic_ref.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_lic_ref.set_defaults(func=_diag._cmd_license_refresh)

    # serve
    p_serve = subparsers.add_parser(
        "serve",
        help="Start a local HTTP serving endpoint backed by ServingPipeline.",
    )
    p_serve.add_argument(
        "--model",
        required=True,
        help=f"Model architecture ({', '.join(_SUPPORTED_CLI_MODELS)}).",
    )
    p_serve.add_argument("--model-id", required=True, help="Diffusers model ID or local model directory.")
    p_serve.add_argument("--transformer-path", "--transformer", dest="transformer_path", default=None, help="QuantFunc transformer weights path.")
    p_serve.add_argument("--vae-path", default=None, help="Optional QuantFunc VAE weights path.")
    p_serve.add_argument("--connectors", default=None, help="Optional LTX-2.5 connectors .safetensors path.")
    p_serve.add_argument("--variant", default=None, help="Optional pipeline variant (e.g. 't2i' or 'edit').")
    p_serve.add_argument("--ref-latents-method", default=None, help="Default ref_latents placement method (moss_image, qwen_image, flux2, flux3).")
    p_serve.add_argument("--rope-scale-x", type=float, default=None, help="Default RoPE X scale (moss_image, wan, flux2, fibo2).")
    p_serve.add_argument("--rope-scale-y", type=float, default=None, help="Default RoPE Y scale (moss_image, wan, flux2, fibo2).")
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
        help="Enable reference token selection speedup for supported reference-conditioning models.",
    )
    p_serve.add_argument("--sampler", choices=("res_multistep", "euler", "lcm"), default=None, help="Initial sampler mode (auto per model if omitted).")
    p_serve.add_argument("--lora-dir", default=None, help="Authorized LoRA root directory (default: deny all LoRA paths).")
    p_serve.add_argument("--lora-registry", default=None, help="Optional JSON file mapping LoRA alias -> path.")
    p_serve.add_argument("--strict-lora-registry", action="store_true", default=False, help="Require LoRA requests to use registered aliases.")
    p_serve.add_argument("--media-dir", action="append", default=None, help="Authorized root directory for local media inputs.")
    p_serve.add_argument("--busy-timeout", type=float, default=30.0, help="Lock acquisition timeout in seconds (default: 30.0).")
    p_serve.add_argument("--stdlib", action="store_true", default=False, help="Force stdlib ThreadingHTTPServer instead of FastAPI/uvicorn.")
    p_serve.add_argument("--devices", default=None, help="Comma-separated multi-GPU device indices (e.g. '0,1').")
    p_serve.add_argument("--parallel-strategy", choices=PARALLEL_STRATEGIES, default=None, help="Multi-GPU parallel strategy.")
    p_serve.add_argument("--refine-steps", type=int, default=None, help="Exact number of steps using step-level activation refinement in [0, 64] (recommended; mutually exclusive with --refine-step-pct).")
    p_serve.add_argument("--refine-step-pct", type=float, default=None, help="Legacy step-level activation refine percentage in [0, 100].")
    p_serve.add_argument("--refine-step-anchor", choices=REFINE_STEP_ANCHORS, default=None, help="Step-level refine anchor mode.")
    p_serve.add_argument("--license-path", default=None, help="Optional explicit license file path.")
    p_serve.set_defaults(func=_cmd_serve)

    # render
    p_render = subparsers.add_parser(
        "render",
        help="Run a single-shot image or audio-video generation from the command line.",
    )
    p_render.add_argument(
        "--model",
        required=True,
        help=f"Model architecture ({', '.join(_SUPPORTED_CLI_MODELS)}).",
    )
    p_render.add_argument("--model-id", required=True, help="Diffusers model ID or local model directory.")
    p_render.add_argument("--transformer-path", "--transformer", dest="transformer_path", default=None, help="QuantFunc transformer weights path.")
    p_render.add_argument("--vae-path", default=None, help="Optional QuantFunc VAE weights path.")
    p_render.add_argument("--connectors", default=None, help="Optional LTX-2.5 connectors .safetensors path.")
    p_render.add_argument("--ref-latents-method", default=None, help="ref_latents placement method (moss_image, qwen_image, flux2, flux3).")
    p_render.add_argument("--rope-scale-x", type=float, default=None, help="RoPE X scale (moss_image, wan, flux2, fibo2).")
    p_render.add_argument("--rope-scale-y", type=float, default=None, help="RoPE Y scale (moss_image, wan, flux2, fibo2).")
    p_render.add_argument("--prompt", default=None, help="Text prompt (required for generative models).")
    p_render.add_argument("--input", dest="input_path", default=None, help="Input video/image path for upscaler models (PSSR, VSR).")
    p_render.add_argument("--draft-path", default=None, help="Optional PSSR Draft 10L checkpoint path.")
    p_render.add_argument("--upscale-factor", type=int, default=None, help="Upscale factor for RelayVSR/FlashVSR (2 or 4).")
    p_render.add_argument("--devices", default=None, help="Comma-separated multi-GPU device indices (e.g. '0,1').")
    p_render.add_argument("--parallel-strategy", choices=PARALLEL_STRATEGIES, default=None, help="Multi-GPU parallel strategy.")
    p_render.add_argument("--refine-steps", type=int, default=None, help="Exact number of steps using step-level activation refinement in [0, 64] (recommended; mutually exclusive with --refine-step-pct).")
    p_render.add_argument("--refine-step-pct", type=float, default=None, help="Legacy step-level activation refine percentage in [0, 100].")
    p_render.add_argument("--refine-step-anchor", choices=REFINE_STEP_ANCHORS, default=None, help="Step-level refine anchor mode.")
    p_render.add_argument("--license-path", default=None, help="Optional explicit license file path.")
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
    p_render.add_argument(
        "--upscaler-sharpness",
        type=int,
        default=_SHARPNESS_DEFAULT,
        help="Neural upscaler sharpness tier (1..6, default: 1).",
    )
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
        help="Enable reference token selection speedup for supported reference-conditioning models.",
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
    try:
        return int(args.func(args))
    except AuthError as exc:
        print(_diag._format_cli_auth_error(exc), file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
