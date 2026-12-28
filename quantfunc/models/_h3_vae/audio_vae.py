"""MiniMax-H3 VAE native handle bridge (unified L0 NativeVaeHandle / LazyNativeVaeHandle)."""

from __future__ import annotations

import ctypes
import json
import logging
import math
import operator
import os
import re
import stat
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantfunc.core.config import (
    DEFAULT_SERVER_URL,
    MAX_VRAM_BUDGET_MB,
    AuthConfig,
    ParallelConfig,
    normalize_parallel_config,
    resolve_auth,
    resolve_vram_budget_mb,
    sync_native_auth_config,
    validate_runtime_memory_options,
)
from quantfunc.native import loader as _native_loader
from quantfunc.native.capi import (
    QF_DTYPE_BF16,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_ERR_INTERNAL,
    QF_OK,
    QF_UINT64_MAX,
    QF_VAE_COLOR_RAW,
    QF_VAE_COLOR_RGB_01,
    QF_VAE_ENC_FLAG_APPLY_LATENT_NORM,
    QF_VAE_ENC_FLAG_OUTPUT_IS_HOST,
    QF_VAE_ENC_FLAG_PIXELS_IS_HOST,
    QF_VAE_ENC_FLAG_RETURN_MOMENTS,
    QF_VAE_FLAG_APPLY_LATENT_DENORM,
    QF_VAE_FLAG_LATENT_IS_HOST,
    QF_VAE_FLAG_OUTPUT_IS_HOST,
    QF_VAE_FLAG_STILL_FRAME_SINGLE,
    QF_VAE_LAYOUT_BCTHW,
    QF_VAE_TEMPORAL_AUTO,
    ColdNeed,
    QFVaeCreateParams,
    QFVaeDecodeParams,
    QFVaeEncodeParams,
    QFVramEstimate,
)
from quantfunc.native.errors import UnsupportedError, raise_for_status
from quantfunc.native.handle import (
    MIN_ENGINE_VERSION_FOR_MULTIGPU,
    MIN_ENGINE_VERSION_FOR_V028_FEATURES,
    LazyNativeVaeHandle as _LazyNativeVaeHandle,
    NativeVaeHandle as _NativeVaeHandle,
    _enter_destroy_scope,
    _exit_destroy_scope,
    _queue_or_flush_discards,
    _refresh_cache_dir_best_effort,
    discard_live_handle,
    register_live_handle,
)
from quantfunc.native.installer import has_ready_so
from quantfunc.native.loader import (
    _bind_optional_vae_encode as bind_optional_vae_encode,
    describe_engine_version,
    has_native_vae_api,
    has_native_vae_encode_api,
    last_err,
    load_lib,
    resolve_effective_engine_version,
)
from . import header_probe as _hp
from . import image_vae as _iv


_DEFAULT_LOAD_LIB = load_lib

def resolve_vae_backend(backend: str = "auto") -> str:
    """Resolve VAE backend ('auto', 'native', or 'python'), with ``QF_VAE_BACKEND`` env override."""
    if not isinstance(backend, str):
        raise ValueError(f"Unsupported VAE backend {backend!r}; expected 'auto', 'native', or 'python'")
    arg_mode = backend.strip().lower()
    if not arg_mode or arg_mode not in _hp._VALID_VAE_BACKENDS:
        raise ValueError(f"Unsupported VAE backend {backend!r}; expected 'auto', 'native', or 'python'")

    raw_env = os.environ.get(_hp._ENV_VAE_BACKEND)
    if raw_env is not None:
        env_mode = raw_env.strip().lower()
        if env_mode:
            if env_mode not in _hp._VALID_VAE_BACKENDS:
                raise ValueError(
                    f"Unsupported {_hp._ENV_VAE_BACKEND}={raw_env!r}; expected 'auto', 'native', or 'python'"
                )
            return env_mode
    return arg_mode

def _require_qf_vae_dtype(dtype: torch.dtype, *, role: str) -> int:
    qf_dt = _hp._TORCH_TO_QF_VAE_DTYPE.get(dtype)
    if qf_dt is None:
        raise ValueError(
            f"Unsupported native VAE {role} dtype {dtype!r}; expected float32, float16, or bfloat16"
        )
    return qf_dt

def _validate_uint64_bytes(bytes_requested: int, *, caller: str = "unload_vram") -> int:
    if isinstance(bytes_requested, bool):
        raise ValueError(f"{caller} bytes_requested must fit uint64, not bool")
    req = operator.index(bytes_requested)
    if not 0 <= req <= QF_UINT64_MAX:
        raise ValueError(f"{caller} bytes_requested must fit uint64 [0, 2^64-1]")
    return req

def _is_physical_cuda_device(dev: torch.device) -> bool:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    if dev.index is None:
        return torch.cuda.device_count() > 0
    return 0 <= int(dev.index) < torch.cuda.device_count()

def _resolve_vae_producer_stream(tensor: torch.Tensor) -> int:
    if not tensor.is_cuda or not torch.cuda.is_available():
        return 0
    try:
        raw = int(getattr(torch.cuda.current_stream(tensor.device), "cuda_stream", 0) or 0)
        return raw if raw != 0 else _hp._CUDA_STREAM_LEGACY
    except Exception:
        return 0

def _resolve_latents_stats(
    info: H3VAECheckpointInfo,
    latents_mean: Sequence[float] | None,
    latents_std: Sequence[float] | None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lm_vals = (
        tuple(float(v) for v in latents_mean)
        if latents_mean is not None
        else (
            info.meta_latents_mean
            if info.meta_latents_mean is not None
            else (
                _hp.DEFAULT_LATENTS_MEAN
                if info.latent_channels == len(_hp.DEFAULT_LATENTS_MEAN)
                else None
            )
        )
    )
    ls_vals = (
        tuple(float(v) for v in latents_std)
        if latents_std is not None
        else (
            info.meta_latents_std
            if info.meta_latents_std is not None
            else (
                _hp.DEFAULT_LATENTS_STD
                if info.latent_channels == len(_hp.DEFAULT_LATENTS_STD)
                else None
            )
        )
    )
    if lm_vals is None and info.is_sealed:
        lm_vals = (0.0,) * info.latent_channels
    if ls_vals is None and info.is_sealed:
        ls_vals = (1.0,) * info.latent_channels
    if lm_vals is None or ls_vals is None:
        raise ValueError(
            f"Checkpoint has latent_channels={info.latent_channels} without latents_mean/latents_std"
        )
    return lm_vals, ls_vals

_resolve_vae_vram_budget_mb = resolve_vram_budget_mb

def _validate_regular_safetensors_path(path: str | os.PathLike[str]) -> str:
    p = os.fspath(path)
    if not p:
        raise ValueError("Checkpoint path must be a non-empty regular file path")
    try:
        st = os.stat(p)
    except OSError as exc:
        raise ValueError(f"Safetensors path is not an accessible regular file: {p!r} ({exc})") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Safetensors path is not a regular file: {p!r}")
    return p

def _validate_fp32_latents_stats(
    latent_channels: int,
    latents_mean: Sequence[float],
    latents_std: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    lm_t = torch.tensor(latents_mean, dtype=torch.float32)
    ls_t = torch.tensor(latents_std, dtype=torch.float32)
    if tuple(lm_t.shape) != (latent_channels,) or tuple(ls_t.shape) != (latent_channels,):
        raise ValueError("latents_mean and latents_std must be 1D tensors of length latent_channels")
    if not torch.isfinite(lm_t).all() or not torch.isfinite(ls_t).all() or not (ls_t > 0).all():
        raise ValueError("latents_mean must be finite and latents_std must be finite and > 0")
    return lm_t, ls_t

def _make_vae_create_params(
    lib: Any,
    *,
    weights_path: str | os.PathLike[str],
    device_id: int,
    config_dict: Mapping[str, Any] | None,
) -> QFVaeCreateParams:
    if isinstance(device_id, bool):
        raise ValueError("device_id must be a nonnegative int32, not bool")
    dev = operator.index(device_id)
    if not 0 <= dev < (1 << 31):
        raise ValueError("device_id must fit nonnegative int32")
    factory = getattr(lib, "qf_default_vae_create_params", None)
    params = factory() if callable(factory) else None
    if not isinstance(params, QFVaeCreateParams):
        params = QFVaeCreateParams()
    if not params.struct_size:
        params.struct_size = ctypes.sizeof(QFVaeCreateParams)
    wpath_bytes = os.fspath(weights_path).encode("utf-8")
    keep: list[bytes] = [wpath_bytes]
    params.weights_path = keep[0]
    params.device_id = dev
    if config_dict is not None:
        cfg_bytes = json.dumps(dict(config_dict), allow_nan=False, separators=(",", ":")).encode("utf-8")
        keep.append(cfg_bytes)
        params.config_json = keep[-1]
    else:
        params.config_json = None
    params._keep = keep
    return params

def _split_sensitive_create_cfg(
    config_dict: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    """Return a sanitized ``create_cfg`` without plaintext ``api_key``, plus the extracted secret."""
    if not config_dict:
        return {}, None
    safe_cfg = dict(config_dict)
    raw_secret = safe_cfg.pop("api_key", None)
    secret = str(raw_secret) if isinstance(raw_secret, str) and raw_secret else None
    return safe_cfg, secret

def _build_wire_create_cfg(
    safe_cfg: Mapping[str, Any] | None,
    secret_api_key: str | None,
) -> dict[str, Any] | None:
    """Re-inject ``api_key`` transiently for C-API invocation without storing plaintext in ``create_cfg``."""
    out = dict(safe_cfg) if safe_cfg else {}
    if secret_api_key:
        out["api_key"] = secret_api_key
    return out or None

def _redact_secret_text(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "<redacted>")
    return text

def _new_native_encode_params(lib: Any) -> QFVaeEncodeParams:
    bind_optional_vae_encode(lib)
    factory = getattr(lib, "qf_default_vae_encode_params", None)
    params = factory() if callable(factory) else None
    if not isinstance(params, QFVaeEncodeParams):
        params = QFVaeEncodeParams()
    if not params.struct_size:
        params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
    return params

def _acquire_native_lib_for_vae(dev_id: int, *, require_native: bool) -> Any | None:
    """Resolve and bind the host engine library for native VAE routing."""
    mod_patched = load_lib is not _DEFAULT_LOAD_LIB
    loader_patched = _native_loader.load_lib is not _DEFAULT_LOAD_LIB
    try:
        if mod_patched:
            return load_lib(device_id=dev_id)
        if loader_patched:
            return _native_loader.load_lib(device_id=dev_id)
        if _native_loader._LIB is not None:
            return _native_loader._LIB
        if not has_ready_so(device_id=dev_id):
            if require_native:
                raise RuntimeError(
                    "QuantFuncMiniMaxH3VideoVAE: backend='native' requested, but no QuantFunc engine library is installed"
                )
            return None
        return _native_loader.load_lib(device_id=dev_id, auto_install=False, check_updates=False)
    except Exception as exc:
        if require_native:
            raise RuntimeError(f"QuantFuncMiniMaxH3VideoVAE: failed to load native engine: {exc}") from exc
        _hp._logger.info("QuantFuncMiniMaxH3VideoVAE native engine load unavailable, falling back to Python: %s", exc)
        return None

def _try_load_native_vae_handle(
    info: H3VAECheckpointInfo,
    ckpt_path: Path,
    target_device: torch.device,
    compute_dtype: torch.dtype,
    *,
    dtype_arg: torch.dtype | str | None,
    attention_mode: str,
    sparse_attention: str | bool = "auto",
    eff_backend: str,
    vram_budget_bytes: int | None,
    latents_mean: Sequence[float],
    latents_std: Sequence[float],
    pinned_memory: bool = False,
    offload_mode: str = "auto",
    vram_budget_mb: int = 0,
    lazy: bool = True,
    parallel_cfg: ParallelConfig | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    api_key: str | None = None,
    server_url: str | None = None,
    license_path: str | os.PathLike[str] | None = None,
) -> _LazyNativeVaeHandle | None:
    attention_mode, norm_sparse = _hp._validate_attention_and_sparse(attention_mode, sparse_attention)
    opts_require_native = _hp._options_require_native(attention_mode, norm_sparse)
    if eff_backend == "python":
        if info.requires_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: this MiniMax-H3 VAE checkpoint requires native CUDA execution; "
                "backend='python' is not supported."
            )
        if opts_require_native:
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE: attention_mode={attention_mode!r}, sparse_attention={norm_sparse!r} "
                "requires native CUDA execution; backend='python' is not supported."
            )
        return None
    require_native = (eff_backend == "native") or info.requires_native or opts_require_native

    if target_device.type != "cuda":
        if info.requires_native:
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE: this MiniMax-H3 VAE checkpoint requires a CUDA device, got {target_device}"
            )
        if opts_require_native:
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE: attention_mode={attention_mode!r}, sparse_attention={norm_sparse!r} "
                f"requires a CUDA device, got {target_device}"
            )
        if require_native:
            raise RuntimeError(
                f"QuantFuncMiniMaxH3VideoVAE: backend='native' requires a CUDA device, got {target_device}"
            )
        return None
    if attention_mode == "sdpa":
        if info.requires_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: this checkpoint requires native execution; attention_mode='sdpa' is not supported"
            )
        if opts_require_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: sparse_attention='on' requires native CUDA execution; "
                "attention_mode='sdpa' is not supported"
            )
        if require_native:
            raise RuntimeError(
                "QuantFuncMiniMaxH3VideoVAE: backend='native' does not support attention_mode='sdpa'"
            )
        return None

    dev_id = (
        int(target_device.index)
        if target_device.index is not None
        else (
            int(parallel_cfg.primary_device)
            if (parallel_cfg is not None and parallel_cfg.devices)
            else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
        )
    )
    lib = _acquire_native_lib_for_vae(dev_id, require_native=require_native)
    if lib is None:
        if info.requires_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: this MiniMax-H3 VAE checkpoint requires an installed QuantFunc native engine"
            )
        if opts_require_native:
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE: attention_mode={attention_mode!r}, sparse_attention={norm_sparse!r} "
                "requires an installed QuantFunc native engine"
            )
        return None

    if not has_native_vae_api(lib):
        if info.requires_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: this MiniMax-H3 VAE checkpoint requires qf_vae_* C-API symbols "
                "(Engine >= 0.0.28); run `quantfunc update`."
            )
        if opts_require_native:
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE: attention_mode={attention_mode!r}, sparse_attention={norm_sparse!r} "
                "requires qf_vae_* C-API symbols; run `quantfunc update`."
            )
        if require_native:
            raise RuntimeError(
                "QuantFuncMiniMaxH3VideoVAE: backend='native' requested, but loaded engine library lacks qf_vae_* C-API symbols"
            )
        _hp._logger.info("QuantFuncMiniMaxH3VideoVAE loaded engine lacks qf_vae_* symbols, falling back to Python")
        return None

    if info.requires_native:
        is_real_or_versioned_lib = (
            isinstance(lib, ctypes.CDLL)
            or callable(getattr(lib, "qf_version", None))
            or getattr(lib, "_qf_engine_version", None) is not None
            or getattr(lib, "_qf_marker_version", None) is not None
        )
        if is_real_or_versioned_lib:
            eff_ver = resolve_effective_engine_version(lib)
            if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V028_FEATURES:
                ver_desc = describe_engine_version(lib, eff_ver)
                min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V028_FEATURES)
                raise UnsupportedError(
                    f"QuantFuncMiniMaxH3VideoVAE: this MiniMax-H3 VAE checkpoint requires QuantFunc Engine >= {min_str}, "
                    f"found {ver_desc}; run `quantfunc update`."
                )

    bind_optional_vae_encode(lib)

    if isinstance(dtype_arg, str) and dtype_arg.strip().lower() == "auto":
        cfg_compute_dtype = "auto"
    elif dtype_arg is None:
        cfg_compute_dtype = "auto"
    elif compute_dtype == torch.bfloat16:
        cfg_compute_dtype = "bf16"
    elif compute_dtype == torch.float16:
        cfg_compute_dtype = "fp16"
    else:
        cfg_compute_dtype = "auto"

    pinned_memory, offload_mode, vram_budget_mb = validate_runtime_memory_options(
        pinned_memory=pinned_memory,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
    )
    eff_budget_mb = _resolve_vae_vram_budget_mb(vram_budget_bytes, vram_budget_mb)
    create_cfg: dict[str, Any] = {
        "vae_arch": "auto" if info.is_sealed else _hp._ARCH_TO_NATIVE_VAE_ARCH[info.arch],
        "compute_dtype": cfg_compute_dtype,
        "attention_mode": attention_mode,
        "offload_mode": offload_mode,
        "pinned_memory": pinned_memory,
        "vram_budget_mb": eff_budget_mb,
        "temporal_mode": "sol_aligned",
        "pixel_mean": list(_hp.IMAGENET_MEAN),
        "pixel_std": list(_hp.IMAGENET_STD),
    }
    if norm_sparse != "auto":
        create_cfg["sparse_attention"] = norm_sparse
    if not info.is_sealed:
        create_cfg["latents_mean"] = [float(v) for v in latents_mean]
        create_cfg["latents_std"] = [float(v) for v in latents_std]

    explicit_api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
    explicit_server_url = server_url.strip() if isinstance(server_url, str) and server_url.strip() else None
    explicit_cache_dir = (
        os.fspath(cache_dir).strip()
        if cache_dir is not None and os.fspath(cache_dir).strip()
        else None
    )
    explicit_license_path = (
        os.fspath(license_path).strip()
        if license_path is not None and os.fspath(license_path).strip()
        else None
    )
    has_explicit_auth = any(
        v is not None
        for v in (explicit_api_key, explicit_server_url, explicit_cache_dir, explicit_license_path)
    )
    needs_auth = bool(info.is_sealed or info.is_4bit)

    def _coerce_auth_cfg(raw_auth: Any) -> AuthConfig | None:
        if raw_auth is None or isinstance(raw_auth, AuthConfig):
            return raw_auth
        raw_key = str(getattr(raw_auth, "api_key", "") or "").strip()
        raw_url = str(getattr(raw_auth, "server_url", "") or "").strip() or DEFAULT_SERVER_URL
        raw_cache = str(getattr(raw_auth, "cache_dir", "") or "").strip()
        raw_src = getattr(raw_auth, "source", None)
        if not isinstance(raw_src, str) or not raw_src:
            raw_src = "explicit" if explicit_api_key else ("config_file" if raw_key else "none")
        return AuthConfig(
            api_key=raw_key,
            server_url=raw_url,
            cache_dir=raw_cache,
            source=raw_src,
        )

    def _resolve_and_sync_wire_cfg(
        base_cfg: Mapping[str, Any],
        target_lib: Any,
        dev: int,
    ) -> dict[str, Any]:
        wire = dict(base_cfg)
        if needs_auth or has_explicit_auth:
            auth_cfg = resolve_auth(
                api_key=explicit_api_key,
                server_url=explicit_server_url,
                cache_dir=explicit_cache_dir,
                required=False,
            )
            sync_native_auth_config(target_lib, _coerce_auth_cfg(auth_cfg), device_id=dev)
            eff_api_key = (
                explicit_api_key
                if explicit_api_key is not None
                else (
                    getattr(auth_cfg, "api_key", None)
                    if needs_auth and getattr(auth_cfg, "api_key", None)
                    else None
                )
            )
            eff_server_url = (
                explicit_server_url
                if explicit_server_url is not None
                else (
                    getattr(auth_cfg, "server_url", None)
                    if needs_auth and getattr(auth_cfg, "server_url", None)
                    else None
                )
            )
            eff_cache_dir = (
                explicit_cache_dir
                if explicit_cache_dir is not None
                else (
                    getattr(auth_cfg, "cache_dir", None)
                    if needs_auth and getattr(auth_cfg, "cache_dir", None)
                    else None
                )
            )
            eff_license_path = (
                explicit_license_path
                if explicit_license_path is not None
                else (os.environ.get("QF_LICENSE_PATH", "").strip() if needs_auth else "")
            )
            if eff_api_key:
                wire["api_key"] = eff_api_key
            if eff_server_url:
                wire["server_url"] = eff_server_url
            if eff_cache_dir:
                wire["cache_dir"] = eff_cache_dir
            if eff_license_path:
                wire["license_path"] = eff_license_path
        else:
            sync_native_auth_config(target_lib, None, device_id=dev)
        return wire

    if parallel_cfg is not None:
        vae_wire = parallel_cfg.to_wire_dict(role="vae")
        if vae_wire is not None:
            eff_ver = resolve_effective_engine_version(lib)
            if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_MULTIGPU:
                ver_desc = describe_engine_version(lib, eff_ver)
                raise UnsupportedError(
                    f"Multi-GPU VAE requires QuantFunc Engine >= {'.'.join(str(x) for x in MIN_ENGINE_VERSION_FOR_MULTIGPU)}, "
                    f"found {ver_desc}; run `quantfunc update`."
                )
            create_cfg["parallel"] = vae_wire

    if lazy:
        return _LazyNativeVaeHandle(
            lib,
            weights_path=ckpt_path,
            device_id=dev_id,
            config_dict=create_cfg,
            wire_config_resolver=_resolve_and_sync_wire_cfg,
        )

    try:
        real = _NativeVaeHandle.create(
            lib,
            weights_path=ckpt_path,
            device_id=dev_id,
            config_dict=create_cfg,
            wire_config_resolver=_resolve_and_sync_wire_cfg,
        )
    except UnsupportedError as exc:
        if info.requires_native:
            raise
        if require_native:
            raise RuntimeError(str(exc)) from exc
        _hp._logger.info("QuantFuncMiniMaxH3VideoVAE native backend unsupported, falling back to Python: %s", exc)
        return None
    return _LazyNativeVaeHandle(
        lib,
        weights_path=ckpt_path,
        device_id=dev_id,
        config_dict=create_cfg,
        real_handle=real,
        wire_config_resolver=_resolve_and_sync_wire_cfg,
    )
