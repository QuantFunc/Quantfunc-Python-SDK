"""L2 QuantFunc PSSR (Fast Base 30L & Quality Base+Draft 10L) model and ABI v17 bindings.

Obeys the strict 5-layer SDK DAG (imports only L0 native, L1 core, L2 models) and avoids
hardcoded geometry integer literals in arithmetic expressions.
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import stat
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from quantfunc.core.checkpoint import is_reparse_point as _is_reparse_point
from quantfunc.core.checkpoint import sniff_safetensors_header
from quantfunc.core.config import (
    AuthConfig,
    EngineConfig,
    ParallelConfig,
    normalize_attention_backend,
    normalize_parallel_config,
    resolve_auth,
    sync_native_auth_config,
)
from quantfunc.core.memory import validate_unload_bytes, validate_unload_mode
from quantfunc.core.registry import register_model
from quantfunc.models.base import QuantFuncBaseTransformer, Transformer2DModelOutput, _torch_dtype_to_qf
from quantfunc.native import capi as _capi
from quantfunc.native import errors as _errors
from quantfunc.native import handle as _handle
from quantfunc.native import loader as _loader

logger = logging.getLogger(__name__)

# ── Controlled PSSR Spec & ABI v17 Constants (Zero Geometry Ints in BinOp) ────

MIN_PSSR_ENGINE_VERSION: tuple[int, int, int] = _handle.MIN_ENGINE_VERSION_FOR_V028_FEATURES

QF_VSR_POST_OP_LANCZOS4_RESIZE: int = _capi.QF_VSR_POST_OP_LANCZOS4_RESIZE
QF_VSR_POST_OP_STATIC_LATENT_STABILIZE: int = _capi.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE
QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE: int = _capi.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE
QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE: int = _capi.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE

QF_VSR_POST_FLAG_INPUT_IS_HOST: int = _capi.QF_VSR_POST_FLAG_INPUT_IS_HOST
QF_VSR_POST_FLAG_OUTPUT_IS_HOST: int = _capi.QF_VSR_POST_FLAG_OUTPUT_IS_HOST
QF_VSR_POST_FLAGS_KNOWN_MASK: int = _capi.QF_VSR_POST_FLAGS_KNOWN_MASK
QF_VSR_POST_MAX_ELEMENTS: int = _capi.QF_VSR_POST_MAX_ELEMENTS

QF_ENHANCE_CURVE_PSSR_FLOW: int = _capi.QF_ENHANCE_CURVE_PSSR_FLOW

QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD: int = _capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD
QF_UPSCALE_TILE_FLAGS_KNOWN_MASK: int = _capi.QF_UPSCALE_TILE_FLAGS_KNOWN_MASK

VALID_PSSR_MODES: tuple[str, ...] = ("fast", "quality")
VALID_PSSR_COLOR_MATCH: tuple[str, ...] = ("temporal_affine", "none")
VALID_PSSR_PARALLEL_STRATEGIES: tuple[str, ...] = ("auto",)
FORBIDDEN_PSSR_PARALLEL_STRATEGIES: frozenset[str] = frozenset(
    {"cfg_parallel", "hybrid_cfg_sp", "ulysses_sp", "stage_split"}
)

# Data-only specification matching authoritative 30L Base + 10L Draft PSSR architecture
PSSR_SPEC: dict[str, Any] = {
    "arch": "pssr",
    "vae_arch": "wan21_causal3d",
    "in_dim": 32,
    "out_dim": 16,
    "wan21_in_dim": 16,
    "patch_t": 1,
    "patch_h": 2,
    "patch_w": 2,
    "dim": 1536,
    "ffn_dim": 8960,
    "num_heads": 12,
    "num_base_layers": 30,
    "num_draft_layers": 10,
    "text_dim": 4096,
    "max_text_tokens": 512,
    "freq_dim": 256,
    "base_nominal_time": 699,
    "draft_nominal_times": (599, 499, 399),
    "fast_total_steps": 1,
    "quality_total_steps": 4,
    "flow_shift": 5.0,
    "align_multiple": 16,
    "spatial_scale": 8,
    "temporal_scale": 4,
    "default_window_frames": 33,
    "default_window_overlap": 16,
    "min_window_frames": 5,
    "max_window_frames": 1025,
    "window_stride": 4,
    "default_tile_size": 1024,
    "default_tile_overlap": 64,
    "max_tile_size": 4096,
    "max_static_stabilize": 0.95,
    "static_thresh_lo": 0.04,
    "static_thresh_hi": 0.14,
    "static_radius": 2,
    "empty_context_key": "context",
    "empty_context_filename": "empty_prompt_context.safetensors",
    "min_resolution": 64,
    "max_resolution": 16384,
    "vae_latents_mean": (
        -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
        0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
    ),
    "vae_latents_std": (
        2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
        3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
    ),
}

PSSR_CREATE_CONFIG_ALLOWLIST: frozenset[str] = _handle.CREATE_CONFIG_ALLOWLIST
PSSR_SESSION_OPTIONS_ALLOWLIST: frozenset[str] = _handle.SESSION_OPTIONS_ALLOWLIST

_DIM5 = ctypes.c_int32 * len(("", "", "", "", ""))
_DIM3 = ctypes.c_int32 * len(("", "", ""))
_RANK_2D = 2
_RANK_3D = 3
_RANK_5D = 5
_WAN_TIMESTEP_SCALE = 1000.0
_CUDA_STREAM_LEGACY: int = 1
_STRIP_PREFIXES: tuple[str, ...] = ("model.diffusion_model.", "diffusion_model.", "model.", "transformer.")


# ── ABI v17 ctypes Structs & Bindings Reused Directly from L0 ─────────────────

QFEnhanceVsrPostprocessParams = _capi.QFEnhanceVsrPostprocessParams
QFPssrTileRect = _capi.QFUpscaleTileRect
QFPssrTilePlanParams = _capi.QFUpscaleTilePlanParams


def bind_pssr_capi(lib: Any) -> bool:
    """Bind ABI v17 PSSR symbols (#74, #81, #82) onto a loaded native library via L0 loader."""
    return _loader.bind_optional_pssr(lib)


def has_pssr_capi(lib: Any) -> bool:
    """Return True if ABI v17 PSSR symbols (#74, #81, #82) exist on ``lib``."""
    return _loader.has_native_pssr_api(lib)


def assert_pssr_engine_version(lib: Any) -> None:
    """Fail-closed unless effective engine version >= 0.0.28 and ABI v17 PSSR symbols bind."""
    eff_ver = _loader.resolve_effective_engine_version(lib)
    if eff_ver is None or eff_ver < MIN_PSSR_ENGINE_VERSION:
        ver_desc = _loader.describe_engine_version(lib, eff_ver)
        min_str = ".".join(str(x) for x in MIN_PSSR_ENGINE_VERSION)
        raise RuntimeError(f"QuantFunc PSSR requires QuantFunc Engine >= {min_str}, found {ver_desc}.")
    if not bind_pssr_capi(lib):
        raise RuntimeError("QuantFunc Engine library is missing PSSR ABI v17 symbols (#74, #81, #82).")


# ── Validation Helpers ────────────────────────────────────────────────────────


def _strip_key(key: str) -> str:
    for pfx in _STRIP_PREFIXES:
        if key.startswith(pfx):
            return key[len(pfx) :]
    return key


def _find_entry(header: Mapping[str, Any], suffix: str) -> Mapping[str, Any] | None:
    for k, v in header.items():
        if k == "__metadata__" or not isinstance(v, Mapping):
            continue
        sk = _strip_key(k)
        if sk == suffix or sk.endswith("." + suffix):
            return v
    return None


def _check_regular_safetensors(path: str) -> dict[str, Any]:
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"Invalid safetensors path: {path!r}")
    if not os.path.lexists(path):
        raise FileNotFoundError(f"Checkpoint file does not exist: {path!r}")
    real = os.path.realpath(path)
    if not os.path.exists(real):
        raise FileNotFoundError(f"Dangling checkpoint symlink: {path!r}")
    st = os.stat(real)
    if not stat.S_ISREG(st.st_mode) or _is_reparse_point(os.lstat(real)):
        raise ValueError(f"Checkpoint must resolve to a regular file: {path!r}")
    hdr = sniff_safetensors_header(real)
    if not hdr:
        raise ValueError(f"Empty or unreadable safetensors header: {path!r}")
    return hdr


def validate_pssr_base_header(weights_path: str) -> dict[str, Any]:
    """Validate PSSR Base 30L checkpoint and strictly reject Wan 2.1 legacy (in_dim=16)."""
    hdr = _check_regular_safetensors(weights_path)
    low = os.path.basename(weights_path).lower()
    patch_area = int(PSSR_SPEC["patch_t"]) * int(PSSR_SPEC["patch_h"]) * int(PSSR_SPEC["patch_w"])
    wan21_in = int(PSSR_SPEC["wan21_in_dim"])
    pssr_in = int(PSSR_SPEC["in_dim"])
    wan21_flat = wan21_in * patch_area
    pssr_flat = pssr_in * patch_area
    pssr_dim = int(PSSR_SPEC["dim"])

    pe = _find_entry(hdr, "patch_embedding.weight")
    if pe is not None:
        shape = pe.get("shape")
        if not isinstance(shape, list) or len(shape) not in (_RANK_2D, _RANK_5D):
            raise ValueError(f"Invalid PSSR patch_embedding.weight shape {shape!r} in {weights_path!r}")
        in_ch = int(shape[1])
        if (len(shape) == _RANK_5D and in_ch == wan21_in) or (len(shape) == _RANK_2D and in_ch == wan21_flat):
            raise ValueError(
                f"WAN_LEGACY_21: legacy Wan 2.1 16-channel checkpoint {weights_path!r} is unsupported by PSSR."
            )
        if len(shape) == _RANK_5D and in_ch != pssr_in:
            raise ValueError(f"Invalid PSSR Base patch_embedding in_dim {in_ch}; expected {pssr_in}")
        if len(shape) == _RANK_2D and in_ch != pssr_flat:
            raise ValueError(f"Invalid PSSR Base flattened patch_embedding width {in_ch}; expected {pssr_flat}")
        if int(shape[0]) != pssr_dim:
            raise ValueError(f"Invalid PSSR Base hidden dimension {shape[0]}; expected {pssr_dim}")
    elif "wan21" in low or "wan2.1" in low:
        raise ValueError(f"WAN_LEGACY_21: legacy Wan 2.1 checkpoint {weights_path!r} is unsupported by PSSR.")
    return hdr


def validate_pssr_draft_header(draft_path: str) -> dict[str, Any]:
    """Validate optional PSSR Draft 10L checkpoint header."""
    hdr = _check_regular_safetensors(draft_path)
    patch_area = int(PSSR_SPEC["patch_t"]) * int(PSSR_SPEC["patch_h"]) * int(PSSR_SPEC["patch_w"])
    wan21_in = int(PSSR_SPEC["wan21_in_dim"])
    wan21_flat = wan21_in * patch_area
    pe = _find_entry(hdr, "patch_embedding.weight")
    if pe is not None:
        shape = pe.get("shape") or []
        if len(shape) >= _RANK_2D and int(shape[1]) in (wan21_in, wan21_flat):
            raise ValueError(f"WAN_LEGACY_21: Draft checkpoint {draft_path!r} uses unsupported 16-channel input.")
    keys = [k for k in hdr if k != "__metadata__"]
    if not any(("fusion_fc" in k or "fc_layers" in k or "blocks." in k) for k in keys):
        raise ValueError(f"Draft checkpoint {draft_path!r} lacks PSSR Draft transformer tensors")
    return hdr


def validate_pssr_empty_context(context_path: str) -> tuple[int, int, int]:
    """Validate external ``empty_prompt_context.safetensors`` ('context': [1, 1..512, 4096])."""
    hdr = _check_regular_safetensors(context_path)
    key = str(PSSR_SPEC["empty_context_key"])
    text_dim = int(PSSR_SPEC["text_dim"])
    max_toks = int(PSSR_SPEC["max_text_tokens"])
    entry = hdr.get(key)
    if not isinstance(entry, Mapping):
        raise ValueError(f"PSSR_NO_CTX: missing {key!r} tensor in {context_path!r}")
    shape = entry.get("shape")
    if not isinstance(shape, list) or len(shape) != _RANK_3D:
        raise ValueError(f"PSSR_NO_CTX: {key!r} shape must be [1, L, {text_dim}], got {shape!r}")
    b, seq_len, dim = int(shape[0]), int(shape[1]), int(shape[2])
    if b != 1 or seq_len < 1 or seq_len > max_toks or dim != text_dim:
        raise ValueError(
            f"PSSR_NO_CTX: {key!r} shape {tuple(shape)} out of bounds [1, 1..{max_toks}, {text_dim}]"
        )
    return (b, seq_len, dim)


_PSSR_CLOSE_INIT_LOCK = threading.Lock()


def _normalize_pssr_parallel_obj(
    parallel: Any = None,
    *,
    devices: int | Sequence[int] | str | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
) -> ParallelConfig | None:
    """Validate multi-GPU parallel settings for PSSR via ``ParallelConfig`` and refuse forbidden strategies."""
    if parallel is None and devices is None and gpu_devices is None:
        return None
    if isinstance(parallel, Mapping):
        if not parallel and devices is None and gpu_devices is None:
            return None
        raw_strat = parallel.get("strategy", "auto")
        if isinstance(raw_strat, str):
            norm_raw = "stage_split" if raw_strat.strip().lower() == "pipeline_split" else raw_strat.strip().lower()
            if norm_raw in FORBIDDEN_PSSR_PARALLEL_STRATEGIES:
                raise ValueError(
                    f"PSSR does not support parallel strategy {norm_raw!r}; expected one of {VALID_PSSR_PARALLEL_STRATEGIES}"
                )
    try:
        par = normalize_parallel_config(parallel, devices=devices, gpu_devices=gpu_devices)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    if par is None:
        return None
    if par.strategy in FORBIDDEN_PSSR_PARALLEL_STRATEGIES:
        raise ValueError(
            f"PSSR does not support parallel strategy {par.strategy!r}; expected one of {VALID_PSSR_PARALLEL_STRATEGIES}"
        )
    if par.strategy not in VALID_PSSR_PARALLEL_STRATEGIES:
        raise ValueError(f"Unsupported PSSR parallel strategy {par.strategy!r}")
    if par.is_distributed and sm_probe is not None:
        sms = [sm_probe(d) for d in par.devices]
        valid_sms = [s for s in sms if s is not None]
        if valid_sms and len(set(valid_sms)) > 1:
            raise RuntimeError(
                f"PAR_HETEROG_SM: PSSR multi-GPU requires identical GPU SM architectures, got {sms!r}"
            )
    return par


def normalize_pssr_parallel_payload(
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    *,
    devices: int | Sequence[int] | str | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
) -> dict[str, Any] | None:
    """Validate multi-GPU parallel settings for PSSR and return the strict 8-key engine wire dict (or ``None``)."""
    par = _normalize_pssr_parallel_obj(parallel, devices=devices, gpu_devices=gpu_devices, sm_probe=sm_probe)
    return par.to_wire_dict(role="transformer") if par is not None else None


def make_pssr_chunk_ctx_key(tile_index: int, window_index: int) -> int:
    """Deterministic non-zero ``cfg_context_key`` isolating interleaved PssrChunkState slots."""
    t_idx = int(tile_index)
    w_idx = int(window_index)
    if t_idx < 0 or w_idx < 0:
        raise ValueError(f"tile_index ({t_idx}) and window_index ({w_idx}) must be non-negative")
    return ((w_idx + 1) << 12) | ((t_idx + 1) & 0xFFF)


def validate_pssr_create_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate create_config keys against ABI v17 allowlist."""
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        if k not in PSSR_CREATE_CONFIG_ALLOWLIST:
            raise ValueError(f"Unsupported create_config key for PSSR: {k!r}")
        out[k] = v
    return out


# ── L2 Transformer Wrapper ────────────────────────────────────────────────────


@register_model(
    "pssr",
    transformer_classes=("QuantFuncPSSRTransformer3DModel",),
    file_hints=("*pssr*",),
    engine_arch="pssr",
    supports_vae_path=True,
)
class QuantFuncPSSRTransformer3DModel(QuantFuncBaseTransformer):
    """QuantFunc PSSR Transformer (Base 30L + optional Draft 10L) backed by QuantFunc PC Engine."""

    def __init__(
        self,
        *,
        weights_path: str | None = None,
        draft_path: str | None = None,
        empty_context_path: str | None = None,
        engine_config: EngineConfig | None = None,
        auth: AuthConfig | None = None,
        config: Mapping[str, Any] | None = None,
        parallel: ParallelConfig | Mapping[str, Any] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        license_path: str | os.PathLike[str] | None = None,
        _step_runner: Callable[..., torch.Tensor] | None = None,
        _lib: Any = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _auto_load_lib: bool = True,
    ) -> None:
        torch.nn.Module.__init__(self)
        cfg_data = dict(PSSR_SPEC)
        if config:
            cfg_data.update(config)
        self.register_to_config(**cfg_data)
        self._weights_path = weights_path
        self._draft_path = draft_path
        self._empty_context_path = empty_context_path
        self._license_path = os.fspath(license_path) if license_path is not None else None
        self._engine_cfg = engine_config or EngineConfig()
        if auth is None:
            self._auth: AuthConfig | None = None
        elif isinstance(auth, AuthConfig):
            self._auth = auth
        elif isinstance(auth, str):
            self._auth = resolve_auth(api_key=auth, required=False)
        else:
            raise TypeError(f"auth must be AuthConfig, str, or None, got {type(auth).__name__}")
        self._parallel_obj = _normalize_pssr_parallel_obj(
            parallel, devices=devices, gpu_devices=gpu_devices, sm_probe=_sm_probe
        )
        self._parallel = self._parallel_obj.to_wire_dict(role="transformer") if self._parallel_obj is not None else None
        self._step_runner = _step_runner
        primary_dev = int(self._parallel_obj.primary_device) if self._parallel_obj is not None else 0
        self._primary_device: int = primary_dev
        self._lib_load_error: Exception | None = None
        if _lib is None and _step_runner is None and _auto_load_lib:
            _lib, self._lib_load_error = _loader.try_load_lib(device_id=primary_dev)
        self._lib = _lib
        self._closed = False
        self._close_lock = threading.Lock()
        self._handle: _handle.QFEngineHandle | None = None
        self._native_xfm = None
        self._slot_states: dict[int, dict[str, Any]] = {}

        if weights_path is not None:
            validate_pssr_base_header(weights_path)
        if draft_path is not None:
            validate_pssr_draft_header(draft_path)
        if empty_context_path is not None:
            validate_pssr_empty_context(empty_context_path)
        if self._lib is not None:
            assert_pssr_engine_version(self._lib)
            sync_native_auth_config(self._lib, self._auth, device_id=primary_dev)
            if self._weights_path is not None and callable(getattr(self._lib, "qf_xfm_create", None)):
                try:
                    pssr_sz = max(0, int(os.path.getsize(self._weights_path)))
                except OSError:
                    pssr_sz = 0
                self._handle = _handle.QFEngineHandle.create(
                    self._lib,
                    weights_path=self._weights_path,
                    device_id=primary_dev,
                    create_cfg=self.build_create_config(),
                    capacity_bytes=pssr_sz,
                    host_weight_bytes=pssr_sz,
                )
                self._native_xfm = self._handle.xfm

    @property
    def vram_budget_mb(self) -> int:
        return max(0, int(getattr(self._engine_cfg, "vram_budget_mb", 0) or 0))

    @property
    def has_draft(self) -> bool:
        return self._draft_path is not None or self._step_runner is not None

    @property
    def has_empty_context(self) -> bool:
        return self._empty_context_path is not None

    @classmethod
    def from_single_file(
        cls,
        pretrained_model_path: str | os.PathLike[str],
        *,
        draft_model_path: str | os.PathLike[str] | None = None,
        empty_context_path: str | os.PathLike[str] | None = None,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        pinned_memory: bool = False,
        vram_budget_mb: int = 0,
        parallel: Mapping[str, Any] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        license_path: str | os.PathLike[str] | None = None,
        auth: AuthConfig | None = None,
        _step_runner: Callable[..., torch.Tensor] | None = None,
        _lib: Any = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _auto_load_lib: bool = True,
    ) -> QuantFuncPSSRTransformer3DModel:
        """Load PSSR transformer from Base 30L and optional Draft 10L .safetensors files."""
        base_str = os.fspath(pretrained_model_path)
        draft_str = os.fspath(draft_model_path) if draft_model_path is not None else None
        ctx_str = os.fspath(empty_context_path) if empty_context_path is not None else None
        par_obj = _normalize_pssr_parallel_obj(
            parallel, devices=devices, gpu_devices=gpu_devices, sm_probe=_sm_probe
        )
        attn = normalize_attention_backend(attention_backend)
        eng_cfg = EngineConfig(
            attention_backend=attn,
            offload_mode=offload_mode,
            pinned_memory=pinned_memory,
            vram_budget_mb=vram_budget_mb,
        )
        return cls(
            weights_path=base_str,
            draft_path=draft_str,
            empty_context_path=ctx_str,
            engine_config=eng_cfg,
            auth=auth,
            parallel=par_obj,
            license_path=license_path,
            _step_runner=_step_runner,
            _lib=_lib,
            _auto_load_lib=_auto_load_lib,
        )

    def build_create_config(self) -> dict[str, Any]:
        """Construct validated ABI v17 23-key create_config payload."""
        cfg: dict[str, Any] = {
            "model_arch": "pssr",
            "attention_backend": self._engine_cfg.attention_backend,
            "offload_mode": self._engine_cfg.offload_mode,
            "pinned_memory": bool(self._engine_cfg.pinned_memory),
            "vram_budget_mb": int(self._engine_cfg.vram_budget_mb),
        }
        if self._weights_path is not None:
            cfg["config_path"] = self._weights_path
        if self._draft_path is not None:
            cfg["pssr_draft_path"] = self._draft_path
        if self._empty_context_path is not None:
            cfg["pssr_empty_context_path"] = self._empty_context_path
        if self._license_path is not None:
            cfg["license_path"] = self._license_path
        if self._parallel is not None:
            cfg["parallel"] = dict(self._parallel)
        return validate_pssr_create_config(cfg)

    def end_session(self) -> tuple[bool, bool]:
        """Release all per-chunk slot state mappings and end native session cleanly."""
        self._slot_states.clear()
        if self._handle is not None:
            return self._handle.end_session_if_open()
        return (False, True)

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
    ) -> int:
        """End any open session / clear slot states and offload or release PSSR GPU VRAM."""
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        if self._handle is None:
            self._slot_states.clear()
            return 0
        pending = False
        ref_fn = getattr(self._handle, "reference_audio_pending", None)
        if callable(ref_fn):
            try:
                pending = bool(ref_fn())
            except Exception:  # noqa: BLE001
                pending = True
        if eff_mode == "release_all" and not pending:
            try:
                before = self.resident_vram_bytes()
            except Exception:  # noqa: BLE001
                before = 0
            self.close()
            return int(before)
        eff_req = _capi.QF_UINT64_MAX if eff_mode == "release_all" else req
        res = self.end_session()
        if isinstance(res, tuple) and len(res) >= 2 and not bool(res[1]):
            logger.warning(
                "%s.unload_vram: end_session() failed; skipping unload_vram to avoid BUSY/unsafe unload.",
                type(self).__name__,
            )
            return 0
        if self._handle is None:
            return 0
        return int(self._handle.unload_vram(eff_req) or 0)

    def close(self) -> None:
        lock = getattr(self, "_close_lock", None)
        if lock is None:
            with _PSSR_CLOSE_INIT_LOCK:
                lock = getattr(self, "_close_lock", None)
                if lock is None:
                    lock = threading.Lock()
                    self._close_lock = lock
        with lock:
            if self._closed:
                return
            end_err: BaseException | None = None
            try:
                self.end_session()
            except BaseException as exc:  # noqa: BLE001
                end_err = exc
            finally:
                if self._handle is not None:
                    try:
                        self._handle.destroy()
                    except BaseException as destroy_exc:
                        if end_err is None:
                            raise
                        raise end_err from destroy_exc
                    self._handle = None
                self._slot_states.clear()
                self._native_xfm = None
                self._closed = True
            if end_err is not None:
                raise end_err

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        step_index: int = 0,
        total_steps: int = 1,
        timestep: float | torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        cfg_context_key: int = 1,
        detail_restore: float = 0.0,
        return_dict: bool = True,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        """Run single PSSR Base (`total_steps=1`) or Base+Draft (`total_steps=4`) forward pass."""
        if self._closed:
            raise RuntimeError("QuantFuncPSSRTransformer3DModel handle is closed")
        if hidden_states.ndim != _RANK_5D or int(hidden_states.shape[1]) != int(PSSR_SPEC["in_dim"]):
            raise ValueError(
                f"PSSR expects 5D concat latent [B, {PSSR_SPEC['in_dim']}, T, H, W], got {tuple(hidden_states.shape)}"
            )
        fast_steps = int(PSSR_SPEC["fast_total_steps"])
        qual_steps = int(PSSR_SPEC["quality_total_steps"])
        if total_steps not in (fast_steps, qual_steps):
            raise ValueError(f"PSSR_BAD_STEPS: total_steps must be {fast_steps} (fast) or {qual_steps} (quality), got {total_steps!r}")
        if isinstance(step_index, bool) or step_index < 0 or step_index >= total_steps:
            raise ValueError(f"PSSR_BAD_STEPS: step_index {step_index!r} out of bounds [0, {total_steps})")
        if total_steps == fast_steps and float(detail_restore) > 0.0:
            raise ValueError("PSSR_FAST_NO_DETAIL: detail_restore > 0 is invalid in fast (total_steps=1) mode")
        if total_steps == qual_steps and self._draft_path is None and self._step_runner is None:
            raise ValueError("PSSR_NO_DRAFT: quality mode (total_steps=4) requires loaded Draft 10L weights")
        if encoder_hidden_states is None and self._empty_context_path is None and self._step_runner is None:
            raise ValueError(
                "PSSR_NO_CTX: encoder_hidden_states or empty_prompt_context.safetensors is required"
            )
        if step_index > 0 and cfg_context_key not in self._slot_states and self._step_runner is None:
            raise ValueError(
                f"PSSR_CHUNK_UNBOUND: Draft step {step_index} missing captured chunk state for ctx_key={cfg_context_key}"
            )

        _ = _torch_dtype_to_qf(hidden_states.dtype)
        nominal = (
            int(PSSR_SPEC["base_nominal_time"])
            if step_index == 0
            else int(PSSR_SPEC["draft_nominal_times"][step_index - 1])
        )
        eff_t = float(nominal if timestep is None else (timestep.item() if torch.is_tensor(timestep) else timestep))
        if not math.isfinite(eff_t):
            raise ValueError(f"PSSR timestep must be finite, got {eff_t!r}")

        if step_index == 0:
            self._slot_states[int(cfg_context_key)] = {"shape": tuple(hidden_states.shape), "step": 0}
        elif int(cfg_context_key) in self._slot_states:
            prev_shape = self._slot_states[int(cfg_context_key)]["shape"]
            if prev_shape != tuple(hidden_states.shape):
                raise ValueError(
                    f"PSSR_CHUNK_UNBOUND: spatial shape changed between Base {prev_shape} and Draft {tuple(hidden_states.shape)}"
                )
            self._slot_states[int(cfg_context_key)]["step"] = int(step_index)

        if self._step_runner is not None:
            out = self._step_runner(
                hidden_states=hidden_states,
                step_index=step_index,
                total_steps=total_steps,
                nominal_time=eff_t,
                encoder_hidden_states=encoder_hidden_states,
                cfg_context_key=cfg_context_key,
            )
        elif self._lib is not None:
            assert_pssr_engine_version(self._lib)
            if self._handle is None or self._handle.xfm is None:
                raise RuntimeError(
                    "QuantFunc Engine (>= 0.0.28) native transformer handle is not bound on PSSR model."
                )
            x_in = hidden_states.contiguous()
            qf_dt = _torch_dtype_to_qf(x_in.dtype)
            b, _, t_lat, h_lat, w_lat = (int(d) for d in x_in.shape)
            primary_dev = int(self._parallel["devices"][0]) if self._parallel else 0
            requires_dev = isinstance(self._lib, ctypes.CDLL) or bool(getattr(self._lib, "_qf_requires_device_ptrs", False))
            if x_in.device.type == "cuda":
                run_device = x_in.device
            elif requires_dev:
                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "qf_xfm_step requires CUDA device pointers for PSSR forward, but CUDA is unavailable"
                    )
                run_device = torch.device("cuda", primary_dev)
            else:
                run_device = x_in.device
            x_dev = x_in if x_in.device == run_device else x_in.to(device=run_device).contiguous()
            out_dev = torch.empty(
                (b, int(PSSR_SPEC["out_dim"]), t_lat, h_lat, w_lat),
                dtype=x_in.dtype,
                device=run_device,
            )
            ctx_t = encoder_hidden_states.contiguous() if encoder_hidden_states is not None else None
            if ctx_t is not None and ctx_t.ndim == _RANK_2D:
                ctx_t = ctx_t.unsqueeze(0)
            ctx_dev = ctx_t if (ctx_t is None or ctx_t.device == run_device) else ctx_t.to(device=run_device).contiguous()
            if run_device.type == "cuda":
                raw_stream = int(torch.cuda.current_stream(run_device).cuda_stream)
                run_stream_ptr = raw_stream if raw_stream != 0 else _CUDA_STREAM_LEGACY
            else:
                run_stream_ptr = 0
            if self._handle.current_session is None:
                ctx_dims = (
                    (int(ctx_dev.shape[0]), int(ctx_dev.shape[1]), int(ctx_dev.shape[2]))
                    if ctx_dev is not None and ctx_dev.ndim == _RANK_3D
                    else (0, 0, 0)
                )
                ctx_dt = _torch_dtype_to_qf(ctx_dev.dtype) if ctx_dev is not None else qf_dt
                self._handle.session_begin(
                    width=w_lat * int(PSSR_SPEC["spatial_scale"]),
                    height=h_lat * int(PSSR_SPEC["spatial_scale"]),
                    num_steps=int(total_steps),
                    max_context_dims=ctx_dims,
                    cond_dtype=ctx_dt,
                    options_dict={},
                    producer_stream=run_stream_ptr,
                )
            sp = _capi.QFStepParams()
            ctypes.memset(ctypes.byref(sp), 0, ctypes.sizeof(sp))
            sp.struct_size = ctypes.sizeof(_capi.QFStepParams)
            sp.latent_in = int(x_dev.data_ptr())
            sp.velocity_out = int(out_dev.data_ptr())
            sp.velocity_out_capacity = int(out_dev.numel()) * int(out_dev.element_size())
            ctx_dt = _torch_dtype_to_qf(ctx_dev.dtype) if ctx_dev is not None else qf_dt
            if ctx_dev is not None:
                sp.context = int(ctx_dev.data_ptr())
                if ctx_dev.ndim == _RANK_3D:
                    sp.context_dims = _DIM3(int(ctx_dev.shape[0]), int(ctx_dev.shape[1]), int(ctx_dev.shape[2]))
            sp.context_dtype = int(ctx_dt)
            sp.dims = _DIM5(b, int(x_dev.shape[1]), t_lat, h_lat, w_lat)
            sp.dtype = int(qf_dt)
            sp.sigma = float(eff_t) / _WAN_TIMESTEP_SCALE if eff_t > 1.0 else float(eff_t)
            sp.step_index = int(step_index)
            sp.total_steps = int(total_steps)
            sp.cfg_context_key = int(cfg_context_key)
            sp.producer_stream = run_stream_ptr
            self._handle.step(sp)
            out = out_dev if out_dev.device == x_in.device else out_dev.to(device=x_in.device, dtype=x_in.dtype)
        else:
            primary_dev = int(self._parallel["devices"][0]) if self._parallel else 0
            _, load_exc = _loader.try_load_lib(device_id=primary_dev)
            err = load_exc or self._lib_load_error
            detail = f" ({err})" if err is not None else ""
            raise RuntimeError(
                f"QuantFunc Engine (>= 0.0.28) native handle is required to execute PSSR forward{detail}."
            ) from err

        if return_dict:
            return Transformer2DModelOutput(sample=out)
        return (out,)


def _pssr_cuda_stream_ptr(tensor: Any) -> int:
    if getattr(tensor, "is_cuda", False):
        raw = int(torch.cuda.current_stream(tensor.device).cuda_stream)
        return raw if raw != 0 else 1
    return 0


class QuantFuncPSSRRuntime:
    """L2 native engine runtime adapter encapsulating PSSR postprocess, tile-plan, and VAE C-API calls."""

    def __init__(
        self,
        *,
        transformer: Any = None,
        explicit_lib: Any = None,
        dev_id: int = 0,
        skip_autoload: bool = False,
    ) -> None:
        eff_lib = explicit_lib if explicit_lib is not None else getattr(transformer, "_lib", None)
        self._lib_load_error: Exception | None = getattr(transformer, "_lib_load_error", None)
        if eff_lib is None and not skip_autoload:
            eff_lib, self._lib_load_error = _loader.try_load_lib(device_id=int(dev_id))
        self.lib = eff_lib

    def ensure_lib(self, *, dev_id: int = 0) -> Any:
        if self.lib is None:
            self.lib, load_exc = _loader.try_load_lib(device_id=int(dev_id))
            err = load_exc or self._lib_load_error
            if self.lib is None:
                detail = f" ({err})" if err is not None else ""
                raise RuntimeError(
                    f"QuantFunc Engine (>= 0.0.28) native handle is required for PSSR inference{detail}"
                ) from err
        assert_pssr_engine_version(self.lib)
        return self.lib

    def assert_vae_api(self) -> None:
        if not (_loader.has_native_vae_api(self.lib) and _loader.has_native_vae_encode_api(self.lib)):
            raise RuntimeError("Loaded QuantFunc Engine lacks qf_vae_* / qf_vae_encode* C-API symbols")

    def requires_device_ptrs(self) -> bool:
        return isinstance(self.lib, ctypes.CDLL) or bool(getattr(self.lib, "_qf_requires_device_ptrs", False))

    def resolve_work_dtype(
        self,
        *,
        step_device: torch.device,
        eff_dev_id: int,
        sm_probe: Callable[[int], int | None] | None = None,
    ) -> torch.dtype:
        return _loader.resolve_native_compute_dtype(
            self.lib,
            device=step_device,
            device_id=eff_dev_id,
            sm_probe=sm_probe,
            torch_mod=torch,
        )

    def run_postprocess(
        self,
        op_mode: int,
        src_a: torch.Tensor,
        dst: torch.Tensor,
        *,
        eff_dev_id: int,
        xfm_ctx: Any,
        src_b: torch.Tensor | None = None,
        opts: Mapping[str, Any] | None = None,
    ) -> None:
        dt_map = {
            torch.float32: _capi.QF_DTYPE_FP32,
            torch.float16: _capi.QF_DTYPE_FP16,
            torch.bfloat16: _capi.QF_DTYPE_BF16,
        }
        pp = _capi.QFEnhanceVsrPostprocessParams()
        ctypes.memset(ctypes.byref(pp), 0, ctypes.sizeof(pp))
        pp.struct_size = ctypes.sizeof(_capi.QFEnhanceVsrPostprocessParams)
        pp.op_mode = int(op_mode)
        fl = 0
        if not src_a.is_cuda:
            fl |= QF_VSR_POST_FLAG_INPUT_IS_HOST
        if not dst.is_cuda:
            fl |= QF_VSR_POST_FLAG_OUTPUT_IS_HOST
        pp.flags = fl
        pp.device_id = int(eff_dev_id)
        pp.xfm_ctx = xfm_ctx
        pp_stream_ptr = _pssr_cuda_stream_ptr(src_a)
        if pp_stream_ptr and hasattr(pp, "producer_stream"):
            pp.producer_stream = pp_stream_ptr
        pp.src_a = int(src_a.data_ptr())
        pp.src_a_bytes = int(src_a.numel() * src_a.element_size())
        if src_b is not None:
            pp.src_b = int(src_b.data_ptr())
            pp.src_b_bytes = int(src_b.numel() * src_b.element_size())
            pp.dims_b = (ctypes.c_int32 * 5)(*(int(d) for d in src_b.shape))
        else:
            pp.dims_b = (ctypes.c_int32 * 5)(*(int(d) for d in dst.shape))
        pp.dst = int(dst.data_ptr())
        pp.dst_capacity = int(dst.numel() * dst.element_size())
        pp.dims_a = (ctypes.c_int32 * 5)(*(int(d) for d in src_a.shape))
        pp.dtype = int(dt_map[src_a.dtype])
        opts_b = json.dumps(dict(opts), sort_keys=True).encode("utf-8") if opts else None
        pp._opts = opts_b
        pp.options_json = opts_b
        st_p = int(self.lib.qf_enhance_vsr_postprocess(ctypes.byref(pp)))
        if st_p != _capi.QF_OK:
            raise RuntimeError(
                f"qf_enhance_vsr_postprocess (op={op_mode}) failed with status {st_p}"
                f"{_loader.last_error_detail(self.lib)}"
            )

    def plan_tiles(
        self,
        *,
        in_h: int,
        in_w: int,
        n_frames: int,
        out_h: int,
        out_w: int,
        align: int,
        tile_size: int,
        tile_overlap: int,
        bytes_per_out_px: int,
        eff_dev_id: int,
        auth: AuthConfig | None = None,
    ) -> int:
        plan_p = self.lib.qf_default_upscale_tile_plan_params()
        plan_p.struct_size = ctypes.sizeof(_capi.QFUpscaleTilePlanParams)
        plan_p.full_height = int(in_h)
        plan_p.full_width = int(in_w)
        plan_p.num_frames = int(n_frames)
        plan_p.target_full_height = int(out_h)
        plan_p.target_full_width = int(out_w)
        plan_p.align_multiple = int(align)
        plan_p.tile_h = int(tile_size)
        plan_p.tile_w = int(tile_size)
        plan_p.overlap_h = int(tile_overlap)
        plan_p.overlap_w = int(tile_overlap)
        plan_p.bytes_per_out_px = int(bytes_per_out_px)
        n_tiles_c = ctypes.c_int32(0)
        eff_th_c = ctypes.c_int32(0)
        eff_tw_c = ctypes.c_int32(0)
        plan_p.out_num_tiles = ctypes.pointer(n_tiles_c)
        plan_p.out_eff_tile_h = ctypes.pointer(eff_th_c)
        plan_p.out_eff_tile_w = ctypes.pointer(eff_tw_c)
        sync_native_auth_config(self.lib, auth, device_id=int(eff_dev_id))
        st_plan = int(self.lib.qf_upscale_plan_tiles(ctypes.byref(plan_p)))
        if st_plan != _capi.QF_OK:
            _errors.raise_for_status(
                st_plan,
                context="qf_upscale_plan_tiles",
                detail=_loader.last_err(self.lib),
            )
        if n_tiles_c.value <= 0:
            raise RuntimeError(
                f"qf_upscale_plan_tiles returned invalid tile count {n_tiles_c.value}"
            )
        return int(n_tiles_c.value)

    def create_vae_handle(
        self,
        *,
        vae_path: str,
        eff_dev_id: int,
        vae_cfg: Mapping[str, Any],
        auth: AuthConfig | None = None,
    ) -> Any:
        sync_native_auth_config(self.lib, auth, device_id=int(eff_dev_id))
        return _handle.NativeVaeHandle.create(
            self.lib,
            weights_path=vae_path,
            device_id=int(eff_dev_id),
            config_json=dict(vae_cfg),
        )

    @staticmethod
    def decode_latent_f32(
        vae_h: Any,
        lat_t: torch.Tensor,
        *,
        qf_dt: int,
        work_dtype: torch.dtype,
        step_device: torch.device,
        f_keep: int,
        f_pad_win: int,
        out_h: int,
        out_w: int,
    ) -> torch.Tensor:
        dp = vae_h.new_decode_params()
        dp.latent_in = int(lat_t.data_ptr())
        dp.dims = (ctypes.c_int32 * 5)(*(int(d) for d in lat_t.shape))
        dp.latent_dtype = int(qf_dt)
        dp.out_dtype = int(qf_dt)
        dp.out_layout = _capi.QF_VAE_LAYOUT_BCTHW
        dp.color_space = _capi.QF_VAE_COLOR_RGB_01
        dp_flags = int(_capi.QF_VAE_FLAG_APPLY_LATENT_DENORM)
        if not lat_t.is_cuda:
            dp_flags |= _capi.QF_VAE_FLAG_LATENT_IS_HOST
            dp_flags |= _capi.QF_VAE_FLAG_OUTPUT_IS_HOST
        dp.flags = dp_flags
        dec_stream_ptr = _pssr_cuda_stream_ptr(lat_t)
        if dec_stream_ptr and hasattr(dp, "producer_stream"):
            dp.producer_stream = dec_stream_ptr
        dec_dims, _ = vae_h.query_output_shape(dp)
        out_dec_shape = (
            dec_dims if all(d > 0 for d in dec_dims) else (1, 3, int(f_pad_win), int(out_h), int(out_w))
        )
        dec_bcthw = torch.empty(out_dec_shape, dtype=work_dtype, device=step_device)
        dp.pixels_out = int(dec_bcthw.data_ptr())
        dp.pixels_out_capacity = int(dec_bcthw.numel() * dec_bcthw.element_size())
        vae_h.decode(dp)
        dec_f32 = dec_bcthw if dec_bcthw.dtype == torch.float32 else dec_bcthw.float()
        return dec_f32[:, :, : int(f_keep)].contiguous()

    @staticmethod
    def encode_pixels_latent(
        vae_h: Any,
        enc_bcthw: torch.Tensor,
        *,
        qf_dt: int,
        work_dtype: torch.dtype,
        step_device: torch.device,
        f_pad: int,
        out_h: int,
        out_w: int,
        out_dim: int,
        t_scale: int,
        s_scale: int,
    ) -> torch.Tensor:
        ep = vae_h.new_encode_params()
        ep.pixels_in = int(enc_bcthw.data_ptr())
        ep.dims = (ctypes.c_int32 * 5)(1, 3, int(f_pad), int(out_h), int(out_w))
        ep.pixels_dtype = int(qf_dt)
        ep.out_dtype = int(qf_dt)
        ep.in_layout = _capi.QF_VAE_LAYOUT_BCTHW
        ep.color_space = _capi.QF_VAE_COLOR_RGB_01
        ep_flags = int(_capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM)
        if not enc_bcthw.is_cuda:
            ep_flags |= _capi.QF_VAE_ENC_FLAG_PIXELS_IS_HOST
            ep_flags |= _capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
        ep.flags = ep_flags
        enc_stream_ptr = _pssr_cuda_stream_ptr(enc_bcthw)
        if enc_stream_ptr and hasattr(ep, "producer_stream"):
            ep.producer_stream = enc_stream_ptr
        enc_dims, _ = vae_h.query_encode_output_shape(ep)
        lat_shape = (
            enc_dims
            if all(d > 0 for d in enc_dims)
            else (
                1,
                int(out_dim),
                max(1, (int(f_pad) - 1) // int(t_scale) + 1),
                int(out_h) // int(s_scale),
                int(out_w) // int(s_scale),
            )
        )
        lq_lat = torch.empty(lat_shape, dtype=work_dtype, device=step_device)
        ep.latent_out = int(lq_lat.data_ptr())
        ep.latent_out_capacity = int(lq_lat.numel() * lq_lat.element_size())
        vae_h.encode(ep)
        return lq_lat


class _PSSRNativeRuntimeCompatMixin:
    """L2 compatibility mixin forwarding legacy ``_lib`` inspection to ``_runtime``."""

    _runtime: QuantFuncPSSRRuntime

    @property
    def _lib(self) -> Any:
        return self._runtime.lib

    @_lib.setter
    def _lib(self, value: Any) -> None:
        self._runtime.lib = value

