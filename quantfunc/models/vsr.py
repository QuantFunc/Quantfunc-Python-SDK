"""L2 native model wrappers, ABI v17 C-API bindings (#75..#82), and VSR planners.

All model geometry constants are loaded dynamically from ``quantfunc/presets/<arch>/preset.json``;
zero hardcoded geometry integers appear in model arithmetic.
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import dataclasses
import inspect
import io
import json
import logging
import math
import os
import stat
import sys
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import lru_cache
from typing import Any

from quantfunc.core import checkpoint as _ckpt
from quantfunc.core import config as _cfg
from quantfunc.core.memory import (
    _close_open_session_before_unload,
    _resolve_obj_device_id,
    _validate_device_id,
    validate_unload_bytes,
    validate_unload_mode,
)
from quantfunc.core.registry import register_model
from quantfunc.native import capi as _capi
from quantfunc.native import errors as _errors
from quantfunc.native import handle as _handle
from quantfunc.native import loader as _loader

# ── Constants & Allowlists (Zero Geometry Integers) ──────────────────────────

MIN_VSR_ENGINE_VERSION: tuple[int, int, int] = _handle.MIN_ENGINE_VERSION_FOR_V028_FEATURES

K_ATTN_CAP_WINDOW_2D3D: int = _capi.QF_ATTN_CAP_WINDOW_2D3D
K_ATTN_CAP_FP16_COMPACT_SPARSE: int = _capi.QF_ATTN_CAP_FP16_COMPACT_SPARSE

QF_VSR_STEP_FLAG_COND_IS_HOST: int = _capi.QF_VSR_STEP_FLAG_COND_IS_HOST
QF_VSR_STEP_FLAG_RESET_CACHE: int = _capi.QF_VSR_STEP_FLAG_RESET_CACHE
QF_VSR_STEP_FLAG_USE_NEG_COND: int = _capi.QF_VSR_STEP_FLAG_USE_NEG_COND
QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK: int = _capi.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK
QF_VSR_STEP_FLAGS_KNOWN_MASK: int = _capi.QF_VSR_STEP_FLAGS_KNOWN_MASK

QF_VAE_COND_FLAG_IS_HOST: int = _capi.QF_VAE_COND_FLAG_IS_HOST
QF_VAE_COND_FLAG_RESET_STREAM_MEM: int = _capi.QF_VAE_COND_FLAG_RESET_STREAM_MEM
QF_VAE_COND_FLAG_STREAM_CONTINUE: int = _capi.QF_VAE_COND_FLAG_STREAM_CONTINUE
QF_VAE_COND_FLAGS_KNOWN_MASK: int = _capi.QF_VAE_COND_FLAGS_KNOWN_MASK

QF_VSR_COLOR_NONE: int = _capi.QF_VSR_COLOR_NONE
QF_VSR_COLOR_WAVELET: int = _capi.QF_VSR_COLOR_WAVELET
QF_VSR_COLOR_LAB: int = _capi.QF_VSR_COLOR_LAB
QF_VSR_COLOR_OKLAB: int = _capi.QF_VSR_COLOR_OKLAB
QF_VSR_COLOR_ADAIN: int = _capi.QF_VSR_COLOR_ADAIN

QF_VSR_COLOR_FLAG_SRC_IS_HOST: int = _capi.QF_VSR_COLOR_FLAG_SRC_IS_HOST
QF_VSR_COLOR_FLAG_REF_IS_HOST: int = _capi.QF_VSR_COLOR_FLAG_REF_IS_HOST
QF_VSR_COLOR_FLAG_DST_IS_HOST: int = _capi.QF_VSR_COLOR_FLAG_DST_IS_HOST
QF_VSR_COLOR_FLAG_LAYOUT_BTHWC: int = _capi.QF_VSR_COLOR_FLAG_LAYOUT_BTHWC
QF_VSR_COLOR_FLAGS_KNOWN_MASK: int = _capi.QF_VSR_COLOR_FLAGS_KNOWN_MASK

QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD: int = _capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD
QF_UPSCALE_TILE_FLAGS_KNOWN_MASK: int = _capi.QF_UPSCALE_TILE_FLAGS_KNOWN_MASK

DEFAULT_VRAM_BUDGET_BYTES: int = 1 << 34  # 16 GiB via shift
MAX_VRAM_BUDGET_MB: int = _cfg.MAX_VRAM_BUDGET_MB
MAX_SAFETENSORS_HEADER_BYTES: int = 1 << 27  # 128 MiB
MAX_WAVELET_LEVELS: int = 8  # validation scalar upper bound only
SEEDVR2_TXT_IN_DIM: int = 5120  # matches kSeedVR2TxtInDim in Engine seedvr2_config.h
_ENV_SEEDVR2_POS_EMB_PATH: str = "QF_SEEDVR2_POS_EMB_PATH"
_SEEDVR2_POS_EMB_MAX_BYTES: int = 1 << 23  # 8 MiB
_SEEDVR2_POS_EMB_FILENAMES: tuple[str, ...] = ("pos_emb.safetensors", "pos_emb.pt")
_SEEDVR2_POS_EMB_KEYS: tuple[str, ...] = (
    "positive_conditioning",
    "model.positive_conditioning",
    "dit.positive_conditioning",
    "pos_emb",
)

VALID_VSR_ARCHES: tuple[str, ...] = ("seedvr2", "relayvsr", "flashvsr")
VALID_KANDINSKY_SR_ARCHES: tuple[str, ...] = ("kandinsky_imagesr", "kandinsky_vsr")
VALID_VSR_PRESET_ARCHES: tuple[str, ...] = (*VALID_VSR_ARCHES, *VALID_KANDINSKY_SR_ARCHES)
MIN_KANDINSKY_SR_ENGINE_VERSION: tuple[int, int, int] = _handle.MIN_ENGINE_VERSION_FOR_V031_FEATURES
_NATIVE_WAVELET_MIN_SIDE: int = 128
VALID_OFFLOAD_MODES: tuple[str, ...] = ("auto", "resident", "block_offload")
VALID_COLOR_MODES: tuple[str, ...] = ("none", "wavelet", "lab", "oklab", "adain")
VALID_FLASH_MODES: tuple[str, ...] = ("tiny_long", "tiny", "full")
VALID_LQ_PROJ_MODES: tuple[str, ...] = ("causal", "buffer")
VALID_SEEDVR2_VARIANTS: tuple[str, ...] = ("auto", "3b", "7b")
VALID_PARALLEL_STRATEGIES: tuple[str, ...] = ("auto",)

# ABI v17 23-key CREATE_CONFIG_ALLOWLIST and 50-key SESSION_OPTIONS_ALLOWLIST from L0
VSR_CREATE_CONFIG_ALLOWLIST: frozenset[str] = _handle.CREATE_CONFIG_ALLOWLIST
VSR_SESSION_OPTIONS_ALLOWLIST: frozenset[str] = _handle.SESSION_OPTIONS_ALLOWLIST
REJECTED_LEGACY_OPTION_KEYS: frozenset[str] = _handle.REJECTED_LEGACY_OPTION_KEYS

_COLOR_MODE_ENUM_MAP: dict[str, int] = {
    "none": QF_VSR_COLOR_NONE,
    "wavelet": QF_VSR_COLOR_WAVELET,
    "lab": QF_VSR_COLOR_LAB,
    "oklab": QF_VSR_COLOR_OKLAB,
    "adain": QF_VSR_COLOR_ADAIN,
}

_DIM5 = ctypes.c_int32 * 5
_STAGE_HEADROOM_FLOOR_BYTES: int = 1 << 28  # 256 MiB
_STAGE_HEADROOM_FACTOR: int = 4
_STAGE_COEXIST_MARGIN_BYTES: int = 2 << 30  # 2 GiB
_STAGE_DIT_ACT_WORKSPACE_FLOOR_BYTES: int = 512 << 20  # 512 MiB P5a DiT activation workspace floor
_STAGE_DIT_ACT_WORKSPACE_DIVISOR: int = 5  # 20% of dit_ws_bytes (P5a)
_STAGE_MIB_SHIFT: int = 20
_STAGE_PEER_UNLOAD_FNS: dict[str, str] = {
    "xfm": "qf_xfm_unload_vram",
    "vae": "qf_vae_unload_vram",
    "lu": "qf_upscaler_unload_vram",
    "upscaler": "qf_upscaler_unload_vram",
}
_STAGE_PEER_PTR_ATTRS: dict[str, str] = {
    "xfm": "xfm",
    "vae": "vae",
    "lu": "upscaler",
    "upscaler": "upscaler",
}
_STAGE_KEEP_BACKUP_KINDS: frozenset[str] = frozenset({"vae", "lu", "upscaler"})
_vsr_logger = logging.getLogger(__name__)


def _resolve_cuda_device_index(device: Any, torch_mod: Any = None) -> int | None:
    if getattr(device, "type", None) != "cuda":
        return None
    idx = getattr(device, "index", None)
    if isinstance(idx, int) and not isinstance(idx, bool):
        return int(idx)
    for mod in (torch_mod, sys.modules.get("torch")):
        if mod is None:
            continue
        cur_fn = getattr(getattr(mod, "cuda", None), "current_device", None)
        if not callable(cur_fn):
            continue
        try:
            val = cur_fn()
        except Exception:  # noqa: BLE001
            return None
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return int(val)
        return None
    return None


def _cuda_device_count_best_effort(torch_mod: Any = None) -> int:
    for mod in (torch_mod, sys.modules.get("torch")):
        if mod is None:
            continue
        cnt_fn = getattr(getattr(mod, "cuda", None), "device_count", None)
        if not callable(cnt_fn):
            continue
        try:
            val = cnt_fn()
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                return int(val)
        except Exception:  # noqa: BLE001
            # Fail closed on device_count probe error: treat as multi-GPU.
            return 2
        return 2
    return 0


def _is_peer_same_cuda_device(target: Any, device: Any, torch_mod: Any = None) -> bool:
    if getattr(device, "type", None) != "cuda":
        return True
    target_idx = _resolve_cuda_device_index(device, torch_mod)
    peer_dev = getattr(target, "device_id", None)
    if isinstance(peer_dev, int) and not isinstance(peer_dev, bool):
        if isinstance(target_idx, int):
            return peer_dev == target_idx
        # Bare "cuda" device whose current_device() could not be resolved:
        # fail closed unless we positively observe a single-GPU host and peer_dev == 0.
        if _cuda_device_count_best_effort(torch_mod) == 1:
            return peer_dev == 0
        return False
    # Unknown peer device_id (None / non-int): fail closed on multi-GPU, non-zero target device,
    # or unresolved bare "cuda" device unless verified single-GPU.
    if target_idx is None:
        return _cuda_device_count_best_effort(torch_mod) == 1
    if target_idx > 0:
        return False
    if _cuda_device_count_best_effort(torch_mod) > 1:
        return False
    return True


def safe_resident_vram_bytes_or_none(obj: Any) -> int | None:
    """Query handle resident VRAM bytes, returning ``None`` when unknown or unavailable."""
    if obj is None:
        return 0
    fn = getattr(obj, "resident_vram_bytes", None)
    if not callable(fn):
        return None
    try:
        val = fn()
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            return None
        return int(val)
    except Exception:  # noqa: BLE001
        return None


def _torch_cuda_reserved_bytes(torch_mod: Any, device: Any) -> int:
    cuda_mod = getattr(torch_mod, "cuda", None)
    fn = getattr(cuda_mod, "memory_reserved", None) if cuda_mod is not None else None
    if not callable(fn):
        return 0
    try:
        val = fn(device)
        return max(0, int(val)) if isinstance(val, int) and not isinstance(val, bool) else 0
    except Exception:  # noqa: BLE001
        return 0


def effective_vram_budget_mb(vram_budget_mb: int = 0) -> int:
    """Return the tightest positive VRAM budget (MiB) across QF_VRAM_BUDGET_MB and node config."""
    pos: list[int] = []
    raw_env = (os.environ.get("QF_VRAM_BUDGET_MB") or "").strip()
    if raw_env:
        try:
            env_mb = int(raw_env)
            if env_mb > 0:
                pos.append(env_mb)
        except ValueError:
            pass
    if isinstance(vram_budget_mb, int) and not isinstance(vram_budget_mb, bool) and vram_budget_mb > 0:
        pos.append(int(vram_budget_mb))
    return min(pos) if pos else 0


def _effective_stage_budget_bytes(vram_budget_mb: int) -> int:
    eff_mb = effective_vram_budget_mb(vram_budget_mb)
    return (eff_mb << _STAGE_MIB_SHIFT) if eff_mb > 0 else 0


def _soft_offload_peer_keep_backup(
    lib: Any,
    kind: str,
    target: Any,
    *,
    device: Any = None,
    torch_mod: Any = None,
    keep_backup: bool = True,
) -> bool:
    """Soft-offload a same-device peer handle, keeping Host Backup Slab (bytes_requested=0) for vae/lu/upscaler."""
    if target is None:
        return False
    if not _is_peer_same_cuda_device(target, device, torch_mod):
        return False
    if kind == "xfm" and getattr(target, "current_session", None) is not None:
        return False
    req_bytes = 0 if kind in _STAGE_KEEP_BACKUP_KINDS else _capi.QF_UINT64_MAX
    if not keep_backup:
        req_bytes = _capi.QF_UINT64_MAX
    ul_fn = getattr(target, "unload_vram", None)
    if callable(ul_fn):
        try:
            ul_fn(req_bytes)
            return True
        except Exception as exc:  # noqa: BLE001
            _vsr_logger.debug("Best-effort peer %s keep-backup offload failed: %s", kind, exc)
            return False
    fn_name = _STAGE_PEER_UNLOAD_FNS.get(kind)
    if lib is None or fn_name is None:
        return False
    fn = getattr(lib, fn_name, None)
    if not callable(fn):
        return False
    ptr_attr = _STAGE_PEER_PTR_ATTRS.get(kind)
    raw = getattr(target, ptr_attr) if (ptr_attr is not None and hasattr(target, ptr_attr)) else target
    if raw is None or isinstance(raw, bool) or raw == 0:
        return False
    if isinstance(raw, ctypes.c_void_p):
        if not raw.value:
            return False
    elif isinstance(raw, int):
        raw = ctypes.c_void_p(raw)
    freed = ctypes.c_uint64(0)
    try:
        st = fn(raw, req_bytes, ctypes.byref(freed))
        return st is None or int(st) == _capi.QF_OK
    except Exception as exc:  # noqa: BLE001
        _vsr_logger.debug("Best-effort %s(req=%d) raised: %s", fn_name, req_bytes, exc)
        return False


def ensure_stage_cuda_headroom(
    lib: Any,
    *,
    peer_handles: Sequence[tuple[str, Any]],
    device: Any,
    min_bytes: int,
    torch_mod: Any,
    dit_ctx: Any = None,
    dit_resident_bytes: int | None = None,
    dit_ws_bytes: int = 0,
    vram_budget_mb: int = 0,
    extra_peers: Sequence[tuple[str, Any]] = (),
    soft_keep_backup: bool = False,
    empty_cache_fn: Callable[[Any, Any], None] | None = None,
    legacy_offload_fn: Callable[..., bool] | None = None,
) -> bool:
    """Single-probe stage CUDA headroom + DiT/peer coexistence guard (zero double probe)."""
    if getattr(device, "type", None) != "cuda":
        return False
    cuda_mod = getattr(torch_mod, "cuda", None)
    mem_get_info = getattr(cuda_mod, "mem_get_info", None) if cuda_mod is not None else None
    if not callable(mem_get_info):
        return False

    def _do_empty_cache() -> None:
        if callable(empty_cache_fn):
            empty_cache_fn(torch_mod, device)
            return
        ef = getattr(cuda_mod, "empty_cache", None)
        if not callable(ef):
            return
        try:
            dev_ctx = getattr(cuda_mod, "device", None)
            is_init = getattr(cuda_mod, "is_initialized", None)
            if callable(dev_ctx) and (not callable(is_init) or bool(is_init())):
                with dev_ctx(device):
                    ef()
            else:
                ef()
        except Exception:  # noqa: BLE001
            pass

    all_peers: list[tuple[str, Any]] = list(peer_handles)
    if extra_peers:
        all_peers.extend(extra_peers)

    req_min_bytes = max(0, int(min_bytes))
    dit_ws = max(0, int(dit_ws_bytes or 0))
    same_dev_peers = [
        (k, p)
        for k, p in all_peers
        if p is not None and _is_peer_same_cuda_device(p, device, torch_mod)
    ]
    peer_res_vals: list[int | None] = []
    peer_res_by_id: dict[int, int | None] = {}
    has_reclaimable_peer = bool(same_dev_peers)
    if dit_ws > 0:
        peer_res_vals = [safe_resident_vram_bytes_or_none(p) for _k, p in same_dev_peers]
        peer_res_by_id = {id(p): v for (_k, p), v in zip(same_dev_peers, peer_res_vals)}
        has_reclaimable_peer = any(v is None or v > 0 for v in peer_res_vals)
        if req_min_bytes <= 0 and not has_reclaimable_peer:
            return False

    def _offload_one(kind: str, target: Any) -> bool:
        if dit_ws > 0 and peer_res_by_id.get(id(target)) == 0:
            return False
        if soft_keep_backup:
            return _soft_offload_peer_keep_backup(
                lib, kind, target, device=device, torch_mod=torch_mod, keep_backup=True
            )
        if callable(legacy_offload_fn):
            return bool(legacy_offload_fn(lib, kind, target, device=device))
        return _soft_offload_peer_keep_backup(
            lib, kind, target, device=device, torch_mod=torch_mod, keep_backup=False
        )

    need = max(_STAGE_HEADROOM_FLOOR_BYTES, _STAGE_HEADROOM_FACTOR * req_min_bytes)
    try:
        info = mem_get_info(device)
        phys_free = max(0, int(info[0]))
        phys_total = max(0, int(info[1])) if len(info) > 1 else 0
    except Exception as exc:  # noqa: BLE001
        _vsr_logger.debug("CUDA mem_get_info probe failed during stage headroom check: %s", exc)
        return False

    def _coexist_needs_reclaim(cur_phys_free: int) -> bool:
        if dit_ws <= 0 or not same_dev_peers or not has_reclaimable_peer:
            return False
        if dit_resident_bytes is not None:
            dit_res = max(0, int(dit_resident_bytes))
        else:
            dit_res_raw = safe_resident_vram_bytes_or_none(dit_ctx)
            dit_res = max(0, int(dit_res_raw)) if dit_res_raw is not None else 0
        eff_budget = _effective_stage_budget_bytes(vram_budget_mb)
        if eff_budget > 0:
            peer_known = (
                dit_res
                + sum(int(v) for v in peer_res_vals if v is not None and v > 0)
                + _torch_cuda_reserved_bytes(torch_mod, device)
            )
            eff_free = min(cur_phys_free, max(0, eff_budget - peer_known))
        else:
            eff_free = cur_phys_free
        is_wddm_env = (os.name == "nt") or ((os.environ.get("QF_WDDM_SIMULATE") or "").strip().lower() in ("1", "true", "yes", "on"))
        eff_total = (
            min(phys_total, eff_budget)
            if (eff_budget > 0 and phys_total > 0)
            else (eff_budget if eff_budget > 0 else phys_total)
        )
        coexist_margin = (
            min(3 << 30, max(_STAGE_COEXIST_MARGIN_BYTES, (eff_total * 18) // 100))
            if (is_wddm_env and eff_total > 0)
            else _STAGE_COEXIST_MARGIN_BYTES
        )
        act_ws = max(
            _STAGE_HEADROOM_FACTOR * req_min_bytes,
            dit_ws // _STAGE_DIT_ACT_WORKSPACE_DIVISOR,
            _STAGE_DIT_ACT_WORKSPACE_FLOOR_BYTES,
        )
        return (eff_free + dit_res) < (dit_ws + act_ws + coexist_margin)

    need_stage = phys_free < need
    need_coexist = _coexist_needs_reclaim(phys_free)
    if not need_stage and not need_coexist:
        return False

    if not has_reclaimable_peer:
        if need_stage:
            _do_empty_cache()
        return False

    if need_stage and not need_coexist:
        _do_empty_cache()
        try:
            phys_free = max(0, int(mem_get_info(device)[0]))
        except Exception as exc:  # noqa: BLE001
            _vsr_logger.debug("CUDA mem_get_info re-probe failed after empty_cache: %s", exc)
            return False
        need_stage = phys_free < need
        need_coexist = _coexist_needs_reclaim(phys_free)
        if not need_stage and not need_coexist:
            return False

    offloaded = False
    for kind, target in same_dev_peers:
        if _offload_one(kind, target):
            offloaded = True
    if offloaded:
        _do_empty_cache()
    return offloaded


# ── ABI v17 C-API Structures (#75..#82) ──────────────────────────────────────


QFStepVsrParams = _capi.QFStepVsrParams
QFVaeDecodeCondParams = _capi.QFVaeDecodeCondParams
QFVsrColorFixParams = _capi.QFVsrColorFixParams
QFUpscaleTileRect = _capi.QFUpscaleTileRect
QFUpscaleTilePlanParams = _capi.QFUpscaleTilePlanParams


def bind_vsr_capi(lib: Any) -> bool:
    """Bind ABI v17 VSR C-API functions (#75..#82) via L0 loader."""
    return _loader.bind_optional_vsr(lib)


def has_vsr_capi(lib: Any) -> bool:
    """Return True if all 8 ABI v17 VSR symbols (#75..#82) are available on ``lib``."""
    return _loader.has_native_vsr_api(lib)


def assert_vsr_engine_version(lib: Any) -> None:
    """Fail-closed unless effective engine version >= 0.0.28 and exposes VSR ABI v17 symbols."""
    eff_ver = _loader.resolve_effective_engine_version(lib)
    if eff_ver is None or eff_ver < MIN_VSR_ENGINE_VERSION:
        ver_desc = _loader.describe_engine_version(lib, eff_ver)
        min_str = ".".join(str(x) for x in MIN_VSR_ENGINE_VERSION)
        raise RuntimeError(f"QuantFunc VSR requires QuantFunc Engine >= {min_str}, found {ver_desc}")
    if not bind_vsr_capi(lib):
        raise RuntimeError(
            "Loaded QuantFunc Engine library is missing VSR ABI v17 exports (#75..#82); "
            "please update QuantFunc Engine to >= 0.0.28"
        )


def assert_kandinsky_sr_engine_version(lib: Any) -> None:
    """Fail-closed unless effective engine version >= 0.0.31 for Kandinsky ImageSR / VSR."""
    eff_ver = _loader.resolve_effective_engine_version(lib)
    if eff_ver is None or eff_ver < MIN_KANDINSKY_SR_ENGINE_VERSION:
        ver_desc = _loader.describe_engine_version(lib, eff_ver)
        min_str = ".".join(str(x) for x in MIN_KANDINSKY_SR_ENGINE_VERSION)
        raise RuntimeError(f"QuantFunc Kandinsky SR requires QuantFunc Engine >= {min_str}, found {ver_desc}")


# ── Preset Loading & Config/Validation Helpers ───────────────────────────────


@lru_cache(maxsize=16)
def load_vsr_preset(arch: str) -> tuple[_ckpt.PresetMetadata, dict[str, Any], dict[str, Any]]:
    """Load ``(PresetMetadata, raw_json, vsr_config)`` for a supported VSR / Kandinsky SR family."""
    if arch not in VALID_VSR_PRESET_ARCHES:
        raise ValueError(
            f"Unsupported VSR architecture {arch!r}; expected one of {VALID_VSR_PRESET_ARCHES}"
        )
    preset_path = _ckpt.bundled_preset_dir(arch) / "preset.json"
    meta = _ckpt.PresetMetadata.from_file(preset_path)
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    vcfg = raw.get("vsr_config")
    if not isinstance(vcfg, dict):
        raise ValueError(f"Preset {preset_path} is missing 'vsr_config' object")
    return meta, raw, vcfg


def plan_temporal_windows(
    total_frames: int,
    window_frames: int,
    window_overlap: int,
    *,
    min_window_frames: int,
    max_window_frames: int,
    window_stride: int,
    overlap_stride: int = 1,
    max_window_overlap: int | None = None,
) -> list[dict[str, int]]:
    """Single-truth temporal window planner with tail backtrack and ``actual_overlap_prev >= 2 -> skip=1``."""
    if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames < 1:
        raise ValueError(f"total_frames must be a positive integer, got {total_frames!r}")
    if (
        isinstance(window_frames, bool)
        or not isinstance(window_frames, int)
        or window_frames < min_window_frames
        or window_frames > max_window_frames
        or (window_frames - 1) % window_stride != 0
    ):
        raise ValueError(
            f"window_frames must satisfy {window_stride}k+1 in [{min_window_frames}, {max_window_frames}], "
            f"got {window_frames!r}"
        )
    if isinstance(window_overlap, bool) or not isinstance(window_overlap, int):
        raise ValueError(f"window_overlap must be an integer, got {window_overlap!r}")
    if overlap_stride > 1 and window_overlap % overlap_stride != 0:
        raise ValueError(
            f"window_overlap must be a multiple of {overlap_stride}, got {window_overlap!r}"
        )
    upper_ov = window_frames - 1 if max_window_overlap is None else min(window_frames - 1, int(max_window_overlap))
    if window_overlap < 0 or window_overlap > upper_ov:
        raise ValueError(
            f"window_overlap must satisfy 0 <= overlap <= {upper_ov}, got {window_overlap!r}"
        )

    if total_frames <= window_frames:
        return [{"start": 0, "count": int(total_frames), "overlap_prev": 0, "skip_leading": 0}]

    eff_step = window_frames - window_overlap
    starts = list(range(0, total_frames - window_frames + 1, eff_step))
    tail_start = total_frames - window_frames
    if starts[-1] != tail_start:
        starts.append(tail_start)

    windows: list[dict[str, int]] = []
    for idx, pos in enumerate(starts):
        count = int(window_frames)
        overlap_prev = 0 if idx == 0 else max(0, (windows[-1]["start"] + windows[-1]["count"]) - pos)
        skip_leading = 1 if (idx > 0 and overlap_prev >= 2) else 0
        windows.append(
            {
                "start": int(pos),
                "count": count,
                "overlap_prev": int(overlap_prev),
                "skip_leading": int(skip_leading),
            }
        )
    return windows


def color_mode_to_enum(mode: str) -> int:
    """Convert color correction string dial to ABI v17 qf_vsr_color_mode_t enum."""
    if not isinstance(mode, str):
        raise ValueError(f"color_mode must be a string, got {type(mode).__name__}")
    key = mode.strip().lower()
    if key not in _COLOR_MODE_ENUM_MAP:
        raise ValueError(f"Unsupported color_mode {mode!r}; expected one of {VALID_COLOR_MODES}")
    return _COLOR_MODE_ENUM_MAP[key]


def validate_finite_range(
    value: Any,
    name: str,
    lo: float,
    hi: float,
    *,
    strict_lo: bool = False,
) -> float:
    """Validate finite numeric scalar in [lo, hi] or (lo, hi]."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    ok = (lo < fval <= hi) if strict_lo else (lo <= fval <= hi)
    if not ok:
        bracket = "(" if strict_lo else "["
        raise ValueError(f"{name} must be in {bracket}{lo}, {hi}], got {value!r}")
    return fval


def resolve_seedvr2_sigma_and_amp(sigma: Any, *, name: str = "sigma") -> tuple[float, float]:
    """Clamp SeedVR2 step sigma to Engine [0.0, 1.0] while preserving (1.0, 2.0] noise amplitude."""
    raw_sigma = validate_finite_range(sigma, name, 0.0, 2.0)
    eff_sigma = min(1.0, raw_sigma)
    noise_amp = raw_sigma if raw_sigma > 1.0 else 1.0
    return eff_sigma, noise_amp


def validate_seedvr2_context_emb(
    context_emb: Any,
    *,
    expected_dim: int = SEEDVR2_TXT_IN_DIM,
    batch_size: int = 1,
    torch_mod: Any = None,
) -> Any:
    """Validate optional external SeedVR2 text embedding ``[L, D]`` or ``[1|B, L, D]`` and normalize to 3D."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    if not torch_mod.is_tensor(context_emb):
        raise ValueError(f"SeedVR2 context_emb must be a torch.Tensor, got {type(context_emb).__name__}")
    if not context_emb.is_floating_point():
        raise ValueError(f"SeedVR2 context_emb must have floating dtype, got {context_emb.dtype}")
    if context_emb.ndim == 2:
        ctx_3d = context_emb.unsqueeze(0)
    elif context_emb.ndim == 3:
        ctx_3d = context_emb
    else:
        raise ValueError(
            f"SeedVR2 context_emb must have shape [L, {expected_dim}] or [1|B, L, {expected_dim}], "
            f"got {tuple(int(d) for d in context_emb.shape)}"
        )
    ctx_b, ctx_l, ctx_d = (int(d) for d in ctx_3d.shape)
    if ctx_b not in (1, int(batch_size)):
        raise ValueError(
            f"SeedVR2 context_emb batch dimension must be 1 or {int(batch_size)}, got {ctx_b}"
        )
    if ctx_l <= 0 or ctx_d != int(expected_dim):
        raise ValueError(
            f"SeedVR2 context_emb must have non-empty sequence length and trailing dim {expected_dim}, "
            f"got shape {tuple(int(d) for d in context_emb.shape)}"
        )
    if not bool(torch_mod.isfinite(ctx_3d).all()):
        raise ValueError("SeedVR2 context_emb contains NaN or Inf values")
    return ctx_3d


def validate_vsr_create_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate VSR create-config dict against ABI v17 23-key allowlist and forbidden keys."""
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        if k in _handle.FORBIDDEN_CREATE_KEYS or k in REJECTED_LEGACY_OPTION_KEYS:
            raise ValueError(f"Forbidden key {k!r} in VSR create config")
        if k not in VSR_CREATE_CONFIG_ALLOWLIST:
            raise ValueError(f"Unknown key {k!r} rejected by 23-key VSR_CREATE_CONFIG_ALLOWLIST")
        out[k] = v
    return out


def validate_vsr_session_options(opts: Mapping[str, Any]) -> dict[str, Any]:
    """Validate VSR session options against ABI v17 50-key allowlist and bounded subkeys."""
    out: dict[str, Any] = {}
    for k, v in opts.items():
        if k in REJECTED_LEGACY_OPTION_KEYS:
            raise ValueError(f"Legacy option key {k!r} is rejected")
        if k not in VSR_SESSION_OPTIONS_ALLOWLIST:
            raise ValueError(f"Unknown session option {k!r} rejected by 50-key VSR_SESSION_OPTIONS_ALLOWLIST")
        if k == "vsr_lcsa":
            if not isinstance(v, Mapping):
                raise ValueError("vsr_lcsa must be a mapping")
            allowed_sub = {"topk_ratio", "kv_ratio", "local_range", "is_full_block"}
            extra = set(v.keys()) - allowed_sub
            if extra:
                raise ValueError(f"Unknown vsr_lcsa subkey(s): {sorted(extra)}")
            if "is_full_block" in v and not isinstance(v["is_full_block"], bool):
                raise ValueError("vsr_lcsa.is_full_block must be bool")
        out[k] = v
    return out


_VSR_PARALLEL_FIELDS: tuple[str, ...] = (
    "devices",
    "strategy",
    "vae_strategy",
    "transport",
    "wire_dtype",
    "balance_mode",
    "timeout_ms",
    "prefix_guard",
    "vram_weights",
)


def _normalize_vsr_parallel_obj(
    parallel_config: Any,
    *,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
) -> _cfg.ParallelConfig | None:
    """Validate multi-GPU configuration for VSR via ``ParallelConfig``, rejecting non-auto strategies & heterogeneous SMs."""
    if parallel_config is None:
        return None

    if isinstance(parallel_config, _cfg.ParallelConfig):
        par = parallel_config
        if not par.devices:
            raise ValueError("parallel_config.devices must be a non-empty sequence of device IDs")
        raw_devices: Any = par.devices
    else:
        if isinstance(parallel_config, Mapping):
            kw: dict[str, Any] = dict(parallel_config)
        else:
            kw = {field: getattr(parallel_config, field) for field in _VSR_PARALLEL_FIELDS if hasattr(parallel_config, field)}
        if "devices" not in kw:
            kw["devices"] = [0]
        raw_devices = kw["devices"]
        if isinstance(raw_devices, bool) or not isinstance(raw_devices, list | tuple | int | str):
            raise ValueError("parallel_config.devices must be a non-empty sequence of device IDs")
        if isinstance(raw_devices, list | tuple) and not raw_devices:
            raise ValueError("parallel_config.devices must be a non-empty sequence of device IDs")
        raw_strategy = kw.get("strategy", "auto")
        if isinstance(raw_strategy, str) and raw_strategy.strip().lower() == "ulysses_sp":
            raise ValueError(
                "VSR_PAR_ULYSSES_UNSUP: strategy='ulysses_sp' is unsupported for VSR; use 'auto'"
            )
        try:
            par = _cfg.normalize_parallel_config(kw)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        if par is None:
            return None

    if par.strategy == "ulysses_sp":
        raise ValueError(
            "VSR_PAR_ULYSSES_UNSUP: strategy='ulysses_sp' is unsupported for VSR; use 'auto'"
        )
    if par.strategy not in VALID_PARALLEL_STRATEGIES:
        raise ValueError(
            f"Unsupported VSR parallel strategy {par.strategy!r}; expected one of {VALID_PARALLEL_STRATEGIES}"
        )
    if not par.devices:
        if isinstance(raw_devices, str) and raw_devices in ("auto", "auto_homogeneous"):
            return None
        raise ValueError("parallel_config.devices must be a non-empty sequence of device IDs")

    if device_count_probe is not None:
        n_avail = device_count_probe()
        if n_avail is not None and max(par.devices) >= n_avail:
            raise ValueError(f"Requested device {max(par.devices)} exceeds visible device count {n_avail}")

    if len(par.devices) > 1 and sm_probe is not None:
        sms = [sm_probe(d) for d in par.devices]
        if any(s is not None for s in sms) and len({s for s in sms if s is not None}) > 1:
            raise ValueError(
                f"PAR_HETEROG_SM: heterogeneous GPU SM architectures across devices {list(par.devices)} ({sms}) are unsupported"
            )

    return par


def normalize_vsr_parallel_config(
    parallel_config: Any,
    *,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
) -> dict[str, Any] | None:
    """Validate multi-GPU configuration for VSR and return the strict 8-key engine wire dict (or ``None``)."""
    par = _normalize_vsr_parallel_obj(
        parallel_config,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
    )
    return par.to_wire_dict(role="transformer") if par is not None else None


def validate_tile_params(tile_size: Any, tile_overlap: Any, *, align_multiple: int, max_res: int) -> tuple[int, int]:
    """Validate spatial tile_size (0 or multiple of align_multiple) and overlap <= tile_size // 2."""
    if isinstance(tile_size, bool) or not isinstance(tile_size, int):
        raise ValueError(f"tile_size must be an int, got {tile_size!r}")
    if isinstance(tile_overlap, bool) or not isinstance(tile_overlap, int):
        raise ValueError(f"tile_overlap must be an int, got {tile_overlap!r}")
    if tile_size < 0 or tile_size > max_res:
        raise ValueError(f"tile_size={tile_size} out of bounds [0, {max_res}]")
    if tile_size != 0 and (tile_size < align_multiple or (tile_size % align_multiple) != 0):
        raise ValueError(f"tile_size={tile_size} must be 0 or a positive multiple of {align_multiple}")
    if tile_overlap < 0:
        raise ValueError(f"tile_overlap must be >= 0, got {tile_overlap!r}")
    if tile_size > 0 and tile_overlap > (tile_size // 2):
        raise ValueError(f"tile_overlap ({tile_overlap}) must be <= tile_size // 2")
    return int(tile_size), int(tile_overlap)


# ── Frame-Grid & Spatial Tile Planning + Streaming Color Correction ──────────


def seedvr2_padded_frame_count(num_frames: int) -> int:
    """Compute SeedVR2 padded frame count: 1 -> 1; F>=2 -> 4n+1 >= min_video_frames."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    _, _, vcfg = load_vsr_preset("seedvr2")
    base_f = int(vcfg["base_frames"])
    stride = int(vcfg["frame_stride"])
    min_vid = int(vcfg["min_video_frames"])
    if num_frames == base_f:
        return base_f
    eff = max(num_frames, min_vid)
    rem = (eff - base_f) % stride
    return eff if rem == 0 else eff + (stride - rem)


def relayvsr_keyframes(num_frames: int) -> list[int]:
    """Compute RelayVSR sparse keyframe indices via preset keyframe_stride."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    if num_frames == 1:
        return [0]
    _, _, vcfg = load_vsr_preset("relayvsr")
    stride = int(vcfg["keyframe_stride"])
    return list(range(0, num_frames - 1, stride)) + [num_frames - 1]


def flashvsr_frame_plan(num_frames: int) -> tuple[int, int]:
    """Return ``(padded_count, effective_frames)`` for FlashVSR from preset rules."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    _, _, vcfg = load_vsr_preset("flashvsr")
    min_padded = int(vcfg["min_padded_frames"])
    stride = int(vcfg["frame_stride"])
    pad_off = int(vcfg["padded_offset"])
    eff_off = int(vcfg["effective_offset"])
    if num_frames < min_padded:
        padded_count = min_padded
    else:
        padded_count = ((num_frames - pad_off + stride - 1) // stride) * stride + pad_off
    target_eff = padded_count + (stride // 2)
    rem = (target_eff - eff_off) % stride
    effective_frames = target_eff if rem == 0 else target_eff + (stride - rem)
    effective_frames = max(effective_frames, int(vcfg["min_effective_frames"]))
    return int(padded_count), int(effective_frames)


def _apply_actual_overlap_feather(rects: list[dict[str, int]]) -> None:
    """Recompute per-side feather widths from pairwise adjacent tile overlaps."""
    for r in rects:
        oy0, oy1 = int(r["out_y0"]), int(r["out_y1"])
        ox0, ox1 = int(r["out_x0"]), int(r["out_x1"])
        tw = max(0, ox1 - ox0)
        th = max(0, oy1 - oy0)
        fl = max(
            (
                int(o["out_x1"]) - ox0
                for o in rects
                if o is not r
                and int(o["out_x0"]) < ox0 < int(o["out_x1"])
                and int(o["out_y0"]) < oy1
                and oy0 < int(o["out_y1"])
            ),
            default=0,
        )
        fr = max(
            (
                ox1 - int(o["out_x0"])
                for o in rects
                if o is not r
                and ox0 < int(o["out_x0"]) < ox1
                and int(o["out_y0"]) < oy1
                and oy0 < int(o["out_y1"])
            ),
            default=0,
        )
        ft = max(
            (
                int(o["out_y1"]) - oy0
                for o in rects
                if o is not r
                and int(o["out_y0"]) < oy0 < int(o["out_y1"])
                and int(o["out_x0"]) < ox1
                and ox0 < int(o["out_x1"])
            ),
            default=0,
        )
        fb = max(
            (
                oy1 - int(o["out_y0"])
                for o in rects
                if o is not r
                and oy0 < int(o["out_y0"]) < oy1
                and int(o["out_x0"]) < ox1
                and ox0 < int(o["out_x1"])
            ),
            default=0,
        )
        r["feather_left"] = min(tw, max(0, fl))
        r["feather_right"] = min(tw, max(0, fr))
        r["feather_top"] = min(th, max(0, ft))
        r["feather_bottom"] = min(th, max(0, fb))


def plan_vsr_tiles(
    full_height: int,
    full_width: int,
    *,
    num_frames: int = 1,
    scale_factor: int = 1,
    align_multiple: int | None = None,
    tile_h: int = 0,
    tile_w: int = 0,
    overlap_h: int = 0,
    overlap_w: int = 0,
    vram_budget_bytes: int = 0,
    bytes_per_out_px: int | None = None,
    lib: Any = None,
    actual_overlap_feather: bool = False,
) -> tuple[int, int, list[dict[str, int]]]:
    """Plan deterministic spatial tiles via ABI v17 #82 or pure-Python fallback."""
    _, _, seed_cfg = load_vsr_preset("seedvr2")
    min_res = int(load_vsr_preset("relayvsr")[2]["min_resolution"])
    max_res = int(seed_cfg["max_resolution"])
    max_tiles = int(seed_cfg["max_tile_index"])
    eff_align = int(align_multiple if align_multiple is not None else seed_cfg["align_multiple"])
    eff_bpp = int(bytes_per_out_px if bytes_per_out_px is not None else seed_cfg["bytes_per_out_px"])

    if not (min_res <= full_height <= max_res and min_res <= full_width <= max_res):
        raise ValueError(f"Resolution {full_width}x{full_height} out of bounds [{min_res}, {max_res}]")
    if num_frames < 1:
        raise ValueError(f"num_frames={num_frames} must be >= 1")

    if lib is not None and has_vsr_capi(lib):
        p = lib.qf_default_upscale_tile_plan_params()
        p.struct_size = ctypes.sizeof(QFUpscaleTilePlanParams)
        p.full_height = int(full_height)
        p.full_width = int(full_width)
        p.num_frames = int(num_frames)
        p.scale_factor = int(scale_factor)
        p.align_multiple = eff_align
        p.tile_h = int(tile_h)
        p.tile_w = int(tile_w)
        p.overlap_h = int(overlap_h)
        p.overlap_w = int(overlap_w)
        p.vram_budget_bytes = int(vram_budget_bytes)
        p.bytes_per_out_px = eff_bpp
        p.rank = 0
        p.world_size = 1
        p.flags = 0
        num_out = ctypes.c_int32(0)
        eff_h = ctypes.c_int32(0)
        eff_w = ctypes.c_int32(0)
        p.out_tiles = None
        p.out_tiles_cap = 0
        p.out_num_tiles = ctypes.pointer(num_out)
        p.out_eff_tile_h = ctypes.pointer(eff_h)
        p.out_eff_tile_w = ctypes.pointer(eff_w)
        st = int(lib.qf_upscale_plan_tiles(ctypes.byref(p)))
        if st != _capi.QF_OK:
            _errors.raise_for_status(st, context="qf_upscale_plan_tiles", detail=_loader.last_err(lib))
        count = int(num_out.value)
        if count <= 0 or count > max_tiles:
            raise ValueError(f"Planned tile count {count} outside [1, {max_tiles}]")
        buf = (QFUpscaleTileRect * count)()
        p.out_tiles = buf
        p.out_tiles_cap = count
        st2 = int(lib.qf_upscale_plan_tiles(ctypes.byref(p)))
        if st2 != _capi.QF_OK:
            _errors.raise_for_status(st2, context="qf_upscale_plan_tiles", detail=_loader.last_err(lib))
        rects = [
            {
                "in_x0": int(buf[i].in_x0),
                "in_y0": int(buf[i].in_y0),
                "in_x1": int(buf[i].in_x1),
                "in_y1": int(buf[i].in_y1),
                "pad_right": int(buf[i].pad_right),
                "pad_bottom": int(buf[i].pad_bottom),
                "out_x0": int(buf[i].out_x0),
                "out_y0": int(buf[i].out_y0),
                "out_x1": int(buf[i].out_x1),
                "out_y1": int(buf[i].out_y1),
                "feather_left": int(buf[i].feather_left),
                "feather_top": int(buf[i].feather_top),
                "feather_right": int(buf[i].feather_right),
                "feather_bottom": int(buf[i].feather_bottom),
                "tile_index": int(buf[i].tile_index),
            }
            for i in range(count)
        ]
        if actual_overlap_feather:
            _apply_actual_overlap_feather(rects)
        return int(eff_h.value), int(eff_w.value), rects

    out_h = full_height * scale_factor
    out_w = full_width * scale_factor
    eff_th = tile_h if tile_h > 0 else min(out_h, ((out_h + eff_align - 1) // eff_align) * eff_align)
    eff_tw = tile_w if tile_w > 0 else min(out_w, ((out_w + eff_align - 1) // eff_align) * eff_align)
    if vram_budget_bytes > 0 and tile_h == 0 and tile_w == 0 and eff_bpp > 0:
        max_px = max(eff_align * eff_align, vram_budget_bytes // max(1, eff_bpp * num_frames))
        side = int(math.isqrt(max_px))
        snapped = max(eff_align, (side // eff_align) * eff_align)
        eff_th = min(eff_th, snapped)
        eff_tw = min(eff_tw, snapped)
    if overlap_h > (eff_th // 2) or overlap_w > (eff_tw // 2):
        raise ValueError("tile overlap exceeds half effective tile dimension")

    def _axis(total: int, win: int, ov: int) -> list[tuple[int, int]]:
        if total <= win:
            return [(0, total)]
        step = max(1, win - ov)
        starts = list(range(0, max(1, total - win + 1), step))
        if starts[-1] + win < total:
            starts.append(total - win)
        return [(s, min(total, s + win)) for s in starts]

    ys = _axis(out_h, eff_th, overlap_h)
    xs = _axis(out_w, eff_tw, overlap_w)
    if len(ys) * len(xs) > max_tiles:
        raise ValueError(f"Planned tiles exceed {max_tiles}")

    rects: list[dict[str, int]] = []
    idx = 0
    for yi, (oy0, oy1) in enumerate(ys):
        for xi, (ox0, ox1) in enumerate(xs):
            iy0 = oy0 // scale_factor
            ix0 = ox0 // scale_factor
            iy1 = min(full_height, (oy1 + scale_factor - 1) // scale_factor)
            ix1 = min(full_width, (ox1 + scale_factor - 1) // scale_factor)
            rects.append(
                {
                    "in_x0": ix0,
                    "in_y0": iy0,
                    "in_x1": ix1,
                    "in_y1": iy1,
                    "pad_right": (-(ix1 - ix0)) % eff_align,
                    "pad_bottom": (-(iy1 - iy0)) % eff_align,
                    "out_x0": ox0,
                    "out_y0": oy0,
                    "out_x1": ox1,
                    "out_y1": oy1,
                    "feather_left": (
                        (max(0, xs[xi - 1][1] - ox0) if xi > 0 else 0)
                        if actual_overlap_feather
                        else (overlap_w if xi > 0 else 0)
                    ),
                    "feather_top": (
                        (max(0, ys[yi - 1][1] - oy0) if yi > 0 else 0)
                        if actual_overlap_feather
                        else (overlap_h if yi > 0 else 0)
                    ),
                    "feather_right": (
                        (max(0, ox1 - xs[xi + 1][0]) if xi + 1 < len(xs) else 0)
                        if actual_overlap_feather
                        else (overlap_w if xi + 1 < len(xs) else 0)
                    ),
                    "feather_bottom": (
                        (max(0, oy1 - ys[yi + 1][0]) if yi + 1 < len(ys) else 0)
                        if actual_overlap_feather
                        else (overlap_h if yi + 1 < len(ys) else 0)
                    ),
                    "tile_index": idx,
                }
            )
            idx += 1
    return int(eff_th), int(eff_tw), rects


def _wavelet_blur_2d(
    img_nchw: Any,
    radius: int,
    torch_mod: Any,
    *,
    strict_dilations: bool = False,
) -> Any:
    if strict_dilations:
        k1d = img_nchw.new_tensor([0.25, 0.5, 0.25])
        c_ch = int(img_nchw.shape[1])
        k2d = torch_mod.outer(k1d, k1d).view(1, 1, 3, 3).repeat(c_ch, 1, 1, 1)
        padded = torch_mod.nn.functional.pad(
            img_nchw, (radius, radius, radius, radius), mode="replicate"
        )
        return torch_mod.nn.functional.conv2d(padded, k2d, dilation=radius, groups=c_ch)
    k = radius * 2 + 1
    padded = torch_mod.nn.functional.pad(img_nchw, (radius, radius, radius, radius), mode="reflect")
    return torch_mod.nn.functional.avg_pool2d(padded, kernel_size=k, stride=1)


def _color_fix_frame_torch(
    src_hwc: Any,
    ref_hwc: Any,
    *,
    mode: str,
    luminance_weight: float,
    fidelity_blend: float,
    wavelet_levels: int,
    torch_mod: Any,
    strict_dilations: bool = False,
) -> Any:
    src = src_hwc.float()
    ref = ref_hwc.float()
    if mode == "none" or fidelity_blend <= 0.0:
        return src_hwc
    if mode == "wavelet":
        curr_s = src.permute(2, 0, 1).unsqueeze(0)
        curr_r = ref.permute(2, 0, 1).unsqueeze(0)
        if strict_dilations:
            delta = curr_r - curr_s
            for lvl in range(wavelet_levels):
                r = 1 << lvl
                delta = _wavelet_blur_2d(delta, r, torch_mod, strict_dilations=True)
            matched = (curr_s + delta).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0)
        else:
            high_s = torch_mod.zeros_like(curr_s)
            for lvl in range(wavelet_levels):
                r = 1 << lvl
                if r >= min(int(src.shape[0]), int(src.shape[1])):
                    break
                low_s = _wavelet_blur_2d(curr_s, r, torch_mod, strict_dilations=False)
                low_r = _wavelet_blur_2d(curr_r, r, torch_mod, strict_dilations=False)
                high_s = high_s + (curr_s - low_s)
                curr_s = low_s
                curr_r = low_r
            matched = (high_s + curr_r).squeeze(0).permute(1, 2, 0)
    elif mode == "adain":
        s_mean = src.mean(dim=(0, 1), keepdim=True)
        s_std = src.std(dim=(0, 1), keepdim=True).clamp(min=1e-5)
        r_mean = ref.mean(dim=(0, 1), keepdim=True)
        r_std = ref.std(dim=(0, 1), keepdim=True).clamp(min=1e-5)
        matched = (src - s_mean) / s_std * r_std + r_mean
    else:
        # lab / oklab channel luminance-preserving moment match
        l_w = torch_mod.tensor([0.2126, 0.7152, 0.0722], device=src.device, dtype=torch_mod.float32)
        src_l = (src * l_w).sum(dim=-1, keepdim=True)
        ref_l = (ref * l_w).sum(dim=-1, keepdim=True)
        src_c = src - src_l
        ref_c = ref - ref_l
        sc_mean = src_c.mean(dim=(0, 1), keepdim=True)
        sc_std = src_c.std(dim=(0, 1), keepdim=True).clamp(min=1e-5)
        rc_mean = ref_c.mean(dim=(0, 1), keepdim=True)
        rc_std = ref_c.std(dim=(0, 1), keepdim=True).clamp(min=1e-5)
        matched_c = (src_c - sc_mean) / sc_std * rc_std + rc_mean
        sl_mean = src_l.mean(dim=(0, 1), keepdim=True)
        sl_std = src_l.std(dim=(0, 1), keepdim=True).clamp(min=1e-5)
        rl_mean = ref_l.mean(dim=(0, 1), keepdim=True)
        rl_std = ref_l.std(dim=(0, 1), keepdim=True).clamp(min=1e-5)
        matched_l_stat = (src_l - sl_mean) / sl_std * rl_std + rl_mean
        matched_l = src_l * (1.0 - luminance_weight) + matched_l_stat * luminance_weight
        matched = matched_l + matched_c

    blended = src * (1.0 - fidelity_blend) + matched * fidelity_blend
    return blended.clamp(0.0, 1.0).to(dtype=src_hwc.dtype)


def apply_vsr_color_fix_streaming(
    src_frames: Any,
    ref_frames: Any | None,
    *,
    mode: str = "lab",
    luminance_weight: float = 0.8,
    fidelity_blend: float = 1.0,
    wavelet_levels: int = 5,
    strict_dilations: bool = False,
    native_wavelet_min_side: int | None = None,
    use_native: bool = True,
    lib: Any = None,
    vae_ctx: Any = None,
    xfm_ctx: Any = None,
    torch_mod: Any = None,
) -> Any:
    """Apply full-frame-assembled F_chunk=1 streaming color correction across all frames."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    mode_enum = color_mode_to_enum(mode)
    norm_mode = mode.strip().lower()
    lum_w = validate_finite_range(luminance_weight, "luminance_weight", 0.0, 1.0)
    blend = validate_finite_range(fidelity_blend, "fidelity_blend", 0.0, 1.0)
    if isinstance(wavelet_levels, bool) or not isinstance(wavelet_levels, int) or not (1 <= wavelet_levels <= MAX_WAVELET_LEVELS):
        raise ValueError(f"wavelet_levels must be in [1, {MAX_WAVELET_LEVELS}], got {wavelet_levels!r}")
    if not isinstance(src_frames, torch_mod.Tensor) or src_frames.ndim != 4 or int(src_frames.shape[-1]) != 3:
        raise ValueError("src_frames must be 4D [F, H, W, 3]")
    if norm_mode != "none":
        if ref_frames is None or not isinstance(ref_frames, torch_mod.Tensor):
            raise ValueError("ref_frames [F, H, W, 3] is required when color_mode != 'none'")
        if tuple(ref_frames.shape) != tuple(src_frames.shape):
            raise ValueError(f"ref_frames shape {tuple(ref_frames.shape)} != src_frames {tuple(src_frames.shape)}")
    if norm_mode == "none" or blend == 0.0:
        return src_frames.clone()

    n_frames, h, w, c = [int(d) for d in src_frames.shape]
    out_frames = torch_mod.empty_like(src_frames)
    run_native = bool(use_native) and lib is not None and has_vsr_capi(lib)
    eff_min_side = _NATIVE_WAVELET_MIN_SIDE if native_wavelet_min_side is None else int(native_wavelet_min_side)
    if strict_dilations and norm_mode == "wavelet" and min(h, w) < eff_min_side:
        run_native = False
    dtype_map = {
        torch_mod.float32: _capi.QF_DTYPE_FP32,
        torch_mod.float16: _capi.QF_DTYPE_FP16,
        torch_mod.bfloat16: _capi.QF_DTYPE_BF16,
    }

    for f_idx in range(n_frames):
        src_one = src_frames[f_idx : f_idx + 1].contiguous()
        ref_one = ref_frames[f_idx : f_idx + 1].contiguous() if ref_frames is not None else None
        if run_native:
            if src_one.dtype not in dtype_map:
                raise ValueError(f"Unsupported tensor dtype for qf_vsr_color_fix: {src_one.dtype}")
            dst_one = torch_mod.empty_like(src_one)
            p = lib.qf_default_vsr_color_fix_params()
            p.struct_size = ctypes.sizeof(QFVsrColorFixParams)
            p.vae_ctx = getattr(vae_ctx, "vae", vae_ctx) if vae_ctx is not None else None
            p.xfm_ctx = (
                None
                if p.vae_ctx is not None
                else (getattr(xfm_ctx, "xfm", xfm_ctx) if xfm_ctx is not None else None)
            )
            p.src_frames = int(src_one.data_ptr())
            p.src_frames_bytes = int(src_one.numel()) * int(src_one.element_size())
            if ref_one is not None:
                p.ref_frames = int(ref_one.data_ptr())
                p.ref_frames_bytes = int(ref_one.numel()) * int(ref_one.element_size())
            else:
                p.ref_frames = None
                p.ref_frames_bytes = 0
            p.dst_frames = int(dst_one.data_ptr())
            p.dst_frames_cap = int(dst_one.numel()) * int(dst_one.element_size())
            p.dims = _DIM5(1, 1, h, w, c)
            p.dtype = dtype_map[src_one.dtype]
            p.color_space = _capi.QF_VAE_COLOR_RGB_01
            p.mode = mode_enum
            p.luminance_weight = lum_w
            p.fidelity_blend = blend
            p.wavelet_levels = wavelet_levels
            flags = QF_VSR_COLOR_FLAG_LAYOUT_BTHWC
            if src_one.device.type == "cpu":
                flags |= QF_VSR_COLOR_FLAG_SRC_IS_HOST | QF_VSR_COLOR_FLAG_DST_IS_HOST
            if ref_one is None or ref_one.device.type == "cpu":
                flags |= QF_VSR_COLOR_FLAG_REF_IS_HOST
            p.flags = flags
            cf_stream = _current_cuda_stream_ptr(src_one.device, torch_mod)
            if cf_stream and hasattr(p, "producer_stream"):
                p.producer_stream = cf_stream
            st = int(lib.qf_vsr_color_fix(ctypes.byref(p)))
            if st != _capi.QF_OK:
                raise RuntimeError(
                    f"qf_vsr_color_fix failed on frame {f_idx} (status {st}){_loader.last_error_detail(lib)}"
                )
            out_frames[f_idx] = dst_one[0]
        else:
            out_frames[f_idx] = _color_fix_frame_torch(
                src_one[0],
                ref_one[0],
                mode=norm_mode,
                luminance_weight=lum_w,
                fidelity_blend=blend,
                wavelet_levels=wavelet_levels,
                torch_mod=torch_mod,
                strict_dilations=strict_dilations,
            )
    return out_frames


def _resolve_vsr_step_geometry(
    arch: str,
    raw_preset: Mapping[str, Any],
    vcfg: Mapping[str, Any],
    *,
    t: int,
    in_h: int,
    in_w: int,
    out_h: int,
    out_w: int,
    upscale_factor: int,
) -> tuple[int, int, int, int, list[int] | None, int]:
    """Return ``(c_lat, t_lat, h_lat, w_lat, keyframes, eff_scale)`` matching Engine 0.0.28 C++."""
    c_lat = int(vcfg["latent_channels"])
    if arch == "relayvsr":
        eff_scale = int(upscale_factor) if int(upscale_factor) in (2, 4) else int(vcfg.get("default_scale", 4))
        keyframes = relayvsr_keyframes(t)
        tile_align = int(vcfg["tile_align_multiple"])
        align_map = vcfg.get("align_multiple_by_scale")
        if isinstance(align_map, Mapping) and str(eff_scale) in align_map:
            stride = int(align_map[str(eff_scale)])
        else:
            stride = (tile_align // eff_scale) * 2
        h_lat = ((in_h + stride - 1) // stride) * 2
        w_lat = ((in_w + stride - 1) // stride) * 2
        return c_lat, len(keyframes), h_lat, w_lat, keyframes, eff_scale

    s_scale = max(1, int(vcfg.get("spatial_scale", raw_preset.get("spatial_compression", 8))))
    t_scale = max(1, int(vcfg.get("temporal_scale", raw_preset.get("temporal_compression", 4))))
    if arch == "seedvr2":
        t_lat = 1 if t == 1 else (1 + (t - 1 + t_scale - 1) // t_scale)
    else:
        t_lat = 1 if t == 1 else max(1, (t - 1) // t_scale + 1)
    h_lat = max(1, out_h // s_scale)
    w_lat = max(1, out_w // s_scale)
    eff_scale = int(upscale_factor) if int(upscale_factor) > 0 else int(vcfg.get("default_scale", 0))
    return c_lat, t_lat, h_lat, w_lat, None, eff_scale


def _resize_bcthw_video(
    vid_bcthw: Any,
    target_h: int,
    target_w: int,
    torch_mod: Any,
    *,
    mode: str = "bilinear",
) -> Any:
    """Spatially resize ``[B, C, T, H, W]`` frame-by-frame to ``(target_h, target_w)``."""
    if mode not in ("bilinear", "bicubic"):
        raise ValueError(f"Unsupported interpolation mode {mode!r}; expected 'bilinear' or 'bicubic'")
    b_v, c_v, t_v, h_v, w_v = (int(d) for d in vid_bcthw.shape)
    if h_v == target_h and w_v == target_w:
        return vid_bcthw.contiguous()
    flat = vid_bcthw.permute(0, 2, 1, 3, 4).reshape(b_v * t_v, c_v, h_v, w_v).float()
    resized = torch_mod.nn.functional.interpolate(
        flat,
        size=(target_h, target_w),
        mode=mode,
        align_corners=False,
    ).clamp(0.0, 1.0)
    return (
        resized.reshape(b_v, t_v, c_v, target_h, target_w)
        .permute(0, 2, 1, 3, 4)
        .to(dtype=vid_bcthw.dtype)
        .contiguous()
    )


def _resolve_vsr_step_device(lib: Any, xfm_ctx: Any, lq_device: Any, torch_mod: Any) -> Any:
    """Resolve step tensor device; auto-stage CPU inputs to CUDA when real/device engine requires it."""
    dev_id = getattr(xfm_ctx, "device_id", None)
    eff_id = int(dev_id) if isinstance(dev_id, int) and dev_id >= 0 else 0
    if lq_device.type == "cuda":
        return torch_mod.device("cuda", eff_id) if dev_id is not None else lq_device
    requires_dev = isinstance(lib, ctypes.CDLL) or bool(getattr(lib, "_qf_requires_device_ptrs", False))
    if not requires_dev:
        return lq_device
    if not torch_mod.cuda.is_available():
        raise RuntimeError(
            "qf_xfm_step_vsr requires CUDA device pointers for latent_in and velocity_out, "
            "but CUDA is unavailable"
        )
    return torch_mod.device("cuda", eff_id)


_CUDA_STREAM_LEGACY: int = 1


def _current_cuda_stream_ptr(device: Any, torch_mod: Any) -> int:
    if getattr(device, "type", None) == "cuda" and getattr(torch_mod, "cuda", None) is not None:
        raw = int(torch_mod.cuda.current_stream(device).cuda_stream)
        return raw if raw != 0 else _CUDA_STREAM_LEGACY
    return 0


def _encode_seedvr2_cond_17ch(
    lib: Any,
    *,
    vae_ctx: Any,
    lq_bcthw: Any,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    out_h: int,
    out_w: int,
    qf_dtype: int,
    act_dtype: Any,
    step_device: Any,
    cond_latent: Any | None,
    torch_mod: Any,
) -> Any:
    """Build SeedVR2 17-channel conditioning ``[B, 17, T_lat, H_lat, W_lat]`` (16ch VAE latent + 1ch mask)."""
    b, _, t, _, _ = (int(d) for d in lq_bcthw.shape)
    expected_cond_shape = (b, c_lat + 1, t_lat, h_lat, w_lat)
    if cond_latent is not None:
        if tuple(int(d) for d in cond_latent.shape) != expected_cond_shape:
            raise ValueError(
                f"SeedVR2 cond_latent shape {tuple(cond_latent.shape)} != expected {expected_cond_shape}"
            )
        return cond_latent.to(device=step_device, dtype=act_dtype).contiguous()

    encode_fn = getattr(lib, "qf_vae_encode", None)
    has_handle_encode = callable(getattr(vae_ctx, "encode", None))
    if vae_ctx is None or (not has_handle_encode and not callable(encode_fn)):
        raise RuntimeError(
            "SeedVR2 requires vae_ctx with qf_vae_encode (or pre-encoded 17ch cond_latent) to encode conditioning"
        )

    lq_scaled = _resize_bcthw_video(lq_bcthw, out_h, out_w, torch_mod, mode="bicubic")
    if lq_scaled.device != step_device or lq_scaled.dtype != act_dtype:
        lq_scaled = lq_scaled.to(device=step_device, dtype=act_dtype).contiguous()

    enc_lat = torch_mod.empty((b, c_lat, t_lat, h_lat, w_lat), dtype=act_dtype, device=step_device)
    new_ep = getattr(vae_ctx, "new_encode_params", None)
    def_ep = getattr(lib, "qf_default_vae_encode_params", None)
    if callable(new_ep):
        ep = new_ep()
    elif callable(def_ep):
        ep = def_ep()
    else:
        ep = _capi.QFVaeEncodeParams()

    ep.struct_size = ctypes.sizeof(_capi.QFVaeEncodeParams)
    ep.pixels_in = int(lq_scaled.data_ptr())
    ep.dims = _DIM5(b, 3, t, out_h, out_w)
    ep.pixels_dtype = int(qf_dtype)
    ep.out_dtype = int(qf_dtype)
    ep.in_layout = _capi.QF_VAE_LAYOUT_BCTHW
    ep.color_space = _capi.QF_VAE_COLOR_RGB_01
    enc_flags = _capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
    if lq_scaled.device.type == "cpu":
        enc_flags |= _capi.QF_VAE_ENC_FLAG_PIXELS_IS_HOST
    if enc_lat.device.type == "cpu":
        enc_flags |= _capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
    ep.flags = int(enc_flags)
    enc_stream_ptr = _current_cuda_stream_ptr(lq_scaled.device, torch_mod)
    if enc_stream_ptr and hasattr(ep, "producer_stream"):
        ep.producer_stream = enc_stream_ptr

    q_shape_fn = getattr(lib, "qf_vae_query_encode_output_shape", None)
    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    if callable(getattr(vae_ctx, "query_encode_output_shape", None)):
        q_dims, q_bytes = vae_ctx.query_encode_output_shape(ep)
        if all(d > 0 for d in q_dims) and (
            q_dims != tuple(int(d) for d in enc_lat.shape)
            or q_bytes > int(enc_lat.numel()) * int(enc_lat.element_size())
        ):
            enc_lat = torch_mod.empty(q_dims, dtype=act_dtype, device=step_device)
    elif callable(q_shape_fn):
        q_dims_arr = (ctypes.c_int32 * 5)()
        q_bytes_u64 = ctypes.c_uint64(0)
        st_q = int(q_shape_fn(vae_ptr, ctypes.byref(ep), q_dims_arr, ctypes.byref(q_bytes_u64)))
        if st_q != _capi.QF_OK:
            raise RuntimeError(
                f"qf_vae_query_encode_output_shape failed (status {st_q}){_loader.last_error_detail(lib)}"
            )
        q_dims = tuple(int(q_dims_arr[i]) for i in range(5))
        if all(d > 0 for d in q_dims) and (
            q_dims != tuple(int(d) for d in enc_lat.shape)
            or int(q_bytes_u64.value) > int(enc_lat.numel()) * int(enc_lat.element_size())
        ):
            enc_lat = torch_mod.empty(q_dims, dtype=act_dtype, device=step_device)

    ep.latent_out = int(enc_lat.data_ptr())
    ep.latent_out_capacity = int(enc_lat.numel()) * int(enc_lat.element_size())
    if has_handle_encode:
        vae_ctx.encode(ep)
    else:
        st_enc = int(encode_fn(vae_ptr, ctypes.byref(ep)))
        if st_enc != _capi.QF_OK:
            raise RuntimeError(f"qf_vae_encode failed (status {st_enc}){_loader.last_error_detail(lib)}")

    mask_ones = torch_mod.ones(
        (b, 1, int(enc_lat.shape[2]), int(enc_lat.shape[3]), int(enc_lat.shape[4])),
        dtype=enc_lat.dtype,
        device=enc_lat.device,
    )
    return torch_mod.cat([enc_lat, mask_ones], dim=1).contiguous()


def _decode_vsr_latent(
    lib: Any,
    *,
    arch: str,
    vae_arch: str = "",
    vae_ctx: Any,
    velocity_buf: Any,
    out_rgb: Any,
    dec_cond: Any | None,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    qf_dtype: int,
    tile_index: int,
    detail: float,
    reset_cache: bool,
    dec_bytes: bytes,
    torch_mod: Any = None,
) -> None:
    """Decode VSR latent via ``qf_vae_decode`` (SeedVR2 / ``wan21_causal3d``) or ``qf_vae_decode_cond``."""
    if vae_ctx is None:
        raise RuntimeError(f"QuantFunc VSR arch={arch!r} requires a live vae_ctx for decode")
    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    dec_stream_ptr = (
        _current_cuda_stream_ptr(out_rgb.device, torch_mod)
        if torch_mod is not None
        else 0
    )
    base_flags = 0
    if velocity_buf.device.type == "cpu":
        base_flags |= _capi.QF_VAE_FLAG_LATENT_IS_HOST
    if out_rgb.device.type == "cpu":
        base_flags |= _capi.QF_VAE_FLAG_OUTPUT_IS_HOST

    if arch == "seedvr2" or vae_arch == "wan21_causal3d":
        new_dp = getattr(vae_ctx, "new_decode_params", None)
        def_dp = getattr(lib, "qf_default_vae_decode_params", None)
        if callable(new_dp):
            dp = new_dp()
        elif callable(def_dp):
            dp = def_dp()
        else:
            dp = _capi.QFVaeDecodeParams()
        dp.struct_size = ctypes.sizeof(_capi.QFVaeDecodeParams)
        dp.latent_in = int(velocity_buf.data_ptr())
        dp.pixels_out = int(out_rgb.data_ptr())
        dp.pixels_out_capacity = int(out_rgb.numel()) * int(out_rgb.element_size())
        dp.dims = _DIM5(int(out_rgb.shape[0]), c_lat, t_lat, h_lat, w_lat)
        dp.latent_dtype = int(qf_dtype)
        dp.out_dtype = int(qf_dtype)
        dp.out_layout = _capi.QF_VAE_LAYOUT_BTHWC
        dp.color_space = _capi.QF_VAE_COLOR_RGB_01
        denorm_bit = _capi.QF_VAE_FLAG_APPLY_LATENT_DENORM if arch == "seedvr2" else 0
        dp.flags = int(base_flags | denorm_bit)
        if dec_stream_ptr and hasattr(dp, "producer_stream"):
            dp.producer_stream = dec_stream_ptr
        if dec_bytes:
            dp._opts = dec_bytes
            dp.options_json = dec_bytes
        if callable(getattr(vae_ctx, "decode", None)):
            vae_ctx.decode(dp)
        else:
            dec_fn = getattr(lib, "qf_vae_decode", None)
            if not callable(dec_fn):
                raise RuntimeError("QuantFunc native runtime lacks qf_vae_decode for SeedVR2 decode")
            st_dec = int(dec_fn(vae_ptr, ctypes.byref(dp)))
            if st_dec != _capi.QF_OK:
                raise RuntimeError(f"qf_vae_decode failed (status {st_dec}){_loader.last_error_detail(lib)}")
        return

    assert dec_cond is not None
    dp = lib.qf_default_vae_decode_cond_params()
    dp.struct_size = ctypes.sizeof(QFVaeDecodeCondParams)
    dp.base.struct_size = ctypes.sizeof(_capi.QFVaeDecodeParams)
    dp.base.latent_in = int(velocity_buf.data_ptr())
    dp.base.pixels_out = int(out_rgb.data_ptr())
    dp.base.pixels_out_capacity = int(out_rgb.numel()) * int(out_rgb.element_size())
    dp.base.dims = _DIM5(int(out_rgb.shape[0]), c_lat, t_lat, h_lat, w_lat)
    dp.base.latent_dtype = int(qf_dtype)
    dp.base.out_dtype = int(qf_dtype)
    dp.base.out_layout = _capi.QF_VAE_LAYOUT_BTHWC
    dp.base.color_space = _capi.QF_VAE_COLOR_RGB_01
    dp.base.flags = int(base_flags)
    if dec_stream_ptr and hasattr(dp.base, "producer_stream"):
        dp.base.producer_stream = dec_stream_ptr
    if dec_bytes:
        dp._opts = dec_bytes
        dp.base.options_json = dec_bytes
    dp.cond_pixels = int(dec_cond.data_ptr())
    dp.cond_pixels_bytes = int(dec_cond.numel()) * int(dec_cond.element_size())
    dp.cond_dims = _DIM5(*(int(d) for d in dec_cond.shape))
    dp.cond_dtype = int(qf_dtype)
    dp.cond_layout = _capi.QF_VAE_LAYOUT_BTHWC
    dp.cond_color_space = _capi.QF_VAE_COLOR_RGB_01
    dp.tile_index = int(tile_index)
    dp.detail = float(detail)
    cond_flags = QF_VAE_COND_FLAG_RESET_STREAM_MEM if reset_cache else QF_VAE_COND_FLAG_STREAM_CONTINUE
    if dec_cond.device.type == "cpu":
        cond_flags |= QF_VAE_COND_FLAG_IS_HOST
    dp.cond_flags = int(cond_flags)
    st_dec = int(lib.qf_vae_decode_cond(vae_ptr, ctypes.byref(dp)))
    if st_dec != _capi.QF_OK:
        raise RuntimeError(f"qf_vae_decode_cond failed (status {st_dec}){_loader.last_error_detail(lib)}")


_VSR_TILE_STEP_CTX: contextvars.ContextVar[tuple[int, int] | None] = contextvars.ContextVar(
    "qf_sdk_vsr_tile_step_ctx",
    default=None,
)


def _resolve_vsr_step_progress(
    stream_chunk_index: int,
    total_stream_chunks: int | None,
    *,
    tile_index: int | None = None,
    total_tiles: int | None = None,
) -> tuple[int, int]:
    """Return bounded ``(step_index, total_steps)`` for multi-tile or multi-chunk VSR runs."""
    for _name, _val in (
        ("stream_chunk_index", stream_chunk_index),
        ("total_stream_chunks", total_stream_chunks),
        ("tile_index", tile_index),
        ("total_tiles", total_tiles),
    ):
        if isinstance(_val, bool):
            raise ValueError(f"{_name} must be an int, got bool {_val!r}")
    n_chunks = 0 if total_stream_chunks is None else int(total_stream_chunks)
    if n_chunks < 0:
        raise ValueError(f"total_stream_chunks must be >= 0, got {total_stream_chunks!r}")
    chunk_idx = int(stream_chunk_index)
    if n_chunks > 1:
        if chunk_idx < 0 or chunk_idx >= n_chunks:
            raise ValueError(
                f"stream_chunk_index={chunk_idx} out of bounds for total_stream_chunks={n_chunks}"
            )
    else:
        n_chunks = 1
        chunk_idx = 0

    if total_tiles is not None:
        n_tiles = int(total_tiles)
        if n_tiles < 0:
            raise ValueError(f"total_tiles must be >= 0, got {total_tiles!r}")
        t_pos = 0 if tile_index is None else int(tile_index)
        if n_tiles > 1:
            if t_pos < 0 or t_pos >= n_tiles:
                raise ValueError(f"tile_index={t_pos} out of bounds for total_tiles={n_tiles}")
        else:
            n_tiles = 1
            t_pos = 0
    else:
        tile_ctx = _VSR_TILE_STEP_CTX.get()
        if tile_ctx is not None and int(tile_ctx[1]) > 1:
            t_pos, n_tiles = int(tile_ctx[0]), int(tile_ctx[1])
            if t_pos < 0 or t_pos >= n_tiles:
                raise ValueError(f"tile context index={t_pos} out of bounds for total_tiles={n_tiles}")
        else:
            t_pos, n_tiles = 0, 1

    eff_total = n_chunks * n_tiles
    if eff_total <= 1:
        return 0, 1
    return chunk_idx * n_tiles + t_pos, eff_total


def _invoke_with_tile_step(fn: Callable[..., Any], tile_pos: int, total_tiles: int, *args: Any) -> Any:
    tok = _VSR_TILE_STEP_CTX.set((int(tile_pos), int(total_tiles)))
    try:
        return fn(*args)
    finally:
        _VSR_TILE_STEP_CTX.reset(tok)


class _VsrSessionScopeState:
    def __init__(
        self,
        max_tile_w: int = 0,
        max_tile_h: int = 0,
    ) -> None:
        self.max_tile_w = max(0, int(max_tile_w))
        self.max_tile_h = max(0, int(max_tile_h))
        self.active_key: tuple[Any, ...] | None = None
        self.active_handle: Any = None
        self.active_lib: Any = None
        self.active_sess_ptr: Any = None
        self.active_sess_end_fn: Any = None
        self.active_sess_w: int = 0
        self.active_sess_h: int = 0


_VSR_SESSION_TLS = threading.local()


def _current_vsr_session_scope() -> _VsrSessionScopeState | None:
    return getattr(_VSR_SESSION_TLS, "scope", None)


def _ptr_identity(obj: Any) -> int:
    if isinstance(obj, ctypes.c_void_p):
        return int(obj.value or 0)
    if isinstance(obj, int) and not isinstance(obj, bool):
        return int(obj)
    return id(obj)


def _check_end_session_result(res: Any, *, lib: Any) -> None:
    if isinstance(res, tuple) and len(res) >= 2 and bool(res[0]) and not bool(res[1]):
        raise RuntimeError(f"Failed to end active VSR DiT session{_loader.last_error_detail(lib)}")


def _close_vsr_scope_session(scope: _VsrSessionScopeState, *, suppress_errors: bool) -> None:
    hdl = scope.active_handle
    sess_ptr = scope.active_sess_ptr
    end_fn = scope.active_sess_end_fn
    lib = scope.active_lib
    scope.active_key = None
    scope.active_handle = None
    scope.active_lib = None
    scope.active_sess_ptr = None
    scope.active_sess_end_fn = None
    scope.active_sess_w = 0
    scope.active_sess_h = 0
    if hdl is not None:
        try:
            res = hdl.end_session_if_open()
            if not suppress_errors:
                _check_end_session_result(res, lib=lib)
        except Exception:  # noqa: BLE001
            if not suppress_errors:
                raise
        return
    if sess_ptr is None or not callable(end_fn):
        return
    try:
        st_end = int(end_fn(sess_ptr))
    except Exception:  # noqa: BLE001
        if not suppress_errors:
            raise
        return
    if st_end != _capi.QF_OK and not suppress_errors:
        raise RuntimeError(f"qf_xfm_session_end failed (status {st_end}){_loader.last_error_detail(lib)}")


@contextlib.contextmanager
def vsr_session_scope(
    max_tile_w: int = 0,
    max_tile_h: int = 0,
) -> Iterator[_VsrSessionScopeState]:
    """Hoist VSR DiT sessions across multi-tile / multi-chunk loops with exception-safe cleanup."""
    outer = _current_vsr_session_scope()
    if outer is not None:
        prev_w = outer.max_tile_w
        prev_h = outer.max_tile_h
        outer.max_tile_w = max(prev_w, max(0, int(max_tile_w)))
        outer.max_tile_h = max(prev_h, max(0, int(max_tile_h)))
        try:
            yield outer
        finally:
            outer.max_tile_w = prev_w
            outer.max_tile_h = prev_h
        return

    scope = _VsrSessionScopeState(
        max_tile_w=max_tile_w,
        max_tile_h=max_tile_h,
    )
    _VSR_SESSION_TLS.scope = scope
    exc_raised = False
    try:
        yield scope
    except BaseException:
        exc_raised = True
        raise
    finally:
        _VSR_SESSION_TLS.scope = None
        _close_vsr_scope_session(scope, suppress_errors=exc_raised)


def execute_native_vsr_step(
    lib: Any,
    *,
    xfm_ctx: Any,
    vae_ctx: Any,
    tile_rgb: Any,
    out_h: int,
    out_w: int,
    sigma: float,
    seed: int,
    arch: str = "seedvr2",
    reset_cache: bool = True,
    stream_chunk_index: int = 0,
    total_stream_chunks: int | None = None,
    is_final_stream_chunk: bool = False,
    tile_index: int = 0,
    total_tiles: int | None = None,
    reuse_session: bool | None = None,
    topk_ratio: float = 0.0,
    kv_ratio: float = 0.0,
    local_range: int = 0,
    upscale_factor: int = 0,
    detail: float = 1.0,
    step_extra_json: Mapping[str, Any] | None = None,
    decode_cond_json: Mapping[str, Any] | None = None,
    vae_arch: str | None = None,
    cond_latent: Any | None = None,
    context_emb: Any | None = None,
    noise_amp: float | None = None,
    vram_budget_mb: int = 0,
    sm_probe: Callable[[int], int | None] | None = None,
    torch_mod: Any = None,
) -> Any:
    """Invoke ABI v17 #76 qf_xfm_step_vsr (inside qf_session_t*) and VAE decode (#78 / qf_vae_decode) for one tile chunk."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    if arch not in VALID_VSR_ARCHES:
        raise ValueError(f"Unsupported VSR architecture {arch!r}; expected one of {VALID_VSR_ARCHES}")
    assert_vsr_engine_version(lib)
    eff_arch = arch
    if context_emb is not None and eff_arch != "seedvr2":
        raise ValueError(f"context_emb is only supported for arch='seedvr2', got {eff_arch!r}")
    if eff_arch == "seedvr2":
        eff_sigma, resolved_amp = resolve_seedvr2_sigma_and_amp(sigma)
        eff_noise_amp = resolved_amp if noise_amp is None else validate_finite_range(noise_amp, "noise_amp", 0.0, 2.0)
    else:
        eff_sigma = float(sigma)
        eff_noise_amp = 1.0
    _, raw_preset, vcfg = load_vsr_preset(eff_arch)
    eff_vae_arch = str(
        vae_arch
        if vae_arch is not None
        else (getattr(vae_ctx, "_vae_arch", None) or getattr(vae_ctx, "vae_arch", None) or vcfg["vae_arch"])
    )

    lq_bthwc = tile_rgb.unsqueeze(0).contiguous()
    if lq_bthwc.dtype not in (torch_mod.float32, torch_mod.float16, torch_mod.bfloat16):
        lq_bthwc = lq_bthwc.float()
    b, t, in_h, in_w, _ = (int(d) for d in lq_bthwc.shape)
    lq_bcthw = lq_bthwc.permute(0, 4, 1, 2, 3).contiguous()
    c_lat, t_lat, h_lat, w_lat, keyframes, eff_scale = _resolve_vsr_step_geometry(
        eff_arch,
        raw_preset,
        vcfg,
        t=t,
        in_h=in_h,
        in_w=in_w,
        out_h=out_h,
        out_w=out_w,
        upscale_factor=upscale_factor,
    )

    allowed_step_opt_keys = frozenset({"vsr_lcsa", "vsr_tile_index"})
    payload = dict(step_extra_json) if step_extra_json else {}
    unknown_step_keys = sorted(set(payload) - allowed_step_opt_keys)
    if unknown_step_keys:
        raise ValueError(
            f"Disallowed step_vsr options_json key(s): {unknown_step_keys}; allowed={sorted(allowed_step_opt_keys)}"
        )
    sess_t_lat = t_lat
    if eff_arch == "flashvsr" and eff_vae_arch != "wan21_causal3d" and t > 1:
        t_scale_sess = max(1, int(vcfg.get("temporal_scale", raw_preset.get("temporal_compression", 4))))
        sess_t_lat = max(t_lat, t // t_scale_sess)
    sess_opts_dict: dict[str, Any] = {"num_frames": int(sess_t_lat)}
    sess_opts = json.dumps(sess_opts_dict, sort_keys=True).encode("utf-8")
    cond_bytes = json.dumps(payload, sort_keys=True).encode("utf-8") if payload else b""
    dec_bytes = json.dumps(decode_cond_json, sort_keys=True).encode("utf-8") if decode_cond_json else b""

    dtype_map = {
        torch_mod.float32: _capi.QF_DTYPE_FP32,
        torch_mod.float16: _capi.QF_DTYPE_FP16,
        torch_mod.bfloat16: _capi.QF_DTYPE_BF16,
    }
    step_device = _resolve_vsr_step_device(lib, xfm_ctx, lq_bthwc.device, torch_mod)
    raw_dev_id = getattr(xfm_ctx, "device_id", None)
    eff_dev_id = (
        step_device.index
        if step_device.type == "cuda" and step_device.index is not None
        else (int(raw_dev_id) if isinstance(raw_dev_id, int) and raw_dev_id >= 0 else 0)
    )
    compute_dtype = _loader.resolve_native_compute_dtype(
        lib,
        device=step_device,
        device_id=eff_dev_id,
        sm_probe=sm_probe,
        torch_mod=torch_mod,
    )
    in_dtype = dtype_map[compute_dtype]

    ctx_staged: Any | None = None
    max_ctx_dims: tuple[int, int, int] = (b, 1, 1)
    if context_emb is not None:
        expected_txt_dim = int(vcfg.get("txt_in_dim", SEEDVR2_TXT_IN_DIM))
        ctx_3d = validate_seedvr2_context_emb(
            context_emb,
            expected_dim=expected_txt_dim,
            batch_size=b,
            torch_mod=torch_mod,
        )
        ctx_staged = ctx_3d.to(device=step_device, dtype=compute_dtype).contiguous()
        max_ctx_dims = (int(ctx_staged.shape[0]), int(ctx_staged.shape[1]), int(ctx_staged.shape[2]))

    if eff_arch == "seedvr2":
        step_cond = _encode_seedvr2_cond_17ch(
            lib,
            vae_ctx=vae_ctx,
            lq_bcthw=lq_bcthw,
            c_lat=c_lat,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            out_h=out_h,
            out_w=out_w,
            qf_dtype=in_dtype,
            act_dtype=compute_dtype,
            step_device=step_device,
            cond_latent=cond_latent,
            torch_mod=torch_mod,
        )
        dec_cond: Any | None = None
        t_scale = max(1, int(vcfg.get("temporal_scale", raw_preset.get("temporal_compression", 4))))
        dec_out_frames = 1 if t_lat == 1 else max(t, 1 + (t_lat - 1) * t_scale)
    elif eff_arch == "relayvsr":
        assert keyframes is not None
        step_cond = (lq_bcthw[:, :, keyframes, :, :].float() * 2.0 - 1.0).to(
            device=step_device, dtype=compute_dtype
        ).contiguous()
        dec_cond = lq_bthwc.to(device=step_device, dtype=compute_dtype).contiguous()
        dec_out_frames = t
    else:  # flashvsr
        lq_out_bcthw = _resize_bcthw_video(lq_bcthw, out_h, out_w, torch_mod)
        step_cond = (lq_out_bcthw.float() * 2.0 - 1.0).to(device=step_device, dtype=compute_dtype).contiguous()
        t_scale = max(1, int(vcfg.get("temporal_scale", raw_preset.get("temporal_compression", 4))))
        if eff_vae_arch == "wan21_causal3d":
            dec_cond = None
            dec_out_frames = 1 if t_lat == 1 else max(t, 1 + (t_lat - 1) * t_scale)
        else:
            dec_cond = lq_out_bcthw.to(device=step_device, dtype=compute_dtype).permute(0, 2, 3, 4, 1).contiguous()
            trim = int(vcfg.get("first_chunk_trim", 3)) if reset_cache else 0
            f_est = max(1, t_lat * t_scale - trim)
            dec_out_frames = max(t, f_est)

    gen = torch_mod.Generator(device="cpu").manual_seed(int(seed) & ((1 << 63) - 1))
    latent_f32 = torch_mod.randn((b, c_lat, t_lat, h_lat, w_lat), generator=gen, dtype=torch_mod.float32)
    if eff_noise_amp != 1.0:
        latent_f32 = latent_f32 * float(eff_noise_amp)
    latent_buf = latent_f32.to(device=step_device, dtype=compute_dtype).contiguous()
    velocity_buf = torch_mod.empty_like(latent_buf)
    out_rgb = torch_mod.empty((b, dec_out_frames, out_h, out_w, 3), dtype=compute_dtype, device=step_device)

    sp = lib.qf_default_step_vsr_params()
    sp.struct_size = ctypes.sizeof(QFStepVsrParams)
    sp.base.struct_size = ctypes.sizeof(_capi.QFStepParams)
    sp.base.latent_in = int(latent_buf.data_ptr())
    sp.base.velocity_out = int(velocity_buf.data_ptr())
    sp.base.velocity_out_capacity = int(velocity_buf.numel()) * int(velocity_buf.element_size())
    sp.base.dims = _DIM5(b, c_lat, t_lat, h_lat, w_lat)
    sp.base.dtype = in_dtype
    sp.base.sigma = float(eff_sigma)
    eff_step_index, eff_total_steps = _resolve_vsr_step_progress(
        stream_chunk_index,
        total_stream_chunks,
        tile_index=tile_index,
        total_tiles=total_tiles,
    )
    sp.base.step_index = int(eff_step_index)
    sp.base.total_steps = int(eff_total_steps)
    if ctx_staged is not None:
        sp.base.context = int(ctx_staged.data_ptr())
        sp.base.context_dims = (ctypes.c_int32 * 3)(*max_ctx_dims)
    else:
        sp.base.context = None
        sp.base.context_dims = (ctypes.c_int32 * 3)(0, 0, 0)
    sp.base.context_dtype = in_dtype
    step_stream_ptr = _current_cuda_stream_ptr(step_device, torch_mod)
    if step_stream_ptr and hasattr(sp.base, "producer_stream"):
        sp.base.producer_stream = step_stream_ptr
    sp.cond_tensor = int(step_cond.data_ptr())
    sp.cond_tensor_bytes = int(step_cond.numel()) * int(step_cond.element_size())
    sp.cond_dims = _DIM5(*(int(d) for d in step_cond.shape))
    sp.cond_dtype = in_dtype
    sp.stream_chunk_index = int(stream_chunk_index)
    sp.tile_index = int(tile_index)
    flags = QF_VSR_STEP_FLAG_RESET_CACHE if reset_cache else 0
    if step_cond.device.type == "cpu":
        flags |= QF_VSR_STEP_FLAG_COND_IS_HOST
    eff_final_chunk = bool(is_final_stream_chunk) or (
        total_stream_chunks is not None
        and int(total_stream_chunks) > 0
        and int(stream_chunk_index) == int(total_stream_chunks) - 1
    )
    if eff_final_chunk:
        eff_ver = _loader.resolve_effective_engine_version(lib)
        if eff_ver is not None and eff_ver >= (0, 0, 30):
            flags |= QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK
    sp.vsr_flags = flags
    sp.topk_ratio = float(topk_ratio)
    sp.kv_ratio = float(kv_ratio)
    sp.local_range = int(local_range)
    sp.upscale_factor = int(eff_scale) if eff_arch in ("relayvsr", "flashvsr") else int(upscale_factor)
    sp._opts = cond_bytes
    sp.options_json = cond_bytes if cond_bytes else None

    raw_ctx_budget = getattr(xfm_ctx, "vram_budget_mb", 0)
    ctx_budget = (
        int(raw_ctx_budget)
        if isinstance(raw_ctx_budget, int) and not isinstance(raw_ctx_budget, bool) and raw_ctx_budget > 0
        else 0
    )
    arg_budget = (
        int(vram_budget_mb)
        if isinstance(vram_budget_mb, int) and not isinstance(vram_budget_mb, bool) and vram_budget_mb > 0
        else 0
    )
    eff_vram_budget_mb = arg_budget if arg_budget > 0 else ctx_budget
    raw_scope = _current_vsr_session_scope()
    use_handle_api = (
        callable(getattr(xfm_ctx, "session_begin", None))
        and callable(getattr(xfm_ctx, "step_vsr", None))
        and callable(getattr(xfm_ctx, "end_session_if_open", None))
    )
    if reuse_session is False:
        if raw_scope is not None and (raw_scope.active_handle is not None or raw_scope.active_sess_ptr is not None):
            _close_vsr_scope_session(raw_scope, suppress_errors=False)
        scope = None
    else:
        scope = raw_scope

    eff_sess_w = max(int(scope.max_tile_w), int(out_w)) if scope is not None else int(out_w)
    eff_sess_h = max(int(scope.max_tile_h), int(out_h)) if scope is not None else int(out_h)

    reuse_key = (
        id(lib),
        _ptr_identity(getattr(xfm_ctx, "xfm", xfm_ctx)),
        int(t),
        int(in_dtype),
        int(eff_total_steps),
        max_ctx_dims,
        sess_opts,
    )
    scope_hoist_hit = (
        scope is not None
        and scope.active_key == reuse_key
        and scope.active_sess_w >= eff_sess_w
        and scope.active_sess_h >= eff_sess_h
        and (
            (
                use_handle_api
                and scope.active_handle is xfm_ctx
                and getattr(xfm_ctx, "current_session", None) is not None
            )
            or (not use_handle_api and scope.active_sess_ptr is not None)
        )
    )
    external_handle_reuse = (
        reuse_session is True
        and scope is None
        and use_handle_api
        and getattr(xfm_ctx, "current_session", None) is not None
    )
    # Always reclaim peer VAE headroom before DiT step (even on hoisted Tile 1..N-1 after Tile 0 decode);
    # ensure_stage_cuda_headroom only inspects dit_ctx resident bytes and never unloads the active DiT session.
    ensure_stage_cuda_headroom(
        lib,
        peer_handles=(("vae", vae_ctx),) if vae_ctx is not None else (),
        device=step_device,
        min_bytes=0,
        torch_mod=torch_mod,
        dit_ctx=xfm_ctx,
        dit_ws_bytes=max(0, int(getattr(xfm_ctx, "capacity_bytes", 0) or 0)),
        vram_budget_mb=eff_vram_budget_mb,
        soft_keep_backup=True,
    )

    if use_handle_api:
        if external_handle_reuse:
            xfm_ctx.step_vsr(sp)
        elif scope is not None:
            if not scope_hoist_hit:
                if scope.active_handle is not None or scope.active_sess_ptr is not None:
                    _close_vsr_scope_session(scope, suppress_errors=False)
                begin_kw: dict[str, Any] = {}
                try:
                    sig = inspect.signature(xfm_ctx.session_begin)
                    if "producer_stream" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        begin_kw["producer_stream"] = step_stream_ptr
                except (TypeError, ValueError):
                    pass
                xfm_ctx.session_begin(
                    eff_sess_w,
                    eff_sess_h,
                    int(eff_total_steps),
                    max_ctx_dims,
                    in_dtype,
                    sess_opts_dict,
                    **begin_kw,
                )
                scope.active_key = reuse_key
                scope.active_handle = xfm_ctx
                scope.active_lib = lib
                scope.active_sess_w = int(eff_sess_w)
                scope.active_sess_h = int(eff_sess_h)
            try:
                xfm_ctx.step_vsr(sp)
            except BaseException:
                _close_vsr_scope_session(scope, suppress_errors=True)
                raise
        else:
            begin_kw = {}
            try:
                sig = inspect.signature(xfm_ctx.session_begin)
                if "producer_stream" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    begin_kw["producer_stream"] = step_stream_ptr
            except (TypeError, ValueError):
                pass
            xfm_ctx.session_begin(
                eff_sess_w,
                eff_sess_h,
                int(eff_total_steps),
                max_ctx_dims,
                in_dtype,
                sess_opts_dict,
                **begin_kw,
            )
            step_failed = False
            try:
                xfm_ctx.step_vsr(sp)
            except BaseException:
                step_failed = True
                raise
            finally:
                res_end = xfm_ctx.end_session_if_open()
                if not step_failed:
                    _check_end_session_result(res_end, lib=lib)
    else:
        begin_fn = getattr(lib, "qf_xfm_session_begin", None)
        end_fn = getattr(lib, "qf_xfm_session_end", None)
        if not callable(begin_fn) or not callable(end_fn):
            raise RuntimeError("QuantFunc native runtime must expose qf_xfm_session_begin/end to invoke qf_xfm_step_vsr")
        xfm_ptr = getattr(xfm_ctx, "xfm", xfm_ctx)
        if scope is not None:
            if not scope_hoist_hit:
                if scope.active_handle is not None or scope.active_sess_ptr is not None:
                    _close_vsr_scope_session(scope, suppress_errors=False)
                bpx = _capi.QFSessionBeginParams()
                ctypes.memset(ctypes.byref(bpx), 0, ctypes.sizeof(bpx))
                bpx.struct_size = ctypes.sizeof(_capi.QFSessionBeginParams)
                bpx.width = int(eff_sess_w)
                bpx.height = int(eff_sess_h)
                bpx.num_steps = int(eff_total_steps)
                bpx.max_context_dims = (ctypes.c_int32 * 3)(*max_ctx_dims)
                bpx.cond_dtype = int(in_dtype)
                if step_stream_ptr and hasattr(bpx, "producer_stream"):
                    bpx.producer_stream = step_stream_ptr
                bpx._opts = sess_opts
                bpx.options_json = sess_opts
                sess_ptr = ctypes.c_void_p()
                st_beg = int(begin_fn(xfm_ptr, ctypes.byref(bpx), ctypes.byref(sess_ptr)))
                if st_beg != _capi.QF_OK or not sess_ptr:
                    raise RuntimeError(f"qf_xfm_session_begin failed (status {st_beg}){_loader.last_error_detail(lib)}")
                scope.active_key = reuse_key
                scope.active_lib = lib
                scope.active_sess_ptr = sess_ptr
                scope.active_sess_end_fn = end_fn
                scope.active_sess_w = int(eff_sess_w)
                scope.active_sess_h = int(eff_sess_h)
            try:
                st_step = int(lib.qf_xfm_step_vsr(scope.active_sess_ptr, ctypes.byref(sp)))
                if st_step != _capi.QF_OK:
                    raise RuntimeError(f"qf_xfm_step_vsr failed (status {st_step}){_loader.last_error_detail(lib)}")
            except BaseException:
                _close_vsr_scope_session(scope, suppress_errors=True)
                raise
        else:
            bpx = _capi.QFSessionBeginParams()
            ctypes.memset(ctypes.byref(bpx), 0, ctypes.sizeof(bpx))
            bpx.struct_size = ctypes.sizeof(_capi.QFSessionBeginParams)
            bpx.width = int(eff_sess_w)
            bpx.height = int(eff_sess_h)
            bpx.num_steps = int(eff_total_steps)
            bpx.max_context_dims = (ctypes.c_int32 * 3)(*max_ctx_dims)
            bpx.cond_dtype = int(in_dtype)
            if step_stream_ptr and hasattr(bpx, "producer_stream"):
                bpx.producer_stream = step_stream_ptr
            bpx._opts = sess_opts
            bpx.options_json = sess_opts
            sess_ptr = ctypes.c_void_p()
            st_beg = int(begin_fn(xfm_ptr, ctypes.byref(bpx), ctypes.byref(sess_ptr)))
            if st_beg != _capi.QF_OK or not sess_ptr:
                raise RuntimeError(f"qf_xfm_session_begin failed (status {st_beg}){_loader.last_error_detail(lib)}")
            step_failed = False
            try:
                st_step = int(lib.qf_xfm_step_vsr(sess_ptr, ctypes.byref(sp)))
                if st_step != _capi.QF_OK:
                    raise RuntimeError(f"qf_xfm_step_vsr failed (status {st_step}){_loader.last_error_detail(lib)}")
            except BaseException:
                step_failed = True
                raise
            finally:
                st_end = int(end_fn(sess_ptr))
                if not step_failed and st_end != _capi.QF_OK:
                    raise RuntimeError(f"qf_xfm_session_end failed (status {st_end}){_loader.last_error_detail(lib)}")

    decode_latent = (latent_buf.float() - float(eff_sigma) * velocity_buf.float()).to(
        dtype=compute_dtype
    ).contiguous()

    _decode_vsr_latent(
        lib,
        arch=eff_arch,
        vae_arch=eff_vae_arch,
        vae_ctx=vae_ctx,
        velocity_buf=decode_latent,
        out_rgb=out_rgb,
        dec_cond=dec_cond,
        c_lat=c_lat,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        qf_dtype=in_dtype,
        tile_index=tile_index,
        detail=detail,
        reset_cache=reset_cache,
        dec_bytes=dec_bytes,
        torch_mod=torch_mod,
    )
    res_frames = out_rgb[0, :t]
    return res_frames.to(device=lq_bthwc.device, dtype=torch_mod.float32).contiguous()


# ── Safetensors Header Check & L2 Transformer Classes ────────────────────────


def _match_hint(key: str, hints: Sequence[str]) -> bool:
    return any(key == h or key.startswith(f"{h}.") or h in key for h in hints)


def validate_vsr_safetensors_header(
    path: str | os.PathLike[str],
    arch: str,
    *,
    expected_shapes: Mapping[str, Sequence[int | None]] | None = None,
) -> dict[str, list[int]]:
    """Fail-closed safetensors signature check against bundled preset."""
    meta, _, _ = load_vsr_preset(arch)
    hdr = _ckpt.sniff_safetensors_header(path, max_header_bytes=MAX_SAFETENSORS_HEADER_BYTES)
    keys: list[str] = []
    shapes: dict[str, list[int]] = {}
    for k, entry in hdr.items():
        if k == "__metadata__" or not isinstance(entry, Mapping):
            continue
        keys.append(str(k))
        shp = entry.get("shape")
        if isinstance(shp, list) and all(isinstance(d, int) and not isinstance(d, bool) for d in shp):
            shapes[str(k)] = [int(d) for d in shp]
    if not keys:
        return shapes
    for k in keys:
        if meta.exclude_tensor_hints and _match_hint(k, meta.exclude_tensor_hints):
            raise ValueError(
                f"Cross-family checkpoint mismatch in {os.path.basename(os.fspath(path))!r}: "
                f"tensor {k!r} is excluded for {arch!r}"
            )
    if meta.require_header_check and meta.required_tensor_hints:
        if not any(_match_hint(k, meta.required_tensor_hints) for k in keys):
            raise ValueError(
                f"Checkpoint {os.path.basename(os.fspath(path))!r} is missing required "
                f"{arch!r} tensor signatures ({list(meta.required_tensor_hints)})"
            )
    if expected_shapes:
        for tkey, exp in expected_shapes.items():
            if tkey not in shapes:
                continue
            actual = shapes[tkey]
            if len(actual) < len(exp):
                raise ValueError(f"Tensor {tkey!r} rank mismatch: expected >= {len(exp)}D, got {len(actual)}D")
            for idx, exp_d in enumerate(exp):
                if exp_d is not None and actual[idx] != exp_d:
                    raise ValueError(
                        f"Tensor {tkey!r} dim[{idx}] mismatch in {os.path.basename(os.fspath(path))!r}: "
                        f"expected {exp_d}, got {actual[idx]}"
                    )
    return shapes


def normalize_vsr_optional_artifact_path(path: str | os.PathLike[str] | None) -> str | None:
    """Normalize optional VSR artifact paths, mapping the ``'embedded'`` sentinel to ``None``."""
    if path is None:
        return None
    if not isinstance(path, str | os.PathLike):
        raise ValueError(f"Optional artifact path must be str, PathLike, or None, got {type(path).__name__}")
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError(f"Invalid optional artifact path: {path!r}")
    if raw.strip().lower() == "embedded":
        return None
    return raw


def _is_native_ctx_dead(ctx: Any) -> bool:
    """Return True if a native handle wrapper has been destroyed/closed (e.g. by global ``release_all``)."""
    if ctx is None:
        return True
    for ptr_attr in ("xfm", "vae", "upscaler"):
        if hasattr(ctx, ptr_attr):
            return getattr(ctx, ptr_attr) is None
    for flag_attr in ("closed", "_destroyed"):
        flag_val = getattr(ctx, flag_attr, None)
        if isinstance(flag_val, bool):
            return flag_val
    return False


def _resolve_live_vsr_auth(auth: _cfg.AuthConfig | None) -> _cfg.AuthConfig | None:
    """Re-resolve non-explicit auth fields from live config/env so ``save_api_key()`` takes effect."""
    if auth is None or _cfg._is_explicit_api_key_auth(auth):
        return auth
    eff = _cfg.resolve_auth(required=False)
    exp_url = getattr(auth, "_explicit_server_url", None)
    exp_cache = getattr(auth, "_explicit_cache_dir", None)
    exp_fb = getattr(auth, "_explicit_fallback_endpoints", None)
    exp_promo = getattr(auth, "_explicit_plugin_promo_code", None)
    return dataclasses.replace(
        eff,
        server_url=exp_url if exp_url is not None else eff.server_url,
        cache_dir=exp_cache if exp_cache is not None else eff.cache_dir,
        fallback_endpoints=exp_fb if exp_fb is not None else eff.fallback_endpoints,
        plugin_promo_code=exp_promo if exp_promo is not None else eff.plugin_promo_code,
        _explicit_server_url=exp_url,
        _explicit_cache_dir=exp_cache,
        _explicit_fallback_endpoints=exp_fb,
        _explicit_plugin_promo_code=exp_promo,
        _from_resolve_auth=True,
        _resolved_fallback_endpoints=eff.fallback_endpoints,
    )


class QuantFuncVsrTransformerBase:
    """L2 base class for QuantFunc VSR and Kandinsky SR native wrappers."""

    arch: str = ""
    _native_ctx_attrs: tuple[str, ...] = ("_xfm_ctx", "_vae_ctx")

    def __init__(
        self,
        *,
        dit_path: str,
        vae_path: str,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        extra_create_config: Mapping[str, Any] | None = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        auth: _cfg.AuthConfig | str | None = None,
        lib: Any = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        _auto_load_lib: bool = True,
    ) -> None:
        preset, raw_preset, vcfg = load_vsr_preset(self.arch)
        self.preset = preset
        self.raw_preset = raw_preset
        self.vsr_config = vcfg
        self.dit_path = str(dit_path)
        self.vae_path = str(vae_path)
        self.attention_backend = _cfg.normalize_attention_backend(attention_backend)
        if offload_mode not in VALID_OFFLOAD_MODES:
            raise ValueError(f"offload_mode must be one of {VALID_OFFLOAD_MODES}, got {offload_mode!r}")
        self.offload_mode = offload_mode
        self.vram_budget_mb = _cfg._validate_vram_budget_mb(vram_budget_mb)
        par_obj = _normalize_vsr_parallel_obj(
            parallel_config,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
        )
        self.parallel_config = par_obj.to_wire_dict(role="transformer") if par_obj is not None else None
        self._parallel_obj = par_obj
        self._sm_probe = sm_probe
        self.license_path: str | None = os.fspath(license_path) if license_path is not None else None
        if auth is not None:
            if isinstance(auth, _cfg.AuthConfig):
                if api_key is not None or cache_dir is not None:
                    has_new_key = api_key is not None and bool(str(api_key).strip())
                    has_new_cache = cache_dir is not None and bool(str(os.fspath(cache_dir)).strip())
                    if (
                        not has_new_key
                        and bool(getattr(auth, "_custom_keyfile", False))
                        and not (auth.api_key or "").strip()
                    ):
                        resolved_cache = (
                            os.path.abspath(os.path.expanduser(os.fspath(cache_dir)))
                            if has_new_cache
                            else auth.cache_dir
                        )
                        self._auth = dataclasses.replace(
                            auth,
                            cache_dir=resolved_cache,
                            _explicit_cache_dir=(
                                resolved_cache
                                if has_new_cache
                                else getattr(auth, "_explicit_cache_dir", None)
                            ),
                        )
                    else:
                        eff_key = api_key if has_new_key else (auth.api_key or None)
                        resolved_auth = _cfg.resolve_auth(
                            api_key=eff_key,
                            server_url=auth.server_url or None,
                            cache_dir=cache_dir if has_new_cache else (auth.cache_dir or None),
                            plugin_promo_code=auth.plugin_promo_code or None,
                            fallback_endpoints=auth.fallback_endpoints,
                            required=False,
                        )
                        resolved_auth = dataclasses.replace(
                            resolved_auth,
                            source=(
                                resolved_auth.source
                                if has_new_key or not (auth.api_key or "").strip()
                                else auth.source
                            ),
                            _custom_keyfile=(
                                False
                                if has_new_key
                                else bool(getattr(auth, "_custom_keyfile", False))
                            ),
                            _explicit_server_url=getattr(auth, "_explicit_server_url", None),
                            _explicit_cache_dir=(
                                resolved_auth._explicit_cache_dir
                                if has_new_cache
                                else getattr(auth, "_explicit_cache_dir", None)
                            ),
                            _explicit_fallback_endpoints=getattr(auth, "_explicit_fallback_endpoints", None),
                            _explicit_plugin_promo_code=getattr(auth, "_explicit_plugin_promo_code", None),
                            _from_resolve_auth=True,
                        )
                        self._auth: _cfg.AuthConfig | None = resolved_auth
                else:
                    self._auth = auth
            elif isinstance(auth, str):
                self._auth = _cfg.resolve_auth(api_key=auth, cache_dir=cache_dir, required=False)
            else:
                raise TypeError(f"auth must be AuthConfig, str, or None, got {type(auth).__name__}")
        elif api_key is not None or cache_dir is not None:
            has_key_arg = api_key is not None and bool(str(api_key).strip())
            has_cache_arg = cache_dir is not None and bool(str(os.fspath(cache_dir)).strip())
            if has_key_arg or has_cache_arg:
                self._auth = _cfg.resolve_auth(
                    api_key=api_key if has_key_arg else None,
                    cache_dir=cache_dir if has_cache_arg else None,
                    required=False,
                )
            else:
                self._auth = None
        else:
            self._auth = None
        create_cfg: dict[str, Any] = {
            "model_arch": self.arch,
            "attention_backend": self.attention_backend,
            "offload_mode": self.offload_mode,
            "vram_budget_mb": self.vram_budget_mb,
        }
        if self.parallel_config is not None:
            create_cfg["parallel"] = self.parallel_config
        if self.license_path is not None:
            create_cfg["license_path"] = self.license_path
        if extra_create_config:
            create_cfg.update(extra_create_config)
        self.create_config = validate_vsr_create_config(create_cfg)
        primary_dev = int(par_obj.primary_device) if par_obj is not None else 0
        self._primary_device: int = primary_dev
        self._auto_load_lib: bool = bool(_auto_load_lib)
        self._lib_load_error: Exception | None = None
        if lib is None and _auto_load_lib:
            lib, self._lib_load_error = _loader.try_load_lib(device_id=primary_dev)
        self._lib = lib
        self.vae_arch = (
            "wan21_causal3d"
            if (self.arch == "flashvsr" and getattr(self, "mode", None) == "full")
            else str(vcfg["vae_arch"])
        )
        self._xfm_ctx: Any = None
        self._vae_ctx: Any = None
        self._released_for_reload: bool = False
        self._closed: bool = False
        if self._lib is not None:
            if self.arch in VALID_KANDINSKY_SR_ARCHES:
                assert_kandinsky_sr_engine_version(self._lib)
            else:
                assert_vsr_engine_version(self._lib)
            _cfg.sync_native_auth_config(self._lib, self._resolve_live_auth(), device_id=primary_dev)
            self._create_xfm_handle()
            try:
                self._create_vae_handle()
            except BaseException:
                xfm_ctx = self._xfm_ctx
                self._xfm_ctx = None
                if xfm_ctx is not None:
                    destroy_fn = getattr(xfm_ctx, "destroy", None)
                    if callable(destroy_fn):
                        try:
                            destroy_fn()
                        except Exception:  # noqa: BLE001
                            pass
                raise

    def _create_xfm_handle(self) -> Any:
        if self._lib is None or not callable(getattr(self._lib, "qf_xfm_create", None)):
            return None
        try:
            dit_sz = int(os.path.getsize(self.dit_path))
        except OSError:
            dit_sz = 0
        ctx = _handle.QFEngineHandle.create(
            self._lib,
            weights_path=self.dit_path,
            device_id=self._primary_device,
            create_cfg=self.create_config,
            capacity_bytes=dit_sz,
            host_weight_bytes=dit_sz,
        )
        try:
            ctx.vram_budget_mb = int(self.vram_budget_mb)
        except (AttributeError, TypeError):
            pass
        self._xfm_ctx = ctx
        return ctx

    def _create_vae_handle(self) -> Any:
        if self._lib is None or not (
            callable(getattr(self._lib, "qf_vae_create", None)) and _loader.has_native_vae_api(self._lib)
        ):
            return None
        vae_cfg: dict[str, Any] = {
            "vae_arch": self.vae_arch,
            "offload_mode": self.offload_mode,
            "vram_budget_mb": self.vram_budget_mb,
        }
        if "upscale_factor" in self.create_config and self.vae_arch in (
            "relayvsr_flash",
            "flashvsr_tcdecoder",
        ):
            vae_cfg["upscale_factor"] = int(self.create_config["upscale_factor"])
        elif self.vae_arch == "wan21_causal3d":
            from quantfunc.models.vae import _WAN21_LATENTS_MEAN, _WAN21_LATENTS_STD

            vae_cfg["latents_mean"] = list(_WAN21_LATENTS_MEAN)
            vae_cfg["latents_std"] = list(_WAN21_LATENTS_STD)
        vae_dev = self._primary_device
        if self._parallel_obj is not None:
            vae_par = self._parallel_obj.to_wire_dict(role="vae")
            if vae_par is not None:
                vae_cfg["parallel"] = vae_par
                vae_devs = vae_par.get("devices")
                if isinstance(vae_devs, list | tuple) and vae_devs:
                    vae_dev = int(vae_devs[0])
        if self.license_path is not None:
            vae_cfg["license_path"] = self.license_path
        ctx = _handle.NativeVaeHandle.create(
            self._lib,
            weights_path=self.vae_path,
            device_id=vae_dev,
            config_json=vae_cfg,
        )
        try:
            ctx._vae_arch = self.vae_arch
        except (AttributeError, TypeError):
            pass
        self._vae_ctx = ctx
        return ctx

    def _resolve_live_auth(self) -> _cfg.AuthConfig | None:
        return _resolve_live_vsr_auth(self._auth)

    def _ensure_native_handles(self, *, need_xfm: bool = False, need_vae: bool = False) -> None:
        """Lazily recreate native handles destroyed by ``unload_vram(mode='release_all')`` (local or global)."""
        if getattr(self, "_closed", False):
            return
        if self._lib is None:
            return
        released = bool(getattr(self, "_released_for_reload", False))
        xfm_dead = (self._xfm_ctx is None and released) or (
            self._xfm_ctx is not None and _is_native_ctx_dead(self._xfm_ctx)
        )
        vae_dead = (self._vae_ctx is None and released) or (
            self._vae_ctx is not None and _is_native_ctx_dead(self._vae_ctx)
        )
        need_recreate_xfm = need_xfm and xfm_dead
        need_recreate_vae = need_vae and vae_dead
        if not (need_recreate_xfm or need_recreate_vae):
            return
        _cfg.sync_native_auth_config(self._lib, self._resolve_live_auth(), device_id=self._primary_device)
        if need_recreate_xfm:
            self._xfm_ctx = None
            self._create_xfm_handle()
        if need_recreate_vae:
            self._vae_ctx = None
            self._create_vae_handle()

    def sync_runtime_lib(self, runtime: Any) -> None:
        """Bind a runtime's native library when preparing to reload after ``release_all``."""
        if getattr(self, "_closed", False):
            return
        needs_reload = bool(getattr(self, "_released_for_reload", False)) or any(
            getattr(self, attr, None) is not None and _is_native_ctx_dead(getattr(self, attr, None))
            for attr in self._native_ctx_attrs
        )
        if needs_reload and self._lib is None and getattr(runtime, "lib", None) is not None:
            self._lib = runtime.lib

    def _destroy_native_handles(self) -> None:
        first_err: BaseException | None = None
        for attr in reversed(self._native_ctx_attrs):
            ctx = getattr(self, attr, None)
            if ctx is None:
                continue
            setattr(self, attr, None)
            destroy_fn = getattr(ctx, "destroy", None)
            if callable(destroy_fn):
                try:
                    destroy_fn()
                except BaseException as exc:  # noqa: BLE001
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    def resident_vram_bytes(self) -> int:
        total = 0
        for attr in self._native_ctx_attrs:
            ctx = getattr(self, attr, None)
            if ctx is not None and callable(getattr(ctx, "resident_vram_bytes", None)):
                total += int(ctx.resident_vram_bytes() or 0)
        return total

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
        device_id: int | None = None,
    ) -> int:
        """Offload or release GPU VRAM held by this VSR model's native handles."""
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        eff_dev = _validate_device_id(device_id)

        matched: list[tuple[str, Any]] = []
        for attr in self._native_ctx_attrs:
            ctx = getattr(self, attr, None)
            if ctx is None:
                continue
            if eff_dev is not None:
                ctx_dev = _resolve_obj_device_id(ctx)
                if ctx_dev is not None and ctx_dev != eff_dev:
                    continue
            matched.append((attr, ctx))
        if not matched:
            return 0

        pending = False
        for _attr, ctx in matched:
            ref_fn = getattr(ctx, "reference_audio_pending", None)
            if callable(ref_fn):
                try:
                    if bool(ref_fn()):
                        pending = True
                        break
                except Exception:  # noqa: BLE001
                    pending = True
                    break

        first_err: BaseException | None = None
        if eff_mode == "release_all" and not pending:
            before = 0
            for _attr, ctx in matched:
                res_fn = getattr(ctx, "resident_vram_bytes", None)
                if callable(res_fn):
                    try:
                        before += max(0, int(res_fn() or 0))
                    except Exception:  # noqa: BLE001
                        pass
            if eff_dev is None:
                self._released_for_reload = True
                self._destroy_native_handles()
                return int(before)
            self._released_for_reload = True
            for attr, ctx in reversed(matched):
                setattr(self, attr, None)
                destroy_fn = getattr(ctx, "destroy", None)
                if callable(destroy_fn):
                    try:
                        destroy_fn()
                    except BaseException as exc:  # noqa: BLE001
                        if first_err is None:
                            first_err = exc
            if first_err is not None:
                raise first_err
            return int(before)

        if eff_mode == "release_all" and pending:
            logging.getLogger(__name__).warning(
                "%s.unload_vram(mode='release_all'): skipping destroy because reference audio is pending; "
                "downgrading to offload_to_ram.",
                type(self).__name__,
            )
        eff_req = _capi.QF_UINT64_MAX if eff_mode == "release_all" else req
        total_freed = 0
        for _attr, ctx in reversed(matched):
            try:
                if not _close_open_session_before_unload(ctx):
                    continue
                ul_fn = getattr(ctx, "unload_vram", None)
                if callable(ul_fn):
                    total_freed += max(0, int(ul_fn(eff_req) or 0))
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
        return total_freed

    def close(self) -> None:
        self._closed = True
        self._released_for_reload = False
        self._destroy_native_handles()

    def __enter__(self) -> QuantFuncVsrTransformerBase:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def _is_positive_cond_key(key: str) -> bool:
    return key == "positive_conditioning" or key.endswith(".positive_conditioning")


def _candidate_seedvr2_pos_emb_paths(dit_path: str) -> list[str]:
    """Enumerate deduplicated candidate paths for external SeedVR2 ``pos_emb`` artifacts."""
    raw_path = os.fspath(dit_path)
    real_dir = os.path.dirname(os.path.realpath(raw_path))
    abs_dir = os.path.dirname(os.path.abspath(raw_path))
    cand_dirs: list[str] = []
    seen_dirs: set[str] = set()
    for base in (real_dir, os.path.join(real_dir, "text_embeddings"), abs_dir, os.path.join(abs_dir, "text_embeddings")):
        norm = os.path.normpath(base)
        if norm not in seen_dirs:
            seen_dirs.add(norm)
            cand_dirs.append(base)
    out: list[str] = []
    seen_files: set[str] = set()
    for d in cand_dirs:
        for fname in _SEEDVR2_POS_EMB_FILENAMES:
            fp = os.path.join(d, fname)
            norm_fp = os.path.normpath(fp)
            if norm_fp not in seen_files:
                seen_files.add(norm_fp)
                out.append(fp)
    return out


def _extract_pos_emb_tensor(obj: Any, *, torch_mod: Any) -> Any:
    if torch_mod.is_tensor(obj):
        return obj
    if isinstance(obj, Mapping):
        for key in _SEEDVR2_POS_EMB_KEYS:
            val = obj.get(key)
            if val is not None and torch_mod.is_tensor(val):
                return val
        for key, val in obj.items():
            if isinstance(key, str) and _is_positive_cond_key(key) and torch_mod.is_tensor(val):
                return val
        if len(obj) == 1:
            sole = next(iter(obj.values()))
            if torch_mod.is_tensor(sole):
                return sole
    if isinstance(obj, list | tuple) and len(obj) > 0 and torch_mod.is_tensor(obj[0]):
        return obj[0]
    raise ValueError("Could not locate positive_conditioning tensor in pos_emb file")


def _path_in_allowed_real_roots(real_target: str, allowed_real_roots: Sequence[str] | None) -> bool:
    if not allowed_real_roots:
        return False
    for raw_root in allowed_real_roots:
        canon_root = os.path.realpath(raw_root)
        try:
            if os.path.commonpath([real_target, canon_root]) == canon_root:
                return True
        except ValueError:
            continue
    return False


def _load_pos_emb_from_path_bounded(
    path: str,
    *,
    expected_dim: int = SEEDVR2_TXT_IN_DIM,
    max_bytes: int = _SEEDVR2_POS_EMB_MAX_BYTES,
    follow_symlink: bool = False,
    allowed_real_roots: Sequence[str] | None = None,
    strict_errors: bool = False,
) -> Any | None:
    """Load and validate a SeedVR2 ``pos_emb`` tensor via a single bounded non-blocking fd."""
    def _reject(msg: str, exc: BaseException | None = None) -> None:
        if strict_errors:
            if exc is not None:
                raise ValueError(msg) from exc
            raise ValueError(msg)
        return None

    open_path = path
    if not follow_symlink:
        if allowed_real_roots:
            try:
                real_target = os.path.realpath(path)
            except OSError as exc:
                return _reject(f"Failed to resolve SeedVR2 pos_emb path {path!r}: {exc}", exc)
            if not _path_in_allowed_real_roots(real_target, allowed_real_roots):
                return _reject(f"Refusing pos_emb escaping allowed roots: {path!r}")
            open_path = real_target
        elif os.path.islink(path):
            return _reject(f"Refusing symlink pos_emb outside allowed roots: {path!r}")

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if not follow_symlink:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(open_path, flags)
    except OSError as exc:
        return _reject(f"Failed to open SeedVR2 pos_emb file {path!r}: {exc}", exc)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return _reject(f"SeedVR2 pos_emb path must be a regular file: {path!r}")
        if st.st_size <= 0 or st.st_size > max_bytes:
            return _reject(
                f"SeedVR2 pos_emb file size ({st.st_size} bytes) out of bounds (1..{max_bytes}): {path!r}"
            )
        chunks: list[bytes] = []
        total = 0
        limit = max_bytes + 1
        while total < limit:
            blk = os.read(fd, min(65536, limit - total))
            if not blk:
                break
            chunks.append(blk)
            total += len(blk)
        raw = b"".join(chunks)
    except OSError as exc:
        return _reject(f"Failed to read SeedVR2 pos_emb file {path!r}: {exc}", exc)
    finally:
        os.close(fd)

    if len(raw) <= 0 or len(raw) > max_bytes:
        return _reject(
            f"SeedVR2 pos_emb payload size ({len(raw)} bytes) out of bounds (1..{max_bytes}): {path!r}"
        )

    try:
        import torch  # noqa: PLC0415

        low_open = open_path.lower()
        low_path = path.lower()
        is_st = low_open.endswith(".safetensors") or low_path.endswith(".safetensors")
        if not is_st and not (
            low_open.endswith((".pt", ".pth", ".bin", ".ckpt"))
            or low_path.endswith((".pt", ".pth", ".bin", ".ckpt"))
        ):
            is_st = _looks_like_safetensors_bytes(raw)
        if is_st:
            from safetensors.torch import load as _st_load  # noqa: PLC0415

            obj = _st_load(raw)
        else:
            from quantfunc.core.checkpoint import load_torch_weights_only_compat  # noqa: PLC0415

            obj = load_torch_weights_only_compat(
                io.BytesIO(raw),
                torch,
                max_unpacked_bytes=len(raw),
            )
        tensor = _extract_pos_emb_tensor(obj, torch_mod=torch)
        validated = validate_seedvr2_context_emb(
            tensor,
            expected_dim=expected_dim,
            batch_size=1,
            torch_mod=torch,
        )
        return validated.detach().cpu().contiguous()
    except ValueError as exc:
        return _reject(f"Invalid SeedVR2 pos_emb file {path!r}: {exc}", exc)
    except Exception as exc:  # noqa: BLE001
        return _reject(f"Corrupt or unreadable SeedVR2 pos_emb file {path!r}: {exc}", exc)


def _discover_seedvr2_pos_emb_with_source(
    dit_path: str,
    *,
    pos_emb_path: str | os.PathLike[str] | None = None,
    expected_dim: int = SEEDVR2_TXT_IN_DIM,
) -> tuple[Any | None, str | None]:
    if pos_emb_path is not None:
        norm_explicit = normalize_vsr_optional_artifact_path(pos_emb_path)
        if norm_explicit is None:
            return None, None
        tensor = _load_pos_emb_from_path_bounded(
            norm_explicit,
            expected_dim=expected_dim,
            follow_symlink=True,
            allowed_real_roots=None,
            strict_errors=True,
        )
        return tensor, norm_explicit

    env_path = os.environ.get(_ENV_SEEDVR2_POS_EMB_PATH, "").strip()
    if env_path:
        norm_env = normalize_vsr_optional_artifact_path(env_path)
        if norm_env is None:
            return None, None
        tensor = _load_pos_emb_from_path_bounded(
            norm_env,
            expected_dim=expected_dim,
            follow_symlink=True,
            allowed_real_roots=None,
            strict_errors=True,
        )
        return tensor, norm_env

    raw_dit = os.fspath(dit_path)
    allowed_roots = [
        os.path.realpath(os.path.dirname(os.path.realpath(raw_dit))),
        os.path.realpath(os.path.dirname(os.path.abspath(raw_dit))),
    ]
    for cand in _candidate_seedvr2_pos_emb_paths(raw_dit):
        tensor = _load_pos_emb_from_path_bounded(
            cand,
            expected_dim=expected_dim,
            follow_symlink=False,
            allowed_real_roots=allowed_roots,
            strict_errors=False,
        )
        if tensor is not None:
            return tensor, cand
    return None, None


def discover_seedvr2_pos_emb(
    dit_path: str,
    *,
    pos_emb_path: str | os.PathLike[str] | None = None,
    expected_dim: int = SEEDVR2_TXT_IN_DIM,
) -> Any | None:
    """Discover and validate an external SeedVR2 ``pos_emb`` tensor (or return ``None``)."""
    tensor, _ = _discover_seedvr2_pos_emb_with_source(
        dit_path,
        pos_emb_path=pos_emb_path,
        expected_dim=expected_dim,
    )
    return tensor


def _looks_like_safetensors_bytes(raw: bytes) -> bool:
    if len(raw) < 10:
        return False
    hdr_len = int.from_bytes(raw[:8], "little")
    if hdr_len < 2 or hdr_len > len(raw) - 8:
        return False
    return raw[8 : 8 + min(hdr_len, 64)].lstrip().startswith(b"{")


@register_model(
    "seedvr2",
    pipeline_classes=("QuantFuncSeedVR2Pipeline",),
    transformer_classes=("QuantFuncSeedVR2Transformer",),
    file_hints=("*seedvr2*3b*", "*seedvr2*7b*", "*seedvr2*ema*", "*seedvr2*sharp*"),
    engine_arch="seedvr2",
    supports_vae_path=True,
)
class QuantFuncSeedVR2Transformer(QuantFuncVsrTransformerBase):
    """L2 SeedVR2 (3B / 7B) transformer wrapper."""

    arch = "seedvr2"

    def __init__(
        self,
        *,
        dit_path: str,
        vae_path: str,
        variant: str = "auto",
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        auth: _cfg.AuthConfig | str | None = None,
        lib: Any = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        _auto_load_lib: bool = True,
        pos_emb_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if variant not in VALID_SEEDVR2_VARIANTS:
            raise ValueError(f"SeedVR2 variant must be one of {VALID_SEEDVR2_VARIANTS}, got {variant!r}")
        lower = os.path.basename(dit_path).lower()
        if variant == "auto":
            resolved = "7b" if "7b" in lower else ("3b" if "3b" in lower else "auto")
        else:
            if ("7b" in lower and variant == "3b") or ("3b" in lower and variant == "7b"):
                raise ValueError(f"SeedVR2 variant={variant!r} conflicts with filename {dit_path!r}")
            resolved = variant
        dit_shapes = validate_vsr_safetensors_header(dit_path, self.arch)
        self._dit_header_populated: bool = bool(dit_shapes)
        self.has_embedded_pos_cond: bool = any(_is_positive_cond_key(k) for k in dit_shapes)
        _, _, vcfg = load_vsr_preset(self.arch)
        expected_txt_dim = int(vcfg.get("txt_in_dim", SEEDVR2_TXT_IN_DIM))
        default_ctx, resolved_pos_emb_path = _discover_seedvr2_pos_emb_with_source(
            dit_path,
            pos_emb_path=pos_emb_path,
            expected_dim=expected_txt_dim,
        )
        self.pos_emb_path: str | None = resolved_pos_emb_path
        self.default_context_emb: Any = default_ctx
        self.variant = resolved
        super().__init__(
            dit_path=dit_path,
            vae_path=vae_path,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=parallel_config,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            auth=auth,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=_auto_load_lib,
        )


def _auth_sync_identity(auth: _cfg.AuthConfig | None) -> tuple[Any, ...] | None:
    if auth is None:
        return None
    if not isinstance(auth, _cfg.AuthConfig):
        return (auth,)
    return (
        auth.api_key,
        auth.server_url,
        auth.cache_dir,
        auth.source,
        auth.plugin_promo_code,
        auth.fallback_endpoints,
        bool(getattr(auth, "_custom_keyfile", False)),
        getattr(auth, "_explicit_server_url", None),
        getattr(auth, "_explicit_cache_dir", None),
        getattr(auth, "_explicit_fallback_endpoints", None),
        getattr(auth, "_explicit_plugin_promo_code", None),
    )


class QuantFuncVsrRuntime:
    """L2 native engine runtime adapter encapsulating VSR library resolution, step execution, and color fix."""

    def __init__(
        self,
        *,
        transformer: QuantFuncVsrTransformerBase,
        explicit_lib: Any = None,
        auth: _cfg.AuthConfig | None = None,
        skip_autoload: bool = False,
    ) -> None:
        self.transformer = transformer
        self._auth = auth
        self._auth_synced_lib: weakref.ReferenceType[Any] | None = None
        self._auth_synced_lib_strong: Any = None
        xfm_lib = getattr(transformer, "_lib", None)
        eff_lib = explicit_lib if explicit_lib is not None else xfm_lib
        loaded_in_init = False
        self._lib_load_error: Exception | None = getattr(transformer, "_lib_load_error", None)
        if eff_lib is None and not skip_autoload:
            eff_lib, self._lib_load_error = _loader.try_load_lib(device_id=self._resolve_dev_id())
            loaded_in_init = eff_lib is not None
        self.lib = eff_lib
        if self.lib is not None:
            if getattr(self.transformer, "arch", "") in VALID_KANDINSKY_SR_ARCHES:
                assert_kandinsky_sr_engine_version(self.lib)
            else:
                assert_vsr_engine_version(self.lib)
            xfm_auth = getattr(transformer, "_auth", None)
            if (
                loaded_in_init
                or self.lib is not xfm_lib
                or _auth_sync_identity(self._auth) != _auth_sync_identity(xfm_auth)
            ):
                _cfg.sync_native_auth_config(
                    self.lib,
                    _resolve_live_vsr_auth(self._auth),
                    device_id=self._resolve_dev_id(),
                )
            self._mark_auth_synced(self.lib)

    def _mark_auth_synced(self, lib: Any) -> None:
        try:
            self._auth_synced_lib = weakref.ref(lib)
            self._auth_synced_lib_strong = None
        except TypeError:
            self._auth_synced_lib = None
            self._auth_synced_lib_strong = lib

    def _is_auth_synced_for(self, lib: Any) -> bool:
        if lib is None:
            return False
        if self._auth_synced_lib is not None:
            return self._auth_synced_lib() is lib
        return self._auth_synced_lib_strong is lib

    def _resolve_dev_id(self) -> int:
        prim = getattr(self.transformer, "_primary_device", None)
        if prim is not None and not isinstance(prim, bool) and isinstance(prim, int):
            return int(prim)
        par = getattr(self.transformer, "parallel_config", None)
        if isinstance(par, Mapping) and par.get("devices"):
            return int(par["devices"][0])
        return 0

    def ensure_lib(self) -> Any:
        is_kandinsky = getattr(self.transformer, "arch", "") in VALID_KANDINSKY_SR_ARCHES
        dev_id = self._resolve_dev_id()
        if self.lib is None:
            self.lib, load_exc = _loader.try_load_lib(device_id=dev_id)
            err = load_exc or self._lib_load_error
            if self.lib is None:
                detail = f": {err}" if err is not None else ""
                min_ver = "0.0.31" if is_kandinsky else "0.0.28"
                raise RuntimeError(
                    f"QuantFunc native runtime (>= {min_ver}) or runner callback required{detail}"
                ) from err
            _cfg.sync_native_auth_config(self.lib, _resolve_live_vsr_auth(self._auth), device_id=dev_id)
            self._mark_auth_synced(self.lib)
        if is_kandinsky:
            assert_kandinsky_sr_engine_version(self.lib)
        else:
            assert_vsr_engine_version(self.lib)
        if not self._is_auth_synced_for(self.lib):
            _cfg.sync_native_auth_config(self.lib, _resolve_live_vsr_auth(self._auth), device_id=dev_id)
            self._mark_auth_synced(self.lib)
        return self.lib

    def run_native_vsr_tile(self, *, arch: str, **step_kw: Any) -> Any:
        if arch not in VALID_VSR_ARCHES:
            raise ValueError(f"Unsupported VSR architecture {arch!r}; expected one of {VALID_VSR_ARCHES}")
        lib = self.ensure_lib()
        if not getattr(self.transformer, "_closed", False):
            need_reopen = bool(getattr(self.transformer, "_released_for_reload", False)) or (
                self.transformer._xfm_ctx is not None and _is_native_ctx_dead(self.transformer._xfm_ctx)
            ) or (
                self.transformer._vae_ctx is not None and _is_native_ctx_dead(self.transformer._vae_ctx)
            )
            if need_reopen:
                if self.transformer._lib is None:
                    self.transformer._lib = lib
                self.transformer._ensure_native_handles(need_xfm=True, need_vae=True)
        if self.transformer._xfm_ctx is None:
            raise RuntimeError(
                f"QuantFunc VSR native transformer handle was not initialized for arch={arch!r}."
            )
        if arch == "flashvsr" and "vae_arch" not in step_kw:
            step_kw = {**step_kw, "vae_arch": getattr(self.transformer, "vae_arch", None)}
        if "vram_budget_mb" not in step_kw:
            step_kw = {
                **step_kw,
                "vram_budget_mb": max(0, int(getattr(self.transformer, "vram_budget_mb", 0) or 0)),
            }
        return execute_native_vsr_step(
            lib,
            xfm_ctx=self.transformer._xfm_ctx,
            vae_ctx=self.transformer._vae_ctx,
            arch=arch,
            sm_probe=getattr(self.transformer, "_sm_probe", None),
            **step_kw,
        )

    def apply_color_fix(
        self,
        upscaled_f32: Any,
        ref: Any,
        *,
        mode: str,
        luminance_weight: float,
        fidelity_blend: float,
        wavelet_levels: int,
        torch_mod: Any,
        strict_dilations: bool = False,
        native_wavelet_min_side: int | None = None,
        use_native: bool = True,
    ) -> Any:
        return apply_vsr_color_fix_streaming(
            upscaled_f32,
            ref,
            mode=mode,
            luminance_weight=luminance_weight,
            fidelity_blend=fidelity_blend,
            wavelet_levels=wavelet_levels,
            strict_dilations=strict_dilations,
            native_wavelet_min_side=native_wavelet_min_side,
            use_native=use_native,
            lib=self.lib,
            vae_ctx=self.transformer._vae_ctx,
            xfm_ctx=self.transformer._xfm_ctx,
            torch_mod=torch_mod,
        )


class _VsrNativeRuntimeCompatMixin:
    """L2 compatibility mixin forwarding legacy ``_lib`` inspection to ``_runtime``."""

    _runtime: QuantFuncVsrRuntime

    @property
    def _lib(self) -> Any:
        return self._runtime.lib

    @_lib.setter
    def _lib(self, value: Any) -> None:
        self._runtime.lib = value



@register_model(
    "relayvsr",
    pipeline_classes=("QuantFuncRelayVSRPipeline",),
    transformer_classes=("QuantFuncRelayVSRTransformer",),
    file_hints=("*relayvsr*x2*", "*relayvsr*x4*", "*relay_vsr*"),
    engine_arch="relayvsr",
    supports_vae_path=True,
)
class QuantFuncRelayVSRTransformer(QuantFuncVsrTransformerBase):
    """L2 RelayVSR (x2 / x4 sparse-keyframe) transformer wrapper."""

    arch = "relayvsr"

    def __init__(
        self,
        *,
        dit_path: str,
        vae_path: str,
        upscale_factor: int = 4,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        auth: _cfg.AuthConfig | str | None = None,
        lib: Any = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        _auto_load_lib: bool = True,
    ) -> None:
        _, _, vcfg = load_vsr_preset(self.arch)
        supported = tuple(int(s) for s in vcfg["supported_scales"])
        if isinstance(upscale_factor, bool) or not isinstance(upscale_factor, int) or upscale_factor not in supported:
            raise ValueError(f"RelayVSR upscale_factor must be in {supported}, got {upscale_factor!r}")
        lower = os.path.basename(dit_path).lower()
        if ("x2" in lower and upscale_factor != 2) or ("x4" in lower and upscale_factor != 4):
            raise ValueError(f"RelayVSR upscale_factor={upscale_factor} mismatches {dit_path!r}")
        expected_in = int(vcfg["conv1_in_by_scale"][str(upscale_factor)])
        validate_vsr_safetensors_header(
            dit_path,
            self.arch,
            expected_shapes={"lq_proj_in.conv1.weight": (None, expected_in)},
        )
        self.upscale_factor = int(upscale_factor)
        super().__init__(
            dit_path=dit_path,
            vae_path=vae_path,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=parallel_config,
            extra_create_config={"upscale_factor": int(upscale_factor)},
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            auth=auth,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=_auto_load_lib,
        )
@register_model(
    "flashvsr",
    pipeline_classes=("QuantFuncFlashVSRPipeline",),
    transformer_classes=("QuantFuncFlashVSRTransformer",),
    file_hints=("*flashvsr*", "*flash_vsr*"),
    engine_arch="flashvsr",
    supports_vae_path=True,
)
class QuantFuncFlashVSRTransformer(QuantFuncVsrTransformerBase):
    """L2 FlashVSR / FlashVSR+ (1.3B streaming) transformer wrapper."""

    arch = "flashvsr"

    def __init__(
        self,
        *,
        dit_path: str,
        vae_path: str,
        lq_proj_path: str | os.PathLike[str] | None = None,
        prompt_emb_path: str | os.PathLike[str] | None = None,
        mode: str = "tiny_long",
        lq_proj_mode: str = "buffer",
        upscale_factor: int = 4,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        auth: _cfg.AuthConfig | str | None = None,
        lib: Any = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        _auto_load_lib: bool = True,
    ) -> None:
        _, _, vcfg = load_vsr_preset(self.arch)
        if mode not in VALID_FLASH_MODES:
            raise ValueError(f"FlashVSR mode must be one of {VALID_FLASH_MODES}, got {mode!r}")
        if lq_proj_mode not in VALID_LQ_PROJ_MODES:
            raise ValueError(f"FlashVSR lq_proj_mode must be one of {VALID_LQ_PROJ_MODES}, got {lq_proj_mode!r}")
        supported = tuple(int(s) for s in vcfg["supported_scales"])
        if isinstance(upscale_factor, bool) or not isinstance(upscale_factor, int) or upscale_factor not in supported:
            raise ValueError(f"FlashVSR upscale_factor must be in {supported}, got {upscale_factor!r}")
        if mode == "full" and "tcdecoder" in os.path.basename(vae_path).lower():
            raise ValueError(f"FlashVSR mode='full' requires Wan VAE, cannot use TCDecoder {vae_path!r}")
        norm_lq_proj = normalize_vsr_optional_artifact_path(lq_proj_path)
        norm_prompt_emb = normalize_vsr_optional_artifact_path(prompt_emb_path)
        dit_shapes = validate_vsr_safetensors_header(dit_path, self.arch)
        if (
            norm_prompt_emb is None
            and dit_shapes
            and not any(k == "positive_conditioning" or k.endswith(".positive_conditioning") for k in dit_shapes)
        ):
            raise ValueError(
                f"FlashVSR DiT checkpoint {os.path.basename(os.fspath(dit_path))!r} does not contain an "
                "embedded 'positive_conditioning' tensor. Provide an external prompt embedding file "
                "(e.g. posi_prompt.pth / posi_prompt_emb.pth) via prompt_emb_path=..."
            )
        self.mode = mode
        self.lq_proj_mode = lq_proj_mode
        self.upscale_factor = int(upscale_factor)
        self.lq_proj_path = norm_lq_proj
        self.prompt_emb_path = norm_prompt_emb
        extra: dict[str, Any] = {"upscale_factor": int(upscale_factor), "lq_proj_mode": lq_proj_mode}
        if self.lq_proj_path is not None:
            extra["aux_weights_path"] = self.lq_proj_path
        if self.prompt_emb_path is not None:
            extra["prompt_weights_path"] = self.prompt_emb_path
        super().__init__(
            dit_path=dit_path,
            vae_path=vae_path,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=parallel_config,
            extra_create_config=extra,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            auth=auth,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=_auto_load_lib,
        )
