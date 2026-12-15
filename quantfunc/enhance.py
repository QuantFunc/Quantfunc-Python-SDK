"""Model-agnostic Layer-3 native region detection, refinement, and progressive AV handoff.

This module sits at Layer 3 in the SDK dependency hierarchy:
- Zero imports from ``quantfunc.pipelines`` or ``quantfunc.cli``.
- Zero model-specific assumptions or identifiers; heterogeneous model encoding,
  sampling, and decoding are injected via ``SdkRefineBackend``.
- Zero eager optional-dependency imports (``numpy``, ``onnxruntime``, ``cv2``,
  and ``ultralytics`` are imported lazily only when invoked).
- Zero automatic weight downloads; missing or untrusted detector files fail
  closed with actionable errors.
- Third-party pretrained weights notice: user-supplied ONNX checkpoints matching
  ``DEFAULT_DETECTOR_FILENAME`` (``2.5g_bnkps.onnx``, SCRFD-2.5G) and
  ``FACE_ID_ONNX_FILENAME`` (``w600k_mbf.onnx``, ArcFace) rely on InsightFace
  upstream releases whose code is MIT-licensed while the pretrained weights are
  Non-Commercial Research Only; commercial deployments must obtain separate
  upstream authorization or substitute commercially licensed models.
"""

from __future__ import annotations

import ctypes
import inspect
import json
import logging
import math
import os
import stat
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from quantfunc.native import capi, loader
from quantfunc.native.capi import QF_DTYPE_FP32
from quantfunc.native.errors import UnsupportedError, raise_for_status

if TYPE_CHECKING:
    import numpy as np


_logger = logging.getLogger(__name__)

# ── Constants & Native ABI Bindings ──────────────────────────────────────────

REGION_TRACK_SCHEMA_VERSION: int = 1
REGION_TRACK_SCHEMA_VERSION_V2: int = 2
SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS: tuple[int, ...] = (
    REGION_TRACK_SCHEMA_VERSION,
    REGION_TRACK_SCHEMA_VERSION_V2,
)
_MIN_ENGINE_VERSION_ENHANCE_V2: tuple[int, int, int] = (0, 0, 28)

MAX_REGIONS: int = 16
MAX_ONNX_MODEL_BYTES: int = 512 * 1024 * 1024
MAX_FACE_ID_ONNX_BYTES: int = 128 * 1024 * 1024
MAX_OPTIONS_JSON_BYTES: int = 64 * 1024
DEFAULT_DETECTOR_FILENAME: str = "2.5g_bnkps.onnx"
FACE_ID_ONNX_FILENAME: str = "w600k_mbf.onnx"
SUPPORTED_DETECTOR_EXTENSIONS: tuple[str, ...] = (".onnx", ".pt")
VALID_MASK_MODES: tuple[str, ...] = ("face_ellipse", "face_rect", "full_crop", "anatomical_5pt")
VALID_SMALL_FACE_MODES: tuple[str, ...] = ("auto", "off", "always")
VALID_REFINE_MODES: tuple[str, ...] = ("auto", "refine", "redraw")
VALID_FLOW_LOCK_MODES: tuple[str, ...] = ("auto", "on", "off", "host")
VALID_REF_VLM_ENCODE_MODES: tuple[str, ...] = ("auto", "off", "always")
VALID_REF_MATCH_MODES: tuple[str, ...] = ("auto", "left_to_right", "by_track_order")
DETECTOR_BACKENDS: tuple[str, ...] = ("onnx_yunet", "onnx_scrfd", "onnx_yolo", "ultralytics_pt")

# Pillar (a): Shot-cut detection, 5-point keypoint geometry & on-demand SAHI recall
SHOT_CUT_HIST_THRESH: float = 0.45
SHOT_CUT_PIXEL_THRESH: float = 0.18
SHOT_CUT_HIST_PURE_THRESH: float = 0.62
SHOT_CUT_MAD_K: float = 4.5
SHOT_CUT_MAD_FLOOR: float = 0.015
SHOT_CUT_MIN_FRAMES: int = 6
KPTS_BBOX_MARGIN: float = 0.15
KPTS_MIN_EYE_PX: float = 2.0
KPTS_MIN_EYE_RATIO: float = 0.14
KPTS_MIN_ROLL_EYE_PX: float = 6.0
KPTS_ROLL_SPIKE_DEG: float = 18.0
KPTS_ROLL_SMOOTH_WINDOW: int = 9
KPTS_MAX_ROLL_DEG: float = 35.0
SMALL_FACE_FALLBACK_CONF_FLOOR: float = 0.42

SAHI_MIN_TRIGGER_DIM: int = 960
SAHI_PRIMARY_FACE_PX: float = 48.0
SAHI_PRIMARY_FRAME_FRAC: float = 0.75
SAHI_OVERLAP_FRAC: float = 0.20
SAHI_TILE_MAX_BATCH: int = 20
SAHI_TILE_MIN_BATCH: int = 4
SAHI_TILE_LOW_VRAM_MAX_BATCH: int = 8
SAHI_TILE_INPUT_SIZE: int = 640
SAHI_SEAM_MARGIN_PX: float = 4.0
SAHI_SEAM_IOS_THRESH: float = 0.55
SAHI_MIN_RECALL_FACE_PX: int = 12

# V2 native tracker option defaults
DEFAULT_MIN_TRACK_FRAMES: int = 2
DEFAULT_SINGLE_FRAME_CONF_FLOOR: float = 0.75
DEFAULT_MAX_SCALE_RATIO: float = 2.2
DEFAULT_REACH_FRAME_FLOOR_FRAC: float = 0.025
DEFAULT_REP_AREA_P90_WEIGHT: float = 0.5
DEFAULT_SMALL_FACE_CROP_PX: float = 48.0
DEFAULT_SMALL_FACE_CROP_FACTOR: float = 1.65

# Pillar (b): Scale + sharpness adaptive continuous denoise ramp & redraw gating
ADAPTIVE_SMALL_FACE_PX: float = 96.0
ADAPTIVE_SHARP_FACE_PX: float = 148.0
ADAPTIVE_MIN_EFF_SHARP_PX: float = 128.0
ADAPTIVE_MAX_FRAME_RATIO: float = 0.30
ADAPTIVE_SHARP_BLUR: float = 0.04
ADAPTIVE_SHARP_CRISP: float = 0.16
ADAPTIVE_RESCUE_BLUR_LO: float = 0.025
ADAPTIVE_RESCUE_BLUR_HI: float = 0.060
ADAPTIVE_RESCUE_MAX: float = 0.35
ADAPTIVE_SKIP_ALPHA: float = 0.08
ADAPTIVE_SKIP_DENOISE: float = 0.02
ADAPTIVE_MIN_ACTIVE_DENOISE: float = 0.04
ADAPTIVE_STITCH_RAMP_TOP: float = 0.25
ACTIVE_SPAN_PAD_FRAMES: int = 4
ACTIVE_SPAN_MERGE_GAP: int = 16
HIGH_VRAM_SPAN_MERGE_MAX_GAP: int = 48
ADAPTIVE_CANVAS_SMALL_FACE_PX: float = 80.0
ADAPTIVE_CANVAS_MID_FACE_PX: float = 130.0
ADAPTIVE_CANVAS_SMALL_PX: int = 320
ADAPTIVE_CANVAS_MID_PX: int = 384
DEFAULT_SPATIAL_COMPRESSION: int = 8
HIGH_SPATIAL_COMPRESSION_RATIO: int = 16
SMALL_FACE_UNSHARP_MAX_PX: float = 80.0
SMALL_FACE_UNSHARP_STRENGTH: float = 0.15
REDRAW_FACE_PX_THRESH: float = 48.0
REDRAW_MIN_CANVAS_PX: int = 512
REDRAW_STEPS: int = 4
REDRAW_SIGMA_0: float = 0.58
REFINE_SIGMA_MIN: float = 0.05
REFINE_SIGMA_MAX: float = 0.45
ZOOM_ALPHA_SPLIT_DELTA: float = 0.35
ZOOM_ALPHA_P85_PERCENTILE: float = 85.0
ONNX_BATCH_SIZE_CUDA: int = 32
ONNX_BATCH_SIZE_CPU: int = 16
_ORT_CUDA_PROVIDER_OPTIONS: dict[str, str] = {
    "cudnn_conv_algo_search": "HEURISTIC",
    "do_copy_in_default_stream": "1",
}
_GPU_DETECT_MIN_FREE_VRAM_BYTES: int = 512 * 1024 * 1024
_GPU_DETECT_HIGH_VRAM_BYTES: int = 2 * 1024**3
_GPU_DETECT_UPLOAD_BUDGET_BYTES: int = 96 * 1024 * 1024
_GPU_PREP_MAX_UPLOAD_BYTES: int = _GPU_DETECT_UPLOAD_BUDGET_BYTES
_GPU_SHOTCUT_MIN_FREE_VRAM_BYTES: int = 256 * 1024 * 1024

# Pillar (c): 5-layer multi-character 1:1 matching & OKLab Torso / ArcFace guards
ANCHOR_MIN_FACE_PX: float = 64.0
ANCHOR_MIN_SHARP: float = 0.05
ANCHOR_MIN_SCALE_GAIN: float = 1.30
ANCHOR_SELF_SIM_THRESH: float = 0.32
ANCHOR_EXT_SIM_THRESH: float = 0.28
ANCHOR_AMBIGUITY_MARGIN: float = 0.06
ANCHOR_DISTINCT_SIM_CAP: float = 0.85
FACE_ID_BANK_MERGE_COS: float = 0.55
FACE_ID_TOP_K_FRAMES: int = 5
FACE_ID_ARC_FULL_PX: float = 32.0
FACE_ID_ARC_MIN_PX: float = 12.0
FACE_ID_ARC_MIN_WEIGHT: float = 0.35
TORSO_OKLAB_BINS: tuple[int, int, int] = (4, 8, 8)
REF_IMAGES_MAX_COUNT: int = 8
REF_IMAGES_MAX_DIM: int = 16384
REF_IMAGES_MAX_TOTAL_PIXELS: int = 64 * 1024 * 1024
REF_IMAGES_ALPHA_MIN: float = 0.1
REF_IMAGES_MIN_ALPHA_COVERAGE: float = 0.05

# Pillar (d): Temporal chunking, low-VRAM guard, 5-frame lighting lock & flow lock
MIN_CHUNK_FRAMES: int = 17
MAX_CHUNK_FRAMES: int = 365
DEFAULT_CHUNK_FRAMES: int = 260
HIGH_VRAM_CHUNK_FRAMES: int = 129
HIGH_VRAM_THRESHOLD_BYTES: int = 22 * 1024**3
MID_VRAM_CHUNK_FRAMES: int = 65
MID_VRAM_THRESHOLD_BYTES: int = 16 * 1024**3
LOW_VRAM_CHUNK_FRAMES: int = 39
LOW_VRAM_THRESHOLD_BYTES: int = 7 * 1024**3
MIN_OVERLAP_FRAMES: int = 5
MAX_OVERLAP_FRAMES: int = 64
DEFAULT_OVERLAP_FRAMES: int = 9
COLOR_LOCK_SMOOTH_WINDOW: int = 5
DEFAULT_SEAM_FADE_FRAMES: int = 2
MIN_SEAM_FADE_TRACK_FRAMES: int = 5
DEFAULT_CORE_PROTECT_RATIO: float = 0.55
FLOW_LOCK_MIN_FRAMES: int = 4
FLOW_LOCK_DEFAULT_STRENGTH: float = 0.35
FLOW_LOCK_DEFAULT_FB_THRESH_PX: float = 1.5
FLOW_LOCK_DEFAULT_COLOR_REJECT: float = 0.12
FLOW_LOCK_DEFAULT_PYR_LEVELS: int = 4
FLOW_LOCK_DEFAULT_LK_RADIUS: int = 3
FLOW_LOCK_DEFAULT_LK_ITERS: int = 5
FLOW_LOCK_JITTER_RATIO_THRESH: float = 0.08
_SHORT_SEQUENCE_RANK0_TOKENS: int = 4096
_MAX_PARALLEL_WORLD: int = 8

QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL: int = capi.QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL
QF_ENHANCE_PLAN_FLAG_V2_TRACKER: int = int(getattr(capi, "QF_ENHANCE_PLAN_FLAG_V2_TRACKER", 1 << 1))
QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE: int = int(getattr(capi, "QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE", 1 << 0))
QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK: int = capi.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK: int = capi.QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK
QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE: int = capi.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE
QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE: int = int(getattr(capi, "QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE", 1 << 3))
QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH: int = int(
    getattr(capi, "QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH", 1 << 4)
)
QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE: int = int(
    getattr(capi, "QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE", 1 << 5)
)
QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK: int = int(
    getattr(capi, "QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK", 1 << 6)
)
QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK: int = capi.QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK
QF_ENHANCE_STITCH_FLAGS_V2_KNOWN_MASK: int = int(getattr(capi, "QF_ENHANCE_STITCH_FLAGS_V2_KNOWN_MASK", 0x7F))

QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST: int = int(getattr(capi, "QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST", 1 << 0))
QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY: int = int(
    getattr(capi, "QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY", 1 << 1)
)
QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST: int = int(getattr(capi, "QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST", 1 << 2))
QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST: int = int(
    getattr(capi, "QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST", 1 << 3)
)
QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST: int = int(getattr(capi, "QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST", 1 << 4))
QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST: int = int(
    getattr(capi, "QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST", 1 << 5)
)
QF_ENHANCE_FLOW_LOCK_FLAGS_KNOWN_MASK: int = int(getattr(capi, "QF_ENHANCE_FLOW_LOCK_FLAGS_KNOWN_MASK", 0x3F))

QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS: int = capi.QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS
QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV: int = capi.QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV

QF_ENHANCE_CURVE_SIMPLE: int = capi.QF_ENHANCE_CURVE_SIMPLE
QF_ENHANCE_CURVE_CURVED_4STEP: int = capi.QF_ENHANCE_CURVE_CURVED_4STEP
QF_ENHANCE_CURVE_FLEX_STD: int = capi.QF_ENHANCE_CURVE_FLEX_STD
QF_ENHANCE_CURVE_FLEX_SHARP: int = capi.QF_ENHANCE_CURVE_FLEX_SHARP

PROGRESSIVE_CURVE_PRESETS: dict[str, int] = {
    "simple": QF_ENHANCE_CURVE_SIMPLE,
    "curved_4step": QF_ENHANCE_CURVE_CURVED_4STEP,
    "standard": QF_ENHANCE_CURVE_FLEX_STD,
    "two_stage_sharp": QF_ENHANCE_CURVE_FLEX_SHARP,
}

ENHANCE_CAPI_SYMBOL_NAMES: tuple[str, ...] = tuple(
    name for name, _, _ in capi._OPTIONAL_ENHANCE_CAPI_SIGNATURES
)


class _EnhanceFlowLockParamsCompat(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("num_frames", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("src_crops", ctypes.c_void_p),
        ("src_crops_bytes", ctypes.c_size_t),
        ("refined_crops", ctypes.c_void_p),
        ("refined_crops_bytes", ctypes.c_size_t),
        ("frame_weights", ctypes.POINTER(ctypes.c_float)),
        ("frame_weights_bytes", ctypes.c_size_t),
        ("out_crops", ctypes.c_void_p),
        ("out_crops_capacity", ctypes.c_size_t),
        ("blend_strength", ctypes.c_float),
        ("fb_threshold_px", ctypes.c_float),
        ("color_reject_thresh", ctypes.c_float),
        ("pyramid_levels", ctypes.c_int32),
        ("lk_window_radius", ctypes.c_int32),
        ("lk_iters", ctypes.c_int32),
        ("options_json", ctypes.c_char_p),
    ]


QFEnhanceFlowLockParams = getattr(capi, "QFEnhanceFlowLockParams", _EnhanceFlowLockParamsCompat)

_MIN_FRAME_DIM: int = 16
_MAX_FRAME_DIM: int = 16384
_MAX_NUM_FRAMES: int = 65536
_MIN_CANVAS_SIZE: int = 64
_MAX_CANVAS_SIZE: int = 2048
_MAX_STEPS: int = 32
_MAX_CFG: float = 30.0
_MAX_MASK_PX: int = 256
_MAX_VIDEO_NUMEL: int = 1 << 28
_MAX_AUDIO_NUMEL: int = 1 << 27
_MAX_PROGRESSIVE_STEPS: int = 256
_DEFAULT_SMOOTH_POS_WINDOW: int = 5
_DEFAULT_SMOOTH_SIZE_WINDOW: int = 9
_DEFAULT_SMOOTH_WEIGHT_WINDOW: int = 5
_DEFAULT_NMS_IOU: float = 0.45
_DEFAULT_ONNX_INPUT_SIZE: int = 640
_UINT64_MAX: int = (1 << 64) - 1


def _supports_enhance_v2_extensions(lib: Any) -> bool:
    """Gate v0.0.28 enhance flags/options so legacy 57-symbol 0.0.27 engines stay 100% compatible."""
    if lib is None:
        return False
    ver = loader.resolve_effective_engine_version(lib)
    if ver is not None:
        return ver >= _MIN_ENGINE_VERSION_ENHANCE_V2
    marker = getattr(lib, "_qf_engine_version", None)
    if isinstance(marker, tuple | list) and len(marker) == 3:
        try:
            mver = (int(marker[0]), int(marker[1]), int(marker[2]))
            if mver < _MIN_ENGINE_VERSION_ENHANCE_V2:
                return False
        except (TypeError, ValueError):
            pass
    return callable(getattr(lib, "qf_enhance_flow_lock", None))


def bind_flow_lock_api(lib: Any) -> bool:
    """Non-intrusively probe and bind optional ``qf_enhance_flow_lock`` symbol."""
    if lib is None:
        return False
    loader_bind = getattr(loader, "bind_optional_flow_lock", None)
    if callable(loader_bind):
        return bool(loader_bind(lib))
    fn = getattr(lib, "qf_enhance_flow_lock", None)
    if fn is None or not callable(fn):
        return False
    try:
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(QFEnhanceFlowLockParams)]
    except (AttributeError, TypeError):
        pass
    return True


def has_native_flow_lock_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or the active native library) exports v0.0.28 ``qf_enhance_flow_lock``."""
    target = getattr(loader, "_LIB", None) if lib is None else lib
    if target is None:
        return False
    if not _supports_enhance_v2_extensions(target):
        return False
    loader_has = getattr(loader, "has_native_flow_lock_api", None)
    if callable(loader_has):
        return bool(loader_has(target))
    return callable(getattr(target, "qf_enhance_flow_lock", None))


def bind_enhance_api(lib: Any) -> bool:
    """Non-intrusively probe and bind the optional ``qf_enhance_*`` native symbols."""
    ok = bool(loader.bind_optional_enhance(lib))
    if ok:
        bind_flow_lock_api(lib)
    return ok


def has_enhance_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or the active native library) exports all 4 core ``qf_enhance_*`` symbols."""
    return bool(loader.has_native_enhance_api(lib))


def _require_enhance_lib(lib: Any = None) -> Any:
    target = loader.load_lib() if lib is None else lib
    if not bind_enhance_api(target) or not has_enhance_api(target):
        raise UnsupportedError(
            "QuantFunc native library does not export the optional enhance C-API symbols "
            "(qf_enhance_plan_regions / qf_enhance_crop_regions / qf_enhance_stitch_regions / "
            "qf_enhance_progressive_step). Upgrade your native engine via `quantfunc update` "
            "or `quantfunc install-engine`."
        )
    return target


def _safe_last_err(lib: Any) -> str:
    fn = getattr(lib, "qf_last_error", None)
    if not callable(fn):
        return "(none)"
    try:
        return loader.last_err(lib)
    except Exception:  # noqa: BLE001
        return "(none)"


def _require_numpy() -> Any:
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "numpy is required for quantfunc.enhance operations. Install with `pip install numpy`."
        ) from exc
    return np


def _field_ptr(struct_cls: type[Any], field_name: str, arr: Any) -> Any:
    """Marshal a contiguous numpy array into either ``c_void_p`` or typed ``POINTER(...)``."""
    if arr is None:
        return None
    ftype = dict(getattr(struct_cls, "_fields_", ())).get(field_name)
    if ftype is ctypes.c_void_p:
        return ctypes.c_void_p(int(arr.ctypes.data))
    if ftype is not None:
        return arr.ctypes.data_as(ftype)
    return ctypes.c_void_p(int(arr.ctypes.data))


def _encode_options_json(options: Mapping[str, Any] | None) -> bytes | None:
    if options is None:
        return None
    if not isinstance(options, Mapping):
        raise ValueError(f"options must be a mapping or None, got {type(options).__name__}")
    raw = json.dumps(dict(options), separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > MAX_OPTIONS_JSON_BYTES:
        raise ValueError(
            f"Serialized options JSON exceeds {MAX_OPTIONS_JSON_BYTES} bytes ({len(raw)} bytes)"
        )
    return raw


# ── Primitive Validation Helpers ─────────────────────────────────────────────


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _validate_int_range(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int in [{lo}, {hi}], got {value!r}")
    if value < lo or value > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value!r}")
    return int(value)


def _validate_float_range(
    value: Any,
    name: str,
    lo: float,
    hi: float,
    *,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    lo_ok = out > lo if strict_lo else out >= lo
    hi_ok = out < hi if strict_hi else out <= hi
    if not (lo_ok and hi_ok):
        lb = "(" if strict_lo else "["
        rb = ")" if strict_hi else "]"
        raise ValueError(f"{name} must be in {lb}{lo}, {hi}{rb}, got {out!r}")
    return out


def _validate_choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return value


def _validate_parallel_devices(devices: Any) -> tuple[int, ...] | None:
    if devices is None:
        return None
    if isinstance(devices, str | bytes) or not isinstance(devices, Sequence):
        raise ValueError(f"parallel_devices must be a sequence of device indices or None, got {devices!r}")
    out: list[int] = []
    seen: set[int] = set()
    for item in devices:
        dev = _validate_int_range(item, "parallel_devices[]", 0, _MAX_FRAME_DIM)
        if dev in seen:
            raise ValueError(f"parallel_devices contains duplicate rank {dev}: {devices!r}")
        seen.add(dev)
        out.append(dev)
    if not out:
        raise ValueError("parallel_devices must be non-empty when provided")
    if len(out) > _MAX_PARALLEL_WORLD:
        raise ValueError(f"parallel_devices supports at most {_MAX_PARALLEL_WORLD} devices, got {len(out)}")
    return tuple(out)


def _validate_face_id_model_setting(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str | os.PathLike):
        raise ValueError(f"face_id_model must be 'auto', 'off', path, or None, got {type(value).__name__}")
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError(f"face_id_model must be a non-empty string/path or None, got {value!r}")
    cleaned = raw.strip()
    if cleaned in ("auto", "off"):
        return cleaned
    return raw


def _validate_parallel_config(cfg: Any) -> Any | None:
    if cfg is None:
        return None
    try:
        qf_config = sys.modules.get("quantfunc.core.config")
        if qf_config is None:
            import quantfunc.core.config as qf_config  # noqa: PLC0415
        parallel_cls = getattr(qf_config, "ParallelConfig", None)
    except Exception:
        parallel_cls = None
    if parallel_cls is not None and isinstance(cfg, parallel_cls):
        _validate_parallel_devices(getattr(cfg, "devices", None))
        return cfg
    if not hasattr(cfg, "devices"):
        raise ValueError(f"parallel_config must be ParallelConfig or None, got {type(cfg).__name__}")
    devices = _validate_parallel_devices(getattr(cfg, "devices", None))
    if devices is None:
        raise ValueError("parallel_config.devices must not be None")
    strategy = getattr(cfg, "strategy", "auto")
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError(f"parallel_config.strategy must be a non-empty string, got {strategy!r}")
    return cfg


# ── Configuration & Protocol Data Classes ────────────────────────────────────


@dataclass(frozen=True)
class FaceDetectConfig:
    """Configuration for model-agnostic strided face/region detection and track planning."""

    detector: str | os.PathLike[str] | None = DEFAULT_DETECTOR_FILENAME
    max_faces: int = 4
    detect_stride: int = 4
    confidence: float = 0.35
    crop_factor: float = 2.0
    align_face: bool = True
    min_face_px: int = 24
    max_face_ratio: float = 1.0
    device: str | None = None
    shot_cut_detect: bool = True
    small_face_mode: str = "auto"
    min_track_frames: int = DEFAULT_MIN_TRACK_FRAMES
    single_frame_conf_floor: float = DEFAULT_SINGLE_FRAME_CONF_FLOOR
    parallel_devices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.detector is not None:
            if not isinstance(self.detector, str | os.PathLike):
                raise ValueError(
                    f"detector must be a path string, PathLike, or None, got {type(self.detector).__name__}"
                )
            det_str = os.fspath(self.detector)
            if not isinstance(det_str, str) or not det_str.strip() or "\x00" in det_str:
                raise ValueError(f"detector must be a non-empty path without NUL bytes, got {self.detector!r}")
            object.__setattr__(self, "detector", det_str)
        object.__setattr__(self, "max_faces", _validate_int_range(self.max_faces, "max_faces", 1, MAX_REGIONS))
        object.__setattr__(self, "detect_stride", _validate_int_range(self.detect_stride, "detect_stride", 1, 16))
        object.__setattr__(self, "confidence", _validate_float_range(self.confidence, "confidence", 0.0, 1.0))
        object.__setattr__(self, "crop_factor", _validate_float_range(self.crop_factor, "crop_factor", 1.1, 6.0))
        object.__setattr__(self, "align_face", _validate_bool(self.align_face, "align_face"))
        object.__setattr__(
            self, "min_face_px", _validate_int_range(self.min_face_px, "min_face_px", 0, _MAX_FRAME_DIM)
        )
        object.__setattr__(
            self,
            "max_face_ratio",
            _validate_float_range(self.max_face_ratio, "max_face_ratio", 0.0, 10.0, strict_lo=True),
        )
        if self.device is not None:
            if not isinstance(self.device, str) or not self.device.strip() or "\x00" in self.device:
                raise ValueError(f"device must be a non-empty string or None, got {self.device!r}")
            object.__setattr__(self, "device", self.device.strip())
        object.__setattr__(self, "shot_cut_detect", _validate_bool(self.shot_cut_detect, "shot_cut_detect"))
        object.__setattr__(
            self,
            "small_face_mode",
            _validate_choice(self.small_face_mode, "small_face_mode", VALID_SMALL_FACE_MODES),
        )
        object.__setattr__(
            self, "min_track_frames", _validate_int_range(self.min_track_frames, "min_track_frames", 1, 16)
        )
        object.__setattr__(
            self,
            "single_frame_conf_floor",
            _validate_float_range(self.single_frame_conf_floor, "single_frame_conf_floor", 0.0, 1.0),
        )
        object.__setattr__(self, "parallel_devices", _validate_parallel_devices(self.parallel_devices))


@dataclass(frozen=True)
class RegionRefineConfig:
    """Configuration for closed-loop region refinement, color matching, and de-shine stitching."""

    enabled: bool = True
    canvas_size: int = 512
    steps: int = 2
    denoise: float = 0.35
    de_shine: float = 0.0
    color_match: float = 0.85
    mask_mode: str = "face_ellipse"
    cfg: float = 1.0
    seed: int = 0
    blend: float = 1.0
    mask_dilation_px: int = 8
    feather_px: int = 16
    adaptive_denoise: bool = True
    identity_anchor: bool = True
    chunk_frames: int = DEFAULT_CHUNK_FRAMES
    overlap_frames: int = DEFAULT_OVERLAP_FRAMES
    refine_mode: str = "auto"
    flow_lock: str = "auto"
    face_id_model: str | os.PathLike[str] | None = "auto"
    ref_vlm_encode: str = "auto"
    ref_match_mode: str = "auto"
    parallel_config: Any | None = None
    temporal_period_tuple: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "enabled", _validate_bool(self.enabled, "enabled"))
        object.__setattr__(
            self,
            "canvas_size",
            _validate_int_range(self.canvas_size, "canvas_size", _MIN_CANVAS_SIZE, _MAX_CANVAS_SIZE),
        )
        object.__setattr__(self, "steps", _validate_int_range(self.steps, "steps", 0, _MAX_STEPS))
        object.__setattr__(self, "denoise", _validate_float_range(self.denoise, "denoise", 0.0, 1.0))
        object.__setattr__(self, "de_shine", _validate_float_range(self.de_shine, "de_shine", 0.0, 1.0))
        object.__setattr__(self, "color_match", _validate_float_range(self.color_match, "color_match", 0.0, 1.0))
        if not isinstance(self.mask_mode, str) or self.mask_mode not in VALID_MASK_MODES:
            raise ValueError(f"mask_mode must be one of {VALID_MASK_MODES}, got {self.mask_mode!r}")
        object.__setattr__(self, "cfg", _validate_float_range(self.cfg, "cfg", 1.0, _MAX_CFG))
        object.__setattr__(self, "seed", _validate_int_range(self.seed, "seed", 0, _UINT64_MAX))
        object.__setattr__(self, "blend", _validate_float_range(self.blend, "blend", 0.0, 1.0))
        object.__setattr__(
            self,
            "mask_dilation_px",
            _validate_int_range(self.mask_dilation_px, "mask_dilation_px", 0, _MAX_MASK_PX),
        )
        object.__setattr__(
            self,
            "feather_px",
            _validate_int_range(self.feather_px, "feather_px", 0, _MAX_MASK_PX),
        )
        object.__setattr__(self, "adaptive_denoise", _validate_bool(self.adaptive_denoise, "adaptive_denoise"))
        object.__setattr__(self, "identity_anchor", _validate_bool(self.identity_anchor, "identity_anchor"))
        cf = _validate_int_range(self.chunk_frames, "chunk_frames", MIN_CHUNK_FRAMES, MAX_CHUNK_FRAMES)
        ov = _validate_int_range(self.overlap_frames, "overlap_frames", MIN_OVERLAP_FRAMES, MAX_OVERLAP_FRAMES)
        if ov >= cf:
            raise ValueError(f"overlap_frames ({ov}) must be strictly less than chunk_frames ({cf})")
        object.__setattr__(self, "chunk_frames", cf)
        object.__setattr__(self, "overlap_frames", ov)
        object.__setattr__(self, "refine_mode", _validate_choice(self.refine_mode, "refine_mode", VALID_REFINE_MODES))
        object.__setattr__(self, "flow_lock", _validate_choice(self.flow_lock, "flow_lock", VALID_FLOW_LOCK_MODES))
        object.__setattr__(self, "face_id_model", _validate_face_id_model_setting(self.face_id_model))
        object.__setattr__(
            self,
            "ref_vlm_encode",
            _validate_choice(self.ref_vlm_encode, "ref_vlm_encode", VALID_REF_VLM_ENCODE_MODES),
        )
        object.__setattr__(
            self,
            "ref_match_mode",
            _validate_choice(self.ref_match_mode, "ref_match_mode", VALID_REF_MATCH_MODES),
        )
        object.__setattr__(self, "parallel_config", _validate_parallel_config(self.parallel_config))
        if self.temporal_period_tuple is not None:
            object.__setattr__(
                self,
                "temporal_period_tuple",
                _validate_temporal_chunk_spec(self.temporal_period_tuple),
            )


@dataclass(frozen=True)
class FaceRefineConfig:
    """Composite convenience config combining face detection and region refinement."""

    enabled: bool = True
    detector: str | os.PathLike[str] | None = DEFAULT_DETECTOR_FILENAME
    max_faces: int = 4
    detect_stride: int = 4
    confidence: float = 0.35
    crop_factor: float = 2.0
    align_face: bool = True
    min_face_px: int = 24
    max_face_ratio: float = 1.0
    device: str | None = None
    shot_cut_detect: bool = True
    canvas_size: int = 512
    steps: int = 2
    denoise: float = 0.35
    de_shine: float = 0.0
    color_match: float = 0.85
    mask_mode: str = "face_ellipse"
    cfg: float = 1.0
    seed: int = 0
    blend: float = 1.0
    mask_dilation_px: int = 8
    feather_px: int = 16
    adaptive_denoise: bool = True
    identity_anchor: bool = True
    chunk_frames: int = DEFAULT_CHUNK_FRAMES
    overlap_frames: int = DEFAULT_OVERLAP_FRAMES
    small_face_mode: str = "auto"
    min_track_frames: int = DEFAULT_MIN_TRACK_FRAMES
    single_frame_conf_floor: float = DEFAULT_SINGLE_FRAME_CONF_FLOOR
    parallel_devices: tuple[int, ...] | None = None
    refine_mode: str = "auto"
    flow_lock: str = "auto"
    face_id_model: str | os.PathLike[str] | None = "auto"
    ref_vlm_encode: str = "auto"
    ref_match_mode: str = "auto"
    parallel_config: Any | None = None
    temporal_period_tuple: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        det = self.to_detect_config()
        ref = self.to_refine_config()
        object.__setattr__(self, "detector", det.detector)
        object.__setattr__(self, "max_faces", det.max_faces)
        object.__setattr__(self, "detect_stride", det.detect_stride)
        object.__setattr__(self, "confidence", det.confidence)
        object.__setattr__(self, "crop_factor", det.crop_factor)
        object.__setattr__(self, "align_face", det.align_face)
        object.__setattr__(self, "min_face_px", det.min_face_px)
        object.__setattr__(self, "max_face_ratio", det.max_face_ratio)
        object.__setattr__(self, "device", det.device)
        object.__setattr__(self, "shot_cut_detect", det.shot_cut_detect)
        object.__setattr__(self, "small_face_mode", det.small_face_mode)
        object.__setattr__(self, "min_track_frames", det.min_track_frames)
        object.__setattr__(self, "single_frame_conf_floor", det.single_frame_conf_floor)
        object.__setattr__(self, "parallel_devices", det.parallel_devices)
        object.__setattr__(self, "enabled", ref.enabled)
        object.__setattr__(self, "canvas_size", ref.canvas_size)
        object.__setattr__(self, "steps", ref.steps)
        object.__setattr__(self, "denoise", ref.denoise)
        object.__setattr__(self, "de_shine", ref.de_shine)
        object.__setattr__(self, "color_match", ref.color_match)
        object.__setattr__(self, "mask_mode", ref.mask_mode)
        object.__setattr__(self, "cfg", ref.cfg)
        object.__setattr__(self, "seed", ref.seed)
        object.__setattr__(self, "blend", ref.blend)
        object.__setattr__(self, "mask_dilation_px", ref.mask_dilation_px)
        object.__setattr__(self, "feather_px", ref.feather_px)
        object.__setattr__(self, "adaptive_denoise", ref.adaptive_denoise)
        object.__setattr__(self, "identity_anchor", ref.identity_anchor)
        object.__setattr__(self, "chunk_frames", ref.chunk_frames)
        object.__setattr__(self, "overlap_frames", ref.overlap_frames)
        object.__setattr__(self, "refine_mode", ref.refine_mode)
        object.__setattr__(self, "flow_lock", ref.flow_lock)
        object.__setattr__(self, "face_id_model", ref.face_id_model)
        object.__setattr__(self, "ref_vlm_encode", ref.ref_vlm_encode)
        object.__setattr__(self, "ref_match_mode", ref.ref_match_mode)
        object.__setattr__(self, "parallel_config", ref.parallel_config)
        object.__setattr__(self, "temporal_period_tuple", ref.temporal_period_tuple)

    def to_detect_config(self) -> FaceDetectConfig:
        return FaceDetectConfig(
            detector=self.detector,
            max_faces=self.max_faces,
            detect_stride=self.detect_stride,
            confidence=self.confidence,
            crop_factor=self.crop_factor,
            align_face=self.align_face,
            min_face_px=self.min_face_px,
            max_face_ratio=self.max_face_ratio,
            device=self.device,
            shot_cut_detect=self.shot_cut_detect,
            small_face_mode=self.small_face_mode,
            min_track_frames=self.min_track_frames,
            single_frame_conf_floor=self.single_frame_conf_floor,
            parallel_devices=self.parallel_devices,
        )

    def to_refine_config(self) -> RegionRefineConfig:
        return RegionRefineConfig(
            enabled=self.enabled,
            canvas_size=self.canvas_size,
            steps=self.steps,
            denoise=self.denoise,
            de_shine=self.de_shine,
            color_match=self.color_match,
            mask_mode=self.mask_mode,
            cfg=self.cfg,
            seed=self.seed,
            blend=self.blend,
            mask_dilation_px=self.mask_dilation_px,
            feather_px=self.feather_px,
            adaptive_denoise=self.adaptive_denoise,
            identity_anchor=self.identity_anchor,
            chunk_frames=self.chunk_frames,
            overlap_frames=self.overlap_frames,
            refine_mode=self.refine_mode,
            flow_lock=self.flow_lock,
            face_id_model=self.face_id_model,
            ref_vlm_encode=self.ref_vlm_encode,
            ref_match_mode=self.ref_match_mode,
            parallel_config=self.parallel_config,
            temporal_period_tuple=self.temporal_period_tuple,
        )

    @classmethod
    def from_configs(cls, detect: FaceDetectConfig, refine: RegionRefineConfig) -> FaceRefineConfig:
        return cls(
            enabled=refine.enabled,
            detector=detect.detector,
            max_faces=detect.max_faces,
            detect_stride=detect.detect_stride,
            confidence=detect.confidence,
            crop_factor=detect.crop_factor,
            align_face=detect.align_face,
            min_face_px=detect.min_face_px,
            max_face_ratio=detect.max_face_ratio,
            device=detect.device,
            shot_cut_detect=detect.shot_cut_detect,
            small_face_mode=detect.small_face_mode,
            min_track_frames=detect.min_track_frames,
            single_frame_conf_floor=detect.single_frame_conf_floor,
            parallel_devices=detect.parallel_devices,
            canvas_size=refine.canvas_size,
            steps=refine.steps,
            denoise=refine.denoise,
            de_shine=refine.de_shine,
            color_match=refine.color_match,
            mask_mode=refine.mask_mode,
            cfg=refine.cfg,
            seed=refine.seed,
            blend=refine.blend,
            mask_dilation_px=refine.mask_dilation_px,
            feather_px=refine.feather_px,
            adaptive_denoise=refine.adaptive_denoise,
            identity_anchor=refine.identity_anchor,
            chunk_frames=refine.chunk_frames,
            overlap_frames=refine.overlap_frames,
            refine_mode=refine.refine_mode,
            flow_lock=refine.flow_lock,
            face_id_model=refine.face_id_model,
            ref_vlm_encode=refine.ref_vlm_encode,
            ref_match_mode=refine.ref_match_mode,
            parallel_config=refine.parallel_config,
            temporal_period_tuple=refine.temporal_period_tuple,
        )


@dataclass(frozen=True)
class RegionDetection:
    """Single detector-agnostic region observation in source-pixel coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float
    frame_index: int
    kpts: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        coords = (self.x0, self.y0, self.x1, self.y1)
        fcoords = tuple(float(c) for c in coords)
        if not all(math.isfinite(c) for c in fcoords):
            raise ValueError(f"RegionDetection coordinates must be finite, got {coords!r}")
        if fcoords[0] >= fcoords[2] or fcoords[1] >= fcoords[3]:
            raise ValueError(f"RegionDetection requires x0 < x1 and y0 < y1, got {fcoords!r}")
        conf = _validate_float_range(self.confidence, "confidence", 0.0, 1.0)
        fidx = _validate_int_range(self.frame_index, "frame_index", 0, _MAX_NUM_FRAMES - 1)
        object.__setattr__(self, "x0", fcoords[0])
        object.__setattr__(self, "y0", fcoords[1])
        object.__setattr__(self, "x1", fcoords[2])
        object.__setattr__(self, "y1", fcoords[3])
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "frame_index", fidx)
        if self.kpts is not None:
            pts = tuple(float(v) for v in self.kpts)
            if len(pts) != 10 or not all(math.isfinite(v) for v in pts):
                raise ValueError("RegionDetection kpts must contain exactly 10 finite floats")
            object.__setattr__(self, "kpts", pts)


def _validate_track_arrays(
    *,
    num_tracks: int,
    num_frames: int,
    crop_boxes: np.ndarray,
    region_rects_norm: np.ndarray,
    frame_weights: np.ndarray,
    roll_angles: np.ndarray | None,
    track_areas: tuple[float, ...],
    prefix: str = "",
) -> None:
    np = _require_numpy()
    if crop_boxes.shape != (num_tracks, num_frames, 4):
        raise ValueError(
            f"{prefix}crop_boxes shape {crop_boxes.shape} != expected {(num_tracks, num_frames, 4)}"
        )
    if region_rects_norm.shape != (num_tracks, num_frames, 4):
        raise ValueError(
            f"{prefix}region_rects_norm shape {region_rects_norm.shape} != expected {(num_tracks, num_frames, 4)}"
        )
    if frame_weights.shape != (num_tracks, num_frames):
        raise ValueError(
            f"{prefix}frame_weights shape {frame_weights.shape} != expected {(num_tracks, num_frames)}"
        )
    if roll_angles is not None and roll_angles.shape != (num_tracks, num_frames):
        raise ValueError(
            f"{prefix}roll_angles shape {roll_angles.shape} != expected {(num_tracks, num_frames)}"
        )
    if len(track_areas) != num_tracks:
        raise ValueError(f"{prefix}track_areas length {len(track_areas)} != num_tracks {num_tracks}")

    if num_tracks > 0:
        if not bool(np.isfinite(crop_boxes).all()):
            raise ValueError(f"{prefix}crop_boxes contains non-finite values")
        bw = crop_boxes[..., 2]
        bh = crop_boxes[..., 3]
        if bool(np.any(bw < 1.0) or np.any(bh < 1.0) or np.any(bw > 1e6) or np.any(bh > 1e6)):
            raise ValueError(f"{prefix}crop_boxes width/height must lie in [1.0, 1e6]")

        if not bool(np.isfinite(region_rects_norm).all()):
            raise ValueError(f"{prefix}region_rects_norm contains non-finite values")
        if bool(np.any(region_rects_norm[..., 2] <= 0.0) or np.any(region_rects_norm[..., 3] <= 0.0)):
            raise ValueError(f"{prefix}region_rects_norm width/height must be strictly > 0")

        if not bool(np.isfinite(frame_weights).all()):
            raise ValueError(f"{prefix}frame_weights contains non-finite values")
        if bool(np.any(frame_weights < 0.0) or np.any(frame_weights > 1.0)):
            raise ValueError(f"{prefix}frame_weights values must lie in [0.0, 1.0]")

        if roll_angles is not None and not bool(np.isfinite(roll_angles).all()):
            raise ValueError(f"{prefix}roll_angles contains non-finite values")

        for idx, area in enumerate(track_areas):
            if not math.isfinite(area) or area < 0.0:
                raise ValueError(f"{prefix}track_areas[{idx}] must be finite and >= 0, got {area!r}")
            if idx > 0 and area > track_areas[idx - 1] + 1e-4:
                raise ValueError(
                    f"{prefix}track_areas must be sorted non-increasing, got {track_areas!r}"
                )


@dataclass(frozen=True)
class ShotSegment:
    """Single-shot slice of region tracks inside a v1 view or v2 multi-shot bundle."""

    frame_start: int
    frame_end: int
    num_tracks: int
    crop_boxes: np.ndarray
    region_rects_norm: np.ndarray
    frame_weights: np.ndarray
    roll_angles: np.ndarray | None
    track_areas: tuple[float, ...]
    is_video_start: bool = False
    is_video_end: bool = False
    is_cut_start: bool = False
    is_cut_end: bool = False

    def __post_init__(self) -> None:
        np = _require_numpy()
        fs = _validate_int_range(self.frame_start, "frame_start", 0, _MAX_NUM_FRAMES - 1)
        fe = _validate_int_range(self.frame_end, "frame_end", fs + 1, _MAX_NUM_FRAMES)
        nt = _validate_int_range(self.num_tracks, "num_tracks", 0, MAX_REGIONS)
        object.__setattr__(self, "frame_start", fs)
        object.__setattr__(self, "frame_end", fe)
        object.__setattr__(self, "num_tracks", nt)
        object.__setattr__(self, "crop_boxes", np.ascontiguousarray(self.crop_boxes, dtype=np.float32))
        object.__setattr__(
            self, "region_rects_norm", np.ascontiguousarray(self.region_rects_norm, dtype=np.float32)
        )
        object.__setattr__(self, "frame_weights", np.ascontiguousarray(self.frame_weights, dtype=np.float32))
        if self.roll_angles is not None:
            object.__setattr__(self, "roll_angles", np.ascontiguousarray(self.roll_angles, dtype=np.float32))
        object.__setattr__(self, "track_areas", tuple(float(a) for a in self.track_areas))
        object.__setattr__(self, "is_video_start", _validate_bool(self.is_video_start, "is_video_start"))
        object.__setattr__(self, "is_video_end", _validate_bool(self.is_video_end, "is_video_end"))
        object.__setattr__(self, "is_cut_start", _validate_bool(self.is_cut_start, "is_cut_start"))
        object.__setattr__(self, "is_cut_end", _validate_bool(self.is_cut_end, "is_cut_end"))
        self.validate()

    @property
    def num_frames(self) -> int:
        return int(self.frame_end - self.frame_start)

    def validate(self, *, prefix: str = "") -> None:
        _validate_track_arrays(
            num_tracks=self.num_tracks,
            num_frames=self.num_frames,
            crop_boxes=self.crop_boxes,
            region_rects_norm=self.region_rects_norm,
            frame_weights=self.frame_weights,
            roll_angles=self.roll_angles,
            track_areas=self.track_areas,
            prefix=prefix,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "num_tracks": self.num_tracks,
            "crop_boxes": self.crop_boxes,
            "region_rects_norm": self.region_rects_norm,
            "frame_weights": self.frame_weights,
            "roll_angles": self.roll_angles,
            "track_areas": list(self.track_areas),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShotSegment:
        if not isinstance(data, Mapping):
            raise ValueError(f"segment must be a ShotSegment or mapping, got {type(data).__name__}")
        required = (
            "frame_start",
            "frame_end",
            "num_tracks",
            "crop_boxes",
            "region_rects_norm",
            "frame_weights",
            "track_areas",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"segment is missing required keys: {missing}")
        return cls(
            frame_start=data["frame_start"],
            frame_end=data["frame_end"],
            num_tracks=data["num_tracks"],
            crop_boxes=data["crop_boxes"],
            region_rects_norm=data["region_rects_norm"],
            frame_weights=data["frame_weights"],
            roll_angles=data.get("roll_angles"),
            track_areas=tuple(data["track_areas"]),
        )


@dataclass(frozen=True)
class RegionTrackBundle:
    """Model-agnostic region track bundle strictly isomorphic with ``QF_REGION_TRACK`` (v1 single-shot / v2 multi-shot)."""

    schema_version: int
    kind: str
    num_frames: int
    src_size: tuple[int, int]
    num_tracks: int
    crop_boxes: np.ndarray | None = None
    region_rects_norm: np.ndarray | None = None
    frame_weights: np.ndarray | None = None
    roll_angles: np.ndarray | None = None
    track_areas: tuple[float, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)
    segments: tuple[ShotSegment, ...] = ()

    def __post_init__(self) -> None:
        np = _require_numpy()
        if isinstance(self.src_size, list | tuple) and len(self.src_size) == 2:
            w, h = self.src_size
            if (
                not isinstance(w, bool)
                and not isinstance(h, bool)
                and isinstance(w, int)
                and isinstance(h, int)
            ):
                object.__setattr__(self, "src_size", (int(w), int(h)))
        if not isinstance(self.meta, Mapping):
            raise ValueError(f"meta must be a mapping, got {type(self.meta).__name__}")
        object.__setattr__(self, "meta", dict(self.meta))

        if isinstance(self.schema_version, bool) or self.schema_version not in SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported RegionTrackBundle schema_version={self.schema_version!r}; "
                f"expected one of {SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS}."
            )

        if self.schema_version == REGION_TRACK_SCHEMA_VERSION:
            if self.segments:
                raise ValueError("RegionTrackBundle schema_version=1 must not carry non-empty segments")
            if self.crop_boxes is None or self.region_rects_norm is None or self.frame_weights is None:
                raise ValueError(
                    "RegionTrackBundle schema_version=1 requires crop_boxes, region_rects_norm, and frame_weights"
                )
            object.__setattr__(self, "crop_boxes", np.ascontiguousarray(self.crop_boxes, dtype=np.float32))
            object.__setattr__(
                self, "region_rects_norm", np.ascontiguousarray(self.region_rects_norm, dtype=np.float32)
            )
            object.__setattr__(self, "frame_weights", np.ascontiguousarray(self.frame_weights, dtype=np.float32))
            if self.roll_angles is not None:
                object.__setattr__(self, "roll_angles", np.ascontiguousarray(self.roll_angles, dtype=np.float32))
            object.__setattr__(self, "track_areas", tuple(float(a) for a in self.track_areas))
            object.__setattr__(self, "segments", ())
        else:
            raw_segs = self.segments
            if not isinstance(raw_segs, Sequence) or isinstance(raw_segs, str | bytes) or len(raw_segs) < 1:
                raise ValueError("RegionTrackBundle schema_version=2 requires a non-empty segments sequence")
            nf_checked = _validate_int_range(self.num_frames, "num_frames", 1, _MAX_NUM_FRAMES)
            norm_segs: list[ShotSegment] = []
            for raw_seg in raw_segs:
                seg = raw_seg if isinstance(raw_seg, ShotSegment) else ShotSegment.from_dict(raw_seg)
                norm_segs.append(
                    ShotSegment(
                        frame_start=seg.frame_start,
                        frame_end=seg.frame_end,
                        num_tracks=seg.num_tracks,
                        crop_boxes=seg.crop_boxes,
                        region_rects_norm=seg.region_rects_norm,
                        frame_weights=seg.frame_weights,
                        roll_angles=seg.roll_angles,
                        track_areas=seg.track_areas,
                        is_video_start=(seg.frame_start == 0),
                        is_video_end=(seg.frame_end == nf_checked),
                        is_cut_start=(seg.frame_start > 0),
                        is_cut_end=(seg.frame_end < nf_checked),
                    )
                )
            object.__setattr__(self, "segments", tuple(norm_segs))
            object.__setattr__(
                self,
                "crop_boxes",
                np.ascontiguousarray(self.crop_boxes, dtype=np.float32)
                if self.crop_boxes is not None
                else np.empty((0, 0, 4), dtype=np.float32),
            )
            object.__setattr__(
                self,
                "region_rects_norm",
                np.ascontiguousarray(self.region_rects_norm, dtype=np.float32)
                if self.region_rects_norm is not None
                else np.empty((0, 0, 4), dtype=np.float32),
            )
            object.__setattr__(
                self,
                "frame_weights",
                np.ascontiguousarray(self.frame_weights, dtype=np.float32)
                if self.frame_weights is not None
                else np.empty((0, 0), dtype=np.float32),
            )
            if self.roll_angles is not None:
                object.__setattr__(self, "roll_angles", np.ascontiguousarray(self.roll_angles, dtype=np.float32))
            if self.track_areas:
                object.__setattr__(self, "track_areas", tuple(float(a) for a in self.track_areas))
            else:
                object.__setattr__(
                    self,
                    "track_areas",
                    tuple(area for seg in norm_segs for area in seg.track_areas),
                )
        self.validate()

    @property
    def shot_segments(self) -> tuple[tuple[int, int], ...]:
        """Return contiguous ``(frame_start, frame_end)`` shot boundaries covering ``[0, num_frames)``."""
        return tuple((seg.frame_start, seg.frame_end) for seg in self.iter_segments())

    def iter_segments(self) -> tuple[ShotSegment, ...]:
        """Return a uniform tuple of ``ShotSegment`` records for both v1 (single-shot) and v2 (multi-shot)."""
        if self.schema_version == REGION_TRACK_SCHEMA_VERSION_V2:
            return self.segments
        assert self.crop_boxes is not None
        assert self.region_rects_norm is not None
        assert self.frame_weights is not None
        return (
            ShotSegment(
                frame_start=0,
                frame_end=self.num_frames,
                num_tracks=self.num_tracks,
                crop_boxes=self.crop_boxes,
                region_rects_norm=self.region_rects_norm,
                frame_weights=self.frame_weights,
                roll_angles=self.roll_angles,
                track_areas=self.track_areas,
                is_video_start=True,
                is_video_end=True,
                is_cut_start=False,
                is_cut_end=False,
            ),
        )

    def validate(
        self,
        *,
        expected_num_frames: int | None = None,
        expected_src_size: tuple[int, int] | None = None,
    ) -> None:
        """Strictly validate schema (v1/v2), shapes, finite numeric bounds, and frame/size compatibility."""
        if isinstance(self.schema_version, bool) or self.schema_version not in SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported RegionTrackBundle schema_version={self.schema_version!r}; "
                f"expected one of {SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS}."
            )
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError(f"RegionTrackBundle kind must be a non-empty string, got {self.kind!r}")
        num_frames = _validate_int_range(self.num_frames, "num_frames", 1, _MAX_NUM_FRAMES)
        if not isinstance(self.src_size, tuple) or len(self.src_size) != 2:
            raise ValueError(f"src_size must be a (width, height) tuple, got {self.src_size!r}")
        sw, sh = self.src_size
        _validate_int_range(sw, "src_size[0]", _MIN_FRAME_DIM, _MAX_FRAME_DIM)
        _validate_int_range(sh, "src_size[1]", _MIN_FRAME_DIM, _MAX_FRAME_DIM)

        if self.schema_version == REGION_TRACK_SCHEMA_VERSION:
            num_tracks = _validate_int_range(self.num_tracks, "num_tracks", 0, MAX_REGIONS)
            assert self.crop_boxes is not None
            assert self.region_rects_norm is not None
            assert self.frame_weights is not None
            _validate_track_arrays(
                num_tracks=num_tracks,
                num_frames=num_frames,
                crop_boxes=self.crop_boxes,
                region_rects_norm=self.region_rects_norm,
                frame_weights=self.frame_weights,
                roll_angles=self.roll_angles,
                track_areas=self.track_areas,
            )
        else:
            if not self.segments:
                raise ValueError("RegionTrackBundle schema_version=2 requires at least one segment")
            cursor = 0
            total_tracks = 0
            for seg_idx, seg in enumerate(self.segments):
                if seg.frame_start != cursor:
                    raise ValueError(
                        f"segments[{seg_idx}] frame_start={seg.frame_start} does not form a contiguous "
                        f"partition of [0, {num_frames}) (expected {cursor})"
                    )
                if seg.frame_end > num_frames:
                    raise ValueError(
                        f"segments[{seg_idx}] frame_end={seg.frame_end} exceeds num_frames={num_frames}"
                    )
                seg.validate(prefix=f"segments[{seg_idx}].")
                cursor = seg.frame_end
                total_tracks += seg.num_tracks
            if cursor != num_frames:
                raise ValueError(
                    f"segments end at frame {cursor}, which does not cover num_frames={num_frames}"
                )
            if isinstance(self.num_tracks, bool) or not isinstance(self.num_tracks, int):
                raise ValueError(f"num_tracks must be an int, got {self.num_tracks!r}")
            if self.num_tracks != total_tracks:
                raise ValueError(
                    f"RegionTrackBundle v2 num_tracks={self.num_tracks} != sum(segments.num_tracks)={total_tracks}"
                )

        if expected_num_frames is not None and num_frames != expected_num_frames:
            raise ValueError(
                f"RegionTrackBundle num_frames={num_frames} does not match input frames={expected_num_frames}"
            )
        if expected_src_size is not None and self.src_size != expected_src_size:
            raise ValueError(
                f"RegionTrackBundle src_size={self.src_size} does not match input frames size={expected_src_size}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into the standard cross-runtime ``QF_REGION_TRACK`` dictionary."""
        if self.schema_version == REGION_TRACK_SCHEMA_VERSION_V2:
            return {
                "schema_version": self.schema_version,
                "kind": self.kind,
                "num_frames": self.num_frames,
                "src_size": self.src_size,
                "num_tracks": self.num_tracks,
                "shot_segments": [(seg.frame_start, seg.frame_end) for seg in self.segments],
                "segments": [seg.to_dict() for seg in self.segments],
                "track_areas": list(self.track_areas),
                "meta": dict(self.meta),
            }
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "num_frames": self.num_frames,
            "src_size": self.src_size,
            "num_tracks": self.num_tracks,
            "crop_boxes": self.crop_boxes,
            "region_rects_norm": self.region_rects_norm,
            "frame_weights": self.frame_weights,
            "roll_angles": self.roll_angles,
            "track_areas": list(self.track_areas),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegionTrackBundle:
        """Construct and validate a ``RegionTrackBundle`` from a ``QF_REGION_TRACK`` mapping (v1 or v2)."""
        if not isinstance(data, Mapping):
            raise ValueError(f"region_track must be a RegionTrackBundle or mapping, got {type(data).__name__}")
        if "schema_version" not in data:
            raise ValueError("region_track is missing required keys: ['schema_version']")
        sv = data["schema_version"]
        if isinstance(sv, bool) or sv not in SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported RegionTrackBundle schema_version={sv!r}; "
                f"expected one of {SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS}."
            )
        if sv == REGION_TRACK_SCHEMA_VERSION_V2:
            required_v2 = ("schema_version", "kind", "num_frames", "src_size", "segments")
            missing_v2 = [k for k in required_v2 if k not in data]
            if missing_v2:
                raise ValueError(f"region_track v2 is missing required keys: {missing_v2}")
            raw_segs = data["segments"]
            if not isinstance(raw_segs, Sequence) or isinstance(raw_segs, str | bytes) or not raw_segs:
                raise ValueError("region_track v2 segments must be a non-empty sequence")
            segs = tuple(s if isinstance(s, ShotSegment) else ShotSegment.from_dict(s) for s in raw_segs)
            if "shot_segments" in data and data["shot_segments"] is not None:
                expected_shots = [(s.frame_start, s.frame_end) for s in segs]
                provided_shots = [(int(pair[0]), int(pair[1])) for pair in data["shot_segments"]]
                if provided_shots != expected_shots:
                    raise ValueError(
                        f"region_track v2 shot_segments {provided_shots} != segment spans {expected_shots}"
                    )
            total_k = int(data["num_tracks"]) if "num_tracks" in data else sum(s.num_tracks for s in segs)
            return cls(
                schema_version=REGION_TRACK_SCHEMA_VERSION_V2,
                kind=data["kind"],
                num_frames=data["num_frames"],
                src_size=tuple(data["src_size"]),  # type: ignore[arg-type]
                num_tracks=total_k,
                track_areas=tuple(data.get("track_areas") or ()),
                meta=dict(data.get("meta") or {}),
                segments=segs,
            )

        required = (
            "schema_version",
            "kind",
            "num_frames",
            "src_size",
            "num_tracks",
            "crop_boxes",
            "region_rects_norm",
            "frame_weights",
            "track_areas",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"region_track is missing required keys: {missing}")
        return cls(
            schema_version=data["schema_version"],
            kind=data["kind"],
            num_frames=data["num_frames"],
            src_size=tuple(data["src_size"]),  # type: ignore[arg-type]
            num_tracks=data["num_tracks"],
            crop_boxes=data["crop_boxes"],
            region_rects_norm=data["region_rects_norm"],
            frame_weights=data["frame_weights"],
            roll_angles=data.get("roll_angles"),
            track_areas=tuple(data["track_areas"]),
            meta=dict(data.get("meta") or {}),
        )


# ── Model-Agnostic Refinement Backend Protocol & Factory ─────────────────────


def _validate_temporal_chunk_spec(spec: Any) -> tuple[int, int, int]:
    if not isinstance(spec, tuple | list) or len(spec) != 3:
        raise ValueError(f"temporal_chunk_spec must return a 3-int tuple (P, I, P_lat), got {spec!r}")
    p, init_f, p_lat = spec
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (p, init_f, p_lat)):
        raise ValueError(f"temporal_chunk_spec elements must be ints, got {spec!r}")
    if p < 1 or init_f < 0 or p_lat < 1:
        raise ValueError(f"temporal_chunk_spec requires P>=1, I>=0, P_lat>=1, got {spec!r}")
    return (int(p), int(init_f), int(p_lat))


@runtime_checkable
class SdkRefineBackend(Protocol):
    """Protocol implemented by model-family adapters to refine cropped regions."""

    def align_canvas(self, canvas_size: int, num_frames: int) -> tuple[int, int, int]:
        """Return ``(canvas_h, canvas_w, pad_to_frames)`` aligned for the target model."""

    def temporal_chunk_spec(self) -> tuple[int, int, int]:
        """Return ``(period_frames, init_frames, period_latents)`` for temporal chunking.

        Frame-independent 2D backends return ``(1, 1, 1)`` (no temporal chunking).
        """
        return (1, 1, 1)

    def spatial_compression(self) -> int:
        """Return the VAE spatial downsampling ratio (e.g. ``8``, ``16``, ``32``)."""
        return DEFAULT_SPATIAL_COMPRESSION

    def encode_crops(self, crops_nhwc_f32: np.ndarray) -> Any:
        """Encode ``[out_N, H_c, W_c, 3]`` FP32 ``[0, 1]`` crops into model-native latent space."""

    def sample_crops(
        self,
        latent: Any,
        *,
        steps: int,
        denoise: float,
        seed: int,
        cfg: float,
        anchor_crop: np.ndarray | None = None,
        latent_frame_offset: int = 0,
    ) -> Any:
        """Run low-denoise deterministic sampling on cropped latents."""

    def decode_crops(self, refined_latent: Any, num_frames: int | None = None) -> np.ndarray:
        """Decode refined latents into FP32 ``[N, H_c, W_c, 3]`` in ``[0, 1]``."""

    def parallel_devices(self) -> tuple[int, ...]:
        """Return device rank tuple owned by this backend pool (model-agnostic)."""
        return (0,)

    def parallel_strategy(self) -> str:
        """Return parallel strategy identifier owned by this backend (e.g. ``'auto'``)."""
        return "auto"

    def supports_rank_local(self) -> bool:
        """Return True iff ``with_rank_pin(rank)`` returns an independent rank-pinned executor."""
        return False

    def with_rank_pin(self, rank: int) -> SdkRefineBackend:
        """Return a rank-pinned backend bound strictly to CUDA device ``rank``."""
        raise UnsupportedError(f"{type(self).__name__} does not implement with_rank_pin({rank})")


def _callable_accepts_two_positional(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_count += 1
    return pos_count >= 2


def _callable_accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _is_valid_refine_backend(backend: Any) -> bool:
    if backend is None:
        return False
    if isinstance(backend, SdkRefineBackend):
        return True
    return all(
        callable(getattr(backend, attr, None))
        for attr in ("align_canvas", "encode_crops", "sample_crops", "decode_crops")
    )


def _get_backend_temporal_chunk_spec(backend: Any) -> tuple[int, int, int]:
    fn = getattr(backend, "temporal_chunk_spec", None)
    if callable(fn):
        return _validate_temporal_chunk_spec(fn())
    return (1, 1, 1)


def _validate_spatial_compression(ratio: Any) -> int:
    if isinstance(ratio, bool) or not isinstance(ratio, int) or ratio < 1 or ratio > 64:
        raise ValueError(f"spatial_compression must be an integer in [1, 64], got {ratio!r}")
    return int(ratio)


def _get_backend_spatial_compression(backend: Any) -> int:
    fn = getattr(backend, "spatial_compression", None)
    if callable(fn):
        return _validate_spatial_compression(fn())
    if isinstance(fn, int) and not isinstance(fn, bool):
        return _validate_spatial_compression(fn)
    return DEFAULT_SPATIAL_COMPRESSION


def _get_backend_parallel_devices(backend: Any) -> tuple[int, ...]:
    fn = getattr(backend, "parallel_devices", None)
    raw = fn() if callable(fn) else fn
    if raw is None:
        return (0,)
    parsed = _validate_parallel_devices(raw)
    return (0,) if parsed is None else parsed


def _get_backend_parallel_strategy(backend: Any) -> str:
    fn = getattr(backend, "parallel_strategy", None)
    raw = fn() if callable(fn) else fn
    if raw is None:
        return "auto"
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"backend.parallel_strategy must return a non-empty string, got {raw!r}")
    return raw.strip()


def _backend_supports_rank_local(backend: Any) -> bool:
    fn = getattr(backend, "supports_rank_local", None)
    if callable(fn):
        return bool(fn())
    return False


def _pin_backend_rank(backend: Any, rank: int) -> Any:
    rank_i = _validate_int_range(rank, "rank", 0, _MAX_FRAME_DIM)
    fn = getattr(backend, "with_rank_pin", None)
    if not callable(fn):
        raise UnsupportedError(f"{type(backend).__name__} does not implement with_rank_pin")
    pinned = fn(rank_i)
    if not _is_valid_refine_backend(pinned):
        raise TypeError(f"with_rank_pin({rank_i}) must return a valid SdkRefineBackend, got {type(pinned).__name__}")
    return pinned


def _call_backend_sample(
    backend: Any,
    latent: Any,
    *,
    steps: int,
    denoise: float,
    seed: int,
    cfg: float,
    anchor_crop: np.ndarray | None = None,
    latent_frame_offset: int = 0,
    refine_mode: str = "refine",
    sample_sigmas: np.ndarray | None = None,
    repaint_mask: np.ndarray | None = None,
    region_rects_norm: np.ndarray | None = None,
) -> Any:
    sample_fn = backend.sample_crops
    kw: dict[str, Any] = {
        "steps": int(steps),
        "denoise": float(denoise),
        "seed": int(seed),
        "cfg": float(cfg),
    }
    if isinstance(backend, CallbackRefineBackend):
        kw["anchor_crop"] = anchor_crop
        kw["latent_frame_offset"] = int(latent_frame_offset)
        for opt_k, opt_v in (
            ("refine_mode", str(refine_mode)),
            ("sample_sigmas", sample_sigmas),
            ("repaint_mask", repaint_mask),
            ("region_rects_norm", region_rects_norm),
        ):
            if getattr(backend, f"_sample_takes_{opt_k}", False):
                kw[opt_k] = opt_v
        return sample_fn(latent, **kw)
    for opt_k, opt_v in (
        ("anchor_crop", anchor_crop),
        ("latent_frame_offset", int(latent_frame_offset)),
        ("refine_mode", str(refine_mode)),
        ("sample_sigmas", sample_sigmas),
        ("repaint_mask", repaint_mask),
        ("region_rects_norm", region_rects_norm),
    ):
        if _callable_accepts_kwarg(sample_fn, opt_k):
            kw[opt_k] = opt_v
    return sample_fn(latent, **kw)


class CallbackRefineBackend:
    """Lightweight factory wrapping model-family callbacks as an ``SdkRefineBackend``."""

    def __init__(
        self,
        *,
        align_canvas: Callable[[int, int], tuple[int, int, int]],
        encode_crops: Callable[[np.ndarray], Any],
        sample_crops: Callable[..., Any],
        decode_crops: Callable[..., np.ndarray],
        temporal_chunk_spec: Callable[[], tuple[int, int, int]] | tuple[int, int, int] | None = None,
        spatial_compression: Callable[[], int] | int | None = None,
        clear_anchor_cache: Callable[[], None] | None = None,
        parallel_devices: Sequence[int] | None = None,
        parallel_strategy: str = "auto",
        supports_rank_local: bool | None = None,
        with_rank_pin: Callable[[int], Any] | None = None,
        name: str = "callback",
    ) -> None:
        for label, fn in (
            ("align_canvas", align_canvas),
            ("encode_crops", encode_crops),
            ("sample_crops", sample_crops),
            ("decode_crops", decode_crops),
        ):
            if not callable(fn):
                raise TypeError(f"CallbackRefineBackend.{label} must be callable, got {type(fn).__name__}")
        if clear_anchor_cache is not None and not callable(clear_anchor_cache):
            raise TypeError(
                f"CallbackRefineBackend.clear_anchor_cache must be callable or None, got {type(clear_anchor_cache).__name__}"
            )
        if with_rank_pin is not None and not callable(with_rank_pin):
            raise TypeError(
                f"CallbackRefineBackend.with_rank_pin must be callable or None, got {type(with_rank_pin).__name__}"
            )
        devices_norm = _validate_parallel_devices(parallel_devices)
        self._parallel_devices: tuple[int, ...] = (0,) if devices_norm is None else devices_norm
        if not isinstance(parallel_strategy, str) or not parallel_strategy.strip():
            raise ValueError(f"parallel_strategy must be a non-empty string, got {parallel_strategy!r}")
        self._parallel_strategy: str = parallel_strategy.strip()
        self._with_rank_pin_fn = with_rank_pin
        if supports_rank_local is None:
            self._supports_rank_local = with_rank_pin is not None
        else:
            self._supports_rank_local = _validate_bool(supports_rank_local, "supports_rank_local")
        if self._supports_rank_local and with_rank_pin is None:
            raise ValueError("CallbackRefineBackend requires with_rank_pin when supports_rank_local=True")
        if temporal_chunk_spec is None:
            self._temporal_spec_fn: Callable[[], tuple[int, int, int]] = lambda: (1, 1, 1)
        elif callable(temporal_chunk_spec):
            self._temporal_spec_fn = temporal_chunk_spec
        else:
            fixed_spec = _validate_temporal_chunk_spec(temporal_chunk_spec)
            self._temporal_spec_fn = lambda _s=fixed_spec: _s  # type: ignore[misc]
        if spatial_compression is None:
            self._spatial_compression_fn: Callable[[], int] = lambda: DEFAULT_SPATIAL_COMPRESSION
        elif callable(spatial_compression):
            self._spatial_compression_fn = spatial_compression
        else:
            fixed_sc = _validate_spatial_compression(spatial_compression)
            self._spatial_compression_fn = lambda _r=fixed_sc: _r  # type: ignore[misc]
        self._align_fn = align_canvas
        self._encode_fn = encode_crops
        self._sample_fn = sample_crops
        self._decode_fn = decode_crops
        self._clear_anchor_cache_fn = clear_anchor_cache
        self._decode_takes_num_frames = _callable_accepts_two_positional(decode_crops)
        self._sample_takes_anchor_crop = _callable_accepts_kwarg(sample_crops, "anchor_crop")
        self._sample_takes_latent_frame_offset = _callable_accepts_kwarg(sample_crops, "latent_frame_offset")
        self._sample_takes_refine_mode = _callable_accepts_kwarg(sample_crops, "refine_mode")
        self._sample_takes_sample_sigmas = _callable_accepts_kwarg(sample_crops, "sample_sigmas")
        self._sample_takes_repaint_mask = _callable_accepts_kwarg(sample_crops, "repaint_mask")
        self._sample_takes_region_rects_norm = _callable_accepts_kwarg(sample_crops, "region_rects_norm")
        self.name = str(name)

    def clear_anchor_cache(self) -> None:
        if self._clear_anchor_cache_fn is not None:
            self._clear_anchor_cache_fn()

    def align_canvas(self, canvas_size: int, num_frames: int) -> tuple[int, int, int]:
        h_c, w_c, pad_n = self._align_fn(int(canvas_size), int(num_frames))
        return (int(h_c), int(w_c), int(pad_n))

    def temporal_chunk_spec(self) -> tuple[int, int, int]:
        return _validate_temporal_chunk_spec(self._temporal_spec_fn())

    def spatial_compression(self) -> int:
        return _validate_spatial_compression(self._spatial_compression_fn())

    def parallel_devices(self) -> tuple[int, ...]:
        return self._parallel_devices

    def parallel_strategy(self) -> str:
        return self._parallel_strategy

    def supports_rank_local(self) -> bool:
        return self._supports_rank_local

    def with_rank_pin(self, rank: int) -> Any:
        rank_i = _validate_int_range(rank, "rank", 0, _MAX_FRAME_DIM)
        if not self._supports_rank_local or self._with_rank_pin_fn is None:
            raise UnsupportedError(f"CallbackRefineBackend {self.name!r} does not support rank pinning")
        pinned = self._with_rank_pin_fn(rank_i)
        if not _is_valid_refine_backend(pinned):
            raise TypeError(
                f"with_rank_pin({rank_i}) must return a valid SdkRefineBackend, got {type(pinned).__name__}"
            )
        return pinned

    def encode_crops(self, crops_nhwc_f32: np.ndarray) -> Any:
        return self._encode_fn(crops_nhwc_f32)

    def sample_crops(
        self,
        latent: Any,
        *,
        steps: int,
        denoise: float,
        seed: int,
        cfg: float,
        anchor_crop: np.ndarray | None = None,
        latent_frame_offset: int = 0,
        refine_mode: str = "auto",
        sample_sigmas: np.ndarray | None = None,
        repaint_mask: np.ndarray | None = None,
        region_rects_norm: np.ndarray | None = None,
    ) -> Any:
        kw: dict[str, Any] = {
            "steps": int(steps),
            "denoise": float(denoise),
            "seed": int(seed),
            "cfg": float(cfg),
        }
        if self._sample_takes_anchor_crop:
            kw["anchor_crop"] = anchor_crop
        if self._sample_takes_latent_frame_offset:
            kw["latent_frame_offset"] = int(latent_frame_offset)
        if self._sample_takes_refine_mode:
            kw["refine_mode"] = str(refine_mode)
        if self._sample_takes_sample_sigmas:
            kw["sample_sigmas"] = sample_sigmas
        if self._sample_takes_repaint_mask:
            kw["repaint_mask"] = repaint_mask
        if self._sample_takes_region_rects_norm:
            kw["region_rects_norm"] = region_rects_norm
        return self._sample_fn(latent, **kw)

    def decode_crops(self, refined_latent: Any, num_frames: int | None = None) -> np.ndarray:
        if self._decode_takes_num_frames and num_frames is not None:
            return self._decode_fn(refined_latent, int(num_frames))
        return self._decode_fn(refined_latent)


# ── Detector Path Validation & Multi-Backend Pluggable ONNX/.pt Runtime ──────

_DETECTOR_CACHE: OrderedDict[tuple[str, int, int, str], Any] = OrderedDict()
_DETECTOR_CACHE_LOCK = threading.Lock()
_MAX_DETECTOR_CACHE_ENTRIES: int = 4


def clear_detector_cache() -> None:
    """Release all cached detector runtime sessions."""
    with _DETECTOR_CACHE_LOCK:
        _DETECTOR_CACHE.clear()


def validate_detector_path(
    detector: str | os.PathLike[str] | None,
    *,
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
) -> tuple[str, str]:
    """Validate local detector weight path fail-closed (no auto-download, 512 MiB ONNX cap).

    Returns ``(real_path, extension)`` where ``extension`` is ``".onnx"`` or ``".pt"``.
    """
    if detector is None:
        raise FileNotFoundError(
            "No face detector model path configured. Download a local ONNX face detector "
            f"(recommended: {DEFAULT_DETECTOR_FILENAME}) and pass `FaceDetectConfig(detector=...)`."
        )
    if not isinstance(detector, str | os.PathLike):
        raise ValueError(f"detector must be a path string or PathLike, got {type(detector).__name__}")
    raw = os.fspath(detector)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("detector path must be a non-empty string")
    if "\x00" in raw:
        raise ValueError("detector path must not contain NUL bytes")

    expanded = os.path.expanduser(raw)
    if os.path.islink(expanded) and not os.path.exists(expanded):
        raise ValueError(f"detector path is a broken symlink: {raw!r}")

    real_path = os.path.realpath(expanded)
    if allowed_roots is not None:
        roots = [os.path.realpath(os.path.expanduser(os.fspath(r))) for r in allowed_roots]
        inside_any = False
        for root in roots:
            try:
                if os.path.commonpath([root, real_path]) == root and real_path != root:
                    inside_any = True
                    break
            except ValueError:
                continue
        if not inside_any:
            raise ValueError(f"detector path {raw!r} resolves outside allowed roots")

    if not os.path.exists(real_path):
        raise FileNotFoundError(
            f"Detector weight file not found: {raw!r}. Place a local .onnx detector "
            f"(e.g. {DEFAULT_DETECTOR_FILENAME}) on disk; automatic downloading is disabled."
        )
    try:
        st = os.stat(real_path)
    except OSError as exc:
        raise ValueError(f"Cannot stat detector file {raw!r}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"detector path is not a regular file: {raw!r}")

    ext = os.path.splitext(real_path)[1].lower()
    if ext not in SUPPORTED_DETECTOR_EXTENSIONS:
        raise ValueError(
            f"Unsupported detector extension {ext!r} for {raw!r}; expected one of {SUPPORTED_DETECTOR_EXTENSIONS}."
        )
    if ext == ".onnx":
        if st.st_size <= 0 or st.st_size > MAX_ONNX_MODEL_BYTES:
            raise ValueError(
                f"ONNX detector file size {st.st_size} bytes is outside allowed range "
                f"(1..{MAX_ONNX_MODEL_BYTES} bytes) for {raw!r}."
            )
    return real_path, ext


def _is_scrfd_filename(path: str) -> bool:
    low = os.path.basename(path).lower()
    return any(tok in low for tok in ("scrfd", "bnkps", "det_2.5g", "det_10g", "det_500m", "2.5g_", "10g_"))


def _infer_onnx_family(path: str, outputs: Sequence[Any]) -> str:
    low = os.path.basename(path).lower()
    if "yunet" in low:
        return "onnx_yunet"
    if _is_scrfd_filename(path):
        return "onnx_scrfd"
    if "yolo" in low:
        return "onnx_yolo"
    n_out = len(outputs)
    if n_out == 12:
        return "onnx_yunet"
    if n_out in (6, 9, 10, 15):
        return "onnx_scrfd"
    if n_out == 1:
        shape = getattr(outputs[0], "shape", ())
        if len(shape) == 2 and shape[-1] == 15:
            return "onnx_yunet"
        return "onnx_yolo"
    raise ValueError(
        f"Malformed ONNX detector output: unrecognized output count {n_out} for {os.path.basename(path)!r}"
    )


def _nms_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = _DEFAULT_NMS_IOU,
) -> list[int]:
    np = _require_numpy()
    if boxes.shape[0] == 0:
        return []
    order = np.argsort(-scores, kind="mergesort")
    x0 = boxes[:, 0]
    y0 = boxes[:, 1]
    x1 = boxes[:, 2]
    y1 = boxes[:, 3]
    areas = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(x0[idx], x0[rest])
        yy0 = np.maximum(y0[idx], y0[rest])
        xx1 = np.minimum(x1[idx], x1[rest])
        yy1 = np.minimum(y1[idx], y1[rest])
        inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
        denom = np.maximum(areas[idx] + areas[rest] - inter, 1e-12)
        iou = inter / denom
        order = rest[iou <= iou_thresh]
    return keep


def _resize_letterbox_rgb(
    frame_rgb_f32: np.ndarray,
    dst_h: int,
    dst_w: int,
) -> tuple[np.ndarray, float, float, float]:
    """Pure-numpy bilinear resize + bottom-right letterbox returning ``(canvas, scale, pad_x, pad_y)``."""
    np = _require_numpy()
    src_h, src_w = int(frame_rgb_f32.shape[0]), int(frame_rgb_f32.shape[1])
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    new_w = max(1, min(dst_w, int(round(src_w * scale))))
    new_h = max(1, min(dst_h, int(round(src_h * scale))))

    ys = np.linspace(0.0, max(0, src_h - 1), new_h, dtype=np.float32)
    xs = np.linspace(0.0, max(0, src_w - 1), new_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    top = frame_rgb_f32[y0[:, None], x0[None, :]] * (1.0 - wx) + frame_rgb_f32[y0[:, None], x1[None, :]] * wx
    bot = frame_rgb_f32[y1[:, None], x0[None, :]] * (1.0 - wx) + frame_rgb_f32[y1[:, None], x1[None, :]] * wx
    resized = top * (1.0 - wy) + bot * wy

    canvas = np.zeros((dst_h, dst_w, 3), dtype=np.float32)
    canvas[:new_h, :new_w] = resized
    return canvas, float(scale), 0.0, 0.0


def _validate_onnx_array(arr: Any, name: str) -> np.ndarray:
    np = _require_numpy()
    if not isinstance(arr, np.ndarray):
        try:
            arr = np.asarray(arr)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Malformed ONNX detector output {name}: cannot convert to ndarray") from exc
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"Malformed ONNX detector output {name}: expected floating dtype, got {arr.dtype}")
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if not bool(np.isfinite(arr_f32).all()):
        raise ValueError(f"Malformed ONNX detector output {name}: contains NaN or Inf values")
    return arr_f32


def _is_plausible_face_kpts(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    kpts: Sequence[float] | None,
) -> bool:
    """Scale-invariant 5-point face anatomy check rejecting back-of-head/inverted/collapsed/OOB false positives.

    Uses relative-to-bbox ratios (no fixed pixel eye floor) so valid 20-35px far-shot faces are preserved.
    """
    if kpts is None:
        return True
    bw = float(x1) - float(x0)
    bh = float(y1) - float(y0)
    if not (math.isfinite(bw) and math.isfinite(bh) and bw > 0.0 and bh > 0.0):
        return False
    try:
        pts = tuple(float(v) for v in kpts)
    except (TypeError, ValueError):
        return False
    if len(pts) != 10 or not all(math.isfinite(v) for v in pts):
        return False

    margin = 0.30
    xmin = float(x0) - margin * bw
    xmax = float(x1) + margin * bw
    ymin = float(y0) - margin * bh
    ymax = float(y1) + margin * bh
    for idx in range(0, 10, 2):
        px, py = pts[idx], pts[idx + 1]
        if px < xmin or px > xmax or py < ymin or py > ymax:
            return False

    le_x, le_y, re_x, re_y, _nose_x, nose_y, lm_x, lm_y, rm_x, rm_y = pts
    if re_x <= le_x:
        return False
    d_eye = math.hypot(re_x - le_x, re_y - le_y)
    if d_eye < 0.12 * bw:
        return False
    if abs(math.degrees(math.atan2(re_y - le_y, re_x - le_x))) > 65.0:
        return False

    eye_x = 0.5 * (le_x + re_x)
    eye_y = 0.5 * (le_y + re_y)
    mouth_x = 0.5 * (lm_x + rm_x)
    mouth_y = 0.5 * (lm_y + rm_y)
    if mouth_y <= eye_y + 0.10 * bh:
        return False
    if nose_y < eye_y - 0.05 * bh or nose_y > mouth_y + 0.05 * bh:
        return False
    if math.hypot(mouth_x - eye_x, mouth_y - eye_y) < 0.15 * bh:
        return False
    return True


def _sanitize_five_point_kpts(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    kpts: Sequence[float] | None,
) -> tuple[float, ...] | None:
    """Validate 5-point facial landmarks (le, re, nose, lm, rm); strip malformed points while keeping bbox."""
    if kpts is None:
        return None
    bw = float(x1) - float(x0)
    bh = float(y1) - float(y0)
    if not (math.isfinite(bw) and math.isfinite(bh) and bw > 0.0 and bh > 0.0):
        return None
    try:
        pts = tuple(float(v) for v in kpts)
    except (TypeError, ValueError):
        return None
    if len(pts) != 10 or not all(math.isfinite(v) for v in pts):
        return None

    xmin = float(x0) - KPTS_BBOX_MARGIN * bw
    xmax = float(x1) + KPTS_BBOX_MARGIN * bw
    ymin = float(y0) - KPTS_BBOX_MARGIN * bh
    ymax = float(y1) + KPTS_BBOX_MARGIN * bh
    for idx in range(0, 10, 2):
        px, py = pts[idx], pts[idx + 1]
        if px < xmin or px > xmax or py < ymin or py > ymax:
            return None

    le_x, le_y, re_x, re_y, nose_x, nose_y, lm_x, lm_y, rm_x, rm_y = pts
    _ = nose_x, lm_x, rm_x
    if re_x <= le_x:
        return None
    d_eye = math.hypot(re_x - le_x, re_y - le_y)
    if d_eye < max(KPTS_MIN_EYE_PX, KPTS_MIN_EYE_RATIO * bw):
        return None
    eye_y = 0.5 * (le_y + re_y)
    mouth_y = 0.5 * (lm_y + rm_y)
    if not (eye_y < nose_y < mouth_y):
        return None
    return pts


def _angle_diff_deg(a_deg: float, b_deg: float) -> float:
    return ((float(a_deg) - float(b_deg) + 180.0) % 360.0) - 180.0


def _filter_roll_spikes_per_shot(
    detections: Sequence[RegionDetection],
    *,
    spike_deg: float = KPTS_ROLL_SPIKE_DEG,
) -> list[RegionDetection]:
    """Strip isolated single-frame roll spikes (> ``spike_deg``) per spatial track cluster while keeping bboxes."""
    if len(detections) < 3:
        return list(detections)

    out = list(detections)
    # Cluster detections within a single shot by approximate spatial proximity.
    clusters: list[list[int]] = []
    for det_idx, det in enumerate(out):
        cx = 0.5 * (det.x0 + det.x1)
        cy = 0.5 * (det.y0 + det.y1)
        placed = False
        for cl in clusters:
            ref = out[cl[0]]
            rcx = 0.5 * (ref.x0 + ref.x1)
            rcy = 0.5 * (ref.y0 + ref.y1)
            tol = max(40.0, 0.6 * max(ref.x1 - ref.x0, ref.y1 - ref.y0))
            if math.hypot(cx - rcx, cy - rcy) <= tol:
                cl.append(det_idx)
                placed = True
                break
        if not placed:
            clusters.append([det_idx])

    for cl in clusters:
        kpt_obs: list[tuple[int, int, float]] = []
        for det_idx in cl:
            d = out[det_idx]
            if d.kpts is not None:
                roll_deg = math.degrees(math.atan2(d.kpts[3] - d.kpts[1], d.kpts[2] - d.kpts[0]))
                kpt_obs.append((det_idx, d.frame_index, roll_deg))
        kpt_obs.sort(key=lambda item: item[1])
        m = len(kpt_obs)
        if m < 3:
            continue
        strip_indices: list[int] = []
        for i in range(m):
            det_idx, _fidx, r_cur = kpt_obs[i]
            if 0 < i < m - 1:
                r_prev = kpt_obs[i - 1][2]
                r_next = kpt_obs[i + 1][2]
                if (
                    abs(_angle_diff_deg(r_cur, r_prev)) > spike_deg
                    and abs(_angle_diff_deg(r_cur, r_next)) > spike_deg
                ):
                    strip_indices.append(det_idx)
            elif i == 0:
                r1, r2 = kpt_obs[1][2], kpt_obs[2][2]
                if (
                    abs(_angle_diff_deg(r1, r2)) <= spike_deg
                    and abs(_angle_diff_deg(r_cur, r1)) > spike_deg
                    and abs(_angle_diff_deg(r_cur, r2)) > spike_deg
                ):
                    strip_indices.append(det_idx)
            else:
                r1, r2 = kpt_obs[m - 2][2], kpt_obs[m - 3][2]
                if (
                    abs(_angle_diff_deg(r1, r2)) <= spike_deg
                    and abs(_angle_diff_deg(r_cur, r1)) > spike_deg
                    and abs(_angle_diff_deg(r_cur, r2)) > spike_deg
                ):
                    strip_indices.append(det_idx)
        for det_idx in strip_indices:
            d = out[det_idx]
            out[det_idx] = RegionDetection(
                x0=d.x0,
                y0=d.y0,
                x1=d.x1,
                y1=d.y1,
                confidence=d.confidence,
                frame_index=d.frame_index,
                kpts=None,
            )
    return out


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch") and hasattr(obj, "detach")


def _compute_quad_soft_histograms_cpu(thumb: np.ndarray) -> np.ndarray:
    """Vectorized single-pass CPU soft 16-bin 2x2-quadrant RGB histogram (``[N, Q, 3, 16]`` FP32)."""
    np = _require_numpy()
    num_frames, th, tw, _ = (int(d) for d in thumb.shape)
    if th >= 2 and tw >= 2:
        mh, mw = th // 2, tw // 2
        y_hi = (np.arange(th, dtype=np.int64) >= mh).astype(np.int64)
        x_hi = (np.arange(tw, dtype=np.int64) >= mw).astype(np.int64)
        q_map = y_hi[:, None] * 2 + x_hi[None, :]
        n_quads = 4
        q_counts = np.array(
            [mh * mw, mh * (tw - mw), (th - mh) * mw, (th - mh) * (tw - mw)],
            dtype=np.float64,
        )
    else:
        q_map = np.zeros((th, tw), dtype=np.int64)
        n_quads = 1
        q_counts = np.array([max(th * tw, 1)], dtype=np.float64)
    inv_qpix = (1.0 / np.maximum(q_counts, 1.0)).reshape(1, n_quads, 1, 1)

    pos = thumb * 15.0
    lo = np.minimum(np.floor(pos).astype(np.int64), 14)
    hi = lo + 1
    w_hi = (pos - lo.astype(np.float32)).astype(np.float64, copy=False)
    w_lo = 1.0 - w_hi

    t_off = np.arange(num_frames, dtype=np.int64).reshape(num_frames, 1, 1, 1) * (n_quads * 48)
    q_off = q_map.reshape(1, th, tw, 1) * 48
    c_off = np.arange(3, dtype=np.int64).reshape(1, 1, 1, 3) * 16
    base = t_off + q_off + c_off
    total_bins = num_frames * n_quads * 48
    flat_lo = np.bincount((base + lo).ravel(), weights=w_lo.ravel(), minlength=total_bins)
    flat_hi = np.bincount((base + hi).ravel(), weights=w_hi.ravel(), minlength=total_bins)
    return np.ascontiguousarray(
        ((flat_lo + flat_hi).reshape(num_frames, n_quads, 3, 16) * inv_qpix).astype(np.float32),
        dtype=np.float32,
    )


def _compute_quad_soft_histograms_torch(thumb_t: Any) -> np.ndarray:
    """Single-pass ``torch.scatter_add_`` soft 16-bin 2x2-quadrant RGB histogram (``[N, Q, 3, 16]`` FP32)."""
    np = _require_numpy()
    import torch  # noqa: PLC0415

    dev = thumb_t.device
    num_frames, th, tw, _ = (int(d) for d in thumb_t.shape)
    if th >= 2 and tw >= 2:
        mh, mw = th // 2, tw // 2
        y_hi = (torch.arange(th, device=dev, dtype=torch.int64) >= mh).to(dtype=torch.int64)
        x_hi = (torch.arange(tw, device=dev, dtype=torch.int64) >= mw).to(dtype=torch.int64)
        q_map = y_hi[:, None] * 2 + x_hi[None, :]
        n_quads = 4
        q_counts = torch.tensor(
            [mh * mw, mh * (tw - mw), (th - mh) * mw, (th - mh) * (tw - mw)],
            dtype=torch.float32,
            device=dev,
        )
    else:
        q_map = torch.zeros((th, tw), device=dev, dtype=torch.int64)
        n_quads = 1
        q_counts = torch.tensor([float(max(th * tw, 1))], dtype=torch.float32, device=dev)
    inv_qpix = (1.0 / q_counts.clamp(min=1.0)).view(1, n_quads, 1, 1)

    pos = thumb_t * 15.0
    lo = torch.floor(pos).to(dtype=torch.int64).clamp(max=14)
    hi = lo + 1
    w_hi = pos - lo.to(dtype=torch.float32)
    w_lo = 1.0 - w_hi

    t_off = torch.arange(num_frames, device=dev, dtype=torch.int64).view(num_frames, 1, 1, 1) * (n_quads * 48)
    q_off = q_map.view(1, th, tw, 1) * 48
    c_off = torch.arange(3, device=dev, dtype=torch.int64).view(1, 1, 1, 3) * 16
    base = t_off + q_off + c_off
    total_bins = num_frames * n_quads * 48
    flat = torch.zeros((total_bins,), dtype=torch.float32, device=dev)
    flat.scatter_add_(0, (base + lo).reshape(-1), w_lo.reshape(-1))
    flat.scatter_add_(0, (base + hi).reshape(-1), w_hi.reshape(-1))
    hists_t = flat.view(num_frames, n_quads, 3, 16) * inv_qpix
    return np.ascontiguousarray(hists_t.cpu().numpy(), dtype=np.float32)


def _detect_shot_cuts(
    frames_rgb_f32: Any,
    *,
    hist_thresh: float = SHOT_CUT_HIST_THRESH,
    pixel_thresh: float = SHOT_CUT_PIXEL_THRESH,
    hist_pure_thresh: float = SHOT_CUT_HIST_PURE_THRESH,
    mad_k: float = SHOT_CUT_MAD_K,
    min_shot_frames: int = SHOT_CUT_MIN_FRAMES,
) -> list[tuple[int, int]]:
    """O(N) 2x2-grid soft 16-bin RGB histogram + pixel L1 (lag-1 & lag-2) hard/blended cut detector.

    When given a ``torch.Tensor`` (CPU or CUDA), downsamples directly on the source device to
    ``<= ~64px`` short-side before transferring to CPU NumPy (avoids copying multi-GB full videos).
    Computes soft quadrant histograms in a single vectorized pass (GPU ``scatter_add_`` when CUDA
    has ``>= 256 MiB`` free, otherwise CPU flattened ``np.bincount``).
    """
    np = _require_numpy()
    num_frames, height, width, _ = (int(d) for d in frames_rgb_f32.shape)
    if num_frames < 2 * min_shot_frames:
        return [(0, int(num_frames))]

    pre_stride = 2 if (height >= 256 and width >= 256) else 1
    work_h = (height + pre_stride - 1) // pre_stride
    work_w = (width + pre_stride - 1) // pre_stride
    step = max(1, min(work_h, work_w) // 64)
    total_step = pre_stride * step

    free_vram = _get_free_vram_bytes()
    gpu_shotcut_ok = free_vram is not None and free_vram >= _GPU_SHOTCUT_MIN_FREE_VRAM_BYTES
    hists: np.ndarray | None = None

    if _is_torch_tensor(frames_rgb_f32):
        import torch  # noqa: PLC0415

        sub = frames_rgb_f32[:, ::total_step, ::total_step, :3].detach()
        if sub.dtype == torch.uint8:
            sub_f32 = sub.to(dtype=torch.float32) * (1.0 / 255.0)
        else:
            sub_f32 = sub.to(dtype=torch.float32)
        if sub_f32.is_cuda and gpu_shotcut_ok:
            if not bool(torch.isfinite(sub_f32).all().item()):
                raise ValueError("frames contains NaN or Inf values")
            thumb_t = sub_f32.clamp(0.0, 1.0)
            try:
                hists = _compute_quad_soft_histograms_torch(thumb_t)
            except Exception:  # noqa: BLE001
                hists = None
            thumb = np.ascontiguousarray(thumb_t.cpu().numpy(), dtype=np.float32)
        else:
            thumb_raw = np.ascontiguousarray(sub_f32.cpu().numpy(), dtype=np.float32)
            if not bool(np.isfinite(thumb_raw).all()):
                raise ValueError("frames contains NaN or Inf values")
            thumb = np.clip(thumb_raw, 0.0, 1.0)
    else:
        work = frames_rgb_f32[:, ::pre_stride, ::pre_stride, :3]
        thumb = np.clip(work[:, ::step, ::step, :3], 0.0, 1.0).astype(np.float32, copy=False)

    if hists is None:
        if gpu_shotcut_ok:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                try:
                    cuda_mod = getattr(torch_mod, "cuda", None)
                    if cuda_mod is not None and cuda_mod.is_available():
                        thumb_gpu = torch_mod.from_numpy(np.ascontiguousarray(thumb, dtype=np.float32)).to(device="cuda")
                        hists = _compute_quad_soft_histograms_torch(thumb_gpu)
                except Exception:  # noqa: BLE001
                    hists = None
        if hists is None:
            hists = _compute_quad_soft_histograms_cpu(thumb)

    hist_w = 0.55
    pix_w = 0.45
    lag2_scale = 0.92
    d_hist_1 = np.zeros((num_frames,), dtype=np.float64)
    d_pix_1 = np.zeros((num_frames,), dtype=np.float64)
    d_hist_1[1:] = 0.5 * np.mean(np.sum(np.abs(hists[1:] - hists[:-1]), axis=-1), axis=(1, 2))
    d_pix_1[1:] = np.mean(np.abs(thumb[1:] - thumb[:-1]), axis=(1, 2, 3))
    score_1 = hist_w * d_hist_1 + pix_w * d_pix_1

    d_hist_2 = np.zeros((num_frames,), dtype=np.float64)
    d_pix_2 = np.zeros((num_frames,), dtype=np.float64)
    if num_frames >= 3:
        d_hist_2[2:] = 0.5 * np.mean(np.sum(np.abs(hists[2:] - hists[:-2]), axis=-1), axis=(1, 2))
        d_pix_2[2:] = np.mean(np.abs(thumb[2:] - thumb[:-2]), axis=(1, 2, 3))
    score_2 = lag2_scale * (hist_w * d_hist_2 + pix_w * d_pix_2)
    d_hist_2_scaled = lag2_scale * d_hist_2

    score = np.maximum(score_1, score_2)
    d_hist = np.maximum(d_hist_1, d_hist_2_scaled)

    scores = score[1:]
    med = float(np.median(scores))
    mad = 1.4826 * float(np.median(np.abs(scores - med)))
    base_thresh = hist_w * float(hist_thresh) + pix_w * float(pixel_thresh)
    t_eff = max(base_thresh, med + float(mad_k) * max(mad, SHOT_CUT_MAD_FLOOR))
    pure_thresh = float(hist_pure_thresh)

    def _pair_diff(t_a: int, t_b: int) -> tuple[float, float]:
        dh = float(0.5 * np.mean(np.sum(np.abs(hists[t_b] - hists[t_a]), axis=-1)))
        dp = float(np.mean(np.abs(thumb[t_b] - thumb[t_a])))
        return dh, hist_w * dh + pix_w * dp

    # Reject transient 1..2-frame flashes; lag-2 blended-cut candidates check strictly outside transition frame (t - 1).
    flash_return_scale = 0.75
    flash_score_cap = flash_return_scale * t_eff
    flash_hist_cap = flash_return_scale * pure_thresh
    lag1_flash_pairs = ((-1, 1), (-1, 2), (-2, 1), (-2, 0), (-3, 0), (-2, 2), (-3, 3))
    lag2_flash_pairs = ((-2, 1), (-2, 2), (-3, 0), (-3, 1), (-3, 2), (-4, 0), (-3, 3))

    candidates: list[int] = []
    for t in range(min_shot_frames, num_frames - min_shot_frames + 1):
        hit_lag1 = (float(score_1[t]) >= t_eff) or (float(d_hist_1[t]) >= pure_thresh)
        hit_lag2 = (float(score_2[t]) >= t_eff) or (float(d_hist_2_scaled[t]) >= pure_thresh)
        if not (hit_lag1 or hit_lag2):
            continue
        guard_pairs = lag1_flash_pairs if hit_lag1 else lag2_flash_pairs
        is_flash = False
        for a_off, b_off in guard_pairs:
            a_idx = t + a_off
            b_idx = t + b_off
            if 0 <= a_idx < num_frames and 0 <= b_idx < num_frames:
                rh, rs = _pair_diff(a_idx, b_idx)
                if rs < flash_score_cap and rh < flash_hist_cap:
                    is_flash = True
                    break
        if not is_flash:
            candidates.append(t)

    if not candidates:
        return [(0, int(num_frames))]

    candidates.sort(key=lambda t: (-float(score[t]), -float(d_hist[t]), t))
    selected: list[int] = []
    for t in candidates:
        if all(abs(t - c) >= min_shot_frames for c in selected):
            selected.append(t)
    selected.sort()

    segments: list[tuple[int, int]] = []
    prev = 0
    for cut in selected:
        segments.append((prev, cut))
        prev = cut
    segments.append((prev, int(num_frames)))
    return segments


def _finalize_decoded_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    kpts: np.ndarray | None,
    *,
    confidence: float,
    scale: float,
    pad_x: float,
    pad_y: float,
    src_w: int,
    src_h: int,
    frame_index: int,
    reject_implausible_kpts: bool = False,
) -> list[RegionDetection]:
    np = _require_numpy()
    if boxes.size == 0:
        return []
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Malformed ONNX detector output: decoded boxes must be [M, 4], got {boxes.shape}")
    if scores.ndim != 1 or scores.shape[0] != boxes.shape[0]:
        raise ValueError(f"Malformed ONNX detector output: scores shape {scores.shape} != boxes {boxes.shape[0]}")
    if kpts is not None and (kpts.ndim != 2 or kpts.shape != (boxes.shape[0], 10)):
        raise ValueError(f"Malformed ONNX detector output: kpts shape {kpts.shape} != {(boxes.shape[0], 10)}")

    keep_conf = scores >= float(confidence)
    if not bool(np.any(keep_conf)):
        return []
    b_sel = boxes[keep_conf].copy()
    s_sel = np.clip(scores[keep_conf], 0.0, 1.0)
    k_sel = kpts[keep_conf].copy() if kpts is not None else None

    if bool(np.any(b_sel[:, 2] < b_sel[:, 0]) or np.any(b_sel[:, 3] < b_sel[:, 1])):
        raise ValueError("Malformed ONNX detector output: negative box width or height detected")

    # Map back from detector letterbox space to source pixel space
    inv_scale = 1.0 / max(float(scale), 1e-12)
    b_sel[:, 0::2] = (b_sel[:, 0::2] - pad_x) * inv_scale
    b_sel[:, 1::2] = (b_sel[:, 1::2] - pad_y) * inv_scale
    if k_sel is not None:
        k_sel[:, 0::2] = (k_sel[:, 0::2] - pad_x) * inv_scale
        k_sel[:, 1::2] = (k_sel[:, 1::2] - pad_y) * inv_scale

    keep_idx = _nms_numpy(b_sel, s_sel, _DEFAULT_NMS_IOU)
    dets: list[RegionDetection] = []
    for idx in keep_idx:
        x0 = float(np.clip(b_sel[idx, 0], 0.0, float(src_w)))
        y0 = float(np.clip(b_sel[idx, 1], 0.0, float(src_h)))
        x1 = float(np.clip(b_sel[idx, 2], 0.0, float(src_w)))
        y1 = float(np.clip(b_sel[idx, 3], 0.0, float(src_h)))
        if x1 <= x0 or y1 <= y0:
            continue
        raw_pts = tuple(float(v) for v in k_sel[idx]) if k_sel is not None else None
        if reject_implausible_kpts and raw_pts is not None and not _is_plausible_face_kpts(x0, y0, x1, y1, raw_pts):
            continue
        pts = _sanitize_five_point_kpts(x0, y0, x1, y1, raw_pts)
        det_conf = float(s_sel[idx])
        if pts is None and (x1 - x0) * (y1 - y0) < 1600.0:
            det_conf = max(det_conf, SMALL_FACE_FALLBACK_CONF_FLOOR)
        dets.append(
            RegionDetection(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                confidence=det_conf,
                frame_index=frame_index,
                kpts=pts,
            )
        )
    return dets


_ANCHOR_GRID_CACHE: OrderedDict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()
_ANCHOR_GRID_CACHE_LOCK = threading.Lock()
_MAX_ANCHOR_GRID_CACHE_ENTRIES: int = 64


def _get_anchor_grid(in_h: int, in_w: int, stride: int, num_anchors: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only flat anchor center coordinates ``(acx, acy)`` in input pixel space."""
    key = (int(in_h), int(in_w), int(stride), int(num_anchors))
    with _ANCHOR_GRID_CACHE_LOCK:
        cached = _ANCHOR_GRID_CACHE.get(key)
        if cached is not None:
            _ANCHOR_GRID_CACHE.move_to_end(key)
            return cached

    np = _require_numpy()
    gh = int(in_h) // int(stride)
    gw = int(in_w) // int(stride)
    gy, gx = np.meshgrid(
        np.arange(gh, dtype=np.float32),
        np.arange(gw, dtype=np.float32),
        indexing="ij",
    )
    acx = gx.reshape(-1) * float(stride)
    acy = gy.reshape(-1) * float(stride)
    if int(num_anchors) > 1:
        acx = np.repeat(acx, int(num_anchors))
        acy = np.repeat(acy, int(num_anchors))
    acx = np.ascontiguousarray(acx, dtype=np.float32)
    acy = np.ascontiguousarray(acy, dtype=np.float32)
    acx.setflags(write=False)
    acy.setflags(write=False)
    with _ANCHOR_GRID_CACHE_LOCK:
        while len(_ANCHOR_GRID_CACHE) >= _MAX_ANCHOR_GRID_CACHE_ENTRIES:
            _ANCHOR_GRID_CACHE.popitem(last=False)
        _ANCHOR_GRID_CACHE[key] = (acx, acy)
    return acx, acy


def decode_yunet_outputs(
    outputs: Sequence[Any],
    *,
    input_hw: tuple[int, int],
    confidence: float,
    scale: float,
    pad_x: float,
    pad_y: float,
    src_w: int,
    src_h: int,
    frame_index: int,
) -> list[RegionDetection]:
    """Decode YuNet ONNX raw 12-tensor head or direct ``[M, 15]`` OpenCV/ONNX output."""
    np = _require_numpy()
    if len(outputs) == 1:
        raw = _validate_onnx_array(outputs[0], "yunet_out")
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim != 2 or raw.shape[1] != 15:
            raise ValueError(f"Malformed ONNX detector output: YuNet single output must be [M, 15], got {raw.shape}")
        if raw.shape[0] == 0:
            return []
        if bool(np.any(raw[:, 2] < 0.0) or np.any(raw[:, 3] < 0.0)):
            raise ValueError("Malformed ONNX detector output: negative width or height in YuNet boxes")
        boxes = np.stack([raw[:, 0], raw[:, 1], raw[:, 0] + raw[:, 2], raw[:, 1] + raw[:, 3]], axis=1)
        kpts = raw[:, 4:14]
        scores = raw[:, 14]
        return _finalize_decoded_detections(
            boxes,
            scores,
            kpts,
            confidence=confidence,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            src_w=src_w,
            src_h=src_h,
            frame_index=frame_index,
        )

    if len(outputs) != 12:
        raise ValueError(f"Malformed ONNX detector output: YuNet expects 1 or 12 tensors, got {len(outputs)}")

    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    strides = (8, 16, 32)
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_kpts: list[np.ndarray] = []

    for s_idx, stride in enumerate(strides):
        cls = _validate_onnx_array(outputs[s_idx], f"yunet_cls_{stride}")
        obj = _validate_onnx_array(outputs[3 + s_idx], f"yunet_obj_{stride}")
        bbox = _validate_onnx_array(outputs[6 + s_idx], f"yunet_bbox_{stride}")
        kps = _validate_onnx_array(outputs[9 + s_idx], f"yunet_kps_{stride}")

        for arr_name, arr, tail_dim in (
            ("cls", cls, 1),
            ("obj", obj, 1),
            ("bbox", bbox, 4),
            ("kps", kps, 10),
        ):
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 2 or arr.shape[1] != tail_dim:
                raise ValueError(
                    f"Malformed ONNX detector output: YuNet {arr_name}_{stride} must be [M, {tail_dim}], got {arr.shape}"
                )
            if arr_name == "cls":
                cls = arr
            elif arr_name == "obj":
                obj = arr
            elif arr_name == "bbox":
                bbox = arr
            else:
                kps = arr

        gh = in_h // stride
        gw = in_w // stride
        expected_m = gh * gw
        if not (cls.shape[0] == obj.shape[0] == bbox.shape[0] == kps.shape[0] == expected_m):
            raise ValueError(
                f"Malformed ONNX detector output: YuNet stride-{stride} anchor count mismatch "
                f"(expected {expected_m}, got cls={cls.shape[0]} obj={obj.shape[0]} "
                f"bbox={bbox.shape[0]} kps={kps.shape[0]})"
            )

        scores_s = np.sqrt(np.clip(cls[:, 0], 0.0, 1.0) * np.clip(obj[:, 0], 0.0, 1.0))
        conf_f = float(confidence)
        if scores_s.size == 0 or float(np.max(scores_s)) < conf_f:
            continue
        keep_idx = np.flatnonzero(scores_s >= conf_f)
        acx, acy = _get_anchor_grid(in_h, in_w, stride, 1)
        acx_k = acx[keep_idx]
        acy_k = acy[keep_idx]
        bbox_k = bbox[keep_idx]
        kps_k = kps[keep_idx]
        stride_f = float(stride)

        cx = bbox_k[:, 0] * stride_f + acx_k
        cy = bbox_k[:, 1] * stride_f + acy_k
        bw = np.exp(np.clip(bbox_k[:, 2], -20.0, 20.0)) * stride_f
        bh = np.exp(np.clip(bbox_k[:, 3], -20.0, 20.0)) * stride_f
        boxes_s = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)

        kpts_s = np.empty((keep_idx.shape[0], 10), dtype=np.float32)
        kpts_s[:, 0::2] = kps_k[:, 0::2] * stride_f + acx_k[:, None]
        kpts_s[:, 1::2] = kps_k[:, 1::2] * stride_f + acy_k[:, None]

        all_boxes.append(boxes_s)
        all_scores.append(scores_s[keep_idx])
        all_kpts.append(kpts_s)

    if not all_boxes:
        return []

    return _finalize_decoded_detections(
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_kpts, axis=0),
        confidence=confidence,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        src_w=src_w,
        src_h=src_h,
        frame_index=frame_index,
    )


def decode_scrfd_outputs(
    outputs: Sequence[Any],
    *,
    input_hw: tuple[int, int],
    confidence: float,
    scale: float,
    pad_x: float,
    pad_y: float,
    src_w: int,
    src_h: int,
    frame_index: int,
) -> list[RegionDetection]:
    """Decode SCRFD-2.5G / SCRFD-10G ONNX multi-stride outputs (6/9/10/15 tensors)."""
    np = _require_numpy()
    n_out = len(outputs)
    if n_out in (6, 9):
        strides = (8, 16, 32)
        fmc = 3
        has_kps = n_out == 9
    elif n_out in (10, 15):
        strides = (8, 16, 32, 64, 128)
        fmc = 5
        has_kps = n_out == 15
    else:
        raise ValueError(f"Malformed ONNX detector output: SCRFD expects 6/9/10/15 tensors, got {n_out}")

    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_kpts: list[np.ndarray] = []

    for idx, stride in enumerate(strides):
        sc = _validate_onnx_array(outputs[idx], f"scrfd_score_{stride}")
        bb = _validate_onnx_array(outputs[fmc + idx], f"scrfd_bbox_{stride}")
        kp = _validate_onnx_array(outputs[2 * fmc + idx], f"scrfd_kps_{stride}") if has_kps else None

        if sc.ndim == 3 and sc.shape[0] == 1:
            sc = sc[0]
        if bb.ndim == 3 and bb.shape[0] == 1:
            bb = bb[0]
        if kp is not None and kp.ndim == 3 and kp.shape[0] == 1:
            kp = kp[0]

        if sc.ndim == 2 and sc.shape[1] == 1:
            sc_1d = sc[:, 0]
        elif sc.ndim == 1:
            sc_1d = sc
        else:
            raise ValueError(f"Malformed ONNX detector output: SCRFD score_{stride} shape {sc.shape}")

        if bb.ndim != 2 or bb.shape[1] != 4 or bb.shape[0] != sc_1d.shape[0]:
            raise ValueError(f"Malformed ONNX detector output: SCRFD bbox_{stride} shape {bb.shape}")
        if kp is not None and (kp.ndim != 2 or kp.shape[1] != 10 or kp.shape[0] != sc_1d.shape[0]):
            raise ValueError(f"Malformed ONNX detector output: SCRFD kps_{stride} shape {kp.shape}")

        gh = in_h // stride
        gw = in_w // stride
        grid_cells = gh * gw
        if grid_cells <= 0 or sc_1d.shape[0] % grid_cells != 0:
            raise ValueError(
                f"Malformed ONNX detector output: SCRFD stride-{stride} anchor count {sc_1d.shape[0]} "
                f"is not a multiple of grid size {grid_cells}"
            )
        num_anchors = sc_1d.shape[0] // grid_cells
        if num_anchors not in (1, 2):
            raise ValueError(f"Malformed ONNX detector output: unsupported SCRFD anchor count {num_anchors}")

        conf_f = float(confidence)
        if sc_1d.size == 0 or float(np.max(sc_1d)) < conf_f:
            continue
        keep_idx = np.flatnonzero(sc_1d >= conf_f)
        acx, acy = _get_anchor_grid(in_h, in_w, stride, num_anchors)
        acx_k = acx[keep_idx]
        acy_k = acy[keep_idx]
        stride_f = float(stride)

        d = bb[keep_idx] * stride_f
        if bool(np.any((d[:, 0] + d[:, 2]) < 0.0) or np.any((d[:, 1] + d[:, 3]) < 0.0)):
            raise ValueError("Malformed ONNX detector output: SCRFD negative decoded box extent")
        boxes_s = np.stack(
            [
                acx_k - d[:, 0],
                acy_k - d[:, 1],
                acx_k + d[:, 2],
                acy_k + d[:, 3],
            ],
            axis=1,
        )
        all_boxes.append(boxes_s)
        all_scores.append(sc_1d[keep_idx])
        if kp is not None:
            kp_k = kp[keep_idx]
            kpts_s = np.empty_like(kp_k)
            kpts_s[:, 0::2] = acx_k[:, None] + kp_k[:, 0::2] * stride_f
            kpts_s[:, 1::2] = acy_k[:, None] + kp_k[:, 1::2] * stride_f
            all_kpts.append(kpts_s)

    if not all_boxes:
        return []

    return _finalize_decoded_detections(
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_kpts, axis=0) if has_kps else None,
        confidence=confidence,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        src_w=src_w,
        src_h=src_h,
        frame_index=frame_index,
        reject_implausible_kpts=has_kps,
    )


def decode_yolo_onnx_outputs(
    outputs: Sequence[Any],
    *,
    confidence: float,
    scale: float,
    pad_x: float,
    pad_y: float,
    src_w: int,
    src_h: int,
    frame_index: int,
) -> list[RegionDetection]:
    """Decode YOLO-face ONNX output (``[1, C, M]`` / ``[1, M, C]`` / ``[M, C]``)."""
    np = _require_numpy()
    if len(outputs) < 1:
        raise ValueError("Malformed ONNX detector output: YOLO output list is empty")
    raw = _validate_onnx_array(outputs[0], "yolo_out")
    if raw.ndim == 3:
        if raw.shape[0] != 1:
            raise ValueError(f"Malformed ONNX detector output: expected batch=1, got shape {raw.shape}")
        mat = raw[0]
    elif raw.ndim == 2:
        mat = raw
    else:
        raise ValueError(f"Malformed ONNX detector output: YOLO output must be 2D or 3D, got {raw.ndim}D")

    valid_cols = (5, 6, 15, 16, 20)
    if raw.ndim == 3 and mat.shape[0] in (15, 20) and mat.shape[1] not in (15, 20):
        preds = mat.T
    elif mat.shape[1] in valid_cols:
        preds = mat
    elif mat.shape[0] in valid_cols:
        preds = mat.T
    else:
        raise ValueError(
            f"Malformed ONNX detector output: unsupported YOLO tensor shape {raw.shape}; "
            f"expected channel dim in {valid_cols}"
        )

    if preds.shape[0] == 0:
        return []

    ncols = int(preds.shape[1])
    kpts: np.ndarray | None = None
    if ncols == 6:
        # Post-NMS [x0, y0, x1, y1, score, class_id]
        boxes = preds[:, :4]
        scores = preds[:, 4]
        if bool(np.any(boxes[:, 2] < boxes[:, 0]) or np.any(boxes[:, 3] < boxes[:, 1])):
            raise ValueError("Malformed ONNX detector output: negative width or height in YOLO boxes")
    elif ncols == 16:
        # Post-NMS [x0, y0, x1, y1, score, class_id, k0x..k4y]
        boxes = preds[:, :4]
        scores = preds[:, 4]
        kpts = preds[:, 6:16]
        if bool(np.any(boxes[:, 2] < boxes[:, 0]) or np.any(boxes[:, 3] < boxes[:, 1])):
            raise ValueError("Malformed ONNX detector output: negative width or height in YOLO boxes")
    else:
        # Raw head [cx, cy, w, h, score, ...]
        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        if bool(np.any(w < 0.0) or np.any(h < 0.0)):
            raise ValueError("Malformed ONNX detector output: negative width or height in YOLO boxes")
        boxes = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)
        scores = preds[:, 4]
        if ncols == 15:
            kpts = preds[:, 5:15]
        elif ncols == 20:
            raw_k = preds[:, 5:20].reshape(-1, 5, 3)
            kpts = raw_k[:, :, :2].reshape(-1, 10)

    return _finalize_decoded_detections(
        boxes,
        scores,
        kpts,
        confidence=confidence,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        src_w=src_w,
        src_h=src_h,
        frame_index=frame_index,
    )


def _build_ort_provider_specs(providers: Sequence[str]) -> list[Any]:
    specs: list[Any] = []
    for p in providers:
        if p == "CUDAExecutionProvider":
            specs.append(("CUDAExecutionProvider", dict(_ORT_CUDA_PROVIDER_OPTIONS)))
        else:
            specs.append(p)
    return specs


def _provider_name(entry: Any) -> str:
    if isinstance(entry, tuple | list) and entry:
        return str(entry[0])
    return str(entry)


def _select_ort_providers(device: str | None) -> list[str]:
    if device is not None and device.lower().startswith("cpu"):
        return ["CPUExecutionProvider"]
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _resolve_onnx_input_hw(session: Any, family_hint: str) -> tuple[int, int]:
    inputs = session.get_inputs()
    if not inputs:
        raise ValueError("Malformed ONNX detector: model defines zero inputs")
    shape = getattr(inputs[0], "shape", None)
    if isinstance(shape, list | tuple) and len(shape) == 4:
        raw_h, raw_w = shape[2], shape[3]
        if isinstance(raw_h, int) and raw_h > 0 and isinstance(raw_w, int) and raw_w > 0:
            return (int(raw_h), int(raw_w))
    if family_hint == "onnx_yunet":
        return (640, 640)
    return (_DEFAULT_ONNX_INPUT_SIZE, _DEFAULT_ONNX_INPUT_SIZE)


def _load_cached_detector(
    real_path: str,
    ext: str,
    device: str | None,
) -> tuple[str, Any]:
    st = os.stat(real_path)
    dev_key = device or "auto"
    cache_key = (real_path, int(st.st_mtime_ns), int(st.st_size), dev_key)
    with _DETECTOR_CACHE_LOCK:
        cached = _DETECTOR_CACHE.get(cache_key)
        if cached is not None:
            _DETECTOR_CACHE.move_to_end(cache_key)
            return cached

        def _store_cached(entry_val: tuple[str, Any]) -> tuple[str, Any]:
            while len(_DETECTOR_CACHE) >= _MAX_DETECTOR_CACHE_ENTRIES:
                _DETECTOR_CACHE.popitem(last=False)
            _DETECTOR_CACHE[cache_key] = entry_val
            return entry_val

        if ext == ".onnx":
            try:
                import onnxruntime as ort  # noqa: PLC0415
            except ImportError as exc:
                # Fallback to OpenCV FaceDetectorYN solely for YuNet ONNX if available
                if "yunet" in os.path.basename(real_path).lower():
                    try:
                        import cv2  # noqa: PLC0415

                        yn = cv2.FaceDetectorYN.create(real_path, "", (640, 640), 0.35, _DEFAULT_NMS_IOU, 5000)
                        return _store_cached(("cv2_yunet", yn))
                    except ImportError:
                        pass
                raise ImportError(
                    "onnxruntime is required to run ONNX face detectors. "
                    "Install with `pip install onnxruntime` (or `onnxruntime-gpu`)."
                ) from exc

            providers = _select_ort_providers(device)
            avail_fn = getattr(ort, "get_available_providers", None)
            if callable(avail_fn):
                avail = set(avail_fn())
                filtered = [p for p in providers if p in avail]
                providers = filtered or ["CPUExecutionProvider"]
            provider_specs = _build_ort_provider_specs(providers)
            sess: Any = None
            if provider_specs != providers:
                try:
                    sess = ort.InferenceSession(real_path, providers=provider_specs)
                except Exception:  # noqa: BLE001
                    sess = None
            if sess is None:
                try:
                    sess = ort.InferenceSession(real_path, providers=providers)
                except Exception:  # noqa: BLE001
                    if providers == ["CPUExecutionProvider"]:
                        raise
                    sess = ort.InferenceSession(real_path, providers=["CPUExecutionProvider"])
            return _store_cached(("onnxruntime", sess))

        # Explicit legacy .pt compatibility path (strictly lazy import)
        try:
            from ultralytics import YOLO  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required only for .pt face detector weights. "
                f"Prefer an ONNX detector ({DEFAULT_DETECTOR_FILENAME}) or install `ultralytics`."
            ) from exc
        model = YOLO(real_path)
        return _store_cached(("ultralytics_pt", model))


def _session_uses_cuda(session: Any) -> bool:
    get_prov = getattr(session, "get_providers", None)
    if callable(get_prov):
        try:
            return any(_provider_name(p) == "CUDAExecutionProvider" for p in get_prov())
        except Exception:  # noqa: BLE001
            pass
    provs = getattr(session, "providers", None)
    return bool(provs and any(_provider_name(p) == "CUDAExecutionProvider" for p in provs))


def _onnx_supports_dynamic_batch(session: Any) -> bool:
    inputs = session.get_inputs()
    if not inputs:
        return False
    shape = getattr(inputs[0], "shape", None)
    if not isinstance(shape, list | tuple) or len(shape) != 4:
        return False
    b_dim = shape[0]
    return b_dim is None or isinstance(b_dim, str) or (isinstance(b_dim, int) and not isinstance(b_dim, bool) and b_dim <= 0)


def _preprocess_onnx_frame_chw(
    frame_rgb_f32: np.ndarray,
    *,
    in_h: int,
    in_w: int,
    real_path: str,
) -> tuple[np.ndarray, float, float, float]:
    np = _require_numpy()
    canvas, scale, pad_x, pad_y = _resize_letterbox_rgb(frame_rgb_f32, in_h, in_w)
    low_name = os.path.basename(real_path).lower()
    if "yunet" in low_name:
        chw = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1) * 255.0, dtype=np.float32)
    elif _is_scrfd_filename(real_path):
        chw = np.ascontiguousarray(((canvas * 255.0 - 127.5) / 128.0).transpose(2, 0, 1), dtype=np.float32)
    else:
        chw = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
    return chw, scale, pad_x, pad_y


def _decode_onnx_outputs_for_frame(
    outputs: Sequence[Any],
    *,
    real_path: str,
    in_h: int,
    in_w: int,
    confidence: float,
    scale: float,
    pad_x: float,
    pad_y: float,
    src_w: int,
    src_h: int,
    frame_index: int,
) -> tuple[list[RegionDetection], str]:
    backend_tag = _infer_onnx_family(real_path, outputs)
    if backend_tag == "onnx_yunet":
        dets = decode_yunet_outputs(
            outputs,
            input_hw=(in_h, in_w),
            confidence=confidence,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            src_w=src_w,
            src_h=src_h,
            frame_index=int(frame_index),
        )
    elif backend_tag == "onnx_scrfd":
        dets = decode_scrfd_outputs(
            outputs,
            input_hw=(in_h, in_w),
            confidence=confidence,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            src_w=src_w,
            src_h=src_h,
            frame_index=int(frame_index),
        )
    else:
        dets = decode_yolo_onnx_outputs(
            outputs,
            confidence=confidence,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            src_w=src_w,
            src_h=src_h,
            frame_index=int(frame_index),
        )
    return dets, backend_tag


def _slice_batch_onnx_outputs(
    outputs: Sequence[Any],
    batch_len: int,
) -> list[list[np.ndarray]] | None:
    """Split a batched ONNX session output into ``batch_len`` per-frame output lists, or return None on mismatch."""
    np = _require_numpy()
    arrs = [np.asarray(o) for o in outputs]
    if not arrs:
        return None
    if batch_len == 1:
        return [arrs]
    # Standard batched layout: [B, ...] on every output tensor.
    if all(a.ndim >= 2 and int(a.shape[0]) == batch_len for a in arrs):
        return [[a[i : i + 1] if a.ndim == 3 else a[i] for a in arrs] for i in range(batch_len)]
    # Flattened dynamic-batch SCRFD layout: 6/9/10/15 2D tensors of shape [B * M_s, C].
    if len(arrs) in (6, 9, 10, 15) and all(
        a.ndim == 2 and int(a.shape[0]) > 0 and int(a.shape[0]) % batch_len == 0 for a in arrs
    ):
        per_items: list[list[np.ndarray]] = []
        for i in range(batch_len):
            item_outs: list[np.ndarray] = []
            for a in arrs:
                stride_m = int(a.shape[0]) // batch_len
                item_outs.append(a[i * stride_m : (i + 1) * stride_m])
            per_items.append(item_outs)
        return per_items
    return None


def _detect_single_frame_with_runtime(
    frame_rgb_f32: np.ndarray,
    *,
    frame_index: int,
    runtime_kind: str,
    runtime_obj: Any,
    real_path: str,
    confidence: float,
    device: str | None = None,
    onnx_input_name: str | None = None,
    onnx_input_hw: tuple[int, int] | None = None,
) -> tuple[list[RegionDetection], str]:
    np = _require_numpy()
    src_h, src_w = int(frame_rgb_f32.shape[0]), int(frame_rgb_f32.shape[1])

    if runtime_kind == "onnxruntime":
        input_name = onnx_input_name or runtime_obj.get_inputs()[0].name
        if onnx_input_hw is None:
            family_hint = os.path.basename(real_path).lower()
            in_h, in_w = _resolve_onnx_input_hw(
                runtime_obj,
                "onnx_yunet" if "yunet" in family_hint else "onnx_generic",
            )
        else:
            in_h, in_w = onnx_input_hw
        chw, scale, pad_x, pad_y = _preprocess_onnx_frame_chw(
            frame_rgb_f32, in_h=in_h, in_w=in_w, real_path=real_path
        )
        inp = np.ascontiguousarray(chw[None], dtype=np.float32)

        outputs = runtime_obj.run(None, {input_name: inp})
        if not isinstance(outputs, list | tuple) or not outputs:
            raise ValueError("Malformed ONNX detector output: session returned empty output")
        return _decode_onnx_outputs_for_frame(
            outputs,
            real_path=real_path,
            in_h=in_h,
            in_w=in_w,
            confidence=confidence,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            src_w=src_w,
            src_h=src_h,
            frame_index=int(frame_index),
        )

    if runtime_kind == "cv2_yunet":
        runtime_obj.setInputSize((src_w, src_h))
        runtime_obj.setScoreThreshold(float(confidence))
        bgr_u8 = np.ascontiguousarray(
            np.clip(frame_rgb_f32[:, :, ::-1] * 255.0, 0.0, 255.0).round(),
            dtype=np.uint8,
        )
        _, faces = runtime_obj.detect(bgr_u8)
        if faces is None or len(faces) == 0:
            return [], "onnx_yunet"
        return (
            decode_yunet_outputs(
                [np.asarray(faces, dtype=np.float32)],
                input_hw=(src_h, src_w),
                confidence=confidence,
                scale=1.0,
                pad_x=0.0,
                pad_y=0.0,
                src_w=src_w,
                src_h=src_h,
                frame_index=int(frame_index),
            ),
            "onnx_yunet",
        )

    bgr_u8 = np.ascontiguousarray(
        np.clip(frame_rgb_f32[:, :, ::-1] * 255.0, 0.0, 255.0).round(),
        dtype=np.uint8,
    )
    predict_kw: dict[str, Any] = {"conf": float(confidence), "verbose": False}
    if device is not None:
        predict_kw["device"] = device
    results = runtime_obj.predict(bgr_u8, **predict_kw)
    if not results:
        return [], "ultralytics_pt"
    res0 = results[0]
    boxes_obj = getattr(res0, "boxes", None)
    if boxes_obj is None or len(boxes_obj) == 0:
        return [], "ultralytics_pt"
    xyxy = np.asarray(boxes_obj.xyxy.cpu().numpy(), dtype=np.float32)
    confs = np.asarray(boxes_obj.conf.cpu().numpy(), dtype=np.float32).reshape(-1)
    kpts_obj = getattr(res0, "keypoints", None)
    kpts_arr: np.ndarray | None = None
    if kpts_obj is not None and getattr(kpts_obj, "xy", None) is not None:
        raw_k = np.asarray(kpts_obj.xy.cpu().numpy(), dtype=np.float32)
        if raw_k.ndim == 3 and raw_k.shape[1] == 5 and raw_k.shape[2] == 2:
            kpts_arr = raw_k.reshape(-1, 10)
    return (
        _finalize_decoded_detections(
            xyxy,
            confs,
            kpts_arr,
            confidence=confidence,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            src_w=src_w,
            src_h=src_h,
            frame_index=int(frame_index),
        ),
        "ultralytics_pt",
    )


def _extract_single_frame_rgb_np(frames_in: Any, fidx: int) -> np.ndarray:
    """Return contiguous FP32 ``[H, W, 3]`` RGB for a single frame without copying the full tensor."""
    np = _require_numpy()
    if not _is_torch_tensor(frames_in):
        return frames_in[int(fidx)]
    import torch  # noqa: PLC0415

    sub = frames_in[int(fidx), ..., :3].detach()
    if sub.dtype == torch.uint8:
        arr = np.ascontiguousarray((sub.to(dtype=torch.float32) / 255.0).cpu().numpy(), dtype=np.float32)
    else:
        arr = np.ascontiguousarray(sub.to(dtype=torch.float32).cpu().numpy(), dtype=np.float32)
        if not bool(np.isfinite(arr).all()):
            raise ValueError("frames contains NaN or Inf values")
    return arr


def _resolve_gpu_detect_config(
    *,
    using_cuda: bool,
    device: str | None = None,
) -> tuple[bool, int, int, Any]:
    """Return ``(enabled, device_index, chunk_size, torch_device)`` for GPU batch preprocess + IOBinding."""
    if not using_cuda or (device is not None and device.lower().startswith("cpu")):
        return (False, 0, 1, None)
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return (False, 0, 1, None)
    try:
        if not torch.cuda.is_available():
            return (False, 0, 1, None)
        dev_idx = 0
        if device is not None and ":" in device:
            try:
                dev_idx = max(0, int(device.split(":", 1)[1].strip()))
            except ValueError:
                dev_idx = int(torch.cuda.current_device())
        else:
            dev_idx = int(torch.cuda.current_device())
        free_vram = _get_free_vram_bytes(dev_idx)
        if free_vram is None or free_vram < _GPU_DETECT_MIN_FREE_VRAM_BYTES:
            return (False, 0, 1, None)
        chunk_sz = ONNX_BATCH_SIZE_CUDA if free_vram >= _GPU_DETECT_HIGH_VRAM_BYTES else 16
        return (True, dev_idx, chunk_sz, torch.device(f"cuda:{dev_idx}"))
    except Exception:  # noqa: BLE001
        return (False, 0, 1, None)


def _preprocess_onnx_batch_tensor(
    frames_rgb_f32: Any,
    batch_indices: Sequence[int],
    *,
    in_h: int,
    in_w: int,
    real_path: str,
    target_device: Any = None,
    upload_budget_bytes: int = _GPU_DETECT_UPLOAD_BUDGET_BYTES,
) -> tuple[Any, float, float, float]:
    """Batch-preprocess sampled frames into a contiguous ``[B, 3, in_h, in_w]`` FP32 ``torch.Tensor``.

    Uploads high-resolution source frames in ``<= upload_budget_bytes`` (default 96 MiB) micro-batches
    and immediately frees each high-res micro-batch after resizing into the preallocated output blob
    so 1080p/4K video stays strictly bounded under 6 GB VRAM cards.
    """
    np = _require_numpy()
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: N812, PLC0415

    idx_list = [int(i) for i in batch_indices]
    cur_b = len(idx_list)
    src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
    scale = min(in_w / float(src_w), in_h / float(src_h))
    new_w = max(1, min(in_w, int(round(src_w * scale))))
    new_h = max(1, min(in_h, int(round(src_h * scale))))

    low_name = os.path.basename(real_path).lower()
    is_yunet = "yunet" in low_name
    is_scrfd = (not is_yunet) and _is_scrfd_filename(real_path)
    pad_fill = -127.5 / 128.0 if is_scrfd else 0.0

    is_t = _is_torch_tensor(frames_rgb_f32)
    out_dev = target_device if target_device is not None else (frames_rgb_f32.device if is_t else torch.device("cpu"))
    blob = torch.full(
        (cur_b, 3, int(in_h), int(in_w)),
        pad_fill,
        dtype=torch.float32,
        device=out_dev,
    )

    frame_bytes = max(1, src_h * src_w * 3 * 4)
    sub_b = max(1, min(cur_b, max(1, int(upload_budget_bytes)) // frame_bytes))
    for m_s in range(0, cur_b, sub_b):
        m_e = min(cur_b, m_s + sub_b)
        sub_idx = idx_list[m_s:m_e]
        if is_t:
            idx_t = torch.tensor(sub_idx, dtype=torch.long, device=frames_rgb_f32.device)
            sub = frames_rgb_f32.index_select(0, idx_t)[..., :3].detach()
            if sub.device != out_dev:
                sub = sub.to(device=out_dev)
        else:
            sub_np = np.ascontiguousarray(frames_rgb_f32[sub_idx, :, :, :3])
            if not sub_np.flags.writeable:
                sub_np = sub_np.copy()
            sub = torch.from_numpy(sub_np)
            if sub.device != out_dev:
                sub = sub.to(device=out_dev)

        if sub.dtype == torch.uint8:
            sub_f32 = sub.to(dtype=torch.float32) * (1.0 / 255.0)
        else:
            sub_f32 = sub.to(dtype=torch.float32)
            if not bool(torch.isfinite(sub_f32).all().item()):
                raise ValueError("frames contains NaN or Inf values")

        resized = F.interpolate(sub_f32.permute(0, 3, 1, 2), size=(new_h, new_w), mode="bilinear", align_corners=False)
        if is_yunet:
            resized_norm = resized[:, [2, 1, 0], :, :] * 255.0
        elif is_scrfd:
            resized_norm = (resized * 255.0 - 127.5) * (1.0 / 128.0)
        else:
            resized_norm = resized

        blob[m_s:m_e, :, :new_h, :new_w] = resized_norm
        del sub, sub_f32, resized, resized_norm

    return blob.contiguous(), float(scale), 0.0, 0.0


def _preprocess_onnx_batch_torch(
    frames_tensor: Any,
    batch_indices: Sequence[int],
    *,
    in_h: int,
    in_w: int,
    real_path: str,
) -> tuple[np.ndarray, float, float, float]:
    """Batch-resize sampled ``torch.Tensor`` frames on-device via ``F.interpolate`` before CPU transfer."""
    np = _require_numpy()
    blob, scale, pad_x, pad_y = _preprocess_onnx_batch_tensor(
        frames_tensor, batch_indices, in_h=in_h, in_w=in_w, real_path=real_path
    )
    return np.ascontiguousarray(blob.cpu().numpy(), dtype=np.float32), scale, pad_x, pad_y


def _run_ort_iobinding(
    session: Any,
    input_name: str,
    blob_tensor: Any,
    *,
    device_type: str = "cuda",
    device_id: int = 0,
) -> list[np.ndarray] | None:
    """Zero-copy ORT ``IOBinding`` inference on a contiguous ``torch.Tensor``; returns ``None`` if unavailable."""
    io_binding_fn = getattr(session, "io_binding", None)
    run_iob = getattr(session, "run_with_iobinding", None)
    get_outputs_fn = getattr(session, "get_outputs", None)
    if not (callable(io_binding_fn) and callable(run_iob) and callable(get_outputs_fn)):
        return None
    try:
        np = _require_numpy()
        out_meta = get_outputs_fn()
        if not out_meta:
            return None
        blob_c = blob_tensor.contiguous()
        if getattr(blob_c, "is_cuda", False):
            import torch  # noqa: PLC0415

            torch.cuda.current_stream(int(device_id)).synchronize()
        iob = io_binding_fn()
        iob.bind_input(
            name=str(input_name),
            device_type=str(device_type),
            device_id=int(device_id),
            element_type=np.float32,
            shape=tuple(int(d) for d in blob_c.shape),
            buffer_ptr=int(blob_c.data_ptr()),
        )
        for out_item in out_meta:
            iob.bind_output(str(out_item.name))
        run_iob(iob)
        outs = iob.copy_outputs_to_cpu()
        if not isinstance(outs, list | tuple) or not outs:
            return None
        return [np.asarray(o) for o in outs]
    except Exception:  # noqa: BLE001
        return None


def _resolve_sahi_mode(config: FaceDetectConfig) -> str:
    env_mode = os.environ.get("QF_FACE_DETECT_SAHI_MODE", "").strip().lower()
    if env_mode:
        return _validate_choice(env_mode, "QF_FACE_DETECT_SAHI_MODE", VALID_SMALL_FACE_MODES)
    return config.small_face_mode


def _compute_sahi_tile_grid(
    src_w: int,
    src_h: int,
    *,
    in_w: int = SAHI_TILE_INPUT_SIZE,
    in_h: int = SAHI_TILE_INPUT_SIZE,
    overlap: float = SAHI_OVERLAP_FRAC,
) -> list[tuple[int, int, int, int, tuple[bool, bool, bool, bool]]]:
    """Return uniform-sized ``(x0, y0, x1, y1, (touch_l, touch_t, touch_r, touch_b))`` SAHI tiles."""
    sw = int(src_w)
    sh = int(src_h)
    if sw <= int(in_w) and sh <= int(in_h):
        return []
    long_dim = max(sw, sh)
    if long_dim >= 2560:
        cols, rows = 4, 2
    elif long_dim >= 1440:
        cols, rows = 3, 2
    else:
        cols, rows = 2, 2
    if sh > sw:
        cols, rows = rows, cols

    def _axis_spans(length: int, count: int) -> list[tuple[int, int]]:
        if count <= 1:
            return [(0, length)]
        denom = float(count) - float(count - 1) * float(overlap)
        span = min(length, max(1, int(math.ceil(float(length) / max(denom, 1.0)))))
        if span >= length:
            return [(0, length)]
        step = float(length - span) / float(count - 1)
        out_spans: list[tuple[int, int]] = []
        for idx in range(count):
            s = max(0, length - span) if idx == count - 1 else int(round(float(idx) * step))
            out_spans.append((s, s + span))
        return out_spans

    xs = _axis_spans(sw, cols)
    ys = _axis_spans(sh, rows)
    tiles: list[tuple[int, int, int, int, tuple[bool, bool, bool, bool]]] = []
    for r_i, (ty0, ty1) in enumerate(ys):
        for c_i, (tx0, tx1) in enumerate(xs):
            tiles.append(
                (
                    tx0,
                    ty0,
                    tx1,
                    ty1,
                    (c_i == 0, r_i == 0, c_i == cols - 1, r_i == rows - 1),
                )
            )
    return tiles


def _compute_sahi_batch_limits(
    *,
    tile_in_bytes: int,
    tile_src_bytes: int,
    free_vram_bytes: int | None,
    upload_budget_bytes: int = _GPU_PREP_MAX_UPLOAD_BYTES,
) -> tuple[int, int]:
    """Compute ``(tile_batch_size, src_upload_micro_batch)`` strictly capped at ``upload_budget_bytes``."""
    budget = max(1, int(upload_budget_bytes))
    in_b = max(1, int(tile_in_bytes))
    src_b = max(1, int(tile_src_bytes))
    tile_batch = min(SAHI_TILE_MAX_BATCH, max(SAHI_TILE_MIN_BATCH, budget // in_b))
    if free_vram_bytes is not None and free_vram_bytes < LOW_VRAM_THRESHOLD_BYTES:
        tile_batch = min(tile_batch, SAHI_TILE_LOW_VRAM_MAX_BATCH)
    tile_batch = min(tile_batch, max(1, budget // in_b))
    src_micro = max(1, min(tile_batch, budget // src_b))
    return int(tile_batch), int(src_micro)


def _count_primary_ge48_frames(detections: Sequence[RegionDetection]) -> int:
    frames: set[int] = set()
    for d in detections:
        bw = max(0.0, float(d.x1) - float(d.x0))
        bh = max(0.0, float(d.y1) - float(d.y0))
        if math.sqrt(bw * bh) >= SAHI_PRIMARY_FACE_PX:
            frames.add(int(d.frame_index))
    return len(frames)


def _should_enable_distant_recall(
    config: FaceDetectConfig,
    pass1_dets: Sequence[RegionDetection],
    *,
    num_sampled_frames: int,
    width: int,
    height: int,
) -> tuple[bool, bool, str]:
    """Return ``(enable_distant_recall, run_sahi_tiles, sahi_mode)`` using the DAG trigger rule."""
    sahi_mode = _resolve_sahi_mode(config)
    explicit_low_min_px = int(config.min_face_px) < 24
    if sahi_mode == "off":
        return (explicit_low_min_px, False, sahi_mode)
    if sahi_mode == "always":
        return (True, bool(_compute_sahi_tile_grid(width, height)), sahi_mode)
    ge48_frames = _count_primary_ge48_frames(pass1_dets)
    has_primary_ge48 = ge48_frames > SAHI_PRIMARY_FRAME_FRAC * float(max(1, num_sampled_frames))
    enable_distant = explicit_low_min_px or (max(int(width), int(height)) >= SAHI_MIN_TRIGGER_DIM and not has_primary_ge48)
    run_sahi = bool(enable_distant and _compute_sahi_tile_grid(width, height))
    return (bool(enable_distant), run_sahi, sahi_mode)


def _translate_detection_from_tile(
    det: RegionDetection,
    *,
    tx0: int,
    ty0: int,
    src_w: int,
    src_h: int,
) -> RegionDetection:
    ox = float(tx0)
    oy = float(ty0)
    kpts = det.kpts
    if kpts is not None:
        kpts = tuple(float(kpts[i]) + (ox if i % 2 == 0 else oy) for i in range(10))
    return RegionDetection(
        x0=max(0.0, min(float(src_w), float(det.x0) + ox)),
        y0=max(0.0, min(float(src_h), float(det.y0) + oy)),
        x1=max(0.0, min(float(src_w), float(det.x1) + ox)),
        y1=max(0.0, min(float(src_h), float(det.y1) + oy)),
        confidence=float(det.confidence),
        frame_index=int(det.frame_index),
        kpts=kpts,
    )


def _box_ios(inner: RegionDetection, outer: RegionDetection) -> float:
    iw = max(0.0, float(inner.x1) - float(inner.x0))
    ih = max(0.0, float(inner.y1) - float(inner.y0))
    area = iw * ih
    if area <= 1e-6:
        return 0.0
    ix0 = max(float(inner.x0), float(outer.x0))
    iy0 = max(float(inner.y0), float(outer.y0))
    ix1 = min(float(inner.x1), float(outer.x1))
    iy1 = min(float(inner.y1), float(outer.y1))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return inter / area


def _suppress_inner_seam_fragments(
    tile_candidates: Sequence[tuple[RegionDetection, tuple[int, int, int, int, tuple[bool, bool, bool, bool]]]],
    pass1_dets: Sequence[RegionDetection],
) -> list[RegionDetection]:
    """Drop partial detections touching an inner SAHI tile seam when covered ``IoS >= 0.55`` by a fuller box."""
    by_frame_pass1: dict[int, list[RegionDetection]] = {}
    for d in pass1_dets:
        by_frame_pass1.setdefault(int(d.frame_index), []).append(d)

    flagged: list[tuple[RegionDetection, bool, int]] = []
    by_frame_all: dict[int, list[tuple[int, RegionDetection, bool]]] = {}
    for idx, (det, tile) in enumerate(tile_candidates):
        tx0, ty0, tx1, ty1, (tl, tt, tr, tb) = tile
        touches_inner = (
            (not tl and (float(det.x0) - float(tx0)) < SAHI_SEAM_MARGIN_PX)
            or (not tt and (float(det.y0) - float(ty0)) < SAHI_SEAM_MARGIN_PX)
            or (not tr and (float(tx1) - float(det.x1)) < SAHI_SEAM_MARGIN_PX)
            or (not tb and (float(ty1) - float(det.y1)) < SAHI_SEAM_MARGIN_PX)
        )
        flagged.append((det, touches_inner, idx))
        by_frame_all.setdefault(int(det.frame_index), []).append((idx, det, touches_inner))

    kept: list[RegionDetection] = []
    for det, touches_inner, idx in flagged:
        if not touches_inner:
            kept.append(det)
            continue
        fidx = int(det.frame_index)
        d_area = max(0.0, float(det.x1) - float(det.x0)) * max(0.0, float(det.y1) - float(det.y0))
        covered = any(_box_ios(det, ref) >= SAHI_SEAM_IOS_THRESH for ref in by_frame_pass1.get(fidx, ()))
        if not covered:
            for other_idx, other, other_seam in by_frame_all.get(fidx, ()):
                if other_idx == idx:
                    continue
                o_area = max(0.0, float(other.x1) - float(other.x0)) * max(0.0, float(other.y1) - float(other.y0))
                if (not other_seam or o_area > d_area * 1.05) and _box_ios(det, other) >= SAHI_SEAM_IOS_THRESH:
                    covered = True
                    break
        if not covered:
            kept.append(det)
    return kept


def _merge_frame_detections_nms(
    pass1_dets: Sequence[RegionDetection],
    pass2_dets: Sequence[RegionDetection],
    *,
    iou_thresh: float = _DEFAULT_NMS_IOU,
) -> list[RegionDetection]:
    """Merge multi-scale detections across Pass 1 and Pass 2 using per-frame NMS."""
    if not pass2_dets:
        return list(pass1_dets)
    if not pass1_dets:
        pass1_dets = ()
    np = _require_numpy()
    by_frame: dict[int, list[RegionDetection]] = {}
    for d in pass1_dets:
        by_frame.setdefault(int(d.frame_index), []).append(d)
    for d in pass2_dets:
        by_frame.setdefault(int(d.frame_index), []).append(d)
    merged: list[RegionDetection] = []
    for fidx in sorted(by_frame.keys()):
        items = by_frame[fidx]
        if len(items) <= 1:
            merged.extend(items)
            continue
        boxes = np.array([[d.x0, d.y0, d.x1, d.y1] for d in items], dtype=np.float32)
        scores = np.array([d.confidence for d in items], dtype=np.float32)
        keep = _nms_numpy(boxes, scores, iou_thresh)
        for k in keep:
            merged.append(items[int(k)])
    return merged


def _preprocess_sahi_tile_batch_tensor(
    frames_rgb_f32: Any,
    tile_jobs: Sequence[tuple[int, int, int, int, int]],
    *,
    in_h: int,
    in_w: int,
    real_path: str,
    target_device: Any = None,
    upload_budget_bytes: int = _GPU_PREP_MAX_UPLOAD_BYTES,
) -> tuple[Any, float, float, float]:
    """Assemble and resize a bounded streaming batch of uniform SAHI tiles ``[B, 3, in_h, in_w]``."""
    np = _require_numpy()
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: N812, PLC0415

    cur_b = len(tile_jobs)
    _, tx0_0, ty0_0, tx1_0, ty1_0 = tile_jobs[0]
    tile_w = int(tx1_0 - tx0_0)
    tile_h = int(ty1_0 - ty0_0)
    scale = min(float(in_w) / float(tile_w), float(in_h) / float(tile_h))
    new_w = max(1, min(int(in_w), int(round(tile_w * scale))))
    new_h = max(1, min(int(in_h), int(round(tile_h * scale))))

    low_name = os.path.basename(real_path).lower()
    is_yunet = "yunet" in low_name
    is_scrfd = (not is_yunet) and _is_scrfd_filename(real_path)
    pad_fill = -127.5 / 128.0 if is_scrfd else 0.0

    is_t = _is_torch_tensor(frames_rgb_f32)
    out_dev = target_device if target_device is not None else (frames_rgb_f32.device if is_t else torch.device("cpu"))
    blob = torch.full((cur_b, 3, int(in_h), int(in_w)), pad_fill, dtype=torch.float32, device=out_dev)

    tile_src_bytes = max(1, tile_h * tile_w * 3 * 4)
    sub_b = max(1, min(cur_b, max(1, int(upload_budget_bytes)) // tile_src_bytes))
    for m_s in range(0, cur_b, sub_b):
        m_e = min(cur_b, m_s + sub_b)
        sub_jobs = tile_jobs[m_s:m_e]
        if is_t:
            patches = [frames_rgb_f32[fidx, ty0:ty1, tx0:tx1, :3].detach() for fidx, tx0, ty0, tx1, ty1 in sub_jobs]
            sub = torch.stack(patches, dim=0)
            if sub.device != out_dev:
                sub = sub.to(device=out_dev)
        else:
            patches_np = [np.ascontiguousarray(frames_rgb_f32[fidx, ty0:ty1, tx0:tx1, :3]) for fidx, tx0, ty0, tx1, ty1 in sub_jobs]
            sub_np = np.ascontiguousarray(np.stack(patches_np, axis=0))
            if not sub_np.flags.writeable:
                sub_np = sub_np.copy()
            sub = torch.from_numpy(sub_np)
            if sub.device != out_dev:
                sub = sub.to(device=out_dev)

        sub_f32 = sub.to(dtype=torch.float32) * (1.0 / 255.0) if sub.dtype == torch.uint8 else sub.to(dtype=torch.float32)
        resized = F.interpolate(sub_f32.permute(0, 3, 1, 2), size=(new_h, new_w), mode="bilinear", align_corners=False)
        if is_yunet:
            resized_norm = resized[:, [2, 1, 0], :, :] * 255.0
        elif is_scrfd:
            resized_norm = (resized * 255.0 - 127.5) * (1.0 / 128.0)
        else:
            resized_norm = resized
        blob[m_s:m_e, :, :new_h, :new_w] = resized_norm
        del sub, sub_f32, resized, resized_norm

    return blob.contiguous(), float(scale), 0.0, 0.0


def _run_sahi_pass2_on_frames(
    frames_rgb_f32: Any,
    frame_indices: Sequence[int],
    config: FaceDetectConfig,
    *,
    pass1_dets: Sequence[RegionDetection],
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
    upload_budget_bytes: int = _GPU_PREP_MAX_UPLOAD_BYTES,
) -> list[RegionDetection]:
    """Execute bounded streaming ``<= 96 MiB`` SAHI Pass 2 over overlapping tiles with seam suppression."""
    src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
    grid = _compute_sahi_tile_grid(src_w, src_h)
    if not grid or not frame_indices:
        return []

    real_path, ext = validate_detector_path(config.detector, allowed_roots=allowed_roots)
    runtime_kind, runtime_obj = _load_cached_detector(real_path, ext, config.device)
    is_torch_in = _is_torch_tensor(frames_rgb_f32)

    onnx_input_name: str | None = None
    onnx_input_hw: tuple[int, int] | None = None
    dynamic_batch = False
    use_gpu_batch = False
    gpu_dev_idx = 0
    gpu_target_dev: Any = None
    in_h, in_w = SAHI_TILE_INPUT_SIZE, SAHI_TILE_INPUT_SIZE
    free_vram: int | None = None

    if runtime_kind == "onnxruntime":
        onnx_input_name = runtime_obj.get_inputs()[0].name
        family_hint = os.path.basename(real_path).lower()
        onnx_input_hw = _resolve_onnx_input_hw(runtime_obj, "onnx_yunet" if "yunet" in family_hint else "onnx_generic")
        in_h, in_w = onnx_input_hw
        using_cuda = _session_uses_cuda(runtime_obj)
        dynamic_batch = _onnx_supports_dynamic_batch(runtime_obj)
        use_gpu_batch, gpu_dev_idx, _chunk_sz, gpu_target_dev = _resolve_gpu_detect_config(
            using_cuda=using_cuda,
            device=config.device,
        )
        if use_gpu_batch:
            free_vram = _get_free_vram_bytes(gpu_dev_idx)

    tile_w = int(grid[0][2] - grid[0][0])
    tile_h = int(grid[0][3] - grid[0][1])
    tile_in_bytes = max(1, in_h * in_w * 3 * 4)
    tile_src_bytes = max(1, tile_h * tile_w * 3 * 4)
    tile_batch, _src_micro = _compute_sahi_batch_limits(
        tile_in_bytes=tile_in_bytes,
        tile_src_bytes=tile_src_bytes,
        free_vram_bytes=free_vram,
        upload_budget_bytes=upload_budget_bytes,
    )

    jobs: list[tuple[int, tuple[int, int, int, int, tuple[bool, bool, bool, bool]]]] = [
        (int(fidx), tile) for fidx in frame_indices for tile in grid
    ]

    def _run_tile_single(fidx: int, tile: tuple[int, int, int, int, tuple[bool, bool, bool, bool]]) -> list[RegionDetection]:
        tx0, ty0, tx1, ty1, _borders = tile
        frame_np = _extract_single_frame_rgb_np(frames_rgb_f32, fidx)
        tile_np = _require_numpy().ascontiguousarray(frame_np[ty0:ty1, tx0:tx1, :3], dtype=np.float32)
        dets_loc, _ = _detect_single_frame_with_runtime(
            tile_np,
            frame_index=int(fidx),
            runtime_kind=runtime_kind,
            runtime_obj=runtime_obj,
            real_path=real_path,
            confidence=config.confidence,
            device=config.device,
            onnx_input_name=onnx_input_name,
            onnx_input_hw=onnx_input_hw,
        )
        return [_translate_detection_from_tile(d, tx0=tx0, ty0=ty0, src_w=src_w, src_h=src_h) for d in dets_loc]

    tile_candidates: list[tuple[RegionDetection, tuple[int, int, int, int, tuple[bool, bool, bool, bool]]]] = []
    if runtime_kind != "onnxruntime":
        for fidx, tile in jobs:
            for d_glob in _run_tile_single(fidx, tile):
                tile_candidates.append((d_glob, tile))
        return _suppress_inner_seam_fragments(tile_candidates, pass1_dets)

    np = _require_numpy()
    try:
        import torch  # noqa: F401, PLC0415

        has_torch = True
    except ImportError:
        has_torch = False

    pos = 0
    while pos < len(jobs):
        chunk = jobs[pos : pos + tile_batch]
        pos += len(chunk)
        if not has_torch or (not use_gpu_batch and not is_torch_in and not dynamic_batch):
            for fidx, tile in chunk:
                for d_glob in _run_tile_single(fidx, tile):
                    tile_candidates.append((d_glob, tile))
            continue

        job_coords = [(fidx, t[0], t[1], t[2], t[3]) for fidx, t in chunk]
        gpu_blob: Any = None
        try:
            gpu_blob, sc_b, px_b, py_b = _preprocess_sahi_tile_batch_tensor(
                frames_rgb_f32,
                job_coords,
                in_h=in_h,
                in_w=in_w,
                real_path=real_path,
                target_device=gpu_target_dev,
                upload_budget_bytes=upload_budget_bytes,
            )
            sliced: list[list[np.ndarray]] | None = None
            if dynamic_batch and len(chunk) > 1:
                raw_outputs = None
                if use_gpu_batch:
                    iob_dev_type = (
                        "cuda"
                        if (gpu_target_dev is not None and getattr(gpu_target_dev, "type", "cuda") == "cuda")
                        else "cpu"
                    )
                    raw_outputs = _run_ort_iobinding(
                        runtime_obj,
                        str(onnx_input_name),
                        gpu_blob,
                        device_type=iob_dev_type,
                        device_id=gpu_dev_idx,
                    )
                if raw_outputs is None:
                    raw_outputs = runtime_obj.run(
                        None,
                        {str(onnx_input_name): np.ascontiguousarray(gpu_blob.cpu().numpy(), dtype=np.float32)},
                    )
                if isinstance(raw_outputs, list | tuple) and raw_outputs:
                    sliced = _slice_batch_onnx_outputs(raw_outputs, len(chunk))
            if sliced is None:
                dynamic_batch = False
                sliced = []
                for sub_i in range(len(chunk)):
                    slice_blob = gpu_blob[sub_i : sub_i + 1]
                    outs_s = None
                    if use_gpu_batch:
                        iob_dev_type = (
                            "cuda"
                            if (gpu_target_dev is not None and getattr(gpu_target_dev, "type", "cuda") == "cuda")
                            else "cpu"
                        )
                        outs_s = _run_ort_iobinding(
                            runtime_obj,
                            str(onnx_input_name),
                            slice_blob,
                            device_type=iob_dev_type,
                            device_id=gpu_dev_idx,
                        )
                    if outs_s is None:
                        outs_s = runtime_obj.run(
                            None,
                            {str(onnx_input_name): np.ascontiguousarray(slice_blob.cpu().numpy(), dtype=np.float32)},
                        )
                    sliced.append([np.asarray(o) for o in outs_s])

            tw_cur, th_cur = tile_w, tile_h
            for (fidx, tile), item_outs in zip(chunk, sliced, strict=True):
                tx0, ty0, _tx1, _ty1, _borders = tile
                dets_loc, _ = _decode_onnx_outputs_for_frame(
                    item_outs,
                    real_path=real_path,
                    in_h=in_h,
                    in_w=in_w,
                    confidence=config.confidence,
                    scale=sc_b,
                    pad_x=px_b,
                    pad_y=py_b,
                    src_w=tw_cur,
                    src_h=th_cur,
                    frame_index=int(fidx),
                )
                for d_loc in dets_loc:
                    tile_candidates.append((_translate_detection_from_tile(d_loc, tx0=tx0, ty0=ty0, src_w=src_w, src_h=src_h), tile))
        finally:
            if gpu_blob is not None:
                del gpu_blob

    return _suppress_inner_seam_fragments(tile_candidates, pass1_dets)


def _run_detector_on_frames(
    frames_rgb_f32: Any,
    frame_indices: Sequence[int],
    config: FaceDetectConfig,
    *,
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
) -> tuple[list[RegionDetection], str, str]:
    real_path, ext = validate_detector_path(config.detector, allowed_roots=allowed_roots)
    runtime_kind, runtime_obj = _load_cached_detector(real_path, ext, config.device)
    all_dets: list[RegionDetection] = []
    backend_tag = runtime_kind
    is_torch_in = _is_torch_tensor(frames_rgb_f32)

    onnx_input_name: str | None = None
    onnx_input_hw: tuple[int, int] | None = None
    dynamic_batch = False
    batch_size = 1
    use_gpu_batch = False
    gpu_dev_idx = 0
    gpu_chunk_size = 1
    gpu_target_dev: Any = None
    if runtime_kind == "onnxruntime":
        onnx_input_name = runtime_obj.get_inputs()[0].name
        family_hint = os.path.basename(real_path).lower()
        onnx_input_hw = _resolve_onnx_input_hw(
            runtime_obj,
            "onnx_yunet" if "yunet" in family_hint else "onnx_generic",
        )
        using_cuda = _session_uses_cuda(runtime_obj)
        dynamic_batch = _onnx_supports_dynamic_batch(runtime_obj)
        if dynamic_batch:
            batch_size = ONNX_BATCH_SIZE_CUDA if using_cuda else ONNX_BATCH_SIZE_CPU
        use_gpu_batch, gpu_dev_idx, gpu_chunk_size, gpu_target_dev = _resolve_gpu_detect_config(
            using_cuda=using_cuda,
            device=config.device,
        )

    remaining_indices: list[int] = [int(i) for i in frame_indices]
    gpu_preprocess_failed = False

    def _run_single_frame(fidx: int) -> tuple[list[RegionDetection], str]:
        if runtime_kind == "onnxruntime" and is_torch_in and not gpu_preprocess_failed and onnx_input_hw is not None:
            in_h_s, in_w_s = onnx_input_hw
            src_h_s, src_w_s = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
            inp_s, sc_s, px_s, py_s = _preprocess_onnx_batch_torch(
                frames_rgb_f32, [fidx], in_h=in_h_s, in_w=in_w_s, real_path=real_path
            )
            outs_s = runtime_obj.run(None, {str(onnx_input_name): inp_s})
            if not isinstance(outs_s, list | tuple) or not outs_s:
                raise ValueError("Malformed ONNX detector output: session returned empty output")
            return _decode_onnx_outputs_for_frame(
                outs_s,
                real_path=real_path,
                in_h=in_h_s,
                in_w=in_w_s,
                confidence=config.confidence,
                scale=sc_s,
                pad_x=px_s,
                pad_y=py_s,
                src_w=src_w_s,
                src_h=src_h_s,
                frame_index=int(fidx),
            )
        return _detect_single_frame_with_runtime(
            _extract_single_frame_rgb_np(frames_rgb_f32, fidx),
            frame_index=int(fidx),
            runtime_kind=runtime_kind,
            runtime_obj=runtime_obj,
            real_path=real_path,
            confidence=config.confidence,
            device=config.device,
            onnx_input_name=onnx_input_name,
            onnx_input_hw=onnx_input_hw,
        )

    if runtime_kind == "onnxruntime" and use_gpu_batch and remaining_indices and onnx_input_hw is not None:
        np = _require_numpy()
        in_h, in_w = onnx_input_hw
        src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
        idx_list = remaining_indices
        iob_dev_type = "cuda" if (gpu_target_dev is not None and getattr(gpu_target_dev, "type", "cuda") == "cuda") else "cpu"
        pos = 0
        while pos < len(idx_list):
            chunk_start = pos
            chunk_idx = idx_list[pos : pos + gpu_chunk_size]
            pos += len(chunk_idx)
            gpu_blob: Any = None
            try:
                gpu_blob, sc_b, px_b, py_b = _preprocess_onnx_batch_tensor(
                    frames_rgb_f32,
                    chunk_idx,
                    in_h=in_h,
                    in_w=in_w,
                    real_path=real_path,
                    target_device=gpu_target_dev,
                )
            except ValueError:
                raise
            except Exception:  # noqa: BLE001
                gpu_blob = None
                _soft_empty_cuda_cache()
                gpu_preprocess_failed = True
                remaining_indices = idx_list[chunk_start:]
                break

            if dynamic_batch and len(chunk_idx) > 1:
                raw_outputs = _run_ort_iobinding(
                    runtime_obj,
                    str(onnx_input_name),
                    gpu_blob,
                    device_type=iob_dev_type,
                    device_id=gpu_dev_idx,
                )
                if raw_outputs is None:
                    try:
                        raw_outputs = runtime_obj.run(
                            None,
                            {str(onnx_input_name): np.ascontiguousarray(gpu_blob.cpu().numpy(), dtype=np.float32)},
                        )
                    except Exception:  # noqa: BLE001
                        raw_outputs = None
                sliced = (
                    _slice_batch_onnx_outputs(raw_outputs, len(chunk_idx))
                    if isinstance(raw_outputs, list | tuple) and raw_outputs
                    else None
                )
                if sliced is not None:
                    for fidx, item_outs in zip(chunk_idx, sliced, strict=True):
                        dets, backend_tag = _decode_onnx_outputs_for_frame(
                            item_outs,
                            real_path=real_path,
                            in_h=in_h,
                            in_w=in_w,
                            confidence=config.confidence,
                            scale=sc_b,
                            pad_x=px_b,
                            pad_y=py_b,
                            src_w=src_w,
                            src_h=src_h,
                            frame_index=fidx,
                        )
                        all_dets.extend(dets)
                    del gpu_blob
                    continue
                # Dynamic-labeled graph rejected B > 1 -> fall through to per-slice zero-copy on prebuilt gpu_blob!
                dynamic_batch = False

            for sub_i, fidx in enumerate(chunk_idx):
                slice_blob = gpu_blob[sub_i : sub_i + 1]
                outs_s = _run_ort_iobinding(
                    runtime_obj,
                    str(onnx_input_name),
                    slice_blob,
                    device_type=iob_dev_type,
                    device_id=gpu_dev_idx,
                )
                if outs_s is None:
                    outs_s = runtime_obj.run(
                        None,
                        {str(onnx_input_name): np.ascontiguousarray(slice_blob.cpu().numpy(), dtype=np.float32)},
                    )
                if not isinstance(outs_s, list | tuple) or not outs_s:
                    raise ValueError("Malformed ONNX detector output: session returned empty output")
                dets, backend_tag = _decode_onnx_outputs_for_frame(
                    outs_s,
                    real_path=real_path,
                    in_h=in_h,
                    in_w=in_w,
                    confidence=config.confidence,
                    scale=sc_b,
                    pad_x=px_b,
                    pad_y=py_b,
                    src_w=src_w,
                    src_h=src_h,
                    frame_index=fidx,
                )
                all_dets.extend(dets)
            del gpu_blob
        else:
            remaining_indices = []

    if remaining_indices and runtime_kind == "onnxruntime" and dynamic_batch and len(remaining_indices) > 1 and onnx_input_hw is not None:
        np = _require_numpy()
        in_h, in_w = onnx_input_hw
        src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
        idx_list = remaining_indices
        pos = 0
        while pos < len(idx_list):
            chunk_idx = idx_list[pos : pos + batch_size]
            pos += len(chunk_idx)
            if len(chunk_idx) == 1:
                dets, backend_tag = _run_single_frame(chunk_idx[0])
                all_dets.extend(dets)
                continue

            if is_torch_in and not gpu_preprocess_failed:
                batch_inp, sc_b, px_b, py_b = _preprocess_onnx_batch_torch(
                    frames_rgb_f32, chunk_idx, in_h=in_h, in_w=in_w, real_path=real_path
                )
                metas = [(fidx, sc_b, px_b, py_b) for fidx in chunk_idx]
            else:
                chws: list[np.ndarray] = []
                metas = []
                for fidx in chunk_idx:
                    chw, sc, px, py = _preprocess_onnx_frame_chw(
                        _extract_single_frame_rgb_np(frames_rgb_f32, fidx), in_h=in_h, in_w=in_w, real_path=real_path
                    )
                    chws.append(chw)
                    metas.append((fidx, sc, px, py))
                batch_inp = np.ascontiguousarray(np.stack(chws, axis=0), dtype=np.float32)

            sliced: list[list[np.ndarray]] | None = None
            try:
                raw_outputs = runtime_obj.run(None, {str(onnx_input_name): batch_inp})
                if isinstance(raw_outputs, list | tuple) and raw_outputs:
                    sliced = _slice_batch_onnx_outputs(raw_outputs, len(chunk_idx))
            except Exception:  # noqa: BLE001
                sliced = None

            if sliced is None:
                # Transparent fallback to single-frame execution when a dynamic-labeled graph rejects B > 1.
                dynamic_batch = False
                for fidx in chunk_idx:
                    dets, backend_tag = _run_single_frame(fidx)
                    all_dets.extend(dets)
                for rem_fidx in idx_list[pos:]:
                    dets, backend_tag = _run_single_frame(rem_fidx)
                    all_dets.extend(dets)
                break

            for (fidx, sc, px, py), item_outs in zip(metas, sliced, strict=True):
                dets, backend_tag = _decode_onnx_outputs_for_frame(
                    item_outs,
                    real_path=real_path,
                    in_h=in_h,
                    in_w=in_w,
                    confidence=config.confidence,
                    scale=sc,
                    pad_x=px,
                    pad_y=py,
                    src_w=src_w,
                    src_h=src_h,
                    frame_index=fidx,
                )
                all_dets.extend(dets)
    elif remaining_indices:
        for fidx in remaining_indices:
            dets, backend_tag = _run_single_frame(int(fidx))
            all_dets.extend(dets)

    return all_dets, backend_tag, os.path.basename(real_path)


def _extract_portrait_crop(img_hwc: np.ndarray) -> np.ndarray:
    """Upper-center square portrait crop fallback (y0=0.04*H, side=min(W, 0.75*H), centered horizontally)."""
    np = _require_numpy()
    h, w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    side = max(1, min(w, int(round(0.75 * h))))
    y0 = max(0, min(h - side, int(round(0.04 * h))))
    x0 = max(0, (w - side) // 2)
    return np.ascontiguousarray(img_hwc[y0 : y0 + side, x0 : x0 + side], dtype=np.float32)


def _get_cached_detector_entry(
    detector_name: str | None = None,
) -> tuple[str, str, Any, str | None, tuple[int, int] | None] | None:
    """Resolve an in-memory cached detector without ever hitting disk."""
    with _DETECTOR_CACHE_LOCK:
        if not _DETECTOR_CACHE:
            return None
        chosen_key: tuple[str, int, int, str] | None = None
        chosen_val: tuple[str, Any] | None = None
        if detector_name:
            target_base = os.path.basename(str(detector_name))
            for key, val in reversed(_DETECTOR_CACHE.items()):
                if key[0] == detector_name or os.path.basename(key[0]) == target_base:
                    chosen_key, chosen_val = key, val
                    break
        if chosen_key is None or chosen_val is None:
            chosen_key, chosen_val = next(reversed(_DETECTOR_CACHE.items()))

    real_path = chosen_key[0]
    runtime_kind, runtime_obj = chosen_val
    onnx_input_name: str | None = None
    onnx_input_hw: tuple[int, int] | None = None
    if runtime_kind == "onnxruntime":
        onnx_input_name = runtime_obj.get_inputs()[0].name
        family_hint = os.path.basename(real_path).lower()
        onnx_input_hw = _resolve_onnx_input_hw(
            runtime_obj,
            "onnx_yunet" if "yunet" in family_hint else "onnx_generic",
        )
    return (real_path, runtime_kind, runtime_obj, onnx_input_name, onnx_input_hw)


def try_detect_single_face_crops(
    ref_images_nhwc_f32: np.ndarray,
    *,
    detector_name: str | None = None,
    crop_factor: float = 2.0,
    confidence: float = 0.35,
) -> list[np.ndarray] | None:
    """Detect and crop the primary face from each reference image using ONLY the in-memory detector cache.

    Never loads new weights from disk or network; returns ``None`` if no detector is cached.
    Preserves RGB (3-ch) or RGBA (4-ch) channels identically.
    """
    np = _require_numpy()
    entry = _get_cached_detector_entry(detector_name)
    if entry is None:
        return None
    real_path, runtime_kind, runtime_obj, onnx_input_name, onnx_input_hw = entry

    crops: list[np.ndarray] = []
    num_refs = int(ref_images_nhwc_f32.shape[0])
    for r_idx in range(num_refs):
        img = ref_images_nhwc_f32[r_idx]
        rgb_img = np.ascontiguousarray(img[..., :3], dtype=np.float32)
        h, w = int(rgb_img.shape[0]), int(rgb_img.shape[1])
        try:
            dets, _ = _detect_single_frame_with_runtime(
                rgb_img,
                frame_index=0,
                runtime_kind=runtime_kind,
                runtime_obj=runtime_obj,
                real_path=real_path,
                confidence=confidence,
                onnx_input_name=onnx_input_name,
                onnx_input_hw=onnx_input_hw,
            )
        except Exception:  # noqa: BLE001
            dets = []
        if not dets:
            crops.append(_extract_portrait_crop(img))
            continue
        best = max(dets, key=lambda d: (d.x1 - d.x0) * (d.y1 - d.y0))
        bw = best.x1 - best.x0
        bh = best.y1 - best.y0
        cx = 0.5 * (best.x0 + best.x1)
        cy = 0.5 * (best.y0 + best.y1)
        side = max(1, min(w, h, int(round(max(bw, bh) * float(crop_factor)))))
        x0 = max(0, min(w - side, int(round(cx - 0.5 * side))))
        y0 = max(0, min(h - side, int(round(cy - 0.5 * side))))
        crops.append(np.ascontiguousarray(img[y0 : y0 + side, x0 : x0 + side], dtype=np.float32))
    return crops


def try_detect_all_face_crops(
    ref_images_nhwc_f32: np.ndarray,
    *,
    detector_name: str | None = None,
    crop_factor: float = 2.0,
    confidence: float = 0.35,
    min_face_px: float = 12.0,
) -> list[RefFaceEntry] | None:
    """Detect and extract ALL faces per reference image (group photos & multi-view sheets) from cache.

    Masking RGBA ``alpha <= REF_IMAGES_ALPHA_MIN`` skips transparent backdrops cleanly; fully
    transparent reference batches degrade cleanly by returning ``[]``. Returns ``None`` if
    non-transparent references exist and no detector is currently cached.
    """
    np = _require_numpy()
    num_refs = int(ref_images_nhwc_f32.shape[0])
    has_non_transparent = False
    valid_refs: list[int] = []
    for r_idx in range(num_refs):
        img = ref_images_nhwc_f32[r_idx]
        if img.shape[-1] == 4:
            if float(np.mean(img[..., 3] > REF_IMAGES_ALPHA_MIN)) < REF_IMAGES_MIN_ALPHA_COVERAGE:
                continue
        has_non_transparent = True
        valid_refs.append(r_idx)
    if not has_non_transparent:
        return []

    entry = _get_cached_detector_entry(detector_name)
    if entry is None:
        return None
    real_path, runtime_kind, runtime_obj, onnx_input_name, onnx_input_hw = entry

    entries: list[RefFaceEntry] = []
    for r_idx in valid_refs:
        img = ref_images_nhwc_f32[r_idx]
        h, w = int(img.shape[0]), int(img.shape[1])
        alpha_r = np.ascontiguousarray(img[..., 3], dtype=np.float32) if img.shape[-1] == 4 else None
        rgb_src = np.ascontiguousarray(img[..., :3], dtype=np.float32)
        rgb_det = (
            np.ascontiguousarray(np.where(alpha_r[..., None] > REF_IMAGES_ALPHA_MIN, rgb_src, 0.5), dtype=np.float32)
            if alpha_r is not None
            else rgb_src
        )
        try:
            dets, _ = _detect_single_frame_with_runtime(
                rgb_det,
                frame_index=0,
                runtime_kind=runtime_kind,
                runtime_obj=runtime_obj,
                real_path=real_path,
                confidence=confidence,
                onnx_input_name=onnx_input_name,
                onnx_input_hw=onnx_input_hw,
            )
        except Exception:  # noqa: BLE001
            dets = []
        dets_filtered = [
            d
            for d in dets
            if math.sqrt(max(0.0, d.x1 - d.x0) * max(0.0, d.y1 - d.y0)) >= float(min_face_px)
        ]
        dets_filtered.sort(key=lambda d: (0.5 * (d.x0 + d.x1), 0.5 * (d.y0 + d.y1)))
        if not dets_filtered:
            crop = _extract_portrait_crop(img)
            torso = compute_torso_oklab_256(rgb_src, bbox=None, alpha_mask=alpha_r)
            entries.append(
                RefFaceEntry(
                    ref_index=int(r_idx),
                    bbox=(0.15 * w, 0.08 * h, 0.85 * w, 0.72 * h),
                    crop=crop,
                    kpts=None,
                    confidence=1.0,
                    torso_oklab=torso,
                )
            )
            continue

        for d in dets_filtered:
            bw = d.x1 - d.x0
            bh = d.y1 - d.y0
            cx = 0.5 * (d.x0 + d.x1)
            cy = 0.5 * (d.y0 + d.y1)
            side = max(1, min(w, h, int(round(max(bw, bh) * float(crop_factor)))))
            x0 = max(0, min(w - side, int(round(cx - 0.5 * side))))
            y0 = max(0, min(h - side, int(round(cy - 0.5 * side))))
            crop = np.ascontiguousarray(img[y0 : y0 + side, x0 : x0 + side], dtype=np.float32)
            crop_kpts = (
                tuple(float(d.kpts[i]) - float(x0 if i % 2 == 0 else y0) for i in range(10))
                if d.kpts is not None
                else None
            )
            torso = compute_torso_oklab_256(rgb_src, bbox=(d.x0, d.y0, d.x1, d.y1), alpha_mask=alpha_r)
            entries.append(
                RefFaceEntry(
                    ref_index=int(r_idx),
                    bbox=(float(d.x0), float(d.y0), float(d.x1), float(d.y1)),
                    crop=crop,
                    kpts=crop_kpts,
                    confidence=float(d.confidence),
                    torso_oklab=torso,
                )
            )
    return entries


# ── Frame Normalization & Public API ─────────────────────────────────────────


def _validate_frames_meta_nhwc(frames: Any) -> tuple[int, int, int, int, bool]:
    """Validate 4D ``[N, H, W, C]`` metadata & dtype WITHOUT triggering a full-tensor DtoH copy."""
    np = _require_numpy()
    is_torch = _is_torch_tensor(frames)
    if not is_torch and not isinstance(frames, np.ndarray):
        raise TypeError(f"frames must be a 4D numpy.ndarray or torch.Tensor, got {type(frames).__name__}")

    shape = getattr(frames, "shape", None)
    if shape is None or len(shape) != 4:
        raise ValueError(f"frames must be 4D [N, H, W, C], got shape {shape}")
    n, h, w, c = (int(d) for d in shape)
    if n < 1 or n > _MAX_NUM_FRAMES:
        raise ValueError(f"frames N={n} must be in [1, {_MAX_NUM_FRAMES}]")
    if h < _MIN_FRAME_DIM or h > _MAX_FRAME_DIM or w < _MIN_FRAME_DIM or w > _MAX_FRAME_DIM:
        raise ValueError(
            f"frames spatial dims ({h}, {w}) must be in [{_MIN_FRAME_DIM}, {_MAX_FRAME_DIM}]"
        )
    if c not in (3, 4):
        raise ValueError(f"frames must have 3 (RGB) or 4 (RGBA) channels, got {c}")

    if is_torch:
        import torch  # noqa: PLC0415

        if frames.dtype != torch.uint8 and not bool(frames.is_floating_point()):
            raise ValueError(f"frames must be floating-point or uint8, got dtype {frames.dtype}")
    else:
        if frames.dtype != np.uint8 and not np.issubdtype(frames.dtype, np.floating):
            raise ValueError(f"frames must be floating-point or uint8, got dtype {frames.dtype}")
    return n, h, w, c, is_torch


def _normalize_frames_nhwc(frames: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate 4D ``[N, H, W, C]`` (C=3 or 4) input into contiguous FP32 RGB ``[0, 1]`` + optional Alpha."""
    np = _require_numpy()
    if type(frames).__module__.startswith("torch") and hasattr(frames, "detach"):
        arr = frames.detach().cpu().numpy()
    elif isinstance(frames, np.ndarray):
        arr = frames
    else:
        raise TypeError(f"frames must be a 4D numpy.ndarray or torch.Tensor, got {type(frames).__name__}")

    if arr.ndim != 4:
        raise ValueError(f"frames must be 4D [N, H, W, C], got shape {arr.shape}")
    n, h, w, c = (int(d) for d in arr.shape)
    if n < 1 or n > _MAX_NUM_FRAMES:
        raise ValueError(f"frames N={n} must be in [1, {_MAX_NUM_FRAMES}]")
    if h < _MIN_FRAME_DIM or h > _MAX_FRAME_DIM or w < _MIN_FRAME_DIM or w > _MAX_FRAME_DIM:
        raise ValueError(
            f"frames spatial dims ({h}, {w}) must be in [{_MIN_FRAME_DIM}, {_MAX_FRAME_DIM}]"
        )
    if c not in (3, 4):
        raise ValueError(f"frames must have 3 (RGB) or 4 (RGBA) channels, got {c}")

    if arr.dtype == np.uint8:
        f32 = arr.astype(np.float32) / 255.0
    elif np.issubdtype(arr.dtype, np.floating):
        f32 = np.asarray(arr, dtype=np.float32)
        if not bool(np.isfinite(f32).all()):
            raise ValueError("frames contains NaN or Inf values")
    else:
        raise ValueError(f"frames must be floating-point or uint8, got dtype {arr.dtype}")

    rgb = np.ascontiguousarray(f32[..., :3], dtype=np.float32)
    alpha = np.ascontiguousarray(f32[..., 3:4], dtype=np.float32) if c == 4 else None
    return rgb, alpha


def _detect_eye_dist_px(det: RegionDetection) -> float | None:
    if det.kpts is None or len(det.kpts) < 4:
        return None
    return float(math.hypot(float(det.kpts[2]) - float(det.kpts[0]), float(det.kpts[3]) - float(det.kpts[1])))


def _transform_kpts_to_crop_norm(
    kpts: tuple[float, ...],
    box: Sequence[float],
    roll_deg: float,
) -> list[float] | None:
    bx, by, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if bw <= 1e-6 or bh <= 1e-6:
        return None
    cx = bx + 0.5 * bw
    cy = by + 0.5 * bh
    rad = math.radians(float(roll_deg))
    c_val = math.cos(rad)
    s_val = math.sin(rad)
    out: list[float] = []
    for idx in range(0, 10, 2):
        dx = float(kpts[idx]) - cx
        dy = float(kpts[idx + 1]) - cy
        rx = dx * c_val + dy * s_val
        ry = -dx * s_val + dy * c_val
        nx = 0.5 + rx / bw
        ny = 0.5 + ry / bh
        if not (math.isfinite(nx) and math.isfinite(ny)) or nx < -0.5 or nx > 1.5 or ny < -0.5 or ny > 1.5:
            return None
        out.extend((nx, ny))
    return out


def _apply_small_face_roll_gate_and_kpts_norm(
    seg: ShotSegment,
    seg_dets: Sequence[RegionDetection],
    *,
    num_frames: int,
    max_interp_gap: int,
) -> tuple[ShotSegment, list[list[list[float] | None]]]:
    """Zero ``roll_angles`` when matched track detections have ``eye_dist < 6px`` and compute ``kpts_norm``."""
    k_tracks = seg.num_tracks
    if k_tracks <= 0:
        return seg, []
    dets_by_frame: dict[int, list[RegionDetection]] = {}
    for d in seg_dets:
        dets_by_frame.setdefault(int(d.frame_index), []).append(d)

    rolls = seg.roll_angles.copy() if seg.roll_angles is not None else None
    track_kpts: list[list[list[float] | None]] = []
    gap_lim = max(2, int(max_interp_gap) * 2)

    for t in range(k_tracks):
        eye_dists: list[float] = []
        raw_norm_seq: list[list[float] | None] = [None] * int(num_frames)
        for lf in range(int(num_frames)):
            if float(seg.frame_weights[t, lf]) <= 0.0:
                continue
            bx, by, bw, bh = (float(v) for v in seg.crop_boxes[t, lf])
            rx, ry, rw, rh = (float(v) for v in seg.region_rects_norm[t, lf])
            fx = bx + (rx + 0.5 * rw) * bw
            fy = by + (ry + 0.5 * rh) * bh
            face_span = max(rw * bw, rh * bh, 20.0)
            tol = max(32.0, 0.75 * face_span)
            best_det: RegionDetection | None = None
            best_dist = tol + 1.0
            for d in dets_by_frame.get(lf, ()):
                dcx = 0.5 * (float(d.x0) + float(d.x1))
                dcy = 0.5 * (float(d.y0) + float(d.y1))
                dist = math.hypot(dcx - fx, dcy - fy)
                if dist < best_dist:
                    best_dist = dist
                    best_det = d
            if best_det is not None and best_det.kpts is not None:
                ed = _detect_eye_dist_px(best_det)
                if ed is not None:
                    eye_dists.append(ed)
                roll_val = float(rolls[t, lf]) if rolls is not None else 0.0
                if ed is not None and ed < KPTS_MIN_ROLL_EYE_PX:
                    roll_val = 0.0
                raw_norm_seq[lf] = _transform_kpts_to_crop_norm(best_det.kpts, seg.crop_boxes[t, lf], roll_val)

        if eye_dists:
            sorted_ed = sorted(eye_dists)
            med_ed = sorted_ed[len(sorted_ed) // 2]
            if med_ed < KPTS_MIN_ROLL_EYE_PX and rolls is not None:
                rolls[t, :] = 0.0

        # Linearly interpolate crop-normalized keypoints across detect_stride gaps for active frames.
        valid_frames = [lf for lf, val in enumerate(raw_norm_seq) if val is not None]
        if len(valid_frames) >= 2:
            for idx_v in range(len(valid_frames) - 1):
                a = valid_frames[idx_v]
                b = valid_frames[idx_v + 1]
                if 1 < (b - a) <= gap_lim:
                    pa = raw_norm_seq[a]
                    pb = raw_norm_seq[b]
                    if pa is not None and pb is not None:
                        span = float(b - a)
                        for mid in range(a + 1, b):
                            if float(seg.frame_weights[t, mid]) <= 0.0:
                                continue
                            u = float(mid - a) / span
                            interp = [(1.0 - u) * pa[j] + u * pb[j] for j in range(10)]
                            if all(-0.5 <= v <= 1.5 for v in interp):
                                raw_norm_seq[mid] = interp
        track_kpts.append(raw_norm_seq)

    if rolls is not None:
        seg = ShotSegment(
            frame_start=seg.frame_start,
            frame_end=seg.frame_end,
            num_tracks=seg.num_tracks,
            crop_boxes=seg.crop_boxes,
            region_rects_norm=seg.region_rects_norm,
            frame_weights=seg.frame_weights,
            roll_angles=rolls,
            track_areas=seg.track_areas,
            is_video_start=seg.is_video_start,
            is_video_end=seg.is_video_end,
            is_cut_start=seg.is_cut_start,
            is_cut_end=seg.is_cut_end,
        )
    return seg, track_kpts


def _plan_single_shot_native(
    *,
    native_lib: Any,
    num_frames: int,
    width: int,
    height: int,
    detections: Sequence[RegionDetection],
    det_cfg: FaceDetectConfig,
    effective_min_face_px: float,
    plan_flags: int,
    opts_bytes: bytes | None,
    frame_start: int,
    frame_end: int,
    total_frames: int,
) -> tuple[ShotSegment, list[list[list[float] | None]]]:
    np = _require_numpy()
    det_cls = capi.QFRegionDet
    plan_cls = capi.QFEnhancePlanRegionsParams
    filtered_dets = _filter_roll_spikes_per_shot(detections)
    num_dets = len(filtered_dets)
    if num_dets > 0:
        c_dets = (det_cls * num_dets)()
        for idx, d in enumerate(filtered_dets):
            c_dets[idx].x0 = float(d.x0)
            c_dets[idx].y0 = float(d.y0)
            c_dets[idx].x1 = float(d.x1)
            c_dets[idx].y1 = float(d.y1)
            c_dets[idx].confidence = float(d.confidence)
            c_dets[idx].frame_index = int(d.frame_index)
            if d.kpts is not None:
                c_dets[idx].has_kpts = 1
                for k_i, k_v in enumerate(d.kpts):
                    c_dets[idx].kpts[k_i] = float(k_v)
            else:
                c_dets[idx].has_kpts = 0
        det_ptr: Any = c_dets
    else:
        c_dets = None
        det_ptr = None

    max_r = det_cfg.max_faces
    out_crop_boxes = np.empty((max_r, num_frames, 4), dtype=np.float32)
    out_region_rects = np.empty((max_r, num_frames, 4), dtype=np.float32)
    out_frame_weights = np.empty((max_r, num_frames), dtype=np.float32)
    out_roll_angles = np.empty((max_r, num_frames), dtype=np.float32) if det_cfg.align_face else None
    out_track_areas = np.empty((max_r,), dtype=np.float32)
    out_num_tracks = ctypes.c_int32(0)

    params = plan_cls()
    params.struct_size = ctypes.sizeof(params)
    params.num_frames = int(num_frames)
    params.frame_width = int(width)
    params.frame_height = int(height)
    params.detections = det_ptr
    params.num_detections = int(num_dets)
    params.max_regions = int(max_r)
    params.crop_factor = float(det_cfg.crop_factor)
    params.min_region_px = float(effective_min_face_px)
    params.max_region_ratio = float(det_cfg.max_face_ratio)
    params.min_confidence = float(det_cfg.confidence)
    params.smooth_pos_window = _DEFAULT_SMOOTH_POS_WINDOW
    params.smooth_size_window = _DEFAULT_SMOOTH_SIZE_WINDOW
    params.smooth_weight_window = _DEFAULT_SMOOTH_WEIGHT_WINDOW
    params.flags = int(plan_flags)
    params.options_json = opts_bytes
    params.out_crop_boxes = _field_ptr(plan_cls, "out_crop_boxes", out_crop_boxes)
    params.out_crop_boxes_capacity = int(out_crop_boxes.nbytes)
    params.out_region_rects_norm = _field_ptr(plan_cls, "out_region_rects_norm", out_region_rects)
    params.out_region_rects_capacity = int(out_region_rects.nbytes)
    params.out_frame_weights = _field_ptr(plan_cls, "out_frame_weights", out_frame_weights)
    params.out_frame_weights_capacity = int(out_frame_weights.nbytes)
    params.out_roll_angles = _field_ptr(plan_cls, "out_roll_angles", out_roll_angles)
    params.out_roll_angles_capacity = int(out_roll_angles.nbytes) if out_roll_angles is not None else 0
    params.out_track_areas = _field_ptr(plan_cls, "out_track_areas", out_track_areas)
    params.out_track_areas_capacity = int(out_track_areas.nbytes)
    params.out_num_tracks = ctypes.pointer(out_num_tracks)

    st = native_lib.qf_enhance_plan_regions(ctypes.byref(params))
    raise_for_status(st, context="qf_enhance_plan_regions", detail=_safe_last_err(native_lib))

    k_tracks = int(out_num_tracks.value)
    if k_tracks < 0 or k_tracks > max_r:
        raise RuntimeError(f"qf_enhance_plan_regions returned invalid track count {k_tracks} (max={max_r})")

    seg = ShotSegment(
        frame_start=int(frame_start),
        frame_end=int(frame_end),
        num_tracks=k_tracks,
        crop_boxes=np.ascontiguousarray(out_crop_boxes[:k_tracks], dtype=np.float32),
        region_rects_norm=np.ascontiguousarray(out_region_rects[:k_tracks], dtype=np.float32),
        frame_weights=np.ascontiguousarray(out_frame_weights[:k_tracks], dtype=np.float32),
        roll_angles=(
            np.ascontiguousarray(out_roll_angles[:k_tracks], dtype=np.float32)
            if out_roll_angles is not None
            else None
        ),
        track_areas=tuple(float(v) for v in out_track_areas[:k_tracks]),
        is_video_start=(int(frame_start) == 0),
        is_video_end=(int(frame_end) == int(total_frames)),
        is_cut_start=(int(frame_start) > 0),
        is_cut_end=(int(frame_end) < int(total_frames)),
    )
    return _apply_small_face_roll_gate_and_kpts_norm(
        seg,
        filtered_dets,
        num_frames=int(num_frames),
        max_interp_gap=det_cfg.detect_stride,
    )


def plan_region_tracks_by_shots(
    detections: Sequence[RegionDetection],
    *,
    num_frames: int,
    src_size: tuple[int, int],
    shot_segments: Sequence[tuple[int, int]],
    config: FaceDetectConfig | FaceRefineConfig,
    lib: Any = None,
    options: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    effective_min_face_px: float | None = None,
) -> RegionTrackBundle:
    """Plan per-shot native region tracks via ``qf_enhance_plan_regions``.

    - Single-shot (``len(shot_segments) == 1``) strictly emits ``schema_version = 1``.
    - Multi-shot (``len(shot_segments) >= 2``) emits canonical ``schema_version = 2``
      with isolated per-shot ``ShotSegment`` records (0-face shots are legal).
    """
    if isinstance(config, FaceRefineConfig):
        det_cfg = config.to_detect_config()
    elif isinstance(config, FaceDetectConfig):
        det_cfg = config
    else:
        raise TypeError(f"config must be FaceDetectConfig or FaceRefineConfig, got {type(config).__name__}")

    total_frames = _validate_int_range(num_frames, "num_frames", 1, _MAX_NUM_FRAMES)
    sw, sh = (int(src_size[0]), int(src_size[1]))
    _validate_int_range(sw, "src_size[0]", _MIN_FRAME_DIM, _MAX_FRAME_DIM)
    _validate_int_range(sh, "src_size[1]", _MIN_FRAME_DIM, _MAX_FRAME_DIM)

    if not shot_segments:
        raise ValueError("shot_segments must be non-empty")
    segs_norm = [(int(s), int(e)) for s, e in shot_segments]
    cursor = 0
    for s, e in segs_norm:
        if s != cursor or e <= s or e > total_frames:
            raise ValueError(
                f"shot_segments {segs_norm} must form a contiguous partition of [0, {total_frames})"
            )
        cursor = e
    if cursor != total_frames:
        raise ValueError(f"shot_segments {segs_norm} do not cover [0, {total_frames})")

    native_lib = _require_enhance_lib(lib)
    v2_supported = _supports_enhance_v2_extensions(native_lib)
    plan_flags = QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL if det_cfg.align_face else 0
    plan_opts: dict[str, Any] = {
        "smooth_roll_window": KPTS_ROLL_SMOOTH_WINDOW,
        "max_roll_deg": KPTS_MAX_ROLL_DEG,
    }
    if v2_supported:
        plan_flags |= QF_ENHANCE_PLAN_FLAG_V2_TRACKER
        env_min_t = os.environ.get("QF_FACE_DETECT_MIN_TRACK_FRAMES", "").strip()
        min_track_val = int(env_min_t) if env_min_t else int(det_cfg.min_track_frames)
        min_track_val = max(1, min(64, min_track_val))
        plan_opts.update(
            {
                "min_track_frames": 1 if total_frames == 1 else min_track_val,
                "single_frame_conf_floor": float(det_cfg.single_frame_conf_floor),
                "max_scale_ratio": DEFAULT_MAX_SCALE_RATIO,
                "reach_frame_floor_frac": DEFAULT_REACH_FRAME_FLOOR_FRAC,
                "min_roll_eye_px": KPTS_MIN_ROLL_EYE_PX,
                "rep_area_p90_weight": DEFAULT_REP_AREA_P90_WEIGHT,
                "small_face_crop_px": DEFAULT_SMALL_FACE_CROP_PX,
                "small_face_crop_factor": DEFAULT_SMALL_FACE_CROP_FACTOR,
            }
        )
    if options is not None:
        if not isinstance(options, Mapping):
            raise ValueError(f"options must be a mapping or None, got {type(options).__name__}")
        plan_opts.update(dict(options))
    opts_bytes = _encode_options_json(plan_opts)

    eff_min_px = float(det_cfg.min_face_px if effective_min_face_px is None else effective_min_face_px)
    planned: list[ShotSegment] = []
    shot_track_kpts: list[list[list[list[float] | None]]] = []
    for seg_s, seg_e in segs_norm:
        seg_dets = [
            RegionDetection(
                x0=d.x0,
                y0=d.y0,
                x1=d.x1,
                y1=d.y1,
                confidence=d.confidence,
                frame_index=d.frame_index - seg_s,
                kpts=d.kpts,
            )
            for d in detections
            if seg_s <= d.frame_index < seg_e
        ]
        seg_out, seg_kpts = _plan_single_shot_native(
            native_lib=native_lib,
            num_frames=seg_e - seg_s,
            width=sw,
            height=sh,
            detections=seg_dets,
            det_cfg=det_cfg,
            effective_min_face_px=eff_min_px,
            plan_flags=plan_flags,
            opts_bytes=opts_bytes,
            frame_start=seg_s,
            frame_end=seg_e,
            total_frames=total_frames,
        )
        planned.append(seg_out)
        shot_track_kpts.append(seg_kpts)

    out_meta = dict(meta) if meta is not None else {}
    out_meta.setdefault("shot_cut_detect", bool(det_cfg.shot_cut_detect))
    out_meta["shot_segments"] = segs_norm
    if any(kpts is not None for seg_k in shot_track_kpts for tr_k in seg_k for kpts in tr_k):
        out_meta["shot_track_kpts_norm"] = shot_track_kpts

    if len(planned) == 1:
        seg0 = planned[0]
        return RegionTrackBundle(
            schema_version=REGION_TRACK_SCHEMA_VERSION,
            kind="face",
            num_frames=total_frames,
            src_size=(sw, sh),
            num_tracks=seg0.num_tracks,
            crop_boxes=seg0.crop_boxes,
            region_rects_norm=seg0.region_rects_norm,
            frame_weights=seg0.frame_weights,
            roll_angles=seg0.roll_angles,
            track_areas=seg0.track_areas,
            meta=out_meta,
        )

    return RegionTrackBundle(
        schema_version=REGION_TRACK_SCHEMA_VERSION_V2,
        kind="face",
        num_frames=total_frames,
        src_size=(sw, sh),
        num_tracks=sum(seg.num_tracks for seg in planned),
        meta=out_meta,
        segments=tuple(planned),
    )


def detect_face_tracks(
    frames: Any,
    config: FaceDetectConfig | FaceRefineConfig,
    *,
    lib: Any = None,
    options: Mapping[str, Any] | None = None,
    allowed_detector_roots: Sequence[str | os.PathLike[str]] | None = None,
) -> RegionTrackBundle:
    """Run strided detector inference, on-demand streaming SAHI, and native V2 track planning.

    Single-shot videos (including ``shot_cut_detect=False`` and single-frame images) emit
    ``schema_version = 1``; multi-shot videos with ``>= 2`` detected hard cuts emit
    ``schema_version = 2`` with isolated per-shot track planning.
    """
    if isinstance(config, FaceRefineConfig):
        det_cfg = config.to_detect_config()
    elif isinstance(config, FaceDetectConfig):
        det_cfg = config
    else:
        raise TypeError(f"config must be FaceDetectConfig or FaceRefineConfig, got {type(config).__name__}")

    num_frames, height, width, _channels, is_torch_in = _validate_frames_meta_nhwc(frames)
    # Keep torch.Tensor inputs on-device (zero full-tensor DtoH copy); normalize NumPy arrays once.
    detect_src: Any = frames if is_torch_in else _normalize_frames_nhwc(frames)[0]
    native_lib = _require_enhance_lib(lib)

    if det_cfg.shot_cut_detect and num_frames >= 2 * SHOT_CUT_MIN_FRAMES:
        shot_segments = _detect_shot_cuts(detect_src)
    else:
        shot_segments = [(0, int(num_frames))]

    stride = 1 if num_frames == 1 else det_cfg.detect_stride
    sample_set: set[int] = set()
    for seg_s, seg_e in shot_segments:
        seg_stride = 1 if (seg_e - seg_s) == 1 else stride
        sample_set.update(range(seg_s, seg_e, seg_stride))
        sample_set.add(seg_e - 1)
    sample_indices = sorted(sample_set)

    detections, backend_tag, detector_name = _run_detector_on_frames(
        detect_src,
        sample_indices,
        det_cfg,
        allowed_roots=allowed_detector_roots,
    )
    enable_distant_recall, run_sahi, sahi_mode = _should_enable_distant_recall(
        det_cfg,
        detections,
        num_sampled_frames=len(sample_indices),
        width=int(width),
        height=int(height),
    )
    if run_sahi:
        pass2_dets = _run_sahi_pass2_on_frames(
            detect_src,
            sample_indices,
            det_cfg,
            pass1_dets=detections,
            allowed_roots=allowed_detector_roots,
        )
        detections = _merge_frame_detections_nms(detections, pass2_dets)
    eff_min_face_px = (
        float(min(det_cfg.min_face_px, SAHI_MIN_RECALL_FACE_PX))
        if enable_distant_recall
        else float(det_cfg.min_face_px)
    )
    any_kpts = any(d.kpts is not None for d in detections)
    return plan_region_tracks_by_shots(
        detections,
        num_frames=int(num_frames),
        src_size=(int(width), int(height)),
        shot_segments=shot_segments,
        config=det_cfg,
        lib=native_lib,
        options=options,
        effective_min_face_px=eff_min_face_px,
        meta={
            "detector": detector_name,
            "backend": backend_tag,
            "detect_stride": int(stride),
            "has_kpts": bool(any_kpts),
            "shot_cut_detect": bool(det_cfg.shot_cut_detect),
            "sahi_mode": sahi_mode,
            "sahi_triggered": bool(run_sahi),
            "effective_min_face_px": float(eff_min_face_px),
        },
    )


# ── Pillar (b): Scale + Sharpness Adaptive Continuous Denoise Ramp ───────────


def _reflect_pad_1d(arr: np.ndarray, pad: int) -> np.ndarray:
    """Symmetric reflect padding along axis 0 that safely handles any length ``L >= 1``."""
    np = _require_numpy()
    length = int(arr.shape[0])
    if pad <= 0 or length <= 0:
        return arr
    if length == 1:
        return np.repeat(arr, 1 + 2 * pad, axis=0)
    idx_raw = np.arange(-pad, length + pad, dtype=np.int64)
    period = 2 * (length - 1)
    mod = np.mod(idx_raw, period)
    idx = np.where(mod >= length, period - mod, mod)
    return arr[idx]


def _smooth_reflect_1d(arr: np.ndarray, kernel: Sequence[float]) -> np.ndarray:
    """Apply a symmetric odd-length 1D smoothing kernel with reflect boundaries along axis 0."""
    np = _require_numpy()
    length = int(arr.shape[0])
    if length <= 1:
        return np.asarray(arr, dtype=np.float32).copy()
    k = np.asarray(kernel, dtype=np.float32)
    k = k / max(float(k.sum()), 1e-12)
    pad = len(k) // 2
    padded = _reflect_pad_1d(np.asarray(arr, dtype=np.float32), pad)
    out = np.zeros_like(arr, dtype=np.float32)
    for tap_idx, weight in enumerate(k):
        out += float(weight) * padded[tap_idx : tap_idx + length]
    return out


_ALPHA_SMOOTH_KERNEL_7: tuple[float, ...] = (1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0)
_COLOR_LOCK_KERNEL_5: tuple[float, ...] = (
    math.exp(-0.5 * (-2.0 / 1.2) ** 2),
    math.exp(-0.5 * (-1.0 / 1.2) ** 2),
    1.0,
    math.exp(-0.5 * (1.0 / 1.2) ** 2),
    math.exp(-0.5 * (2.0 / 1.2) ** 2),
)


def _smoothstep(x: Any, edge0: float, edge1: float) -> Any:
    np = _require_numpy()
    denom = max(float(edge1) - float(edge0), 1e-12)
    u = np.clip((x - float(edge0)) / denom, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _compute_roi_sharpness(
    src_seg_rgb_f32: np.ndarray,
    boxes: np.ndarray,
    rects: np.ndarray,
) -> np.ndarray:
    """Compute normalized local Laplacian sharpness ``S(t) = std(lap(Y)) / (std(Y) + 0.03)`` per frame."""
    np = _require_numpy()
    seg_len, src_h, src_w, _ = src_seg_rgb_f32.shape
    sharp = np.zeros((seg_len,), dtype=np.float32)
    for t in range(seg_len):
        bw = float(boxes[t, 2])
        bh = float(boxes[t, 3])
        fx0 = float(boxes[t, 0]) + float(rects[t, 0]) * bw
        fy0 = float(boxes[t, 1]) + float(rects[t, 1]) * bh
        fx1 = fx0 + float(rects[t, 2]) * bw
        fy1 = fy0 + float(rects[t, 3]) * bh
        ix0 = max(0, min(src_w - 1, int(math.floor(fx0))))
        iy0 = max(0, min(src_h - 1, int(math.floor(fy0))))
        ix1 = max(ix0 + 1, min(src_w, int(math.ceil(fx1))))
        iy1 = max(iy0 + 1, min(src_h, int(math.ceil(fy1))))
        roi = src_seg_rgb_f32[t, iy0:iy1, ix0:ix1, :3]
        y = (0.299 * roi[..., 0] + 0.587 * roi[..., 1] + 0.114 * roi[..., 2]).astype(np.float32, copy=False)
        while max(y.shape[0], y.shape[1]) >= 256 and min(y.shape[0], y.shape[1]) >= 6:
            h2 = (y.shape[0] // 2) * 2
            w2 = (y.shape[1] // 2) * 2
            y = 0.25 * (
                y[0:h2:2, 0:w2:2]
                + y[0:h2:2, 1:w2:2]
                + y[1:h2:2, 0:w2:2]
                + y[1:h2:2, 1:w2:2]
            )
        if y.shape[0] < 3 or y.shape[1] < 3:
            sharp[t] = 0.0
            continue
        lap = y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:] - 4.0 * y[1:-1, 1:-1]
        sharp[t] = float(np.std(lap)) / (float(np.std(y)) + 0.03)
    return sharp


def _compute_adaptive_alpha(
    src_seg_rgb_f32: np.ndarray,
    boxes: np.ndarray,
    rects: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed per-frame adaptive refinement ramp ``alpha[t]``, ``face_px[t]``, and ``sharp[t]``."""
    np = _require_numpy()
    _seg_len, src_h, src_w, _ = src_seg_rgb_f32.shape
    face_w = rects[:, 2] * boxes[:, 2]
    face_h = rects[:, 3] * boxes[:, 3]
    face_px = np.sqrt(np.maximum(1.0, face_w * face_h)).astype(np.float32)

    eff_sharp_px = max(
        ADAPTIVE_MIN_EFF_SHARP_PX,
        min(ADAPTIVE_SHARP_FACE_PX, ADAPTIVE_MAX_FRAME_RATIO * float(min(src_h, src_w))),
    )
    u_s = np.clip((face_px - ADAPTIVE_SMALL_FACE_PX) / max(eff_sharp_px - ADAPTIVE_SMALL_FACE_PX, 1e-6), 0.0, 1.0)
    alpha_scale = (1.0 - (3.0 * u_s * u_s - 2.0 * u_s * u_s * u_s)).astype(np.float32)

    sharp = _compute_roi_sharpness(src_seg_rgb_f32, boxes, rects)
    # Tiny far-shot faces (<= ADAPTIVE_SMALL_FACE_PX) have inflated discrete pixel-grid
    # Laplacian solely from low pixel count; attenuate sharpness discount by (1 - alpha_scale).
    alpha_sharp = (
        1.0 - 0.70 * (1.0 - alpha_scale) * _smoothstep(sharp, ADAPTIVE_SHARP_BLUR, ADAPTIVE_SHARP_CRISP)
    ).astype(np.float32)
    blur_rescue = (
        ADAPTIVE_RESCUE_MAX * (1.0 - _smoothstep(sharp, ADAPTIVE_RESCUE_BLUR_LO, ADAPTIVE_RESCUE_BLUR_HI))
    ).astype(np.float32)

    raw_alpha = np.clip(np.maximum(alpha_scale * alpha_sharp, blur_rescue), 0.0, 1.0).astype(np.float32)
    if weights is not None:
        vis_f = (weights > 1e-4).astype(np.float32)
        raw_alpha = (raw_alpha * vis_f).astype(np.float32, copy=False)
        alpha = np.clip(_smooth_reflect_1d(raw_alpha, _ALPHA_SMOOTH_KERNEL_7), 0.0, 1.0).astype(np.float32)
        alpha = (alpha * vis_f).astype(np.float32, copy=False)
    else:
        alpha = np.clip(_smooth_reflect_1d(raw_alpha, _ALPHA_SMOOTH_KERNEL_7), 0.0, 1.0).astype(np.float32)
    return alpha, face_px, sharp


# ── Pillar (c): 5-Layer Multi-Character 1:1 FaceID, OKLab Torso & Hungarian ──


@dataclass(frozen=True)
class RefFaceEntry:
    """Single extracted reference face crop paired with crop-space keypoints and 256-D torso."""

    ref_index: int
    bbox: tuple[float, float, float, float]
    crop: np.ndarray
    kpts: tuple[float, ...] | None
    confidence: float
    torso_oklab: np.ndarray | None
    arc_emb: np.ndarray | None = None


@dataclass(frozen=True)
class PrototypeBank:
    """Clustered identity bank aggregating multi-angle views while forbidding same-photo merges."""

    bank_id: int
    ref_indices: tuple[int, ...]
    rep_entry: RefFaceEntry
    arc_emb: np.ndarray | None
    torso_oklab: np.ndarray | None
    rep_crop_1hwc: np.ndarray
    center_x_hint: float


_ARCFACE_DST_5PT: tuple[tuple[float, float], ...] = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)


def _read_pb_varint(buf: bytes, pos: int, end: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("Malformed protobuf varint")
    raise ValueError("Truncated protobuf varint")


def _skip_pb_field(buf: bytes, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:
        _v, pos = _read_pb_varint(buf, pos, end)
        return pos
    if wire_type == 1:
        if pos + 8 > end:
            raise ValueError("Truncated protobuf 64-bit field")
        return pos + 8
    if wire_type == 2:
        length, pos = _read_pb_varint(buf, pos, end)
        if pos + length > end:
            raise ValueError("Truncated protobuf length field")
        return pos + length
    if wire_type == 5:
        if pos + 4 > end:
            raise ValueError("Truncated protobuf 32-bit field")
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


def _scan_pb_tensor_external(buf: bytes, pos: int, end: int) -> bool:
    while pos < end:
        tag, pos = _read_pb_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 13 and wire_type == 2:
            length, sub_start = _read_pb_varint(buf, pos, end)
            if sub_start + length > end:
                raise ValueError("Truncated TensorProto.external_data")
            if length > 0:
                return True
            pos = sub_start + length
        elif field_num == 14 and wire_type == 0:
            loc_val, pos = _read_pb_varint(buf, pos, end)
            if loc_val == 1:
                return True
        else:
            pos = _skip_pb_field(buf, pos, end, wire_type)
    return False


_MAX_ONNX_PB_DEPTH = 32


def _scan_pb_sparse_tensor_external(buf: bytes, pos: int, end: int) -> bool:
    while pos < end:
        tag, pos = _read_pb_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num in (1, 2) and wire_type == 2:
            length, ts = _read_pb_varint(buf, pos, end)
            if ts + length > end:
                raise ValueError("Truncated SparseTensorProto tensor field")
            if _scan_pb_tensor_external(buf, ts, ts + length):
                return True
            pos = ts + length
        else:
            pos = _skip_pb_field(buf, pos, end, wire_type)
    return False


def _scan_pb_node_external(buf: bytes, pos: int, end: int, *, depth: int = 0) -> bool:
    if depth > _MAX_ONNX_PB_DEPTH:
        raise ValueError("ONNX protobuf nesting depth exceeded")
    while pos < end:
        tag, pos = _read_pb_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 5 and wire_type == 2:
            length, attr_s = _read_pb_varint(buf, pos, end)
            attr_e = attr_s + length
            if attr_e > end:
                raise ValueError("Truncated AttributeProto")
            apos = attr_s
            while apos < attr_e:
                atag, apos = _read_pb_varint(buf, apos, attr_e)
                afield = atag >> 3
                awire = atag & 0x07
                if afield in (5, 10) and awire == 2:
                    tlen, ts = _read_pb_varint(buf, apos, attr_e)
                    if ts + tlen > attr_e:
                        raise ValueError("Truncated TensorProto in AttributeProto")
                    if _scan_pb_tensor_external(buf, ts, ts + tlen):
                        return True
                    apos = ts + tlen
                elif afield in (6, 11) and awire == 2:
                    glen, gs = _read_pb_varint(buf, apos, attr_e)
                    if gs + glen > attr_e:
                        raise ValueError("Truncated GraphProto in AttributeProto")
                    if _scan_pb_graph_external(buf, gs, gs + glen, depth=depth + 1):
                        return True
                    apos = gs + glen
                elif afield in (22, 23) and awire == 2:
                    slen, ss = _read_pb_varint(buf, apos, attr_e)
                    if ss + slen > attr_e:
                        raise ValueError("Truncated SparseTensorProto in AttributeProto")
                    if _scan_pb_sparse_tensor_external(buf, ss, ss + slen):
                        return True
                    apos = ss + slen
                else:
                    apos = _skip_pb_field(buf, apos, attr_e, awire)
            pos = attr_e
        else:
            pos = _skip_pb_field(buf, pos, end, wire_type)
    return False


def _scan_pb_graph_external(buf: bytes, pos: int, end: int, *, depth: int = 0) -> bool:
    if depth > _MAX_ONNX_PB_DEPTH:
        raise ValueError("ONNX protobuf nesting depth exceeded")
    while pos < end:
        tag, pos = _read_pb_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 5 and wire_type == 2:
            length, ts = _read_pb_varint(buf, pos, end)
            if ts + length > end:
                raise ValueError("Truncated GraphProto.initializer")
            if _scan_pb_tensor_external(buf, ts, ts + length):
                return True
            pos = ts + length
        elif field_num == 15 and wire_type == 2:
            length, ss = _read_pb_varint(buf, pos, end)
            if ss + length > end:
                raise ValueError("Truncated GraphProto.sparse_initializer")
            if _scan_pb_sparse_tensor_external(buf, ss, ss + length):
                return True
            pos = ss + length
        elif field_num == 1 and wire_type == 2:
            length, ns = _read_pb_varint(buf, pos, end)
            if ns + length > end:
                raise ValueError("Truncated GraphProto.node")
            if _scan_pb_node_external(buf, ns, ns + length, depth=depth):
                return True
            pos = ns + length
        else:
            pos = _skip_pb_field(buf, pos, end, wire_type)
    return False


def _onnx_has_external_data(real_path: str) -> bool:
    """Detect ONNX external tensor references via fail-closed protobuf wire inspection + literal guard."""
    with open(real_path, "rb") as fh:
        data = fh.read()
    if b"external_data" in data or b".onnx_data" in data:
        return True
    try:
        pos = 0
        end = len(data)
        while pos < end:
            tag, pos = _read_pb_varint(data, pos, end)
            field_num = tag >> 3
            wire_type = tag & 0x07
            if field_num == 7 and wire_type == 2:
                length, gs = _read_pb_varint(data, pos, end)
                if gs + length > end:
                    return True
                if _scan_pb_graph_external(data, gs, gs + length):
                    return True
                pos = gs + length
            else:
                pos = _skip_pb_field(data, pos, end, wire_type)
    except ValueError:
        return True
    return False


def _reject_path_traversal_or_unc(raw: str, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if "\x00" in raw:
        raise ValueError(f"{label} must not contain NUL bytes")
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise ValueError(f"{label} rejects UNC network paths: {raw!r}")
    parts = [p for p in raw.replace("\\", "/").split("/") if p]
    if ".." in parts:
        raise ValueError(f"{label} rejects parent directory traversal '..': {raw!r}")
    return raw


def validate_face_id_model_path(
    model_path: str | os.PathLike[str] | None,
    *,
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
) -> str:
    """Fail-closed validation for lightweight FaceID ONNX model paths (<=128 MiB, no external data)."""
    if model_path is None:
        raise FileNotFoundError(
            f"No FaceID ONNX model path provided (recommended: {FACE_ID_ONNX_FILENAME})."
        )
    if not isinstance(model_path, str | os.PathLike):
        raise ValueError(f"face_id_model must be a path string or PathLike, got {type(model_path).__name__}")
    raw = _reject_path_traversal_or_unc(os.fspath(model_path), "face_id_model")
    expanded = os.path.expanduser(raw)
    if os.path.islink(expanded) and not os.path.exists(expanded):
        raise ValueError(f"face_id_model is a broken symlink: {raw!r}")
    real_path = os.path.realpath(expanded)
    if allowed_roots is not None:
        roots = [os.path.realpath(os.path.expanduser(os.fspath(r))) for r in allowed_roots]
        inside_any = False
        for root in roots:
            try:
                if os.path.commonpath([root, real_path]) == root and real_path != root:
                    inside_any = True
                    break
            except ValueError:
                continue
        if not inside_any:
            raise ValueError(f"face_id_model path {raw!r} resolves outside allowed roots")
    if not os.path.exists(real_path):
        raise FileNotFoundError(f"FaceID ONNX file not found: {raw!r}")
    try:
        st = os.stat(real_path)
    except OSError as exc:
        raise ValueError(f"Cannot stat FaceID ONNX file {raw!r}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"face_id_model is not a regular file: {raw!r}")
    ext = os.path.splitext(real_path)[1].lower()
    if ext != ".onnx":
        raise ValueError(f"Unsupported FaceID model extension {ext!r}; expected '.onnx'")
    if st.st_size <= 0 or st.st_size > MAX_FACE_ID_ONNX_BYTES:
        raise ValueError(
            f"FaceID ONNX file size {st.st_size} bytes is outside allowed range (1..{MAX_FACE_ID_ONNX_BYTES})"
        )
    if _onnx_has_external_data(real_path):
        raise ValueError(f"FaceID ONNX model {raw!r} uses forbidden external_data references")
    return real_path


def _resolve_face_id_model_path(
    setting: str | None,
    *,
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
    detector_path: str | None = None,
    warn_missing: bool = True,
) -> str | None:
    """Resolve optional FaceID ONNX file; returns ``None`` cleanly on missing file in ``'auto'`` mode."""
    if setting in (None, "off", "left_to_right", "by_track_order"):
        return None
    if setting != "auto":
        return validate_face_id_model_path(setting, allowed_roots=allowed_roots)

    candidate_dirs: list[str] = []
    env_dir = os.environ.get("QF_FACE_ID_MODELS_DIR", "").strip()
    if env_dir:
        _reject_path_traversal_or_unc(env_dir, "QF_FACE_ID_MODELS_DIR")
        expanded_env = os.path.expanduser(env_dir)
        if os.path.islink(expanded_env) and not os.path.exists(expanded_env):
            raise ValueError(f"QF_FACE_ID_MODELS_DIR is a broken symlink: {env_dir!r}")
        real_env = os.path.realpath(expanded_env)
        if allowed_roots is not None:
            roots = [os.path.realpath(os.path.expanduser(os.fspath(r))) for r in allowed_roots]
            inside_any = False
            for r in roots:
                try:
                    if os.path.commonpath([r, real_env]) == r:
                        inside_any = True
                        break
                except ValueError:
                    continue
            if not inside_any:
                raise ValueError(f"QF_FACE_ID_MODELS_DIR {env_dir!r} resolves outside allowed roots")
        candidate_dirs.append(real_env)
    if detector_path and os.path.dirname(str(detector_path)):
        candidate_dirs.append(os.path.realpath(os.path.dirname(str(detector_path))))

    for d_path in candidate_dirs:
        cand = os.path.join(d_path, FACE_ID_ONNX_FILENAME)
        eff_roots = allowed_roots if allowed_roots is not None else [d_path]
        try:
            return validate_face_id_model_path(cand, allowed_roots=eff_roots)
        except FileNotFoundError:
            continue

    log_fn = _logger.warning if warn_missing else _logger.debug
    log_fn(
        "Optional FaceID model %s not found; degrading gracefully to 256-D OKLab Torso + Hungarian matching.",
        FACE_ID_ONNX_FILENAME,
    )
    return None


def _validate_and_normalize_ref_images(ref_images: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Fail-closed validation of ``ref_images`` BEFORE copying to CPU FP32 (blocks Host RAM OOM DoS).

    Strict pre-copy order:
    ``ndim == 4 -> is_floating_point() -> channels in (3, 4) -> 1 <= R <= 8 ->
    16 <= H_r, W_r <= 16384 -> R * H_r * W_r <= 64_000_000 -> .cpu().float() -> isfinite``.
    """
    np = _require_numpy()
    is_torch = type(ref_images).__module__.startswith("torch") and hasattr(ref_images, "detach")
    if not is_torch and not isinstance(ref_images, np.ndarray):
        raise ValueError(
            f"ref_images must be a 4D floating-point numpy.ndarray or torch.Tensor, got {type(ref_images).__name__}"
        )

    raw_shape = getattr(ref_images, "shape", None)
    if raw_shape is None or len(raw_shape) != 4:
        raise ValueError(f"ref_images must be 4D [R, H, W, C], got shape {raw_shape!r}")

    if is_torch:
        if not bool(ref_images.is_floating_point()):
            raise ValueError(f"ref_images must be floating-point, got dtype {ref_images.dtype}")
    elif not np.issubdtype(ref_images.dtype, np.floating):
        raise ValueError(f"ref_images must be floating-point, got dtype {ref_images.dtype}")

    r_cnt, h_r, w_r, c_r = (int(d) for d in raw_shape)
    if c_r not in (3, 4):
        raise ValueError(f"ref_images must have 3 (RGB) or 4 (RGBA) channels, got {c_r}")
    if r_cnt < 1 or r_cnt > REF_IMAGES_MAX_COUNT:
        raise ValueError(f"ref_images count R={r_cnt} must be in [1, {REF_IMAGES_MAX_COUNT}]")
    if h_r < _MIN_FRAME_DIM or h_r > REF_IMAGES_MAX_DIM or w_r < _MIN_FRAME_DIM or w_r > REF_IMAGES_MAX_DIM:
        raise ValueError(
            f"ref_images spatial dims ({h_r}, {w_r}) must be in [{_MIN_FRAME_DIM}, {REF_IMAGES_MAX_DIM}]"
        )
    total_pixels = r_cnt * h_r * w_r
    if total_pixels > REF_IMAGES_MAX_TOTAL_PIXELS:
        raise ValueError(
            f"ref_images total pixel count {total_pixels} exceeds safety cap {REF_IMAGES_MAX_TOTAL_PIXELS}"
        )

    if is_torch:
        arr = np.ascontiguousarray(ref_images.detach().cpu().float().numpy(), dtype=np.float32)
    else:
        arr = np.ascontiguousarray(ref_images, dtype=np.float32)

    if not bool(np.isfinite(arr).all()):
        raise ValueError("ref_images contains NaN or Inf values")

    rgb = np.ascontiguousarray(np.clip(arr[..., :3], 0.0, 1.0), dtype=np.float32)
    alpha = np.ascontiguousarray(arr[..., 3], dtype=np.float32) if c_r == 4 else None
    return rgb, alpha


def _resize_hwc_bilinear(img_hwc: np.ndarray, dst_h: int, dst_w: int) -> np.ndarray:
    np = _require_numpy()
    src_h, src_w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    if src_h == dst_h and src_w == dst_w:
        return np.ascontiguousarray(img_hwc, dtype=np.float32)
    ys = np.linspace(0.0, max(0, src_h - 1), dst_h, dtype=np.float32)
    xs = np.linspace(0.0, max(0, src_w - 1), dst_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = img_hwc[y0[:, None], x0[None, :]] * (1.0 - wx) + img_hwc[y0[:, None], x1[None, :]] * wx
    bot = img_hwc[y1[:, None], x0[None, :]] * (1.0 - wx) + img_hwc[y1[:, None], x1[None, :]] * wx
    return np.ascontiguousarray(top * (1.0 - wy) + bot * wy, dtype=np.float32)


def _srgb_to_oklab_np(rgb_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized sRGB ``[0, 1]`` to perceptual OKLab ``(L, a, b)``."""
    np = _require_numpy()
    c = np.clip(rgb_f32, 0.0, 1.0).astype(np.float32, copy=False)
    lin = np.where(c <= 0.04045, c * (1.0 / 12.92), ((c + 0.055) * (1.0 / 1.055)) ** 2.4)
    r_ch = lin[..., 0]
    g_ch = lin[..., 1]
    b_ch = lin[..., 2]
    l_cone = np.cbrt(np.maximum(0.4122214708 * r_ch + 0.5363325363 * g_ch + 0.0514459929 * b_ch, 0.0))
    m_cone = np.cbrt(np.maximum(0.2119034982 * r_ch + 0.6806995451 * g_ch + 0.1073969566 * b_ch, 0.0))
    s_cone = np.cbrt(np.maximum(0.0883024619 * r_ch + 0.2817188376 * g_ch + 0.6299787005 * b_ch, 0.0))
    ok_l = 0.2104542553 * l_cone + 0.7936177850 * m_cone - 0.0040720468 * s_cone
    ok_a = 1.9779984951 * l_cone - 2.4285922050 * m_cone + 0.4505937099 * s_cone
    ok_b = 0.0259040371 * l_cone + 0.7827717662 * m_cone - 0.8086757660 * s_cone
    return ok_l, ok_a, ok_b


def compute_torso_oklab_256(
    img_hwc_f32: np.ndarray,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    alpha_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute a 256-D (4x8x8) L2-normalized OKLab torso color histogram with strict RGBA alpha masking.

    Transparent backdrop pixels (``alpha <= REF_IMAGES_ALPHA_MIN``) are masked out completely so
    black, white, or chroma transparent backgrounds yield identical 256-D vectors. Fully transparent
    images cleanly return ``None``.
    """
    np = _require_numpy()
    h, w = int(img_hwc_f32.shape[0]), int(img_hwc_f32.shape[1])
    if h < 1 or w < 1:
        return None
    eff_alpha = alpha_mask
    if eff_alpha is None and img_hwc_f32.shape[-1] == 4:
        eff_alpha = img_hwc_f32[..., 3]
    if eff_alpha is not None and float(np.mean(eff_alpha > REF_IMAGES_ALPHA_MIN)) < REF_IMAGES_MIN_ALPHA_COVERAGE:
        return None

    if bbox is not None:
        x0, y0, x1, y1 = (float(v) for v in bbox)
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        cx = 0.5 * (x0 + x1)
        if (float(h) - y1) >= 0.35 * bh:
            tx0 = max(0, int(round(cx - 0.9 * bw)))
            tx1 = min(w, int(round(cx + 0.9 * bw)))
            ty0 = max(0, min(h - 1, int(round(y1 + 0.1 * bh))))
            ty1 = min(h, int(round(y1 + 2.0 * bh)))
        else:
            tx0 = max(0, int(round(0.10 * w)))
            tx1 = min(w, int(round(0.90 * w)))
            ty0 = max(0, int(round(0.72 * h)))
            ty1 = h
    else:
        tx0 = max(0, int(round(0.10 * w)))
        tx1 = min(w, int(round(0.90 * w)))
        ty0 = max(0, int(round(0.72 * h)))
        ty1 = h

    if ty1 <= ty0:
        ty0 = max(0, h - max(1, h // 4))
        ty1 = h
    if tx1 <= tx0:
        tx0, tx1 = 0, w

    roi_rgb = np.ascontiguousarray(img_hwc_f32[ty0:ty1, tx0:tx1, :3], dtype=np.float32)
    if eff_alpha is not None:
        roi_valid = eff_alpha[ty0:ty1, tx0:tx1] > REF_IMAGES_ALPHA_MIN
        if bool(np.any(roi_valid)):
            sel_rgb = roi_rgb[roi_valid]
        else:
            all_valid = eff_alpha > REF_IMAGES_ALPHA_MIN
            if not bool(np.any(all_valid)):
                return None
            sel_rgb = np.ascontiguousarray(img_hwc_f32[..., :3][all_valid], dtype=np.float32)
    else:
        sel_rgb = roi_rgb.reshape(-1, 3)

    if sel_rgb.size == 0:
        return None
    ok_l, ok_a, ok_b = _srgb_to_oklab_np(sel_rgb)
    bins_l, bins_a, bins_b = TORSO_OKLAB_BINS
    bl = np.clip(np.floor(ok_l * float(bins_l)).astype(np.int32), 0, bins_l - 1)
    ba = np.clip(np.floor(((ok_a + 0.35) / 0.70) * float(bins_a)).astype(np.int32), 0, bins_a - 1)
    bb = np.clip(np.floor(((ok_b + 0.35) / 0.70) * float(bins_b)).astype(np.int32), 0, bins_b - 1)
    flat_idx = bl * (bins_a * bins_b) + ba * bins_b + bb
    hist = np.bincount(flat_idx, minlength=bins_l * bins_a * bins_b).astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm < 1e-8 or not math.isfinite(norm):
        return None
    return np.ascontiguousarray(hist / norm, dtype=np.float32)


def _warp_face_112_5pt(crop_rgb_f32: np.ndarray, kpts: Sequence[float] | None) -> np.ndarray:
    """Align RGB ``[H, W, 3]`` face crop into canonical ``[112, 112, 3]`` ArcFace coordinates (0 OpenCV)."""
    np = _require_numpy()
    rgb = np.clip(np.asarray(crop_rgb_f32[..., :3], dtype=np.float32), 0.0, 1.0)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if kpts is None or len(kpts) != 10:
        return _resize_hwc_bilinear(rgb, 112, 112)

    src = np.array([(float(kpts[2 * i]), float(kpts[2 * i + 1])) for i in range(5)], dtype=np.float64)
    dst = np.array(_ARCFACE_DST_5PT, dtype=np.float64)
    if not bool(np.isfinite(src).all()) or float(np.linalg.norm(src[1] - src[0])) < 1.0:
        return _resize_hwc_bilinear(rgb, 112, 112)

    # Fit 4-DOF similarity transform: dst = [a, -b; b, a] @ src + [tx, ty]
    a_mat = np.zeros((10, 4), dtype=np.float64)
    b_vec = np.zeros((10,), dtype=np.float64)
    for i in range(5):
        sx, sy = src[i, 0], src[i, 1]
        a_mat[2 * i] = [sx, -sy, 1.0, 0.0]
        a_mat[2 * i + 1] = [sy, sx, 0.0, 1.0]
        b_vec[2 * i] = dst[i, 0]
        b_vec[2 * i + 1] = dst[i, 1]
    sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    a_v, b_v, tx, ty = (float(v) for v in sol)
    det = a_v * a_v + b_v * b_v
    if det < 1e-8 or not math.isfinite(det):
        return _resize_hwc_bilinear(rgb, 112, 112)

    inv_det = 1.0 / det
    inv_a = a_v * inv_det
    inv_b = -b_v * inv_det
    gx, gy = np.meshgrid(np.arange(112, dtype=np.float64), np.arange(112, dtype=np.float64), indexing="xy")
    dx = gx - tx
    dy = gy - ty
    sx_map = np.clip(inv_a * dx - inv_b * dy, 0.0, float(max(0, w - 1)))
    sy_map = np.clip(inv_b * dx + inv_a * dy, 0.0, float(max(0, h - 1)))

    x0 = np.floor(sx_map).astype(np.int32)
    y0 = np.floor(sy_map).astype(np.int32)
    x1 = np.minimum(x0 + 1, max(0, w - 1))
    y1 = np.minimum(y0 + 1, max(0, h - 1))
    wx = (sx_map - x0)[..., None].astype(np.float32)
    wy = (sy_map - y0)[..., None].astype(np.float32)
    top = rgb[y0, x0] * (1.0 - wx) + rgb[y0, x1] * wx
    bot = rgb[y1, x0] * (1.0 - wx) + rgb[y1, x1] * wx
    return np.ascontiguousarray(top * (1.0 - wy) + bot * wy, dtype=np.float32)


def _extract_arcface_embeddings_oneshot(
    model_real_path: str,
    aligned_112_nhwc: np.ndarray,
    *,
    device: str | None = None,
) -> np.ndarray:
    """Run one-shot FaceID inference with ``try...finally`` session disposal and finite/shape validation."""
    np = _require_numpy()
    if aligned_112_nhwc.ndim != 4 or aligned_112_nhwc.shape[1:] != (112, 112, 3):
        raise ValueError(f"FaceID expects [N, 112, 112, 3] input crops, got {aligned_112_nhwc.shape}")
    n = int(aligned_112_nhwc.shape[0])
    if n == 0:
        return np.zeros((0, 512), dtype=np.float32)

    try:
        import onnxruntime as ort  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required when running FaceID ONNX embeddings."
        ) from exc

    nchw = np.ascontiguousarray(
        (aligned_112_nhwc.transpose(0, 3, 1, 2) * 255.0 - 127.5) * (1.0 / 127.5),
        dtype=np.float32,
    )
    providers = _select_ort_providers(device)
    avail_fn = getattr(ort, "get_available_providers", None)
    if callable(avail_fn):
        avail = set(avail_fn())
        filtered = [p for p in providers if p in avail]
        providers = filtered or ["CPUExecutionProvider"]
    provider_specs = _build_ort_provider_specs(providers)
    sess: Any = None
    try:
        if provider_specs != providers:
            try:
                sess = ort.InferenceSession(model_real_path, providers=provider_specs)
            except Exception:  # noqa: BLE001
                sess = None
        if sess is None:
            try:
                sess = ort.InferenceSession(model_real_path, providers=providers)
            except Exception:  # noqa: BLE001
                if providers == ["CPUExecutionProvider"]:
                    raise
                sess = ort.InferenceSession(model_real_path, providers=["CPUExecutionProvider"])
        inputs = sess.get_inputs()
        if not inputs:
            raise ValueError("Malformed FaceID ONNX model: no inputs declared")
        in_name = str(inputs[0].name)
        in_shape = tuple(getattr(inputs[0], "shape", ()) or ())
        if len(in_shape) == 4:
            for idx_d, exp_d in ((1, 3), (2, 112), (3, 112)):
                if isinstance(in_shape[idx_d], int) and in_shape[idx_d] > 0 and in_shape[idx_d] != exp_d:
                    raise ValueError(f"FaceID ONNX input shape mismatch: expected dim[{idx_d}]=={exp_d}, got {in_shape}")

        raw_out: Any = None
        if n == 1 or not isinstance(in_shape[0], int) or in_shape[0] <= 0 or in_shape[0] == n:
            try:
                outs = sess.run(None, {in_name: nchw})
                if isinstance(outs, list | tuple) and outs:
                    cand = np.asarray(outs[0], dtype=np.float32)
                    if cand.ndim == 2 and cand.shape[0] == n:
                        raw_out = cand
            except Exception:  # noqa: BLE001
                if n == 1:
                    raise
        if raw_out is None:
            per_item: list[np.ndarray] = []
            for i in range(n):
                outs_i = sess.run(None, {in_name: nchw[i : i + 1]})
                if not isinstance(outs_i, list | tuple) or not outs_i:
                    raise ValueError("FaceID ONNX returned empty output")
                arr_i = np.asarray(outs_i[0], dtype=np.float32)
                if arr_i.ndim != 2 or arr_i.shape[0] != 1:
                    raise ValueError(f"Malformed FaceID ONNX output shape {arr_i.shape} for single input")
                per_item.append(arr_i[0])
            raw_out = np.ascontiguousarray(np.stack(per_item, axis=0), dtype=np.float32)

        if raw_out.ndim != 2 or raw_out.shape[0] != n or raw_out.shape[1] != 512:
            raise ValueError(f"Malformed FaceID ONNX output shape {raw_out.shape}; expected ({n}, 512)")
        if not bool(np.isfinite(raw_out).all()):
            raise ValueError("FaceID ONNX model output contains NaN or Inf values")
        norms = np.maximum(np.linalg.norm(raw_out, axis=1, keepdims=True), 1e-8)
        return np.ascontiguousarray(raw_out / norms, dtype=np.float32)
    finally:
        if sess is not None:
            del sess
        _soft_empty_cuda_cache()


def _l2_normalize_vec(vec: np.ndarray | None) -> np.ndarray | None:
    np = _require_numpy()
    if vec is None:
        return None
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8 or not math.isfinite(norm):
        return None
    return np.ascontiguousarray((vec / norm).astype(np.float32), dtype=np.float32)


def _build_prototype_banks(entries: Sequence[RefFaceEntry]) -> list[PrototypeBank]:
    """Cluster multi-view reference entries (``cos >= 0.55``) while forbidding same-image merges."""
    np = _require_numpy()
    clusters: list[list[RefFaceEntry]] = []
    cluster_arc_means: list[np.ndarray | None] = []
    cluster_ref_sets: list[set[int]] = []

    for ent in entries:
        best_c = -1
        best_sim = -1.0
        if ent.arc_emb is not None:
            for c_idx, c_mean in enumerate(cluster_arc_means):
                if c_mean is None or ent.ref_index in cluster_ref_sets[c_idx]:
                    continue
                sim = float(np.dot(ent.arc_emb, c_mean))
                if sim >= FACE_ID_BANK_MERGE_COS and sim > best_sim:
                    best_sim = sim
                    best_c = c_idx
        if best_c >= 0:
            clusters[best_c].append(ent)
            cluster_ref_sets[best_c].add(int(ent.ref_index))
            arc_list = [e.arc_emb for e in clusters[best_c] if e.arc_emb is not None]
            if arc_list:
                cluster_arc_means[best_c] = _l2_normalize_vec(np.mean(np.stack(arc_list, axis=0), axis=0))
        else:
            clusters.append([ent])
            cluster_ref_sets.append({int(ent.ref_index)})
            cluster_arc_means.append(ent.arc_emb)

    banks: list[PrototypeBank] = []
    for bank_id, cl in enumerate(clusters):
        rep = max(cl, key=lambda e: float(e.confidence) * max(1.0, (e.bbox[2] - e.bbox[0]) * (e.bbox[3] - e.bbox[1])))
        arc_list = [e.arc_emb for e in cl if e.arc_emb is not None]
        arc_mean = _l2_normalize_vec(np.mean(np.stack(arc_list, axis=0), axis=0)) if arc_list else None
        torso_list = [e.torso_oklab for e in cl if e.torso_oklab is not None]
        torso_mean = _l2_normalize_vec(np.mean(np.stack(torso_list, axis=0), axis=0)) if torso_list else None
        rep_rgb = np.ascontiguousarray(np.clip(rep.crop[..., :3], 0.0, 1.0)[None], dtype=np.float32)
        banks.append(
            PrototypeBank(
                bank_id=bank_id,
                ref_indices=tuple(sorted(cluster_ref_sets[bank_id])),
                rep_entry=rep,
                arc_emb=arc_mean,
                torso_oklab=torso_mean,
                rep_crop_1hwc=rep_rgb,
                center_x_hint=0.5 * (rep.bbox[0] + rep.bbox[2]),
            )
        )
    return banks


def _hungarian_max_weight_1to1(scores: np.ndarray, *, min_score: float = 0.0) -> list[tuple[int, int]]:
    """Pure-NumPy exact O(n^3) Hungarian maximum-weight bipartite 1:1 matching."""
    np = _require_numpy()
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        return []
    k_rows, p_cols = (int(scores.shape[0]), int(scores.shape[1]))
    clean = np.where(scores >= float(min_score), scores, 0.0).astype(np.float64, copy=False)
    dim = max(k_rows, p_cols)
    padded = np.zeros((dim, dim), dtype=np.float64)
    padded[:k_rows, :p_cols] = clean
    max_val = float(np.max(padded))
    cost = max_val - padded

    # 1-indexed Jonker-Volgenant / Kuhn-Munkres potential algorithm.
    inf = 1e18
    u = [0.0] * (dim + 1)
    v = [0.0] * (dim + 1)
    p = [0] * (dim + 1)
    way = [0] * (dim + 1)
    for i in range(1, dim + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (dim + 1)
        used = [False] * (dim + 1)
        row_c = cost[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            cur_row = cost[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, dim + 1):
                if not used[j]:
                    cur = float(cur_row[j - 1]) - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(dim + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
        _ = row_c

    row_to_col: dict[int, int] = {}
    for j in range(1, dim + 1):
        if p[j] != 0:
            row_to_col[p[j] - 1] = j - 1
    out: list[tuple[int, int]] = []
    for r in range(k_rows):
        c = row_to_col.get(r, -1)
        if 0 <= c < p_cols and float(scores[r, c]) >= float(min_score):
            out.append((r, c))
    return out


def _arcface_scale_weight(face_px: float) -> float:
    if float(face_px) >= FACE_ID_ARC_FULL_PX:
        return 1.0
    t = (float(face_px) - FACE_ID_ARC_MIN_PX) / max(FACE_ID_ARC_FULL_PX - FACE_ID_ARC_MIN_PX, 1e-6)
    return max(FACE_ID_ARC_MIN_WEIGHT, min(1.0, FACE_ID_ARC_MIN_WEIGHT + (1.0 - FACE_ID_ARC_MIN_WEIGHT) * t))


def _compute_combined_pair_similarity(
    *,
    face_px: float,
    track_arc: np.ndarray | None,
    track_torso: np.ndarray | None,
    bank_arc: np.ndarray | None,
    bank_torso: np.ndarray | None,
) -> float:
    np = _require_numpy()
    has_arc = track_arc is not None and bank_arc is not None
    has_torso = track_torso is not None and bank_torso is not None
    if not has_arc and not has_torso:
        return -1.0
    cos_arc = float(np.dot(track_arc, bank_arc)) if has_arc else 0.0
    cos_torso = float(np.dot(track_torso, bank_torso)) if has_torso else 0.0
    if has_arc and has_torso:
        w_arc = _arcface_scale_weight(face_px)
        return float(w_arc * cos_arc + (1.0 - w_arc) * cos_torso)
    return cos_arc if has_arc else cos_torso


def _match_track_group_against_banks(
    track_ids: Sequence[tuple[int, int]],
    track_arc: Mapping[tuple[int, int], np.ndarray | None],
    track_torso: Mapping[tuple[int, int], np.ndarray | None],
    track_px: Mapping[tuple[int, int], float],
    banks: Sequence[PrototypeBank],
    *,
    thresh: float,
    ambiguity_margin: float = ANCHOR_AMBIGUITY_MARGIN,
    excluded_bank_track_ids: Mapping[int, tuple[int, int]] | None = None,
    min_bank_px_for_track: Mapping[tuple[int, int], float] | None = None,
    bank_face_px: Mapping[int, float] | None = None,
) -> dict[tuple[int, int], PrototypeBank]:
    """Run scale-adaptive similarity + Hungarian 1:1 + ``0.06`` ambiguity guard for one track group."""
    np = _require_numpy()
    k_cnt = len(track_ids)
    p_cnt = len(banks)
    if k_cnt == 0 or p_cnt == 0:
        return {}

    scores = np.full((k_cnt, p_cnt), -1.0, dtype=np.float32)
    for ki, tid in enumerate(track_ids):
        min_b_px = min_bank_px_for_track.get(tid, 0.0) if min_bank_px_for_track is not None else 0.0
        for pi, bank in enumerate(banks):
            if excluded_bank_track_ids is not None and excluded_bank_track_ids.get(bank.bank_id) == tid:
                continue
            if bank_face_px is not None and bank_face_px.get(bank.bank_id, 0.0) < min_b_px:
                continue
            scores[ki, pi] = _compute_combined_pair_similarity(
                face_px=track_px.get(tid, 64.0),
                track_arc=track_arc.get(tid),
                track_torso=track_torso.get(tid),
                bank_arc=bank.arc_emb,
                bank_torso=bank.torso_oklab,
            )

    pairs = _hungarian_max_weight_1to1(scores, min_score=float(thresh))
    matched: dict[tuple[int, int], PrototypeBank] = {}
    for ki, pi in pairs:
        s_best = float(scores[ki, pi])
        best_bank = banks[pi]
        # Ambiguity margin >= 0.06 against distinct competing identity banks prevents character swaps.
        ambiguous = False
        for pj, other_bank in enumerate(banks):
            if pj == pi:
                continue
            s_other = float(scores[ki, pj])
            if s_other < 0.0:
                continue
            mutual = -1.0
            if best_bank.arc_emb is not None and other_bank.arc_emb is not None:
                mutual = float(np.dot(best_bank.arc_emb, other_bank.arc_emb))
            elif best_bank.torso_oklab is not None and other_bank.torso_oklab is not None:
                mutual = float(np.dot(best_bank.torso_oklab, other_bank.torso_oklab))
            if mutual < ANCHOR_DISTINCT_SIM_CAP and (s_best - s_other) < float(ambiguity_margin):
                ambiguous = True
                break
        if not ambiguous:
            matched[track_ids[ki]] = best_bank
    return matched


@dataclass(frozen=True)
class _TrackRepInfo:
    tid: tuple[int, int]
    seg_idx: int
    track_idx: int
    first_active_cx: float
    rep_face_px: float
    best_face_px: float
    best_sharp: float
    best_crop_1hwc: np.ndarray
    top_frames_112: tuple[np.ndarray, ...]
    top_weights: tuple[float, ...]
    torso_oklab: np.ndarray | None


def _compute_frontal_score_from_kpts(kpts: Sequence[float] | None) -> float:
    if kpts is None or len(kpts) != 10:
        return 0.7
    le_x, le_y, re_x, re_y, nx = (float(kpts[0]), float(kpts[1]), float(kpts[2]), float(kpts[3]), float(kpts[4]))
    d_eye = math.hypot(re_x - le_x, re_y - le_y)
    if d_eye < 1e-4:
        return 0.5
    eye_mid_x = 0.5 * (le_x + re_x)
    sym = max(0.05, 1.0 - min(0.95, 2.0 * abs(nx - eye_mid_x) / d_eye))
    return sym


def _collect_track_rep_info(
    *,
    seg_idx: int,
    seg: ShotSegment,
    track_idx: int,
    src_seg: np.ndarray,
    boxes: np.ndarray,
    rects: np.ndarray,
    weights: np.ndarray,
    rolls: np.ndarray | None,
    face_px: np.ndarray,
    sharp: np.ndarray,
    t_star: int,
    med_px: float,
    native_lib: Any,
    anchor_h: int,
    anchor_w: int,
    track_kpts_norm: Sequence[list[float] | None] | None,
) -> _TrackRepInfo:
    """Gather Top-5 sharpest-frontal crops & 256-D OKLab torso for one track."""
    np = _require_numpy()
    tid = (seg_idx, track_idx)
    active_indices = [int(i) for i in range(seg.num_frames) if float(weights[i]) > 1e-4]
    if not active_indices:
        active_indices = [int(t_star)]
    first_f = active_indices[0]
    first_cx = float(boxes[first_f, 0]) + 0.5 * float(boxes[first_f, 2])

    scored_frames: list[tuple[float, int]] = []
    for lf in active_indices:
        frontal = _compute_frontal_score_from_kpts(
            track_kpts_norm[lf] if (track_kpts_norm is not None and lf < len(track_kpts_norm)) else None
        )
        area_f = max(1.0, float(face_px[lf]) * float(face_px[lf]))
        q = (float(sharp[lf]) + 1e-4) * frontal * math.sqrt(area_f)
        scored_frames.append((q, lf))
    scored_frames.sort(key=lambda item: item[0], reverse=True)
    top_k = scored_frames[: min(FACE_ID_TOP_K_FRAMES, len(scored_frames))]

    top_112: list[np.ndarray] = []
    top_w: list[float] = []
    torso_vecs: list[np.ndarray] = []
    best_crop_1hwc: np.ndarray | None = None

    for rank_i, (q_val, lf) in enumerate(top_k):
        box_1 = np.ascontiguousarray(boxes[lf : lf + 1], dtype=np.float32)
        roll_1 = np.ascontiguousarray(rolls[lf : lf + 1], dtype=np.float32) if rolls is not None else None
        crop_1 = _crop_region_native(
            native_lib=native_lib,
            src_frames_f32=src_seg[lf : lf + 1],
            boxes=box_1,
            rolls=roll_1,
            canvas_h=anchor_h,
            canvas_w=anchor_w,
            pad_to_frames=0,
        )
        if rank_i == 0:
            best_crop_1hwc = np.ascontiguousarray(crop_1[:1], dtype=np.float32)
        k_norm = (
            track_kpts_norm[lf] if (track_kpts_norm is not None and lf < len(track_kpts_norm)) else None
        )
        k_crop_px = (
            [float(k_norm[j]) * float(anchor_w if j % 2 == 0 else anchor_h) for j in range(10)]
            if k_norm is not None
            else None
        )
        top_112.append(_warp_face_112_5pt(crop_1[0], k_crop_px))
        top_w.append(max(q_val, 1e-6))
        t_vec = compute_torso_oklab_256(crop_1[0], bbox=None)
        if t_vec is not None:
            torso_vecs.append(t_vec)

    assert best_crop_1hwc is not None
    torso_agg = _l2_normalize_vec(np.mean(np.stack(torso_vecs, axis=0), axis=0)) if torso_vecs else None
    return _TrackRepInfo(
        tid=tid,
        seg_idx=seg_idx,
        track_idx=track_idx,
        first_active_cx=first_cx,
        rep_face_px=float(med_px),
        best_face_px=float(face_px[t_star]),
        best_sharp=float(sharp[t_star]),
        best_crop_1hwc=best_crop_1hwc,
        top_frames_112=tuple(top_112),
        top_weights=tuple(top_w),
        torso_oklab=torso_agg,
    )


def _resolve_face_id_anchors_for_bundle(
    *,
    segments: Sequence[ShotSegment],
    rgb: np.ndarray,
    ref_rgb: np.ndarray | None,
    ref_alpha: np.ndarray | None,
    track_metrics: Mapping[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, int, float]],
    self_candidate_ids: set[tuple[int, int]],
    ref_cfg: RegionRefineConfig,
    bundle_meta: Mapping[str, Any],
    anchor_h: int,
    anchor_w: int,
    native_lib: Any,
    detect_device: str | None = None,
) -> dict[tuple[int, int], np.ndarray | None]:
    """Execute the 5-layer multi-character 1:1 identity matcher deterministically on host."""
    np = _require_numpy()
    anchors_out: dict[tuple[int, int], np.ndarray | None] = {}

    env_match = os.environ.get("QF_FACE_REF_MATCH_MODE", "").strip().lower()
    eff_match_mode = ref_cfg.ref_match_mode
    if ref_cfg.face_id_model in ("left_to_right", "by_track_order"):
        eff_match_mode = str(ref_cfg.face_id_model)
    elif eff_match_mode == "auto" and env_match in VALID_REF_MATCH_MODES:
        eff_match_mode = env_match

    # Build Layer-1 external RefFaceEntry list (handles RGBA masks & group photos).
    ext_entries: list[RefFaceEntry] = []
    if ref_rgb is not None:
        ref_in = (
            np.concatenate([ref_rgb, ref_alpha[..., None]], axis=-1) if ref_alpha is not None else ref_rgb
        )
        det_entries = try_detect_all_face_crops(ref_in, detector_name=bundle_meta.get("detector"))
        if det_entries is None:
            det_entries = []
            for r_idx in range(int(ref_in.shape[0])):
                img_r = ref_in[r_idx]
                if img_r.shape[-1] == 4 and float(np.mean(img_r[..., 3] > REF_IMAGES_ALPHA_MIN)) < REF_IMAGES_MIN_ALPHA_COVERAGE:
                    continue
                rgb_r = np.ascontiguousarray(img_r[..., :3], dtype=np.float32)
                alpha_r = np.ascontiguousarray(img_r[..., 3], dtype=np.float32) if img_r.shape[-1] == 4 else None
                crop_r = _extract_portrait_crop(img_r)
                torso_r = compute_torso_oklab_256(rgb_r, bbox=None, alpha_mask=alpha_r)
                if torso_r is None and alpha_r is not None:
                    continue
                det_entries.append(
                    RefFaceEntry(
                        ref_index=int(r_idx),
                        bbox=(0.15 * img_r.shape[1], 0.08 * img_r.shape[0], 0.85 * img_r.shape[1], 0.72 * img_r.shape[0]),
                        crop=crop_r,
                        kpts=None,
                        confidence=1.0,
                        torso_oklab=torso_r,
                    )
                )
        ext_entries = list(det_entries)

    shot_track_kpts = bundle_meta.get("shot_track_kpts_norm")

    def _collect_tid(tid: tuple[int, int]) -> _TrackRepInfo:
        s_i, t_i = tid
        seg = segments[s_i]
        alpha_t, face_px, sharp, t_star, med_px = track_metrics[tid]
        _ = alpha_t
        kpts_seq = (
            shot_track_kpts[s_i][t_i]
            if isinstance(shot_track_kpts, Sequence) and s_i < len(shot_track_kpts) and t_i < len(shot_track_kpts[s_i])
            else None
        )
        return _collect_track_rep_info(
            seg_idx=s_i,
            seg=seg,
            track_idx=t_i,
            src_seg=rgb[seg.frame_start : seg.frame_end],
            boxes=np.ascontiguousarray(seg.crop_boxes[t_i], dtype=np.float32),
            rects=np.ascontiguousarray(seg.region_rects_norm[t_i], dtype=np.float32),
            weights=np.ascontiguousarray(seg.frame_weights[t_i], dtype=np.float32),
            rolls=np.ascontiguousarray(seg.roll_angles[t_i], dtype=np.float32) if seg.roll_angles is not None else None,
            face_px=face_px,
            sharp=sharp,
            t_star=t_star,
            med_px=med_px,
            native_lib=native_lib,
            anchor_h=anchor_h,
            anchor_w=anchor_w,
            track_kpts_norm=kpts_seq,
        )

    # Layer 3 Fast Path: 1 single-face external ref + 1 track in "auto" mode -> 0 ms direct bind!
    if (
        len(ext_entries) == 1
        and len(track_metrics) == 1
        and eff_match_mode == "auto"
    ):
        only_tid = next(iter(track_metrics.keys()))
        rep_rgb = np.ascontiguousarray(np.clip(ext_entries[0].crop[..., :3], 0.0, 1.0), dtype=np.float32)
        resized = _resize_hwc_bilinear(rep_rgb, anchor_h, anchor_w)
        anchors_out[only_tid] = np.ascontiguousarray(resized[None], dtype=np.float32)
        return anchors_out

    # Determine which tracks participate in matching (external refs or cross-shot self-anchoring).
    has_single_shot_zoom_cand = any(
        tid in self_candidate_ids and segments[tid[0]].num_frames >= 2 for tid in track_metrics
    )
    need_self = bool(self_candidate_ids) and (len(track_metrics) >= 2 or has_single_shot_zoom_cand)
    if not ext_entries and not need_self:
        return anchors_out

    active_tids: list[tuple[int, int]] = []
    for tid, (alpha_t, _fp, _sh, _ts, _mpx) in track_metrics.items():
        will_diff = (not ref_cfg.adaptive_denoise) or (float(np.max(alpha_t)) >= ADAPTIVE_SKIP_ALPHA)
        if tid in self_candidate_ids or will_diff or ext_entries:
            active_tids.append(tid)
    if not active_tids:
        return anchors_out

    track_reps: dict[tuple[int, int], _TrackRepInfo] = {tid: _collect_tid(tid) for tid in active_tids}

    # Layer 4 deterministic fallback (left_to_right / by_track_order) skips FaceID runtime completely (0 ms).
    if eff_match_mode in ("left_to_right", "by_track_order") and ext_entries:
        banks = _build_prototype_banks(ext_entries)
        ordered_banks = sorted(
            banks,
            key=(lambda b: (b.rep_entry.ref_index, b.center_x_hint))
            if eff_match_mode == "left_to_right"
            else (lambda b: b.bank_id),
        )
        for seg_idx, seg in enumerate(segments):
            seg_tids = [(seg_idx, ti) for ti in range(seg.num_tracks) if (seg_idx, ti) in track_reps]
            if eff_match_mode == "left_to_right":
                seg_tids.sort(key=lambda tid: (track_reps[tid].first_active_cx, tid[1]))
            for tid, bank in zip(seg_tids, ordered_banks, strict=False):
                resized = _resize_hwc_bilinear(bank.rep_crop_1hwc[0], anchor_h, anchor_w)
                anchors_out[tid] = np.ascontiguousarray(resized[None], dtype=np.float32)
        return anchors_out

    # Resolve optional FaceID ONNX model (`try...finally` immediate disposal + graceful missing fallback).
    det_path = bundle_meta.get("detector")
    face_id_real = _resolve_face_id_model_path(
        ref_cfg.face_id_model if isinstance(ref_cfg.face_id_model, str | None) else os.fspath(ref_cfg.face_id_model),
        detector_path=str(det_path) if det_path else None,
        warn_missing=bool(ext_entries),
    )
    track_arc: dict[tuple[int, int], np.ndarray | None] = {tid: None for tid in track_reps}
    if face_id_real is not None:
        batch_crops_112: list[np.ndarray] = []
        ext_slices: list[int] = []
        for ent in ext_entries:
            ext_slices.append(len(batch_crops_112))
            batch_crops_112.append(_warp_face_112_5pt(np.ascontiguousarray(ent.crop[..., :3], dtype=np.float32), ent.kpts))
        track_slices: list[tuple[tuple[int, int], int, int, tuple[float, ...]]] = []
        for tid, rep in track_reps.items():
            s_i = len(batch_crops_112)
            batch_crops_112.extend(rep.top_frames_112)
            e_i = len(batch_crops_112)
            track_slices.append((tid, s_i, e_i, rep.top_weights))
        if batch_crops_112:
            embs = _extract_arcface_embeddings_oneshot(
                face_id_real,
                np.ascontiguousarray(np.stack(batch_crops_112, axis=0), dtype=np.float32),
                device=detect_device,
            )
            ext_entries = [
                RefFaceEntry(
                    ref_index=ent.ref_index,
                    bbox=ent.bbox,
                    crop=ent.crop,
                    kpts=ent.kpts,
                    confidence=ent.confidence,
                    torso_oklab=ent.torso_oklab,
                    arc_emb=embs[idx_e],
                )
                for idx_e, ent in enumerate(ext_entries)
            ]
            for tid, s_i, e_i, w_tup in track_slices:
                w_arr = np.asarray(w_tup, dtype=np.float32)[:, None]
                agg = np.sum(embs[s_i:e_i] * w_arr, axis=0)
                track_arc[tid] = _l2_normalize_vec(agg)

    track_torso = {tid: rep.torso_oklab for tid, rep in track_reps.items()}
    track_px = {tid: rep.rep_face_px for tid, rep in track_reps.items()}

    # External prototype matching per shot (preserves 1:1 per-shot matching).
    if ext_entries:
        banks = _build_prototype_banks(ext_entries)
        for seg_idx, seg in enumerate(segments):
            seg_tids = [(seg_idx, ti) for ti in range(seg.num_tracks) if (seg_idx, ti) in track_reps]
            if not seg_tids:
                continue
            if len(banks) == 1 and len(seg_tids) == 1:
                resized = _resize_hwc_bilinear(banks[0].rep_crop_1hwc[0], anchor_h, anchor_w)
                anchors_out[seg_tids[0]] = np.ascontiguousarray(resized[None], dtype=np.float32)
                continue
            ext_matches = _match_track_group_against_banks(
                seg_tids,
                track_arc,
                track_torso,
                track_px,
                banks,
                thresh=ANCHOR_EXT_SIM_THRESH,
            )
            for tid, bank in ext_matches.items():
                resized = _resize_hwc_bilinear(bank.rep_crop_1hwc[0], anchor_h, anchor_w)
                anchors_out[tid] = np.ascontiguousarray(resized[None], dtype=np.float32)

    # Layer 3 Cross-Shot Re-ID + >=64px Self-Anchor for remaining unmatched tracks.
    self_banks: list[PrototypeBank] = []
    self_bank_tid: dict[int, tuple[int, int]] = {}
    self_bank_px: dict[int, float] = {}
    for b_idx, tid in enumerate(sorted(self_candidate_ids)):
        rep = track_reps.get(tid)
        if rep is None:
            continue
        self_banks.append(
            PrototypeBank(
                bank_id=b_idx,
                ref_indices=(tid[0],),
                rep_entry=RefFaceEntry(
                    ref_index=tid[0],
                    bbox=(0.0, 0.0, float(anchor_w), float(anchor_h)),
                    crop=rep.best_crop_1hwc[0],
                    kpts=None,
                    confidence=1.0,
                    torso_oklab=rep.torso_oklab,
                    arc_emb=track_arc.get(tid),
                ),
                arc_emb=track_arc.get(tid),
                torso_oklab=rep.torso_oklab,
                rep_crop_1hwc=rep.best_crop_1hwc,
                center_x_hint=rep.first_active_cx,
            )
        )
        self_bank_tid[b_idx] = tid
        self_bank_px[b_idx] = rep.best_face_px

    if self_banks:
        for seg_idx, seg in enumerate(segments):
            unmatched_tids = [
                (seg_idx, ti)
                for ti in range(seg.num_tracks)
                if (seg_idx, ti) in track_reps and (seg_idx, ti) not in anchors_out
            ]
            if not unmatched_tids:
                continue
            min_px_req = {tid: ANCHOR_MIN_SCALE_GAIN * track_reps[tid].rep_face_px for tid in unmatched_tids}
            reid_matches = _match_track_group_against_banks(
                unmatched_tids,
                track_arc,
                track_torso,
                track_px,
                self_banks,
                thresh=ANCHOR_SELF_SIM_THRESH,
                excluded_bank_track_ids=self_bank_tid,
                min_bank_px_for_track=min_px_req,
                bank_face_px=self_bank_px,
            )
            for tid, bank in reid_matches.items():
                anchors_out[tid] = bank.rep_crop_1hwc

            # Same-track zoom fallback (>= 64px crisp close-up self-anchor only; <64px stays None!).
            for tid in unmatched_tids:
                if tid in anchors_out or seg.num_frames < 2 or tid not in self_candidate_ids:
                    continue
                rep = track_reps[tid]
                weights = np.ascontiguousarray(seg.frame_weights[tid[1]], dtype=np.float32)
                _alpha_t, face_px, sharp, _ts, _mpx = track_metrics[tid]
                active_px = face_px[weights > 0.5]
                if active_px.size == 0:
                    active_px = face_px
                p25_px = float(np.percentile(active_px, 25))
                if (
                    rep.best_face_px >= ANCHOR_MIN_SCALE_GAIN * p25_px
                    and rep.best_face_px >= ANCHOR_MIN_FACE_PX
                    and rep.best_sharp >= ANCHOR_MIN_SHARP
                ):
                    anchors_out[tid] = rep.best_crop_1hwc

    return anchors_out


# ── Pillar (d): Temporal Chunking, Low-VRAM Guard, Lighting Lock & Native Stitch ─


def _get_free_vram_bytes(device_index: int | None = None) -> int | None:
    """Best-effort query of active CUDA free VRAM bytes without eagerly importing torch."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None or not cuda_mod.is_available():
            return None
        free_bytes, _total_bytes = (
            cuda_mod.mem_get_info() if device_index is None else cuda_mod.mem_get_info(int(device_index))
        )
        return int(free_bytes)
    except Exception:  # noqa: BLE001
        return None


def _soft_empty_cuda_cache() -> None:
    """Release cached CUDA allocator blocks when torch CUDA is already loaded (no eager torch import)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and cuda_mod.is_available():
            cuda_mod.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _plan_temporal_chunks(
    num_frames: int,
    *,
    chunk_frames: int,
    overlap_frames: int,
    temporal_spec: tuple[int, int, int],
    free_vram_bytes: int | None = None,
) -> tuple[list[tuple[int, int, int]], int, int, int]:
    """Compute grid-aligned temporal chunk windows ``[(w_s, w_e, t_lat_offset), ...]``.

    Computes ``m`` from ``chunk_budget`` FIRST and then clamps ``q <= m - 1`` so low-VRAM
    budgets (<= 39 frames on 6 GB cards) are never exceeded even when ``overlap_frames`` is high.
    """
    nf = _validate_int_range(num_frames, "num_frames", 1, _MAX_NUM_FRAMES)
    cf = _validate_int_range(chunk_frames, "chunk_frames", MIN_CHUNK_FRAMES, MAX_CHUNK_FRAMES)
    ov = _validate_int_range(overlap_frames, "overlap_frames", MIN_OVERLAP_FRAMES, MAX_OVERLAP_FRAMES)
    if ov >= cf:
        raise ValueError(f"overlap_frames ({ov}) must be strictly less than chunk_frames ({cf})")
    p, init_f, p_lat = _validate_temporal_chunk_spec(temporal_spec)

    if p == 1:
        return [(0, nf, 0)], nf, 0, nf

    if free_vram_bytes is not None and free_vram_bytes < LOW_VRAM_THRESHOLD_BYTES:
        chunk_budget = min(cf, LOW_VRAM_CHUNK_FRAMES)
    elif free_vram_bytes is not None and free_vram_bytes < MID_VRAM_THRESHOLD_BYTES:
        chunk_budget = min(cf, MID_VRAM_CHUNK_FRAMES)
    elif free_vram_bytes is not None and free_vram_bytes < HIGH_VRAM_THRESHOLD_BYTES:
        chunk_budget = min(cf, HIGH_VRAM_CHUNK_FRAMES)
    else:
        chunk_budget = cf
    q_min = max(0, math.ceil((MIN_OVERLAP_FRAMES - init_f) / p))
    m = max(q_min + 1, (chunk_budget - init_f) // p)
    q = min(max(q_min, (ov - init_f) // p), m - 1)
    eff_overlap = q * p + init_f
    eff_chunk = m * p + init_f
    stride = (m - q) * p

    if nf <= eff_chunk:
        return [(0, nf, 0)], eff_chunk, eff_overlap, stride

    windows: list[tuple[int, int, int]] = []
    w_s = 0
    while w_s < nf:
        w_e = min(nf, w_s + eff_chunk)
        t_lat_offset = (w_s // p) * p_lat
        windows.append((w_s, w_e, t_lat_offset))
        if w_e >= nf:
            break
        w_s += stride
    return windows, eff_chunk, eff_overlap, stride


def _extract_active_spans(
    alpha_t: np.ndarray,
    *,
    skip_alpha: float = ADAPTIVE_SKIP_ALPHA,
    pad_frames: int = ACTIVE_SPAN_PAD_FRAMES,
    merge_gap: int = ACTIVE_SPAN_MERGE_GAP,
    frame_weights: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Extract merged disjoint ``[s, e)`` active spans where ``alpha_t >= skip_alpha`` (and visible).

    Merges raw active runs separated by ``<= merge_gap`` BEFORE padding up to ``+-pad_frames``,
    and stops padding immediately at invisible ghost frames (``frame_weights <= 1e-4``).
    """
    np = _require_numpy()
    n = int(alpha_t.shape[0])
    if n <= 0:
        return []
    vis: np.ndarray | None = None
    if frame_weights is not None:
        w_arr = np.asarray(frame_weights, dtype=np.float32).reshape(-1)
        if w_arr.shape[0] == n:
            vis = w_arr > 1e-4
    active = np.asarray(alpha_t, dtype=np.float32) >= float(skip_alpha)
    if vis is not None:
        active = active & vis
    if not bool(np.any(active)):
        return []

    raw_runs: list[tuple[int, int]] = []
    in_run = False
    run_s = 0
    for idx in range(n):
        if bool(active[idx]) and not in_run:
            run_s = idx
            in_run = True
        elif not bool(active[idx]) and in_run:
            raw_runs.append((run_s, idx))
            in_run = False
    if in_run:
        raw_runs.append((run_s, n))

    merged_runs: list[tuple[int, int]] = [raw_runs[0]]
    for r_s, r_e in raw_runs[1:]:
        prev_s, prev_e = merged_runs[-1]
        gap_visible = vis is None or bool(np.all(vis[prev_e:r_s]))
        if (r_s - prev_e <= int(merge_gap)) and gap_visible:
            merged_runs[-1] = (prev_s, max(prev_e, r_e))
        else:
            merged_runs.append((r_s, r_e))

    padded: list[tuple[int, int]] = []
    pad_i = max(0, int(pad_frames))
    for r_s, r_e in merged_runs:
        p_s = r_s
        for _ in range(pad_i):
            if p_s <= 0 or (vis is not None and not bool(vis[p_s - 1])):
                break
            p_s -= 1
        p_e = r_e
        for _ in range(pad_i):
            if p_e >= n or (vis is not None and not bool(vis[p_e])):
                break
            p_e += 1
        if padded and p_s <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], p_e))
        else:
            padded.append((p_s, p_e))
    return padded


def _merge_high_vram_spans(
    spans: Sequence[tuple[int, int]],
    *,
    frame_weights: np.ndarray | None,
    chunk_frames: int,
    overlap_frames: int,
    temporal_spec: tuple[int, int, int],
    free_vram_bytes: int | None,
    max_gap: int = HIGH_VRAM_SPAN_MERGE_MAX_GAP,
) -> list[tuple[int, int]]:
    """Merge adjacent visible short-gap spans on high-VRAM (>= 22 GiB) GPUs when combined length fits in 1 chunk.

    Preserves exact original spans on 2D backends (``period == 1``), low/mid VRAM (``< 22 GiB``),
    small explicit chunk budgets (``chunk_frames < 129``), long crisp gaps (``> max_gap``, default 48),
    or whenever any intermediate gap frame is an invisible ghost frame (``frame_weights <= 1e-4``).
    """
    out_in = [(int(s), int(e)) for s, e in spans]
    if len(out_in) <= 1:
        return out_in
    p, _init_f, _p_lat = _validate_temporal_chunk_spec(temporal_spec)
    if p <= 1:
        return out_in
    if free_vram_bytes is not None and free_vram_bytes < HIGH_VRAM_THRESHOLD_BYTES:
        return out_in
    if int(chunk_frames) < HIGH_VRAM_CHUNK_FRAMES:
        return out_in

    np = _require_numpy()
    vis: np.ndarray | None = None
    if frame_weights is not None:
        vis = np.asarray(frame_weights, dtype=np.float32).reshape(-1) > 1e-4

    _wins, eff_chunk, _ov, _st = _plan_temporal_chunks(
        max(1, out_in[-1][1]),
        chunk_frames=chunk_frames,
        overlap_frames=overlap_frames,
        temporal_spec=temporal_spec,
        free_vram_bytes=free_vram_bytes,
    )

    merged: list[tuple[int, int]] = [out_in[0]]
    max_gap_i = max(0, int(max_gap))
    for sp_s, sp_e in out_in[1:]:
        prev_s, prev_e = merged[-1]
        gap_len = sp_s - prev_e
        combined_len = sp_e - prev_s
        gap_all_visible = vis is None or (prev_e >= sp_s) or bool(np.all(vis[prev_e:sp_s]))
        if gap_len <= max_gap_i and combined_len <= eff_chunk and gap_all_visible:
            merged[-1] = (prev_s, sp_e)
        else:
            merged.append((sp_s, sp_e))
    return merged


def _resolve_track_refine_mode(refine_mode: str, span_max_face_px: float, base_canvas: int) -> str:
    mode = _validate_choice(refine_mode, "refine_mode", VALID_REFINE_MODES)
    if mode == "redraw":
        return "redraw"
    if mode == "refine":
        return "refine"
    if float(span_max_face_px) < REDRAW_FACE_PX_THRESH and int(base_canvas) >= 128:
        return "redraw"
    return "refine"


def _resolve_span_canvas_size(
    base_canvas: int,
    span_max_face_px: float,
    *,
    adaptive_denoise: bool,
    spatial_compression: int = DEFAULT_SPATIAL_COMPRESSION,
    refine_mode: str = "auto",
) -> int:
    """Adapt per-span canvas size: preserve ``384``/``320`` on ``refine``; enforce ``>=512`` on ``redraw``."""
    c = int(base_canvas)
    eff_mode = _resolve_track_refine_mode(refine_mode, span_max_face_px, c)
    if eff_mode == "redraw":
        return max(c, REDRAW_MIN_CANVAS_PX)
    floor_px = (
        ADAPTIVE_CANVAS_MID_PX
        if int(spatial_compression) >= HIGH_SPATIAL_COMPRESSION_RATIO
        else ADAPTIVE_CANVAS_SMALL_PX
    )
    if not adaptive_denoise or c <= floor_px:
        return c
    if float(span_max_face_px) < ADAPTIVE_CANVAS_SMALL_FACE_PX:
        return min(c, floor_px)
    if float(span_max_face_px) < ADAPTIVE_CANVAS_MID_FACE_PX:
        return min(c, ADAPTIVE_CANVAS_MID_PX)
    return c


def build_refine_sigmas(steps: int, denoise: float, *, mode: str = "refine") -> list[float]:
    """Compute linear de-inflated ``refine`` or boosted ``redraw`` sampler sigmas."""
    eff_mode = _validate_choice(mode, "mode", ("refine", "redraw"))
    steps_i = _validate_int_range(steps, "steps", 0, _MAX_STEPS)
    den_f = _validate_float_range(denoise, "denoise", 0.0, 1.0)
    if steps_i == 0 or den_f <= 0.0:
        return []
    if eff_mode == "refine":
        sigma_0 = min(REFINE_SIGMA_MAX, max(REFINE_SIGMA_MIN, den_f))
    else:
        sigma_0 = max(REDRAW_SIGMA_0, den_f)
    return [float(sigma_0 * float(steps_i - i) / float(steps_i)) for i in range(steps_i)] + [0.0]


def build_latent_repaint_mask(
    region_rects_norm: np.ndarray,
    latent_hw: tuple[int, int],
    *,
    dilation_frac: float = 0.08,
    feather_frac: float = 0.14,
) -> np.ndarray:
    """Build smooth feathered elliptical RePaint mask ``[H_l, W_l]`` FP32 ``[0, 1]`` from face rects."""
    np = _require_numpy()
    lh = _validate_int_range(latent_hw[0], "latent_hw[0]", 1, _MAX_FRAME_DIM)
    lw = _validate_int_range(latent_hw[1], "latent_hw[1]", 1, _MAX_FRAME_DIM)
    arr = np.asarray(region_rects_norm, dtype=np.float32)
    if arr.ndim == 1:
        rx, ry, rw, rh = (float(v) for v in arr[:4])
    elif arr.ndim == 2 and arr.shape[0] > 0:
        rx, ry, rw, rh = (float(v) for v in np.median(arr[:, :4], axis=0))
    else:
        return np.ones((lh, lw), dtype=np.float32)
    cx = rx + 0.5 * rw
    cy = ry + 0.5 * rh
    ax = max(0.08, 0.5 * rw + float(dilation_frac))
    ay = max(0.08, 0.5 * rh + float(dilation_frac))
    ys = (np.arange(lh, dtype=np.float32) + 0.5) / float(lh)
    xs = (np.arange(lw, dtype=np.float32) + 0.5) / float(lw)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    dist = np.sqrt(((gx - cx) / ax) ** 2 + ((gy - cy) / ay) ** 2)
    rim = max(float(feather_frac), 1e-4)
    fade = 0.5 * (1.0 + np.cos(math.pi * np.clip((dist - 1.0) / rim, 0.0, 1.0)))
    mask = np.where(dist <= 1.0, 1.0, fade).astype(np.float32)
    mask[dist >= (1.0 + rim)] = 0.0
    return np.ascontiguousarray(np.clip(mask, 0.0, 1.0), dtype=np.float32)


def apply_latent_repaint_step(
    x_next: Any,
    x0_lat: Any,
    noise_lat: Any,
    sigma_next: float,
    repaint_mask: np.ndarray,
) -> Any:
    """Blend foreground latent step output with noised source outside the face (0 extra weights)."""
    s = float(sigma_next)
    if s <= 0.0:
        return x_next
    np = _require_numpy()
    m_np = np.asarray(repaint_mask, dtype=np.float32)
    if _is_torch_tensor(x_next):
        import torch  # noqa: PLC0415

        m_t = torch.from_numpy(m_np).to(device=x_next.device, dtype=x_next.dtype)
        while m_t.ndim < x_next.ndim:
            m_t = m_t.unsqueeze(0)
        x_known = (1.0 - s) * x0_lat + s * noise_lat
        return m_t * x_next + (1.0 - m_t) * x_known
    m_arr = m_np
    while m_arr.ndim < x_next.ndim:
        m_arr = np.expand_dims(m_arr, axis=0)
    x_known_np = (1.0 - s) * x0_lat + s * noise_lat
    return m_arr * x_next + (1.0 - m_arr) * x_known_np


def derive_refine_seed(base_seed: int, track_idx: int) -> int:
    """Derive deterministic rank-independent refinement seed per global track index."""
    return (int(base_seed) + int(track_idx)) & _UINT64_MAX


@dataclass(frozen=True)
class _SubSpanPlan:
    sp_s: int
    sp_e: int
    base_lat_offset: int
    is_zoom_split: bool
    ov_s: int
    ov_e: int
    denoise_agg: str


def _plan_zoom_alpha_split(
    sp_s: int,
    sp_e: int,
    alpha_t: np.ndarray,
    weights: np.ndarray,
    temporal_spec: tuple[int, int, int],
) -> list[_SubSpanPlan]:
    """Split rapidly zooming span at ``k * p_period`` with exact ``p_init`` overlap when ``N >= 2*P + I``."""
    np = _require_numpy()
    p_period, p_init, p_lat = temporal_spec
    sp_len = int(sp_e - sp_s)
    if p_period <= 1 or p_init < 1 or sp_len < (2 * p_period + p_init):
        return [_SubSpanPlan(sp_s, sp_e, 0, False, 0, 0, "max")]

    sub_alpha = alpha_t[sp_s:sp_e]
    sub_w = weights[sp_s:sp_e]
    vis = (sub_w > 1e-4) & (sub_alpha >= ADAPTIVE_SKIP_ALPHA)
    if float(np.mean(vis)) < 0.50:
        return [_SubSpanPlan(sp_s, sp_e, 0, False, 0, 0, "max")]
    act = sub_alpha[vis]
    if act.size < 2 or (float(np.max(act)) - float(np.min(act))) <= ZOOM_ALPHA_SPLIT_DELTA:
        return [_SubSpanPlan(sp_s, sp_e, 0, False, 0, 0, "max")]

    mid_val = 0.5 * (float(np.max(act)) + float(np.min(act)))
    best_local = int(np.argmin(np.abs(sub_alpha - mid_val)))
    valid_ks = [
        k
        for k in range(1, sp_len // p_period + 1)
        if (k * p_period + p_init) < sp_len and (sp_len - k * p_period) >= (p_period + p_init)
    ]
    if not valid_ks:
        return [_SubSpanPlan(sp_s, sp_e, 0, False, 0, 0, "max")]

    best_k = min(valid_ks, key=lambda k: abs(k * p_period - best_local))
    cut = int(best_k * p_period)
    left_a = sub_alpha[:cut][vis[:cut]]
    right_a = sub_alpha[cut:][vis[cut:]]
    if left_a.size == 0 or right_a.size == 0:
        return [_SubSpanPlan(sp_s, sp_e, 0, False, 0, 0, "max")]
    if abs(float(np.median(left_a)) - float(np.median(right_a))) <= 0.20:
        return [_SubSpanPlan(sp_s, sp_e, 0, False, 0, 0, "max")]

    ov_s = sp_s + cut
    ov_e = ov_s + p_init
    return [
        _SubSpanPlan(sp_s, ov_e, 0, True, ov_s, ov_e, "p85"),
        _SubSpanPlan(ov_s, sp_e, int(best_k * p_lat), True, ov_s, ov_e, "p85"),
    ]


def _blend_zoom_overlap_cosine(out_left: np.ndarray, out_right: np.ndarray) -> np.ndarray:
    """Explicit raised-cosine cross-blend across ``p_init`` Zoom Alpha overlap frames."""
    np = _require_numpy()
    p_init = int(out_left.shape[0])
    if p_init <= 0:
        return out_right
    i = np.arange(p_init, dtype=np.float32)
    w_cos = (0.5 * (1.0 - np.cos(math.pi * (i + 1.0) / float(p_init + 1)))).astype(np.float32)
    w4 = w_cos[:, None, None, None]
    return np.ascontiguousarray((1.0 - w4) * out_left + w4 * out_right, dtype=np.float32)


def _apply_unsharp_3x3(
    crops_nhwc_f32: np.ndarray,
    *,
    strength: float = SMALL_FACE_UNSHARP_STRENGTH,
) -> np.ndarray:
    """Apply mild separable 3x3 Gaussian unsharp mask ``clip(x + s * (x - blur(x)), 0, 1)`` (<1ms)."""
    np = _require_numpy()
    s = float(strength)
    if s <= 0.0 or crops_nhwc_f32.ndim != 4 or crops_nhwc_f32.shape[1] < 3 or crops_nhwc_f32.shape[2] < 3:
        return crops_nhwc_f32
    p_h = np.pad(crops_nhwc_f32, ((0, 0), (1, 1), (0, 0), (0, 0)), mode="edge")
    blur_h = 0.25 * p_h[:, :-2, :, :] + 0.5 * p_h[:, 1:-1, :, :] + 0.25 * p_h[:, 2:, :, :]
    p_w = np.pad(blur_h, ((0, 0), (0, 0), (1, 1), (0, 0)), mode="edge")
    blur = 0.25 * p_w[:, :, :-2, :] + 0.5 * p_w[:, :, 1:-1, :] + 0.25 * p_w[:, :, 2:, :]
    out = crops_nhwc_f32 + s * (crops_nhwc_f32 - blur)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def _blend_chunk_raised_cosine(
    acc: np.ndarray,
    chunk_out: np.ndarray,
    *,
    w_s: int,
    w_e: int,
    prev_end: int,
    is_first: bool,
) -> None:
    np = _require_numpy()
    if is_first:
        acc[w_s:w_e] = chunk_out
        return
    ov = max(0, min(prev_end - w_s, w_e - w_s))
    if ov > 0:
        k = np.arange(ov, dtype=np.float32)
        w_cos = (0.5 * (1.0 - np.cos(math.pi * (k + 0.5) / float(ov)))).astype(np.float32)
        w4 = w_cos[:, None, None, None]
        acc[w_s : w_s + ov] = (1.0 - w4) * acc[w_s : w_s + ov] + w4 * chunk_out[:ov]
    if w_s + ov < w_e:
        acc[w_s + ov : w_e] = chunk_out[ov:]


def _apply_lighting_lock_5frame(
    src_crops: np.ndarray,
    refined_crops: np.ndarray,
    rects: np.ndarray,
) -> np.ndarray:
    """5-frame reflect-Gaussian low-frequency lighting lock over the per-frame face ROI residual."""
    np = _require_numpy()
    seg_len, ch, cw, _ = refined_crops.shape
    if seg_len <= 1:
        return refined_crops
    delta = np.zeros((seg_len, 3), dtype=np.float32)
    for t in range(seg_len):
        x0 = max(0, min(cw - 1, int(math.floor(float(rects[t, 0]) * cw))))
        y0 = max(0, min(ch - 1, int(math.floor(float(rects[t, 1]) * ch))))
        x1 = max(x0 + 1, min(cw, int(math.ceil((float(rects[t, 0]) + float(rects[t, 2])) * cw))))
        y1 = max(y0 + 1, min(ch, int(math.ceil((float(rects[t, 1]) + float(rects[t, 3])) * ch))))
        diff = refined_crops[t, y0:y1, x0:x1] - src_crops[t, y0:y1, x0:x1]
        delta[t] = np.mean(diff, axis=(0, 1))
    delta_sm = _smooth_reflect_1d(delta, _COLOR_LOCK_KERNEL_5)
    correction = (delta_sm - delta)[:, None, None, :]
    return np.ascontiguousarray(np.clip(refined_crops + correction, 0.0, 1.0), dtype=np.float32)


def _crop_region_native(
    *,
    native_lib: Any,
    src_frames_f32: np.ndarray,
    boxes: np.ndarray,
    rolls: np.ndarray | None,
    canvas_h: int,
    canvas_w: int,
    pad_to_frames: int,
    crop_flags: int = 0,
    opts_bytes: bytes | None = None,
) -> np.ndarray:
    np = _require_numpy()
    crop_cls = capi.QFEnhanceCropRegionsParams
    src_contig = np.ascontiguousarray(src_frames_f32, dtype=np.float32)
    n_frames, src_h, src_w, _ = src_contig.shape
    out_n = int(pad_to_frames) if int(pad_to_frames) > 0 else int(n_frames)
    crops = np.empty((out_n, int(canvas_h), int(canvas_w), 3), dtype=np.float32)

    crop_params = crop_cls()
    crop_params.struct_size = ctypes.sizeof(crop_params)
    crop_params.src_frames = _field_ptr(crop_cls, "src_frames", src_contig)
    crop_params.src_frames_bytes = int(src_contig.nbytes)
    crop_params.num_frames = int(n_frames)
    crop_params.src_height = int(src_h)
    crop_params.src_width = int(src_w)
    crop_params.dtype = QF_DTYPE_FP32
    crop_params.crop_boxes = _field_ptr(crop_cls, "crop_boxes", boxes)
    crop_params.roll_angles = _field_ptr(crop_cls, "roll_angles", rolls)
    crop_params.canvas_height = int(canvas_h)
    crop_params.canvas_width = int(canvas_w)
    crop_params.pad_to_frames = int(pad_to_frames)
    crop_params.out_crops = _field_ptr(crop_cls, "out_crops", crops)
    crop_params.out_crops_capacity = int(crops.nbytes)
    crop_params.flags = int(crop_flags)
    crop_params.options_json = opts_bytes

    st_crop = native_lib.qf_enhance_crop_regions(ctypes.byref(crop_params))
    raise_for_status(st_crop, context="qf_enhance_crop_regions", detail=_safe_last_err(native_lib))
    return crops


def _flow_lock_native(
    *,
    native_lib: Any,
    src_crops_f32: np.ndarray,
    refined_crops_f32: np.ndarray,
    frame_weights: np.ndarray | None,
    force_host: bool,
    device_id: int,
    fb_consistency: bool,
    blend_strength: float,
    fb_threshold_px: float,
    color_reject_thresh: float,
    pyramid_levels: int,
    lk_window_radius: int,
    lk_iters: int,
    opts_bytes: bytes | None,
) -> np.ndarray:
    np = _require_numpy()
    fl_cls = QFEnhanceFlowLockParams
    src_c = np.ascontiguousarray(src_crops_f32, dtype=np.float32)
    ref_c = np.ascontiguousarray(refined_crops_f32, dtype=np.float32)
    w_c = (
        np.ascontiguousarray(frame_weights, dtype=np.float32)
        if frame_weights is not None
        else None
    )
    out_c = np.empty_like(ref_c)

    flags = (
        QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST
        | QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST
        | QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST
    )
    if w_c is not None:
        flags |= QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST
    if fb_consistency:
        flags |= QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY
    if force_host:
        flags |= QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST

    n_f, h_c, w_px, _ = ref_c.shape
    p = fl_cls()
    p.struct_size = ctypes.sizeof(p)
    p.flags = int(flags)
    p.device_id = int(device_id)
    p.dtype = QF_DTYPE_FP32
    p.num_frames = int(n_f)
    p.height = int(h_c)
    p.width = int(w_px)
    p.src_crops = _field_ptr(fl_cls, "src_crops", src_c)
    p.src_crops_bytes = int(src_c.nbytes)
    p.refined_crops = _field_ptr(fl_cls, "refined_crops", ref_c)
    p.refined_crops_bytes = int(ref_c.nbytes)
    p.frame_weights = _field_ptr(fl_cls, "frame_weights", w_c)
    p.frame_weights_bytes = int(w_c.nbytes) if w_c is not None else 0
    p.out_crops = _field_ptr(fl_cls, "out_crops", out_c)
    p.out_crops_capacity = int(out_c.nbytes)
    p.blend_strength = float(blend_strength)
    p.fb_threshold_px = float(fb_threshold_px)
    p.color_reject_thresh = float(color_reject_thresh)
    p.pyramid_levels = int(pyramid_levels)
    p.lk_window_radius = int(lk_window_radius)
    p.lk_iters = int(lk_iters)
    p.options_json = opts_bytes

    st = native_lib.qf_enhance_flow_lock(ctypes.byref(p))
    raise_for_status(st, context="qf_enhance_flow_lock", detail=_safe_last_err(native_lib))
    return out_c


def flow_lock_regions(
    src_crops: np.ndarray,
    refined_crops: np.ndarray,
    *,
    frame_weights: np.ndarray | None = None,
    shot_cut_frames: Sequence[int] | None = None,
    force_host: bool = False,
    device_id: int = -1,
    fb_consistency: bool = True,
    blend_strength: float = FLOW_LOCK_DEFAULT_STRENGTH,
    fb_threshold_px: float = FLOW_LOCK_DEFAULT_FB_THRESH_PX,
    color_reject_thresh: float = FLOW_LOCK_DEFAULT_COLOR_REJECT,
    pyramid_levels: int = FLOW_LOCK_DEFAULT_PYR_LEVELS,
    lk_window_radius: int = FLOW_LOCK_DEFAULT_LK_RADIUS,
    lk_iters: int = FLOW_LOCK_DEFAULT_LK_ITERS,
    lib: Any = None,
) -> np.ndarray:
    """Run native 4-level PyrLK Flow Lock (``#83 qf_enhance_flow_lock``) with strict bounds checks."""
    np = _require_numpy()
    src_a = _as_contiguous_f32_array(src_crops, "src_crops", _MAX_VIDEO_NUMEL)
    ref_a = _as_contiguous_f32_array(refined_crops, "refined_crops", _MAX_VIDEO_NUMEL)
    if src_a.ndim != 4 or src_a.shape[3] != 3:
        raise ValueError(f"src_crops must be [N, H, W, 3], got {src_a.shape}")
    if ref_a.shape != src_a.shape:
        raise ValueError(f"refined_crops shape {ref_a.shape} != src_crops shape {src_a.shape}")
    nf, ch, cw, _ = src_a.shape
    _validate_int_range(nf, "num_frames", 1, _MAX_NUM_FRAMES)
    _validate_int_range(ch, "height", 16, 4096)
    _validate_int_range(cw, "width", 16, 4096)

    w_a: np.ndarray | None = None
    if frame_weights is not None:
        w_a = np.asarray(frame_weights, dtype=np.float32).reshape(-1)
        if w_a.shape != (nf,):
            raise ValueError(f"frame_weights length {w_a.shape} != num_frames {nf}")
        if not bool(np.isfinite(w_a).all()) or bool(np.any((w_a < 0.0) | (w_a > 1.0))):
            raise ValueError("frame_weights must contain finite values in [0, 1]")

    b_str = _validate_float_range(blend_strength, "blend_strength", 0.0, 0.95)
    fb_t = _validate_float_range(fb_threshold_px, "fb_threshold_px", 0.0, 32.0, strict_lo=True)
    col_t = _validate_float_range(color_reject_thresh, "color_reject_thresh", 0.0, 1.0, strict_lo=True)
    pyr = _validate_int_range(pyramid_levels, "pyramid_levels", 1, 5)
    lkr = _validate_int_range(lk_window_radius, "lk_window_radius", 2, 5)
    lki = _validate_int_range(lk_iters, "lk_iters", 1, 10)
    fh = _validate_bool(force_host, "force_host")
    fb = _validate_bool(fb_consistency, "fb_consistency")

    opts_bytes: bytes | None = None
    if shot_cut_frames is not None:
        if isinstance(shot_cut_frames, str | bytes) or not isinstance(shot_cut_frames, Sequence):
            raise ValueError("shot_cut_frames must be a sequence of frame indices")
        cuts = [_validate_int_range(v, "shot_cut_frames[]", 0, nf - 1) for v in shot_cut_frames]
        opts_bytes = _encode_options_json({"shot_cut_frames": cuts})

    native_lib = _require_enhance_lib(lib)
    if not has_native_flow_lock_api(native_lib):
        raise UnsupportedError(
            "qf_enhance_flow_lock (#83) requires native engine >= 0.0.28; upgrade engine binary."
        )
    return _flow_lock_native(
        native_lib=native_lib,
        src_crops_f32=src_a,
        refined_crops_f32=ref_a,
        frame_weights=w_a,
        force_host=fh,
        device_id=int(device_id),
        fb_consistency=fb,
        blend_strength=b_str,
        fb_threshold_px=fb_t,
        color_reject_thresh=col_t,
        pyramid_levels=pyr,
        lk_window_radius=lkr,
        lk_iters=lki,
        opts_bytes=opts_bytes,
    )


def _stitch_region_native(
    *,
    native_lib: Any,
    out_seg: np.ndarray,
    refined_crops: np.ndarray,
    boxes: np.ndarray,
    rects: np.ndarray,
    weights: np.ndarray,
    rolls: np.ndarray | None,
    ref_cfg: RegionRefineConfig,
    stitch_flags: int,
    opts_bytes: bytes | None,
) -> None:
    np = _require_numpy()
    stitch_cls = capi.QFEnhanceStitchRegionsParams
    n_frames, height, width, _ = out_seg.shape
    canvas_h, canvas_w = int(refined_crops.shape[1]), int(refined_crops.shape[2])
    ref_contig = np.ascontiguousarray(refined_crops, dtype=np.float32)

    stitch_params = stitch_cls()
    stitch_params.struct_size = ctypes.sizeof(stitch_params)
    stitch_params.base_frames = _field_ptr(stitch_cls, "base_frames", out_seg)
    stitch_params.base_frames_bytes = int(out_seg.nbytes)
    stitch_params.refined_crops = _field_ptr(stitch_cls, "refined_crops", ref_contig)
    stitch_params.refined_crops_bytes = int(ref_contig.nbytes)
    stitch_params.out_frames = _field_ptr(stitch_cls, "out_frames", out_seg)
    stitch_params.out_frames_capacity = int(out_seg.nbytes)
    stitch_params.num_frames = int(n_frames)
    stitch_params.frame_height = int(height)
    stitch_params.frame_width = int(width)
    stitch_params.canvas_height = int(canvas_h)
    stitch_params.canvas_width = int(canvas_w)
    stitch_params.dtype = QF_DTYPE_FP32
    stitch_params.crop_boxes = _field_ptr(stitch_cls, "crop_boxes", boxes)
    stitch_params.region_rects_norm = _field_ptr(stitch_cls, "region_rects_norm", rects)
    stitch_params.frame_weights = _field_ptr(stitch_cls, "frame_weights", weights)
    stitch_params.roll_angles = _field_ptr(stitch_cls, "roll_angles", rolls)
    stitch_params.mask_dilation_px = int(ref_cfg.mask_dilation_px)
    stitch_params.feather_px = int(ref_cfg.feather_px)
    stitch_params.color_match = float(ref_cfg.color_match)
    stitch_params.blend = float(ref_cfg.blend)
    stitch_params.de_shine_strength = float(ref_cfg.de_shine)
    stitch_params.flags = int(stitch_flags)
    stitch_params.options_json = opts_bytes

    st_stitch = native_lib.qf_enhance_stitch_regions(ctypes.byref(stitch_params))
    raise_for_status(st_stitch, context="qf_enhance_stitch_regions", detail=_safe_last_err(native_lib))


def _call_backend_decode(backend: Any, refined_latent: Any, num_frames: int) -> Any:
    decode_fn = backend.decode_crops
    if isinstance(backend, CallbackRefineBackend) or _callable_accepts_two_positional(decode_fn):
        return decode_fn(refined_latent, num_frames)
    return decode_fn(refined_latent)


def _decode_and_slice_chunk(
    backend: Any,
    refined_latent: Any,
    *,
    expected_frames: int,
    canvas_h: int,
    canvas_w: int,
) -> np.ndarray:
    np = _require_numpy()
    decoded_raw = _call_backend_decode(backend, refined_latent, int(expected_frames))
    if type(decoded_raw).__module__.startswith("torch") and hasattr(decoded_raw, "detach"):
        decoded_arr = decoded_raw.detach().cpu().numpy()
    else:
        decoded_arr = np.asarray(decoded_raw)
    if (
        decoded_arr.ndim != 4
        or decoded_arr.shape[0] < expected_frames
        or decoded_arr.shape[1:] != (canvas_h, canvas_w, 3)
    ):
        raise ValueError(
            f"backend.decode_crops returned invalid shape {decoded_arr.shape}; "
            f"expected (>={expected_frames}, {canvas_h}, {canvas_w}, 3)"
        )
    out = np.ascontiguousarray(decoded_arr[:expected_frames], dtype=np.float32)
    if not bool(np.isfinite(out).all()):
        raise ValueError("backend.decode_crops returned non-finite values")
    return out


def _validate_aligned_canvas(
    canvas_h: Any,
    canvas_w: Any,
    pad_to_frames: Any,
    *,
    num_frames: int,
) -> tuple[int, int, int]:
    ch = _validate_int_range(canvas_h, "canvas_h", 1, _MAX_FRAME_DIM)
    cw = _validate_int_range(canvas_w, "canvas_w", 1, _MAX_FRAME_DIM)
    if isinstance(pad_to_frames, bool) or not isinstance(pad_to_frames, int):
        raise ValueError(f"pad_to_frames must be an int, got {pad_to_frames!r}")
    if pad_to_frames != 0 and (pad_to_frames < num_frames or pad_to_frames > _MAX_NUM_FRAMES):
        raise ValueError(
            f"pad_to_frames={pad_to_frames} must be 0 or in [{num_frames}, {_MAX_NUM_FRAMES}]"
        )
    return ch, cw, int(pad_to_frames)


def _build_segment_stitch_options(
    base_options: Mapping[str, Any] | None,
    *,
    seg: ShotSegment,
    total_frames: int,
    v2_supported: bool = False,
    kpts_norm_slice: Sequence[list[float] | None] | None = None,
    expected_len: int | None = None,
) -> bytes | None:
    stitch_opts: dict[str, Any] = dict(base_options) if base_options is not None else {}
    raw_head = stitch_opts.get("seam_fade_head", DEFAULT_SEAM_FADE_FRAMES)
    raw_tail = stitch_opts.get("seam_fade_tail", DEFAULT_SEAM_FADE_FRAMES)
    if isinstance(raw_head, bool) or not isinstance(raw_head, int):
        raise ValueError(f"seam_fade_head must be an int, got {raw_head!r}")
    if isinstance(raw_tail, bool) or not isinstance(raw_tail, int):
        raise ValueError(f"seam_fade_tail must be an int, got {raw_tail!r}")
    seg_len = seg.num_frames
    if seg.is_video_start or seg.is_cut_start or total_frames == 1 or seg_len < MIN_SEAM_FADE_TRACK_FRAMES:
        seam_head = 0
    else:
        seam_head = max(0, int(raw_head))
    if seg.is_video_end or seg.is_cut_end or total_frames == 1 or seg_len < MIN_SEAM_FADE_TRACK_FRAMES:
        seam_tail = 0
    else:
        seam_tail = max(0, int(raw_tail))
    stitch_opts["seam_fade_head"] = seam_head
    stitch_opts["seam_fade_tail"] = seam_tail
    if v2_supported:
        stitch_opts.setdefault("core_protect_ratio", DEFAULT_CORE_PROTECT_RATIO)
        if kpts_norm_slice is not None and (expected_len is None or len(kpts_norm_slice) == int(expected_len)):
            if any(item is not None for item in kpts_norm_slice):
                stitch_opts["kpts_norm"] = [list(item) if item is not None else None for item in kpts_norm_slice]
    else:
        stitch_opts.pop("core_protect_ratio", None)
        stitch_opts.pop("kpts_norm", None)
        stitch_opts.pop("kpts_q15", None)
    return _encode_options_json(stitch_opts)


def _is_torch_cuda_available() -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    try:
        cuda_mod = getattr(torch_mod, "cuda", None)
        return bool(cuda_mod is not None and cuda_mod.is_available())
    except Exception:  # noqa: BLE001
        return False


def _resolve_flow_lock_mode(ref_cfg: RegionRefineConfig) -> str:
    env_mode = os.environ.get("QF_ENHANCE_FLOW_LOCK", "").strip().lower()
    if env_mode:
        return _validate_choice(env_mode, "QF_ENHANCE_FLOW_LOCK", VALID_FLOW_LOCK_MODES)
    return ref_cfg.flow_lock


def _compute_box_jitter_ratio(boxes: np.ndarray) -> float:
    np = _require_numpy()
    if boxes.shape[0] < 2:
        return 0.0
    cx = boxes[:, 0] + 0.5 * boxes[:, 2]
    cy = boxes[:, 1] + 0.5 * boxes[:, 3]
    steps = np.hypot(np.diff(cx), np.diff(cy))
    med_w = max(float(np.median(boxes[:, 2])), float(np.median(boxes[:, 3])), 1.0)
    return float(np.max(steps)) / med_w


def _should_run_flow_lock(
    mode: str,
    *,
    sp_len: int,
    span_max_face_px: float,
    refine_mode_eff: str,
    boxes: np.ndarray,
    lib: Any,
) -> tuple[bool, bool]:
    """Return ``(should_run, force_host)`` using smart auto-gate + ``0.0.28`` engine check."""
    if int(sp_len) < FLOW_LOCK_MIN_FRAMES or mode == "off":
        return (False, False)
    if not has_native_flow_lock_api(lib):
        return (False, False)
    cuda_ok = _is_torch_cuda_available()
    if mode == "host":
        return (True, True)
    if mode == "on":
        return (True, not cuda_ok)
    jitter = _compute_box_jitter_ratio(boxes)
    is_distant_or_jitter = (
        float(span_max_face_px) < REDRAW_FACE_PX_THRESH
        or refine_mode_eff == "redraw"
        or jitter >= FLOW_LOCK_JITTER_RATIO_THRESH
    )
    if is_distant_or_jitter and cuda_ok:
        return (True, False)
    return (False, False)


def _query_device_sm_tag(rank: int, lib: Any) -> Any:
    """Query SM capability/arch tag via native ``query_device_caps`` or loaded ``torch.cuda``."""
    try:
        caps = loader.query_device_caps(lib, int(rank))
        arch = getattr(caps, "arch_code", None)
        if isinstance(arch, int | str) and int(arch) > 0:
            return ("arch", int(arch))
    except Exception:  # noqa: BLE001
        pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None and cuda_mod.is_available() and cuda_mod.device_count() > int(rank):
                cap = cuda_mod.get_device_capability(int(rank))
                if cap is not None:
                    return ("cap", tuple(int(v) for v in cap))
        except Exception:  # noqa: BLE001
            pass
    return None


def _assert_homogeneous_sm(devices: tuple[int, ...], lib: Any) -> None:
    if len(devices) < 2:
        return
    tags: dict[int, Any] = {}
    for dev in devices:
        tag = _query_device_sm_tag(dev, lib)
        if tag is not None:
            tags[dev] = tag
    unique = set(tags.values())
    if len(unique) > 1:
        raise RuntimeError(
            f"Heterogeneous GPU architectures in parallel pool {devices}: {tags}. "
            "Cross-SM track-parallel execution is rejected fail-closed."
        )


def _drain_device_streams(devices: Sequence[int], *, lib: Any = None, timeout_s: float = 0.45) -> bool:
    """Drain compute/copy CUDA streams BEFORE releasing buffers (strictly bounded ``< 500 ms``)."""
    t_start = time.monotonic()
    synced = False
    for dev in devices:
        sync_fn = getattr(lib, "qf_cuda_stream_sync", None) or getattr(lib, "stream_sync", None)
        if callable(sync_fn):
            sync_fn(int(dev))
            synced = True
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)):
            try:
                if cuda_mod.is_available():
                    sync_dev = getattr(cuda_mod, "synchronize", None)
                    dev_count_fn = getattr(cuda_mod, "device_count", None)
                    n_devs = int(dev_count_fn()) if callable(dev_count_fn) else len(devices)
                    if callable(sync_dev):
                        for dev in devices:
                            if 0 <= int(dev) < max(n_devs, 1):
                                sync_dev(int(dev))
                                synced = True
                            if (time.monotonic() - t_start) > timeout_s:
                                break
            except Exception:  # noqa: BLE001
                pass
    return synced


def _clear_all_device_caches(devices: Sequence[int], *, lib: Any = None) -> None:
    """Drain async streams FIRST, then empty CUDA allocator caches across all pool devices."""
    _drain_device_streams(devices, lib=lib)
    _soft_empty_cuda_cache()


def _is_oom_error(exc: BaseException) -> bool:
    cls_name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return ("outofmemory" in cls_name) or ("out of memory" in msg) or ("cuda oom" in msg)


def _resolve_multigpu_execution_plan(
    backend: Any,
    ref_cfg: RegionRefineConfig,
    lib: Any,
    *,
    num_active_tracks: int,
    max_seq_tokens: int,
) -> tuple[tuple[int, ...], str]:
    """Select Layer C (1-GPU), Layer B (single-track/StageSplit), or Layer A (LPT multi-GPU)."""
    be_devices = _get_backend_parallel_devices(backend) if backend is not None else (0,)
    pc = ref_cfg.parallel_config
    cfg_devices = _validate_parallel_devices(getattr(pc, "devices", None)) if pc is not None else None
    disable_mgpu = os.environ.get("QF_ENHANCE_DISABLE_MULTIGPU", "").strip() == "1"

    if cfg_devices is not None:
        if len(be_devices) >= 2 and set(cfg_devices) != set(be_devices):
            raise RuntimeError(
                f"Parallel device pool mismatch: parallel_config.devices={cfg_devices} != backend.parallel_devices={be_devices}. "
                "Refusing duplicate model weight loading across mismatched pools."
            )
        devices = cfg_devices
    else:
        devices = be_devices

    if disable_mgpu or len(devices) <= 1:
        return ((devices[0],), "layer_c_single_gpu")

    _assert_homogeneous_sm(devices, lib)
    strategy = str(getattr(pc, "strategy", "") or _get_backend_parallel_strategy(backend)).strip().lower()
    if strategy == "stage_split":
        return (devices, "layer_b_stage_split")
    if num_active_tracks <= 1:
        if (
            ref_cfg.cfg <= 1.0
            and max_seq_tokens < _SHORT_SEQUENCE_RANK0_TOKENS
            and _backend_supports_rank_local(backend)
        ):
            return ((devices[0],), "layer_b_rank0_shortcircuit")
        return (devices, f"layer_b_{strategy}")
    if _backend_supports_rank_local(backend):
        return (devices, "layer_a_track_parallel")
    return (devices, f"layer_b_{strategy}")


@dataclass(frozen=True)
class _StitchSubSpanPayload:
    plan: _SubSpanPlan
    blended_crops: np.ndarray | None
    stitch_weights: np.ndarray | None
    boxes: np.ndarray
    rects: np.ndarray
    rolls: np.ndarray | None
    kpts_norm: list[list[float] | None] | None


@dataclass(frozen=True)
class _TrackDiffJob:
    tid: tuple[int, int]
    seg_idx: int
    track_idx: int
    track_seed: int
    work_cost: float
    boxes: np.ndarray
    rects: np.ndarray
    weights: np.ndarray
    rolls: np.ndarray | None
    alpha_t: np.ndarray
    face_px: np.ndarray
    anchor_crop: np.ndarray | None
    sub_spans: tuple[_SubSpanPlan, ...]
    kpts_norm_full: list[list[float] | None] | None


@dataclass(frozen=True)
class _TrackDiffResult:
    tid: tuple[int, int]
    ran_any_diff: bool
    payloads: tuple[_StitchSubSpanPayload, ...]


_DEFAULT_REFINE_CONFIG = RegionRefineConfig()


def refine_regions(
    frames: Any,
    region_track: RegionTrackBundle | Mapping[str, Any] | None,
    *,
    backend: SdkRefineBackend | None = None,
    config: RegionRefineConfig | FaceRefineConfig | None = _DEFAULT_REFINE_CONFIG,
    ref_images: Any = None,
    lib: Any = None,
    options: Mapping[str, Any] | None = None,
) -> Any:
    """Refine tracked regions using ``backend`` and native crop/stitch/de-shine kernels.

    - ``RegionRefineConfig().enabled`` defaults to ``True``; passing ``enabled=False``
      returns ``frames`` zero-copy with zero native or backend calls.
    - When ``region_track.num_tracks == 0``, validates track compatibility and returns
      ``frames`` zero-copy.
    - Supports both v1 (single-shot) and v2 (multi-shot) ``RegionTrackBundle`` inputs.
    - Implements scale+sharpness adaptive continuous denoise ramp, secure ``ref_images``
      validation & same-video self-anchoring (anti-swap), model-agnostic ``temporal_chunk_spec``
      overlapping chunking with low-VRAM clamping & tail replicate-padding, raised-cosine
      blending, 5-frame low-frequency lighting lock, and boundary-safe ``seam_fade``.
    - Always crops from immutable source ``frames`` so neighbor tracks never pollute one another.
    - Preserves RGBA alpha channels losslessly.
    """
    resized_anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
    lifecycle: dict[str, Any] = {"any_diffused": False, "free_vram_bytes": None}
    try:
        return _refine_regions_impl(
            frames,
            region_track,
            backend=backend,
            config=config,
            ref_images=ref_images,
            lib=lib,
            options=options,
            resized_anchor_cache=resized_anchor_cache,
            lifecycle=lifecycle,
        )
    finally:
        resized_anchor_cache.clear()
        if backend is not None:
            clear_fn = getattr(backend, "clear_anchor_cache", None)
            if callable(clear_fn):
                try:
                    clear_fn()
                except Exception:  # noqa: BLE001
                    pass
            elif hasattr(backend, "_anchor_lat_cache"):
                cache_attr = getattr(backend, "_anchor_lat_cache", None)
                if isinstance(cache_attr, list | dict):
                    cache_attr.clear()
                elif cache_attr is not None:
                    try:
                        backend._anchor_lat_cache = None  # type: ignore[attr-defined]
                    except Exception:  # noqa: BLE001
                        pass
        free_vram = lifecycle["free_vram_bytes"]
        if lifecycle["any_diffused"] and (free_vram is None or free_vram >= MID_VRAM_THRESHOLD_BYTES):
            _soft_empty_cuda_cache()


def _refine_regions_impl(
    frames: Any,
    region_track: RegionTrackBundle | Mapping[str, Any] | None,
    *,
    backend: SdkRefineBackend | None,
    config: RegionRefineConfig | FaceRefineConfig | None,
    ref_images: Any,
    lib: Any,
    options: Mapping[str, Any] | None,
    resized_anchor_cache: dict[tuple[int, int, int], np.ndarray],
    lifecycle: dict[str, Any],
) -> Any:
    if config is None:
        ref_cfg = _DEFAULT_REFINE_CONFIG
    elif isinstance(config, FaceRefineConfig):
        ref_cfg = config.to_refine_config()
    elif isinstance(config, RegionRefineConfig):
        ref_cfg = config
    else:
        raise TypeError(f"config must be RegionRefineConfig or FaceRefineConfig, got {type(config).__name__}")

    if not ref_cfg.enabled:
        return frames

    if options is not None and not isinstance(options, Mapping):
        raise ValueError(f"options must be a mapping or None, got {type(options).__name__}")

    np = _require_numpy()

    # Validate ref_images BEFORE any large copy or native call (fail-closed OOM DoS guard).
    ref_rgb: np.ndarray | None = None
    ref_alpha: np.ndarray | None = None
    if ref_images is not None:
        ref_rgb, ref_alpha = _validate_and_normalize_ref_images(ref_images)

    rgb, alpha = _normalize_frames_nhwc(frames)
    num_frames, height, width, _ = rgb.shape

    if region_track is None:
        raise ValueError("region_track must be provided when refinement is enabled")
    bundle = (
        region_track
        if isinstance(region_track, RegionTrackBundle)
        else RegionTrackBundle.from_dict(region_track)
    )
    bundle.validate(expected_num_frames=int(num_frames), expected_src_size=(int(width), int(height)))

    if bundle.num_tracks == 0:
        return frames

    run_diffusion = ref_cfg.steps > 0 and ref_cfg.denoise > 0.0
    if run_diffusion:
        if not _is_valid_refine_backend(backend):
            raise TypeError("backend must implement SdkRefineBackend when steps > 0 and denoise > 0")
    elif backend is not None and not callable(getattr(backend, "align_canvas", None)):
        raise TypeError("backend must implement SdkRefineBackend or be None when steps == 0")

    native_lib = _require_enhance_lib(lib)

    v2_supported = _supports_enhance_v2_extensions(native_lib)
    crop_flags = QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE if v2_supported else 0
    stitch_flags = 0
    if ref_cfg.mask_mode == "face_ellipse":
        stitch_flags |= QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
    elif ref_cfg.mask_mode == "full_crop":
        stitch_flags |= QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK
    elif ref_cfg.mask_mode == "anatomical_5pt":
        if v2_supported:
            stitch_flags |= QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK
        else:
            stitch_flags |= QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
    if ref_cfg.de_shine > 0.0:
        stitch_flags |= QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE
    if v2_supported:
        stitch_flags |= QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE | QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE
        if ref_cfg.color_match > 0.0:
            stitch_flags |= QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH

    if ref_cfg.temporal_period_tuple is not None:
        temporal_spec = ref_cfg.temporal_period_tuple
    elif run_diffusion and backend is not None:
        temporal_spec = _get_backend_temporal_chunk_spec(backend)
    else:
        temporal_spec = (1, 1, 1)
    spatial_compression = (
        _get_backend_spatial_compression(backend)
        if (run_diffusion and backend is not None)
        else DEFAULT_SPATIAL_COMPRESSION
    )
    free_vram_bytes = _get_free_vram_bytes() if run_diffusion else None
    lifecycle["free_vram_bytes"] = free_vram_bytes
    flow_lock_mode = _resolve_flow_lock_mode(ref_cfg)
    anchor_cache_lock = threading.Lock()

    def _get_resized_anchor(anchor_1hwc: np.ndarray | None, dst_h: int, dst_w: int) -> np.ndarray | None:
        if anchor_1hwc is None:
            return None
        key = (id(anchor_1hwc), int(dst_h), int(dst_w))
        with anchor_cache_lock:
            cached = resized_anchor_cache.get(key)
            if cached is not None:
                return cached
        resized = np.ascontiguousarray(_resize_hwc_bilinear(anchor_1hwc[0], dst_h, dst_w)[None], dtype=np.float32)
        resized.setflags(write=False)
        with anchor_cache_lock:
            resized_anchor_cache[key] = resized
        return resized

    segments = bundle.iter_segments()

    # Pass 1: Per-track scale/sharpness analysis (pure CPU, 0 native calls).
    track_metrics: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, int, float]] = {}
    self_candidate_ids: set[tuple[int, int]] = set()
    for seg_idx, seg in enumerate(segments):
        if seg.num_tracks == 0:
            continue
        src_seg = rgb[seg.frame_start : seg.frame_end]
        for track_idx in range(seg.num_tracks):
            boxes = np.ascontiguousarray(seg.crop_boxes[track_idx], dtype=np.float32)
            rects = np.ascontiguousarray(seg.region_rects_norm[track_idx], dtype=np.float32)
            weights = np.ascontiguousarray(seg.frame_weights[track_idx], dtype=np.float32)
            rolls = (
                np.ascontiguousarray(seg.roll_angles[track_idx], dtype=np.float32)
                if seg.roll_angles is not None
                else None
            )
            alpha_t, face_px, sharp = _compute_adaptive_alpha(src_seg, boxes, rects, weights=weights)
            if not ref_cfg.adaptive_denoise:
                alpha_t = np.ones((seg.num_frames,), dtype=np.float32)
            # Zero out ghost frames (frame_weights <= 1e-4) where subject is absent so they never burn DiT chunks.
            vis_mask = (weights > 1e-4).astype(np.float32)
            active_alpha_t = (alpha_t * vis_mask).astype(np.float32, copy=False)
            roll_pen = (
                np.maximum(0.2, 1.0 - np.abs(rolls) / 0.6)
                if rolls is not None
                else np.ones((seg.num_frames,), dtype=np.float32)
            )
            q_score = (face_px * face_px) * np.sqrt(np.maximum(sharp, 1e-4)) * weights * roll_pen
            t_star = int(np.argmax(q_score))
            active_px_m = face_px[weights > 1e-4]
            med_px = float(np.median(active_px_m)) if active_px_m.size > 0 else float(np.median(face_px))
            tid = (seg_idx, track_idx)
            track_metrics[tid] = (active_alpha_t, face_px, sharp, t_star, med_px)
            if (
                float(weights[t_star]) > 1e-4
                and float(face_px[t_star]) >= ANCHOR_MIN_FACE_PX
                and float(sharp[t_star]) >= ANCHOR_MIN_SHARP
            ):
                self_candidate_ids.add(tid)

    # Pass 2: 5-layer multi-character 1:1 external ref & cross-shot self-anchor resolution (runs once on host).
    anchors_by_tid: dict[tuple[int, int], np.ndarray | None] = {}
    if run_diffusion and ref_cfg.identity_anchor:
        assert backend is not None
        anchor_h, anchor_w, _ = _validate_aligned_canvas(
            *backend.align_canvas(ref_cfg.canvas_size, 1),
            num_frames=1,
        )
        anchors_by_tid = _resolve_face_id_anchors_for_bundle(
            segments=segments,
            rgb=rgb,
            ref_rgb=ref_rgb,
            ref_alpha=ref_alpha,
            track_metrics=track_metrics,
            self_candidate_ids=self_candidate_ids,
            ref_cfg=ref_cfg,
            bundle_meta=bundle.meta,
            anchor_h=anchor_h,
            anchor_w=anchor_w,
            native_lib=native_lib,
        )

    out_rgb = np.array(rgb, dtype=np.float32, copy=True, order="C")
    shot_track_kpts = bundle.meta.get("shot_track_kpts_norm")

    if not run_diffusion:
        for seg_idx, seg in enumerate(segments):
            if seg.num_tracks == 0:
                continue
            seg_len = seg.num_frames
            src_seg = rgb[seg.frame_start : seg.frame_end]
            out_seg = out_rgb[seg.frame_start : seg.frame_end]
            for track_idx in range(seg.num_tracks):
                boxes = np.ascontiguousarray(seg.crop_boxes[track_idx], dtype=np.float32)
                rects = np.ascontiguousarray(seg.region_rects_norm[track_idx], dtype=np.float32)
                weights = np.ascontiguousarray(seg.frame_weights[track_idx], dtype=np.float32)
                rolls = (
                    np.ascontiguousarray(seg.roll_angles[track_idx], dtype=np.float32)
                    if seg.roll_angles is not None
                    else None
                )
                k_seq = (
                    shot_track_kpts[seg_idx][track_idx]
                    if isinstance(shot_track_kpts, Sequence)
                    and seg_idx < len(shot_track_kpts)
                    and track_idx < len(shot_track_kpts[seg_idx])
                    else None
                )
                seg_opts_bytes = _build_segment_stitch_options(
                    options,
                    seg=seg,
                    total_frames=int(num_frames),
                    v2_supported=v2_supported,
                    kpts_norm_slice=k_seq,
                    expected_len=seg_len,
                )
                if backend is not None:
                    canvas_h, canvas_w, _ = _validate_aligned_canvas(
                        *backend.align_canvas(ref_cfg.canvas_size, seg_len),
                        num_frames=seg_len,
                    )
                else:
                    canvas_h, canvas_w = ref_cfg.canvas_size, ref_cfg.canvas_size
                src_crops = _crop_region_native(
                    native_lib=native_lib,
                    src_frames_f32=src_seg,
                    boxes=boxes,
                    rolls=rolls,
                    canvas_h=canvas_h,
                    canvas_w=canvas_w,
                    pad_to_frames=0,
                    crop_flags=crop_flags,
                )
                _stitch_region_native(
                    native_lib=native_lib,
                    out_seg=out_seg,
                    refined_crops=src_crops,
                    boxes=boxes,
                    rects=rects,
                    weights=weights,
                    rolls=rolls,
                    ref_cfg=ref_cfg,
                    stitch_flags=stitch_flags,
                    opts_bytes=seg_opts_bytes,
                )
        if alpha is not None:
            return np.ascontiguousarray(np.concatenate([out_rgb, alpha], axis=-1), dtype=np.float32)
        return out_rgb

    assert backend is not None

    # Build normalized track diffusion jobs cleanly in canonical order, plus early skip / de-shine handling.
    jobs: list[_TrackDiffJob] = []
    skip_deshine_tracks: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list[list[float] | None] | None]] = []
    global_track_idx = 0
    max_seq_tokens = 0

    for seg_idx, seg in enumerate(segments):
        if seg.num_tracks == 0:
            continue
        seg_len = seg.num_frames
        for track_idx in range(seg.num_tracks):
            tid = (seg_idx, track_idx)
            track_seed = derive_refine_seed(ref_cfg.seed, global_track_idx)
            global_track_idx += 1
            boxes = np.ascontiguousarray(seg.crop_boxes[track_idx], dtype=np.float32)
            rects = np.ascontiguousarray(seg.region_rects_norm[track_idx], dtype=np.float32)
            weights = np.ascontiguousarray(seg.frame_weights[track_idx], dtype=np.float32)
            rolls = (
                np.ascontiguousarray(seg.roll_angles[track_idx], dtype=np.float32)
                if seg.roll_angles is not None
                else None
            )
            k_seq = (
                list(shot_track_kpts[seg_idx][track_idx])
                if isinstance(shot_track_kpts, Sequence)
                and seg_idx < len(shot_track_kpts)
                and track_idx < len(shot_track_kpts[seg_idx])
                else None
            )
            if not bool(np.any(weights > 1e-4)):
                continue
            alpha_t, face_px, _sharp, _t_star, _med_px = track_metrics[tid]
            max_alpha = float(np.max(alpha_t))
            if ref_cfg.adaptive_denoise and max_alpha < ADAPTIVE_SKIP_ALPHA:
                if ref_cfg.de_shine > 0.0:
                    skip_deshine_tracks.append((seg_idx, track_idx, boxes, rects, weights, rolls, k_seq))
                continue

            if ref_cfg.adaptive_denoise and ref_cfg.de_shine <= 1e-6:
                raw_spans = _extract_active_spans(alpha_t, frame_weights=weights)
                if not raw_spans:
                    continue
                raw_spans = _merge_high_vram_spans(
                    raw_spans,
                    frame_weights=weights,
                    chunk_frames=ref_cfg.chunk_frames,
                    overlap_frames=ref_cfg.overlap_frames,
                    temporal_spec=temporal_spec,
                    free_vram_bytes=free_vram_bytes,
                )
            else:
                raw_spans = [(0, seg_len)]

            expanded_plans: list[_SubSpanPlan] = []
            work_cost = 0.0
            for sp_s, sp_e in raw_spans:
                for sub_p in _plan_zoom_alpha_split(sp_s, sp_e, alpha_t, weights, temporal_spec):
                    expanded_plans.append(sub_p)
                    sub_alpha = alpha_t[sub_p.sp_s : sub_p.sp_e]
                    sub_px = face_px[sub_p.sp_s : sub_p.sp_e]
                    act_px = sub_px[sub_alpha >= ADAPTIVE_SKIP_ALPHA]
                    sp_max_px = float(np.max(act_px)) if act_px.size > 0 else float(np.max(sub_px))
                    sp_mode = _resolve_track_refine_mode(ref_cfg.refine_mode, sp_max_px, ref_cfg.canvas_size)
                    sp_can = _resolve_span_canvas_size(
                        ref_cfg.canvas_size,
                        sp_max_px,
                        adaptive_denoise=ref_cfg.adaptive_denoise,
                        spatial_compression=spatial_compression,
                        refine_mode=ref_cfg.refine_mode,
                    )
                    sp_steps = max(ref_cfg.steps, REDRAW_STEPS) if sp_mode == "redraw" else ref_cfg.steps
                    sp_len = sub_p.sp_e - sub_p.sp_s
                    t_lat_cnt = max(1, (sp_len + max(temporal_spec[0], 1) - 1) // max(temporal_spec[0], 1))
                    seq_tok = (sp_can // max(spatial_compression * 2, 1)) ** 2 * t_lat_cnt
                    max_seq_tokens = max(max_seq_tokens, seq_tok)
                    work_cost += float(sp_len * max(1, sp_steps) * sp_can * sp_can)

            jobs.append(
                _TrackDiffJob(
                    tid=tid,
                    seg_idx=seg_idx,
                    track_idx=track_idx,
                    track_seed=track_seed,
                    work_cost=work_cost,
                    boxes=boxes,
                    rects=rects,
                    weights=weights,
                    rolls=rolls,
                    alpha_t=alpha_t,
                    face_px=face_px,
                    anchor_crop=anchors_by_tid.get(tid),
                    sub_spans=tuple(expanded_plans),
                    kpts_norm_full=k_seq,
                )
            )

    # Flush skipped de_shine-only tracks directly onto out_rgb.
    for seg_idx, _tidx, boxes, rects, weights, rolls, k_seq in skip_deshine_tracks:
        seg = segments[seg_idx]
        seg_len = seg.num_frames
        canvas_h, canvas_w, _ = _validate_aligned_canvas(*backend.align_canvas(ref_cfg.canvas_size, seg_len), num_frames=seg_len)
        src_crops = _crop_region_native(
            native_lib=native_lib,
            src_frames_f32=rgb[seg.frame_start : seg.frame_end],
            boxes=boxes,
            rolls=rolls,
            canvas_h=canvas_h,
            canvas_w=canvas_w,
            pad_to_frames=0,
            crop_flags=crop_flags,
        )
        opts_b = _build_segment_stitch_options(
            options, seg=seg, total_frames=int(num_frames), v2_supported=v2_supported, kpts_norm_slice=k_seq, expected_len=seg_len
        )
        _stitch_region_native(
            native_lib=native_lib,
            out_seg=out_rgb[seg.frame_start : seg.frame_end],
            refined_crops=src_crops,
            boxes=boxes,
            rects=rects,
            weights=weights,
            rolls=rolls,
            ref_cfg=ref_cfg,
            stitch_flags=stitch_flags,
            opts_bytes=opts_b,
        )

    def _run_track_job(job: _TrackDiffJob, *, exec_backend: Any, exec_rank: int) -> _TrackDiffResult:
        seg = segments[job.seg_idx]
        src_seg = rgb[seg.frame_start : seg.frame_end]
        payloads: list[_StitchSubSpanPayload] = []
        ran_any_diff = False

        for sub_p in job.sub_spans:
            sp_s, sp_e = sub_p.sp_s, sub_p.sp_e
            sp_len = sp_e - sp_s
            sp_src = src_seg[sp_s:sp_e]
            sp_boxes = np.ascontiguousarray(job.boxes[sp_s:sp_e], dtype=np.float32)
            sp_rects = np.ascontiguousarray(job.rects[sp_s:sp_e], dtype=np.float32)
            sp_weights = np.ascontiguousarray(job.weights[sp_s:sp_e], dtype=np.float32)
            sp_rolls = np.ascontiguousarray(job.rolls[sp_s:sp_e], dtype=np.float32) if job.rolls is not None else None
            sp_alpha = job.alpha_t[sp_s:sp_e]
            sp_face_px = job.face_px[sp_s:sp_e]
            sp_kpts = job.kpts_norm_full[sp_s:sp_e] if job.kpts_norm_full is not None else None
            sp_active_px = sp_face_px[sp_alpha >= ADAPTIVE_SKIP_ALPHA]
            span_max_face_px = float(np.max(sp_active_px)) if sp_active_px.size > 0 else float(np.max(sp_face_px))

            eff_mode = _resolve_track_refine_mode(ref_cfg.refine_mode, span_max_face_px, ref_cfg.canvas_size)
            eff_steps = max(ref_cfg.steps, REDRAW_STEPS) if eff_mode == "redraw" else ref_cfg.steps
            eff_base_denoise = max(ref_cfg.denoise, REDRAW_SIGMA_0) if eff_mode == "redraw" else ref_cfg.denoise
            span_canvas = _resolve_span_canvas_size(
                ref_cfg.canvas_size,
                span_max_face_px,
                adaptive_denoise=ref_cfg.adaptive_denoise,
                spatial_compression=spatial_compression,
                refine_mode=ref_cfg.refine_mode,
            )

            chunks, eff_chunk, _eff_overlap, _stride = _plan_temporal_chunks(
                sp_len,
                chunk_frames=ref_cfg.chunk_frames,
                overlap_frames=ref_cfg.overlap_frames,
                temporal_spec=temporal_spec,
                free_vram_bytes=free_vram_bytes,
            )

            def _agg_alpha(slice_alpha: np.ndarray, agg_mode: str = sub_p.denoise_agg) -> float:
                if not ref_cfg.adaptive_denoise:
                    return 1.0
                if agg_mode == "p85":
                    act = slice_alpha[slice_alpha >= ADAPTIVE_SKIP_ALPHA]
                    return float(np.percentile(act, ZOOM_ALPHA_P85_PERCENTILE)) if act.size > 0 else float(np.max(slice_alpha))
                return float(np.max(slice_alpha))

            frame_ran_diff = np.zeros((sp_len,), dtype=bool)
            ran_any_chunk = False
            if len(chunks) == 1:
                w_s, w_e, t_lat_offset = chunks[0]
                alpha_chunk = _agg_alpha(sp_alpha[w_s:w_e])
                skip_chunk = ref_cfg.adaptive_denoise and (
                    alpha_chunk < ADAPTIVE_SKIP_ALPHA or (eff_base_denoise * alpha_chunk) < ADAPTIVE_SKIP_DENOISE
                )
                if skip_chunk:
                    if ref_cfg.de_shine <= 0.0:
                        continue
                    canvas_h, canvas_w, _ = _validate_aligned_canvas(
                        *exec_backend.align_canvas(span_canvas, sp_len),
                        num_frames=sp_len,
                    )
                    src_crops = _crop_region_native(
                        native_lib=native_lib,
                        src_frames_f32=sp_src,
                        boxes=sp_boxes,
                        rolls=sp_rolls,
                        canvas_h=canvas_h,
                        canvas_w=canvas_w,
                        pad_to_frames=0,
                        crop_flags=crop_flags,
                    )
                    payloads.append(_StitchSubSpanPayload(sub_p, src_crops, sp_weights, sp_boxes, sp_rects, sp_rolls, sp_kpts))
                    continue

                canvas_h, canvas_w, pad_to_frames = _validate_aligned_canvas(
                    *exec_backend.align_canvas(span_canvas, sp_len),
                    num_frames=sp_len,
                )
                src_crops_padded = _crop_region_native(
                    native_lib=native_lib,
                    src_frames_f32=sp_src,
                    boxes=sp_boxes,
                    rolls=sp_rolls,
                    canvas_h=canvas_h,
                    canvas_w=canvas_w,
                    pad_to_frames=pad_to_frames,
                    crop_flags=crop_flags,
                )
                src_crops = np.ascontiguousarray(src_crops_padded[:sp_len], dtype=np.float32)
                track_anchor = _get_resized_anchor(job.anchor_crop, canvas_h, canvas_w)
                chunk_denoise = (
                    max(ADAPTIVE_MIN_ACTIVE_DENOISE, eff_base_denoise * alpha_chunk)
                    if ref_cfg.adaptive_denoise
                    else eff_base_denoise
                )
                if eff_mode == "redraw":
                    chunk_denoise = max(chunk_denoise, REDRAW_SIGMA_0)
                sigmas_arr = np.asarray(build_refine_sigmas(eff_steps, chunk_denoise, mode=eff_mode), dtype=np.float32)
                repaint_mask_lat = (
                    build_latent_repaint_mask(
                        sp_rects,
                        (max(1, canvas_h // spatial_compression), max(1, canvas_w // spatial_compression)),
                    )
                    if eff_mode == "redraw"
                    else None
                )
                lat = exec_backend.encode_crops(src_crops_padded)
                refined_lat = _call_backend_sample(
                    exec_backend,
                    lat,
                    steps=eff_steps,
                    denoise=chunk_denoise,
                    seed=job.track_seed,
                    cfg=ref_cfg.cfg,
                    anchor_crop=track_anchor,
                    latent_frame_offset=sub_p.base_lat_offset + t_lat_offset,
                    refine_mode=eff_mode,
                    sample_sigmas=sigmas_arr,
                    repaint_mask=repaint_mask_lat,
                    region_rects_norm=sp_rects,
                )
                refined_crops = _decode_and_slice_chunk(
                    exec_backend,
                    refined_lat,
                    expected_frames=sp_len,
                    canvas_h=canvas_h,
                    canvas_w=canvas_w,
                )
                frame_ran_diff[:] = True
                ran_any_chunk = True
            else:
                canvas_h, canvas_w, _ = _validate_aligned_canvas(
                    *exec_backend.align_canvas(span_canvas, eff_chunk),
                    num_frames=eff_chunk,
                )
                src_crops = _crop_region_native(
                    native_lib=native_lib,
                    src_frames_f32=sp_src,
                    boxes=sp_boxes,
                    rolls=sp_rolls,
                    canvas_h=canvas_h,
                    canvas_w=canvas_w,
                    pad_to_frames=0,
                    crop_flags=crop_flags,
                )
                track_anchor = _get_resized_anchor(job.anchor_crop, canvas_h, canvas_w)
                refined_crops = np.empty_like(src_crops)
                prev_end = 0
                for ci, (w_s, w_e, t_lat_offset) in enumerate(chunks):
                    chunk_len = w_e - w_s
                    alpha_chunk = _agg_alpha(sp_alpha[w_s:w_e])
                    skip_chunk = ref_cfg.adaptive_denoise and (
                        alpha_chunk < ADAPTIVE_SKIP_ALPHA or (eff_base_denoise * alpha_chunk) < ADAPTIVE_SKIP_DENOISE
                    )
                    if skip_chunk:
                        chunk_out = src_crops[w_s:w_e]
                    else:
                        frame_ran_diff[w_s:w_e] = True
                        ran_any_chunk = True
                        ch_h, ch_w, ch_pad = _validate_aligned_canvas(
                            *exec_backend.align_canvas(span_canvas, chunk_len),
                            num_frames=chunk_len,
                        )
                        if ch_h != canvas_h or ch_w != canvas_w:
                            raise ValueError(
                                f"backend.align_canvas returned inconsistent spatial dims ({ch_h}, {ch_w}) vs ({canvas_h}, {canvas_w})"
                            )
                        chunk_in = np.ascontiguousarray(src_crops[w_s:w_e], dtype=np.float32)
                        if ch_pad > chunk_len:
                            pad_tail = np.repeat(chunk_in[-1:], ch_pad - chunk_len, axis=0)
                            chunk_in = np.ascontiguousarray(np.concatenate([chunk_in, pad_tail], axis=0), dtype=np.float32)
                        chunk_denoise = (
                            max(ADAPTIVE_MIN_ACTIVE_DENOISE, eff_base_denoise * alpha_chunk)
                            if ref_cfg.adaptive_denoise
                            else eff_base_denoise
                        )
                        if eff_mode == "redraw":
                            chunk_denoise = max(chunk_denoise, REDRAW_SIGMA_0)
                        sigmas_arr = np.asarray(build_refine_sigmas(eff_steps, chunk_denoise, mode=eff_mode), dtype=np.float32)
                        repaint_mask_lat = (
                            build_latent_repaint_mask(
                                sp_rects[w_s:w_e],
                                (max(1, canvas_h // spatial_compression), max(1, canvas_w // spatial_compression)),
                            )
                            if eff_mode == "redraw"
                            else None
                        )
                        lat = exec_backend.encode_crops(chunk_in)
                        refined_lat = _call_backend_sample(
                            exec_backend,
                            lat,
                            steps=eff_steps,
                            denoise=chunk_denoise,
                            seed=job.track_seed,
                            cfg=ref_cfg.cfg,
                            anchor_crop=track_anchor,
                            latent_frame_offset=sub_p.base_lat_offset + t_lat_offset,
                            refine_mode=eff_mode,
                            sample_sigmas=sigmas_arr,
                            repaint_mask=repaint_mask_lat,
                            region_rects_norm=sp_rects[w_s:w_e],
                        )
                        chunk_out = _decode_and_slice_chunk(
                            exec_backend,
                            refined_lat,
                            expected_frames=chunk_len,
                            canvas_h=canvas_h,
                            canvas_w=canvas_w,
                        )
                    _blend_chunk_raised_cosine(
                        refined_crops, chunk_out, w_s=w_s, w_e=w_e, prev_end=prev_end, is_first=(ci == 0)
                    )
                    prev_end = w_e

            if not ran_any_chunk:
                if ref_cfg.de_shine > 0.0:
                    payloads.append(_StitchSubSpanPayload(sub_p, src_crops, sp_weights, sp_boxes, sp_rects, sp_rolls, sp_kpts))
                continue

            ran_any_diff = True
            refined_crops = _apply_lighting_lock_5frame(src_crops, refined_crops, sp_rects)
            if span_max_face_px < SMALL_FACE_UNSHARP_MAX_PX and bool(np.any(frame_ran_diff)):
                if bool(np.all(frame_ran_diff)):
                    refined_crops = _apply_unsharp_3x3(refined_crops, strength=SMALL_FACE_UNSHARP_STRENGTH)
                else:
                    refined_crops = np.array(refined_crops, dtype=np.float32, copy=True)
                    refined_crops[frame_ran_diff] = _apply_unsharp_3x3(
                        refined_crops[frame_ran_diff], strength=SMALL_FACE_UNSHARP_STRENGTH
                    )

            should_fl, fl_host = _should_run_flow_lock(
                flow_lock_mode,
                sp_len=sp_len,
                span_max_face_px=span_max_face_px,
                refine_mode_eff=eff_mode,
                boxes=sp_boxes,
                lib=native_lib,
            )
            if should_fl:
                refined_crops = flow_lock_regions(
                    src_crops,
                    refined_crops,
                    frame_weights=sp_weights,
                    force_host=fl_host,
                    device_id=-1 if fl_host else int(exec_rank),
                    lib=native_lib,
                )

            if ref_cfg.adaptive_denoise:
                if ref_cfg.de_shine <= 0.0:
                    m_w = _smoothstep(sp_alpha, ADAPTIVE_SKIP_ALPHA, ADAPTIVE_STITCH_RAMP_TOP).astype(np.float32, copy=False)
                    m_w[~frame_ran_diff] = 0.0
                    blended_crops = np.ascontiguousarray(refined_crops, dtype=np.float32)
                    stitch_weights = np.ascontiguousarray(sp_weights * m_w, dtype=np.float32)
                else:
                    m_w = _smoothstep(sp_alpha, 0.0, ADAPTIVE_STITCH_RAMP_TOP).astype(np.float32, copy=False)
                    m4 = m_w[:, None, None, None]
                    blended_crops = np.ascontiguousarray((1.0 - m4) * src_crops + m4 * refined_crops, dtype=np.float32)
                    stitch_weights = sp_weights
            else:
                blended_crops = np.ascontiguousarray(refined_crops, dtype=np.float32)
                stitch_weights = sp_weights

            payloads.append(_StitchSubSpanPayload(sub_p, blended_crops, stitch_weights, sp_boxes, sp_rects, sp_rolls, sp_kpts))

        return _TrackDiffResult(tid=job.tid, ran_any_diff=ran_any_diff, payloads=tuple(payloads))

    # Layer C / Layer B / Layer A Execution
    results_by_tid: dict[tuple[int, int], _TrackDiffResult] = {}
    if jobs:
        devices, exec_mode = _resolve_multigpu_execution_plan(
            backend,
            ref_cfg,
            native_lib,
            num_active_tracks=len(jobs),
            max_seq_tokens=max_seq_tokens,
        )
        if exec_mode != "layer_b_rank0_shortcircuit" and len(devices) >= 2:
            from quantfunc.core.config import enforce_multigpu_entitlement

            enforce_multigpu_entitlement(native_lib, len(devices), device_id=int(devices[0]))
        if exec_mode == "layer_a_track_parallel":
            rank_backends = {r: _pin_backend_rank(backend, r) for r in devices}
            lpt_queue = sorted(jobs, key=lambda j: (-j.work_cost, j.seg_idx, j.track_idx))
            next_idx = 0
            q_lock = threading.Lock()
            res_lock = threading.Lock()
            cancel_event = threading.Event()
            fallback_jobs: list[_TrackDiffJob] = []
            fatal_errors: list[BaseException] = []
            primary_rank = devices[0]

            def _worker_rank(rank: int) -> None:
                nonlocal next_idx
                rank_be = rank_backends[rank]
                while not cancel_event.is_set():
                    with q_lock:
                        if next_idx >= len(lpt_queue):
                            return
                        job = lpt_queue[next_idx]
                        next_idx += 1
                    try:
                        res = _run_track_job(job, exec_backend=rank_be, exec_rank=rank)
                    except BaseException as exc:
                        if rank != primary_rank and _is_oom_error(exc):
                            _clear_all_device_caches(devices, lib=native_lib)
                            with res_lock:
                                fallback_jobs.append(job)
                            return
                        cancel_event.set()
                        _drain_device_streams(devices, lib=native_lib)
                        with res_lock:
                            fatal_errors.append(exc)
                        return
                    with res_lock:
                        results_by_tid[job.tid] = res

            try:
                with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                    futures = [pool.submit(_worker_rank, r) for r in devices]
                    for fut in futures:
                        fut.result()
                if fatal_errors:
                    raise fatal_errors[0]
            except BaseException:
                cancel_event.set()
                _drain_device_streams(devices, lib=native_lib)
                _soft_empty_cuda_cache()
                raise

            # Secondary rank OOM fallback executes failed tracks cleanly on Rank 0 after draining & clearing caches.
            for fb_job in fallback_jobs:
                results_by_tid[fb_job.tid] = _run_track_job(
                    fb_job, exec_backend=rank_backends[primary_rank], exec_rank=primary_rank
                )
        elif exec_mode == "layer_b_rank0_shortcircuit":
            pinned0 = _pin_backend_rank(backend, devices[0])
            for job in jobs:
                results_by_tid[job.tid] = _run_track_job(job, exec_backend=pinned0, exec_rank=devices[0])
        else:
            for job in jobs:
                results_by_tid[job.tid] = _run_track_job(job, exec_backend=backend, exec_rank=devices[0])

    # Canonical deterministic stitch in track order (protects pre_span_out across tracks & Zoom overlap!).
    for job in jobs:
        res = results_by_tid.get(job.tid)
        if res is None:
            continue
        seg = segments[job.seg_idx]
        out_seg = out_rgb[seg.frame_start : seg.frame_end]
        payloads = list(res.payloads)
        idx_p = 0
        while idx_p < len(payloads):
            pl = payloads[idx_p]
            if (
                pl.plan.is_zoom_split
                and idx_p + 1 < len(payloads)
                and payloads[idx_p + 1].plan.is_zoom_split
                and payloads[idx_p + 1].plan.ov_s == pl.plan.ov_s
            ):
                pl_left = pl
                pl_right = payloads[idx_p + 1]
                ov_s, ov_e = pl_left.plan.ov_s, pl_left.plan.ov_e
                if pl_left.blended_crops is not None and pl_right.blended_crops is not None:
                    # Preserve prior track 0..t-1 stitched faces & isolate left outer feather before stitching!
                    pre_span_out = out_seg[ov_s:ov_e].copy()
                    opts_l = _build_segment_stitch_options(
                        options,
                        seg=seg,
                        total_frames=int(num_frames),
                        v2_supported=v2_supported,
                        kpts_norm_slice=pl_left.kpts_norm,
                        expected_len=pl_left.plan.sp_e - pl_left.plan.sp_s,
                    )
                    _stitch_region_native(
                        native_lib=native_lib,
                        out_seg=out_seg[pl_left.plan.sp_s : pl_left.plan.sp_e],
                        refined_crops=pl_left.blended_crops,
                        boxes=pl_left.boxes,
                        rects=pl_left.rects,
                        weights=pl_left.stitch_weights if pl_left.stitch_weights is not None else job.weights[pl_left.plan.sp_s : pl_left.plan.sp_e],
                        rolls=pl_left.rolls,
                        ref_cfg=ref_cfg,
                        stitch_flags=stitch_flags,
                        opts_bytes=opts_l,
                    )
                    out_left = out_seg[ov_s:ov_e].copy()
                    out_seg[ov_s:ov_e] = pre_span_out
                    opts_r = _build_segment_stitch_options(
                        options,
                        seg=seg,
                        total_frames=int(num_frames),
                        v2_supported=v2_supported,
                        kpts_norm_slice=pl_right.kpts_norm,
                        expected_len=pl_right.plan.sp_e - pl_right.plan.sp_s,
                    )
                    _stitch_region_native(
                        native_lib=native_lib,
                        out_seg=out_seg[pl_right.plan.sp_s : pl_right.plan.sp_e],
                        refined_crops=pl_right.blended_crops,
                        boxes=pl_right.boxes,
                        rects=pl_right.rects,
                        weights=pl_right.stitch_weights if pl_right.stitch_weights is not None else job.weights[pl_right.plan.sp_s : pl_right.plan.sp_e],
                        rolls=pl_right.rolls,
                        ref_cfg=ref_cfg,
                        stitch_flags=stitch_flags,
                        opts_bytes=opts_r,
                    )
                    out_right = out_seg[ov_s:ov_e].copy()
                    out_seg[ov_s:ov_e] = _blend_zoom_overlap_cosine(out_left, out_right)
                idx_p += 2
                continue

            if pl.blended_crops is not None and pl.stitch_weights is not None:
                opts_s = _build_segment_stitch_options(
                    options,
                    seg=seg,
                    total_frames=int(num_frames),
                    v2_supported=v2_supported,
                    kpts_norm_slice=pl.kpts_norm,
                    expected_len=pl.plan.sp_e - pl.plan.sp_s,
                )
                _stitch_region_native(
                    native_lib=native_lib,
                    out_seg=out_seg[pl.plan.sp_s : pl.plan.sp_e],
                    refined_crops=pl.blended_crops,
                    boxes=pl.boxes,
                    rects=pl.rects,
                    weights=pl.stitch_weights,
                    rolls=pl.rolls,
                    ref_cfg=ref_cfg,
                    stitch_flags=stitch_flags,
                    opts_bytes=opts_s,
                )
            idx_p += 1

        if res.ran_any_diff:
            lifecycle["any_diffused"] = True
            if free_vram_bytes is not None and free_vram_bytes < MID_VRAM_THRESHOLD_BYTES:
                _soft_empty_cuda_cache()

    if alpha is not None:
        return np.ascontiguousarray(np.concatenate([out_rgb, alpha], axis=-1), dtype=np.float32)
    return out_rgb


# ── Native Progressive Sigma Solver & Audio-Scale-Aware AV Handoff ───────────


def solve_progressive_sigmas(
    num_steps: int,
    *,
    curve_preset: str | int = "curved_4step",
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    custom_anchors: Sequence[float] | None = None,
    lib: Any = None,
) -> tuple[list[float], list[float]]:
    """Compute paired video and audio progressive sigma schedules via native C-API."""
    np = _require_numpy()
    steps = _validate_int_range(num_steps, "num_steps", 1, _MAX_PROGRESSIVE_STEPS)
    sv = _validate_float_range(shift_video, "shift_video", 0.0, 1e6, strict_lo=True)
    sa = _validate_float_range(shift_audio, "shift_audio", 0.0, 1e6, strict_lo=True)

    if isinstance(curve_preset, str):
        key = curve_preset.strip().lower()
        if key not in PROGRESSIVE_CURVE_PRESETS:
            raise ValueError(
                f"Unknown curve_preset {curve_preset!r}; expected one of {tuple(PROGRESSIVE_CURVE_PRESETS)}"
            )
        preset_code = PROGRESSIVE_CURVE_PRESETS[key]
    elif not isinstance(curve_preset, bool) and isinstance(curve_preset, int) and 0 <= curve_preset <= 3:
        preset_code = int(curve_preset)
    else:
        raise ValueError(f"curve_preset must be a preset name or int in 0..3, got {curve_preset!r}")

    opts_bytes: bytes | None = None
    if custom_anchors is not None:
        if isinstance(custom_anchors, str | bytes) or not isinstance(custom_anchors, Sequence):
            raise ValueError("custom_anchors must be a sequence of strictly decreasing floats in [0.0, 1.0]")
        anchors = [_validate_float_range(v, "custom_anchors", 0.0, 1.0) for v in custom_anchors]
        if len(anchors) < 2 or any(a <= b for a, b in zip(anchors, anchors[1:], strict=False)):
            raise ValueError("custom_anchors must have >= 2 strictly decreasing values in [0.0, 1.0]")
        opts_bytes = _encode_options_json({"custom_anchors": anchors})

    native_lib = _require_enhance_lib(lib)
    prog_cls = capi.QFEnhanceProgressiveStepParams

    out_v = np.empty((steps + 1,), dtype=np.float32)
    out_a = np.empty((steps + 1,), dtype=np.float32)

    params = prog_cls()
    params.struct_size = ctypes.sizeof(params)
    params.mode = QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS
    params.curve_preset = preset_code
    params.num_steps = steps
    params.shift_video = sv
    params.shift_audio = sa
    params.out_video_sigmas = _field_ptr(prog_cls, "out_video_sigmas", out_v)
    params.out_audio_sigmas = _field_ptr(prog_cls, "out_audio_sigmas", out_a)
    params.sigmas_capacity = int(steps + 1)
    params.flags = 0
    params.options_json = opts_bytes

    st = native_lib.qf_enhance_progressive_step(ctypes.byref(params))
    raise_for_status(st, context="qf_enhance_progressive_step", detail=_safe_last_err(native_lib))
    return ([float(x) for x in out_v], [float(x) for x in out_a])


def _as_contiguous_f32_array(tensor_or_array: Any, name: str, max_numel: int) -> np.ndarray:
    np = _require_numpy()
    if type(tensor_or_array).__module__.startswith("torch") and hasattr(tensor_or_array, "detach"):
        arr = tensor_or_array.detach().cpu().numpy()
    elif isinstance(tensor_or_array, np.ndarray):
        arr = tensor_or_array
    else:
        raise TypeError(f"{name} must be a numpy.ndarray or torch.Tensor, got {type(tensor_or_array).__name__}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"{name} must be floating-point, got dtype {arr.dtype}")
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if out.size < 1 or out.size > max_numel:
        raise ValueError(f"{name} element count {out.size} must be in [1, {max_numel}]")
    if not bool(np.isfinite(out).all()):
        raise ValueError(f"{name} contains NaN or Inf values")
    return out


def progressive_handoff_av(
    video_x0_high: Any,
    video_noise_high: Any,
    *,
    sigma_km1: float,
    sigma_k: float,
    noise_scale: float = 1.0,
    audio_x_km1: Any = None,
    audio_x0_km1: Any = None,
    audio_scale: float = 1.0,
    lib: Any = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute Stage-1 -> Stage-2 progressive AV handoff with explicit ``audio_scale`` normalization.

    Audio is resumed via deterministic Euler continuation and divided by
    ``(1 - sigma_k) * audio_scale`` so downstream ``process_latent_in`` scaling
    restores the exact audio trajectory without double-scaling or audio re-noising.
    """
    np = _require_numpy()
    sk = _validate_float_range(sigma_k, "sigma_k", 0.0, 1.0 - 1e-5, strict_lo=True)
    skm1 = _validate_float_range(sigma_km1, "sigma_km1", sk, 1.0 + 1e-5, strict_lo=True)
    ns = _validate_float_range(noise_scale, "noise_scale", 0.0, 1e6, strict_lo=True)
    asc = _validate_float_range(audio_scale, "audio_scale", 0.0, 1e6, strict_lo=True)

    v_x0 = _as_contiguous_f32_array(video_x0_high, "video_x0_high", _MAX_VIDEO_NUMEL)
    v_noise = _as_contiguous_f32_array(video_noise_high, "video_noise_high", _MAX_VIDEO_NUMEL)
    if v_x0.shape != v_noise.shape:
        raise ValueError(f"video_x0_high shape {v_x0.shape} != video_noise_high shape {v_noise.shape}")

    if (audio_x_km1 is None) != (audio_x0_km1 is None):
        raise ValueError("audio_x_km1 and audio_x0_km1 must either both be provided or both be None")

    a_x: np.ndarray | None = None
    a_x0: np.ndarray | None = None
    out_audio: np.ndarray | None = None
    if audio_x_km1 is not None and audio_x0_km1 is not None:
        a_x = _as_contiguous_f32_array(audio_x_km1, "audio_x_km1", _MAX_AUDIO_NUMEL)
        a_x0 = _as_contiguous_f32_array(audio_x0_km1, "audio_x0_km1", _MAX_AUDIO_NUMEL)
        if a_x.shape != a_x0.shape:
            raise ValueError(f"audio_x_km1 shape {a_x.shape} != audio_x0_km1 shape {a_x0.shape}")
        out_audio = np.empty_like(a_x)

    native_lib = _require_enhance_lib(lib)
    prog_cls = capi.QFEnhanceProgressiveStepParams

    out_video = np.empty_like(v_x0)

    params = prog_cls()
    params.struct_size = ctypes.sizeof(params)
    params.mode = QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV
    params.sigma_km1 = skm1
    params.sigma_k = sk
    params.noise_scale = ns
    params.audio_scale = asc
    params.video_x0_high = _field_ptr(prog_cls, "video_x0_high", v_x0)
    params.video_noise_high = _field_ptr(prog_cls, "video_noise_high", v_noise)
    params.out_video_resume = _field_ptr(prog_cls, "out_video_resume", out_video)
    params.video_numel = int(v_x0.size)
    params.audio_x_km1 = _field_ptr(prog_cls, "audio_x_km1", a_x)
    params.audio_x0_km1 = _field_ptr(prog_cls, "audio_x0_km1", a_x0)
    params.out_audio_resume = _field_ptr(prog_cls, "out_audio_resume", out_audio)
    params.audio_numel = int(a_x.size) if a_x is not None else 0
    params.flags = 0
    params.options_json = None

    st = native_lib.qf_enhance_progressive_step(ctypes.byref(params))
    raise_for_status(st, context="qf_enhance_progressive_step", detail=_safe_last_err(native_lib))
    return out_video, out_audio


__all__ = [
    "DEFAULT_CHUNK_FRAMES",
    "DEFAULT_DETECTOR_FILENAME",
    "DEFAULT_OVERLAP_FRAMES",
    "DETECTOR_BACKENDS",
    "ENHANCE_CAPI_SYMBOL_NAMES",
    "FACE_ID_ONNX_FILENAME",
    "LOW_VRAM_CHUNK_FRAMES",
    "MAX_CHUNK_FRAMES",
    "MAX_FACE_ID_ONNX_BYTES",
    "MAX_ONNX_MODEL_BYTES",
    "MAX_OVERLAP_FRAMES",
    "MAX_REGIONS",
    "MIN_CHUNK_FRAMES",
    "MIN_OVERLAP_FRAMES",
    "PROGRESSIVE_CURVE_PRESETS",
    "QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE",
    "QF_ENHANCE_CURVE_CURVED_4STEP",
    "QF_ENHANCE_CURVE_FLEX_SHARP",
    "QF_ENHANCE_CURVE_FLEX_STD",
    "QF_ENHANCE_CURVE_SIMPLE",
    "QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY",
    "QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST",
    "QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST",
    "QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST",
    "QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST",
    "QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST",
    "QF_ENHANCE_FLOW_LOCK_FLAGS_KNOWN_MASK",
    "QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL",
    "QF_ENHANCE_PLAN_FLAG_V2_TRACKER",
    "QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV",
    "QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS",
    "QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK",
    "QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE",
    "QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK",
    "QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE",
    "QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK",
    "QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE",
    "QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH",
    "QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK",
    "REF_IMAGES_MAX_COUNT",
    "REF_IMAGES_MAX_DIM",
    "REF_IMAGES_MAX_TOTAL_PIXELS",
    "REGION_TRACK_SCHEMA_VERSION",
    "REGION_TRACK_SCHEMA_VERSION_V2",
    "SUPPORTED_DETECTOR_EXTENSIONS",
    "SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS",
    "VALID_FLOW_LOCK_MODES",
    "VALID_MASK_MODES",
    "VALID_REF_MATCH_MODES",
    "VALID_REF_VLM_ENCODE_MODES",
    "VALID_REFINE_MODES",
    "VALID_SMALL_FACE_MODES",
    "CallbackRefineBackend",
    "FaceDetectConfig",
    "FaceRefineConfig",
    "PrototypeBank",
    "RefFaceEntry",
    "RegionDetection",
    "RegionRefineConfig",
    "RegionTrackBundle",
    "SdkRefineBackend",
    "ShotSegment",
    "apply_latent_repaint_step",
    "bind_enhance_api",
    "bind_flow_lock_api",
    "build_latent_repaint_mask",
    "build_refine_sigmas",
    "clear_detector_cache",
    "compute_torso_oklab_256",
    "decode_scrfd_outputs",
    "decode_yolo_onnx_outputs",
    "decode_yunet_outputs",
    "derive_refine_seed",
    "detect_face_tracks",
    "flow_lock_regions",
    "has_enhance_api",
    "has_native_flow_lock_api",
    "plan_region_tracks_by_shots",
    "progressive_handoff_av",
    "refine_regions",
    "solve_progressive_sigmas",
    "try_detect_all_face_crops",
    "try_detect_single_face_crops",
    "validate_detector_path",
    "validate_face_id_model_path",
]
