"""L3 enhance ABI bindings, constants, configs, and protocols."""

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

DEFAULT_MIN_TRACK_FRAMES: int = 2

DEFAULT_SINGLE_FRAME_CONF_FLOOR: float = 0.75

DEFAULT_MAX_SCALE_RATIO: float = 2.2

DEFAULT_REACH_FRAME_FLOOR_FRAC: float = 0.025

DEFAULT_REP_AREA_P90_WEIGHT: float = 0.5

DEFAULT_SMALL_FACE_CROP_PX: float = 48.0

DEFAULT_SMALL_FACE_CROP_FACTOR: float = 1.65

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

