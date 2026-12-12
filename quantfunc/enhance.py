"""Model-agnostic Layer-3 native region detection, refinement, and progressive AV handoff.

This module sits at Layer 3 in the SDK dependency hierarchy:
- Zero imports from ``quantfunc.pipelines`` or ``quantfunc.cli``.
- Zero model-specific assumptions or identifiers; heterogeneous model encoding,
  sampling, and decoding are injected via ``SdkRefineBackend``.
- Zero eager optional-dependency imports (``numpy``, ``onnxruntime``, ``cv2``,
  and ``ultralytics`` are imported lazily only when invoked).
- Zero automatic weight downloads; missing or untrusted detector files fail
  closed with actionable errors.
"""

from __future__ import annotations

import ctypes
import inspect
import json
import math
import os
import stat
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from quantfunc.native import capi, loader
from quantfunc.native.capi import QF_DTYPE_FP32
from quantfunc.native.errors import UnsupportedError, raise_for_status

if TYPE_CHECKING:
    import numpy as np


# ── Constants & Native ABI Bindings ──────────────────────────────────────────

REGION_TRACK_SCHEMA_VERSION: int = 1
REGION_TRACK_SCHEMA_VERSION_V2: int = 2
SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS: tuple[int, ...] = (
    REGION_TRACK_SCHEMA_VERSION,
    REGION_TRACK_SCHEMA_VERSION_V2,
)
MAX_REGIONS: int = 16
MAX_ONNX_MODEL_BYTES: int = 512 * 1024 * 1024
MAX_OPTIONS_JSON_BYTES: int = 64 * 1024
DEFAULT_DETECTOR_FILENAME: str = "2.5g_bnkps.onnx"
SUPPORTED_DETECTOR_EXTENSIONS: tuple[str, ...] = (".onnx", ".pt")
VALID_MASK_MODES: tuple[str, ...] = ("face_ellipse", "face_rect", "full_crop")
DETECTOR_BACKENDS: tuple[str, ...] = ("onnx_yunet", "onnx_scrfd", "onnx_yolo", "ultralytics_pt")

# Pillar (a): Shot-cut detection & 5-point keypoint geometry gate
SHOT_CUT_HIST_THRESH: float = 0.45
SHOT_CUT_PIXEL_THRESH: float = 0.18
SHOT_CUT_HIST_PURE_THRESH: float = 0.62
SHOT_CUT_MAD_K: float = 4.5
SHOT_CUT_MAD_FLOOR: float = 0.015
SHOT_CUT_MIN_FRAMES: int = 6
KPTS_BBOX_MARGIN: float = 0.15
KPTS_MIN_EYE_PX: float = 6.0
KPTS_MIN_EYE_RATIO: float = 0.18
KPTS_ROLL_SPIKE_DEG: float = 18.0
KPTS_ROLL_SMOOTH_WINDOW: int = 9
KPTS_MAX_ROLL_DEG: float = 35.0

# Pillar (b): Scale + sharpness adaptive continuous denoise ramp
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
ONNX_BATCH_SIZE_CUDA: int = 32
ONNX_BATCH_SIZE_CPU: int = 16
_ORT_CUDA_PROVIDER_OPTIONS: dict[str, str] = {
    "cudnn_conv_algo_search": "HEURISTIC",
    "do_copy_in_default_stream": "1",
}
_GPU_DETECT_MIN_FREE_VRAM_BYTES: int = 512 * 1024 * 1024
_GPU_DETECT_HIGH_VRAM_BYTES: int = 2 * 1024**3
_GPU_DETECT_UPLOAD_BUDGET_BYTES: int = 96 * 1024 * 1024
_GPU_SHOTCUT_MIN_FREE_VRAM_BYTES: int = 256 * 1024 * 1024

# Pillar (c): Self-anchoring & secure ref_images identity guard
ANCHOR_MIN_FACE_PX: float = 112.0
ANCHOR_MIN_SHARP: float = 0.05
ANCHOR_MIN_SCALE_GAIN: float = 1.30
ANCHOR_SELF_SIM_THRESH: float = 0.72
ANCHOR_EXT_SIM_THRESH: float = 0.55
ANCHOR_AMBIGUITY_MARGIN: float = 0.08
ANCHOR_DISTINCT_SIM_CAP: float = 0.85
REF_IMAGES_MAX_COUNT: int = 8
REF_IMAGES_MAX_DIM: int = 16384
REF_IMAGES_MAX_TOTAL_PIXELS: int = 64 * 1024 * 1024
REF_IMAGES_ALPHA_MIN: float = 0.1
REF_IMAGES_MIN_ALPHA_COVERAGE: float = 0.05

# Pillar (d): Temporal chunking, low-VRAM guard & 5-frame lighting lock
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

QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL: int = capi.QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL
QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK: int = capi.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK: int = capi.QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK
QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE: int = capi.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE
QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK: int = capi.QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK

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


def bind_enhance_api(lib: Any) -> bool:
    """Non-intrusively probe and bind the 4 optional ``qf_enhance_*`` native symbols."""
    return bool(loader.bind_optional_enhance(lib))


def has_enhance_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or the active native library) exports all 4 ``qf_enhance_*`` symbols."""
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
) -> Any:
    if isinstance(backend, CallbackRefineBackend):
        return backend.sample_crops(
            latent,
            steps=steps,
            denoise=denoise,
            seed=seed,
            cfg=cfg,
            anchor_crop=anchor_crop,
            latent_frame_offset=latent_frame_offset,
        )
    sample_fn = backend.sample_crops
    kw: dict[str, Any] = {
        "steps": int(steps),
        "denoise": float(denoise),
        "seed": int(seed),
        "cfg": float(cfg),
    }
    if _callable_accepts_kwarg(sample_fn, "anchor_crop"):
        kw["anchor_crop"] = anchor_crop
    if _callable_accepts_kwarg(sample_fn, "latent_frame_offset"):
        kw["latent_frame_offset"] = int(latent_frame_offset)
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
        dets.append(
            RegionDetection(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                confidence=float(s_sel[idx]),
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


def _plan_single_shot_native(
    *,
    native_lib: Any,
    num_frames: int,
    width: int,
    height: int,
    detections: Sequence[RegionDetection],
    det_cfg: FaceDetectConfig,
    opts_bytes: bytes | None,
    frame_start: int,
    frame_end: int,
    total_frames: int,
) -> ShotSegment:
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
    params.min_region_px = float(det_cfg.min_face_px)
    params.max_region_ratio = float(det_cfg.max_face_ratio)
    params.min_confidence = float(det_cfg.confidence)
    params.smooth_pos_window = _DEFAULT_SMOOTH_POS_WINDOW
    params.smooth_size_window = _DEFAULT_SMOOTH_SIZE_WINDOW
    params.smooth_weight_window = _DEFAULT_SMOOTH_WEIGHT_WINDOW
    params.flags = QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL if det_cfg.align_face else 0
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

    return ShotSegment(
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

    plan_opts: dict[str, Any] = {
        "smooth_roll_window": KPTS_ROLL_SMOOTH_WINDOW,
        "max_roll_deg": KPTS_MAX_ROLL_DEG,
    }
    if options is not None:
        if not isinstance(options, Mapping):
            raise ValueError(f"options must be a mapping or None, got {type(options).__name__}")
        plan_opts.update(dict(options))
    opts_bytes = _encode_options_json(plan_opts)

    native_lib = _require_enhance_lib(lib)
    planned: list[ShotSegment] = []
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
        planned.append(
            _plan_single_shot_native(
                native_lib=native_lib,
                num_frames=seg_e - seg_s,
                width=sw,
                height=sh,
                detections=seg_dets,
                det_cfg=det_cfg,
                opts_bytes=opts_bytes,
                frame_start=seg_s,
                frame_end=seg_e,
                total_frames=total_frames,
            )
        )

    out_meta = dict(meta) if meta is not None else {}
    out_meta.setdefault("shot_cut_detect", bool(det_cfg.shot_cut_detect))
    out_meta["shot_segments"] = segs_norm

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
    """Run strided detector inference and plan area-prioritized region tracks via native C-API.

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
    any_kpts = any(d.kpts is not None for d in detections)
    return plan_region_tracks_by_shots(
        detections,
        num_frames=int(num_frames),
        src_size=(int(width), int(height)),
        shot_segments=shot_segments,
        config=det_cfg,
        lib=native_lib,
        options=options,
        meta={
            "detector": detector_name,
            "backend": backend_tag,
            "detect_stride": int(stride),
            "has_kpts": bool(any_kpts),
            "shot_cut_detect": bool(det_cfg.shot_cut_detect),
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


# ── Pillar (c): Secure ref_images Guard, 64-D Signature & Anti-Swap Anchoring ──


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


def _hist_1d_masked(vals: np.ndarray, mask: np.ndarray, bins: int, lo: float, hi: float) -> np.ndarray:
    np = _require_numpy()
    sel = vals[mask]
    if sel.size == 0:
        return np.zeros((bins,), dtype=np.float32)
    clipped = np.clip((sel - float(lo)) / max(float(hi) - float(lo), 1e-12), 0.0, 0.999999)
    idx = (clipped * bins).astype(np.int32)
    h = np.bincount(idx, minlength=bins).astype(np.float32)
    total = float(h.sum())
    return (h / total) if total > 0.0 else h


def _l2_scale(vec: np.ndarray, weight: float) -> np.ndarray:
    np = _require_numpy()
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm) * math.sqrt(float(weight))


def _compute_appearance_signature(
    crop_rgb_f32: np.ndarray,
    *,
    alpha_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute a 64-D lighting-robust appearance signature (hair 12 + collar 16 + face 8 + grad 28).

    When ``alpha_mask`` is provided (RGBA), pixels with ``alpha <= REF_IMAGES_ALPHA_MIN`` are masked out
    so transparent background RGB never pollutes histograms or gradients. Fully transparent crops return ``None``.
    """
    np = _require_numpy()
    rgb_clamped = np.clip(crop_rgb_f32[..., :3], 0.0, 1.0).astype(np.float32, copy=False)
    if alpha_mask is not None:
        mask_src = (alpha_mask > REF_IMAGES_ALPHA_MIN).astype(np.float32)[..., None]
        rgb64_premul = _resize_hwc_bilinear(rgb_clamped * mask_src, 64, 64)
        m64 = _resize_hwc_bilinear(mask_src, 64, 64)[..., 0]
        valid = m64 > REF_IMAGES_ALPHA_MIN
        if float(np.mean(valid)) < REF_IMAGES_MIN_ALPHA_COVERAGE:
            return None
        img64 = np.where(valid[..., None], rgb64_premul / np.maximum(m64[..., None], 1e-6), 0.0).astype(
            np.float32
        )
    else:
        img64 = _resize_hwc_bilinear(rgb_clamped, 64, 64)
        valid = np.ones((64, 64), dtype=bool)

    r_ch = img64[..., 0]
    g_ch = img64[..., 1]
    b_ch = img64[..., 2]
    denom = r_ch + g_ch + b_ch + 1e-4
    o1 = (r_ch - g_ch) / denom
    o2 = (2.0 * b_ch - r_ch - g_ch) / (2.0 * denom)
    lum = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
    lum_valid = lum[valid]
    lum_z = np.clip((lum - float(np.mean(lum_valid))) / (float(np.std(lum_valid)) + 0.05), -2.5, 2.5)

    # Part 1: Hair/crown [0.05..0.32, 0.22..0.78] -> 12 dims (weight 0.35)
    h_sl = (slice(3, 21), slice(14, 50))
    h_m = valid[h_sl]
    hair_vec = np.concatenate(
        [
            _hist_1d_masked(o1[h_sl], h_m, 4, -0.6, 0.6),
            _hist_1d_masked(o2[h_sl], h_m, 4, -0.6, 0.6),
            _hist_1d_masked(lum_z[h_sl], h_m, 4, -2.5, 2.5),
        ]
    )

    # Part 2: Collar/shoulder [0.76..0.98, 0.15..0.85] -> 16 dims (weight 0.35)
    c_sl = (slice(49, 63), slice(10, 54))
    c_m = valid[c_sl]
    collar_vec = np.concatenate(
        [
            _hist_1d_masked(o1[c_sl], c_m, 6, -0.6, 0.6),
            _hist_1d_masked(o2[c_sl], c_m, 6, -0.6, 0.6),
            _hist_1d_masked(lum_z[c_sl], c_m, 4, -2.5, 2.5),
        ]
    )

    # Part 3: Inner-face chroma [0.32..0.72, 0.28..0.72] -> 8 dims (weight 0.10)
    f_sl = (slice(20, 46), slice(18, 46))
    f_m = valid[f_sl]
    face_vec = np.concatenate(
        [
            _hist_1d_masked(o1[f_sl], f_m, 4, -0.5, 0.5),
            _hist_1d_masked(o2[f_sl], f_m, 4, -0.5, 0.5),
        ]
    )

    # Part 4: 4x4 normalized (Gx, Gy) structural gradients (14 non-corner cells x 2 = 28 dims, weight 0.20)
    gx_full = np.zeros((64, 64), dtype=np.float32)
    gy_full = np.zeros((64, 64), dtype=np.float32)
    gx_mask = np.zeros((64, 64), dtype=bool)
    gy_mask = np.zeros((64, 64), dtype=bool)
    gx_full[:, 1:] = lum_z[:, 1:] - lum_z[:, :-1]
    gx_mask[:, 1:] = valid[:, 1:] & valid[:, :-1]
    gy_full[1:, :] = lum_z[1:, :] - lum_z[:-1, :]
    gy_mask[1:, :] = valid[1:, :] & valid[:-1, :]

    grad_vals: list[float] = []
    for gy_i in range(4):
        y_a = 10 + gy_i * 11
        y_b = y_a + 11
        for gx_i in range(4):
            if gy_i == 0 and gx_i in (0, 3):
                continue
            x_a = 10 + gx_i * 11
            x_b = x_a + 11
            gm_x = gx_mask[y_a:y_b, x_a:x_b]
            gm_y = gy_mask[y_a:y_b, x_a:x_b]
            grad_vals.append(float(np.mean(gx_full[y_a:y_b, x_a:x_b][gm_x])) if bool(np.any(gm_x)) else 0.0)
            grad_vals.append(float(np.mean(gy_full[y_a:y_b, x_a:x_b][gm_y])) if bool(np.any(gm_y)) else 0.0)
    grad_vec = np.asarray(grad_vals, dtype=np.float32)

    full = np.concatenate(
        [
            _l2_scale(hair_vec, 0.35),
            _l2_scale(collar_vec, 0.35),
            _l2_scale(face_vec, 0.10),
            _l2_scale(grad_vec, 0.20),
        ]
    ).astype(np.float32)
    total_norm = float(np.linalg.norm(full))
    if total_norm < 1e-8:
        return None
    return (full / total_norm).astype(np.float32)


@dataclass(frozen=True)
class _AnchorCandidate:
    track_id: tuple[int, int] | None
    face_px: float
    crop_1hwc: np.ndarray
    sig: np.ndarray


def _match_anchor_from_pool(
    sig: np.ndarray | None,
    candidates: Sequence[_AnchorCandidate],
    *,
    thresh: float,
    exclude_track_id: tuple[int, int] | None = None,
    min_face_px: float | None = None,
) -> np.ndarray | None:
    """Match a target signature to the best anchor with strict anti-swap margin >= 0.08."""
    np = _require_numpy()
    if sig is None or not candidates:
        return None
    scored: list[tuple[float, _AnchorCandidate]] = []
    for cand in candidates:
        if exclude_track_id is not None and cand.track_id == exclude_track_id:
            continue
        if min_face_px is not None and cand.face_px < min_face_px:
            continue
        sim = float(np.dot(sig, cand.sig))
        scored.append((sim, cand))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_sim, best_cand = scored[0]
    if best_sim < float(thresh):
        return None
    second_sim: float | None = None
    for cand_sim, cand in scored[1:]:
        mutual = float(np.dot(best_cand.sig, cand.sig))
        if mutual < ANCHOR_DISTINCT_SIM_CAP:
            second_sim = cand_sim
            break
    if second_sim is not None and (best_sim - second_sim) < ANCHOR_AMBIGUITY_MARGIN:
        return None
    return best_cand.crop_1hwc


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


def _resolve_span_canvas_size(
    base_canvas: int,
    span_max_face_px: float,
    *,
    adaptive_denoise: bool,
    spatial_compression: int = DEFAULT_SPATIAL_COMPRESSION,
) -> int:
    """Adapt per-span canvas size for smaller faces with a VAE-compression-aware floor."""
    c = int(base_canvas)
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
    crop_params.flags = 0
    crop_params.options_json = None

    st_crop = native_lib.qf_enhance_crop_regions(ctypes.byref(crop_params))
    raise_for_status(st_crop, context="qf_enhance_crop_regions", detail=_safe_last_err(native_lib))
    return crops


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
    return _encode_options_json(stitch_opts)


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

    stitch_flags = 0
    if ref_cfg.mask_mode == "face_ellipse":
        stitch_flags |= QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
    elif ref_cfg.mask_mode == "full_crop":
        stitch_flags |= QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK
    if ref_cfg.de_shine > 0.0:
        stitch_flags |= QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE

    temporal_spec = _get_backend_temporal_chunk_spec(backend) if (run_diffusion and backend is not None) else (1, 1, 1)
    spatial_compression = (
        _get_backend_spatial_compression(backend)
        if (run_diffusion and backend is not None)
        else DEFAULT_SPATIAL_COMPRESSION
    )
    free_vram_bytes = _get_free_vram_bytes() if run_diffusion else None
    lifecycle["free_vram_bytes"] = free_vram_bytes

    def _get_resized_anchor(anchor_1hwc: np.ndarray | None, dst_h: int, dst_w: int) -> np.ndarray | None:
        if anchor_1hwc is None:
            return None
        key = (id(anchor_1hwc), int(dst_h), int(dst_w))
        cached = resized_anchor_cache.get(key)
        if cached is not None:
            return cached
        resized = np.ascontiguousarray(_resize_hwc_bilinear(anchor_1hwc[0], dst_h, dst_w)[None], dtype=np.float32)
        resized.setflags(write=False)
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

    # Pass 2: Build external ref_images & same-video self-anchor pools (only when needed).
    ext_pool: list[_AnchorCandidate] = []
    self_pool: list[_AnchorCandidate] = []
    track_sigs: dict[tuple[int, int], np.ndarray | None] = {}

    if run_diffusion and ref_cfg.identity_anchor:
        assert backend is not None
        anchor_h, anchor_w, _ = _validate_aligned_canvas(
            *backend.align_canvas(ref_cfg.canvas_size, 1),
            num_frames=1,
        )
        if ref_rgb is not None:
            ref_in = (
                np.concatenate([ref_rgb, ref_alpha[..., None]], axis=-1)
                if ref_alpha is not None
                else ref_rgb
            )
            det_crops = try_detect_single_face_crops(
                ref_in,
                detector_name=bundle.meta.get("detector"),
            )
            if det_crops is None:
                det_crops = [_extract_portrait_crop(ref_in[r]) for r in range(ref_in.shape[0])]
            for r_crop in det_crops:
                r_rgb = np.ascontiguousarray(r_crop[..., :3], dtype=np.float32)
                r_a = np.ascontiguousarray(r_crop[..., 3], dtype=np.float32) if r_crop.shape[-1] == 4 else None
                sig_r = _compute_appearance_signature(r_rgb, alpha_mask=r_a)
                if sig_r is None:
                    continue
                resized_rgb = _resize_hwc_bilinear(r_rgb, anchor_h, anchor_w)
                ext_pool.append(
                    _AnchorCandidate(
                        track_id=None,
                        face_px=float(max(r_rgb.shape[0], r_rgb.shape[1])),
                        crop_1hwc=np.ascontiguousarray(resized_rgb[None], dtype=np.float32),
                        sig=sig_r,
                    )
                )

        has_single_shot_zoom_cand = any(
            tid in self_candidate_ids and segments[tid[0]].num_frames >= 2
            for tid in track_metrics
        )
        need_self_matching = bool(ext_pool) or (
            bool(self_candidate_ids) and (len(track_metrics) >= 2 or has_single_shot_zoom_cand)
        )
        if need_self_matching:
            for seg_idx, seg in enumerate(segments):
                if seg.num_tracks == 0:
                    continue
                for track_idx in range(seg.num_tracks):
                    tid = (seg_idx, track_idx)
                    alpha_t, face_px, _sharp, t_star, _med_px = track_metrics[tid]
                    is_cand = tid in self_candidate_ids
                    will_diffuse = (not ref_cfg.adaptive_denoise) or (float(np.max(alpha_t)) >= ADAPTIVE_SKIP_ALPHA)
                    if not (is_cand or will_diffuse):
                        continue
                    g_f = seg.frame_start + t_star
                    box_1 = np.ascontiguousarray(seg.crop_boxes[track_idx, t_star : t_star + 1], dtype=np.float32)
                    roll_1 = (
                        np.ascontiguousarray(seg.roll_angles[track_idx, t_star : t_star + 1], dtype=np.float32)
                        if seg.roll_angles is not None
                        else None
                    )
                    crop_1 = _crop_region_native(
                        native_lib=native_lib,
                        src_frames_f32=rgb[g_f : g_f + 1],
                        boxes=box_1,
                        rolls=roll_1,
                        canvas_h=anchor_h,
                        canvas_w=anchor_w,
                        pad_to_frames=0,
                    )
                    sig_t = _compute_appearance_signature(crop_1[0])
                    track_sigs[tid] = sig_t
                    if is_cand and sig_t is not None:
                        self_pool.append(
                            _AnchorCandidate(
                                track_id=tid,
                                face_px=float(face_px[t_star]),
                                crop_1hwc=np.ascontiguousarray(crop_1[:1], dtype=np.float32),
                                sig=sig_t,
                            )
                        )

    out_rgb = np.array(rgb, dtype=np.float32, copy=True, order="C")
    global_track_idx = 0

    for seg_idx, seg in enumerate(segments):
        if seg.num_tracks == 0:
            continue
        seg_len = seg.num_frames
        # Both views are C-contiguous zero-copy slices along axis 0:
        # src_seg is immutable source RGB (prevents neighbor-track pollution);
        # out_seg updates out_rgb in-place.
        src_seg = rgb[seg.frame_start : seg.frame_end]
        out_seg = out_rgb[seg.frame_start : seg.frame_end]
        seg_opts_bytes = _build_segment_stitch_options(options, seg=seg, total_frames=int(num_frames))

        for track_idx in range(seg.num_tracks):
            tid = (seg_idx, track_idx)
            track_seed = (ref_cfg.seed + global_track_idx) & _UINT64_MAX
            global_track_idx += 1

            boxes = np.ascontiguousarray(seg.crop_boxes[track_idx], dtype=np.float32)
            rects = np.ascontiguousarray(seg.region_rects_norm[track_idx], dtype=np.float32)
            weights = np.ascontiguousarray(seg.frame_weights[track_idx], dtype=np.float32)
            rolls = (
                np.ascontiguousarray(seg.roll_angles[track_idx], dtype=np.float32)
                if seg.roll_angles is not None
                else None
            )
            alpha_t, face_px, sharp, t_star, med_px = track_metrics[tid]

            if not run_diffusion:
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
                continue

            assert backend is not None
            if not bool(np.any(weights > 1e-4)):
                continue
            max_alpha = float(np.max(alpha_t))
            if ref_cfg.adaptive_denoise and max_alpha < ADAPTIVE_SKIP_ALPHA:
                if ref_cfg.de_shine <= 0.0:
                    continue
                canvas_h, canvas_w, _ = _validate_aligned_canvas(
                    *backend.align_canvas(ref_cfg.canvas_size, seg_len),
                    num_frames=seg_len,
                )
                src_crops = _crop_region_native(
                    native_lib=native_lib,
                    src_frames_f32=src_seg,
                    boxes=boxes,
                    rolls=rolls,
                    canvas_h=canvas_h,
                    canvas_w=canvas_w,
                    pad_to_frames=0,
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
                continue

            # Resolve anti-swap identity anchor:
            # 1) external ref_images -> 2) cross-track close-up -> 3) same-track far-to-close zoom.
            anchor_crop: np.ndarray | None = None
            if ref_cfg.identity_anchor and (ext_pool or self_pool):
                sig_t = track_sigs.get(tid)
                if ext_pool:
                    anchor_crop = _match_anchor_from_pool(sig_t, ext_pool, thresh=ANCHOR_EXT_SIM_THRESH)
                if anchor_crop is None and self_pool:
                    anchor_crop = _match_anchor_from_pool(
                        sig_t,
                        self_pool,
                        thresh=ANCHOR_SELF_SIM_THRESH,
                        exclude_track_id=tid,
                        min_face_px=ANCHOR_MIN_SCALE_GAIN * med_px,
                    )
                    if anchor_crop is None and seg_len >= 2:
                        active_px = face_px[weights > 0.5]
                        if active_px.size == 0:
                            active_px = face_px
                        p25_px = float(np.percentile(active_px, 25))
                        if (
                            float(face_px[t_star]) >= ANCHOR_MIN_SCALE_GAIN * p25_px
                            and float(sharp[t_star]) >= ANCHOR_MIN_SHARP
                        ):
                            for cand in self_pool:
                                if cand.track_id == tid:
                                    anchor_crop = cand.crop_1hwc
                                    break

            if ref_cfg.adaptive_denoise and ref_cfg.de_shine <= 1e-6:
                active_spans = _extract_active_spans(alpha_t, frame_weights=weights)
                if not active_spans:
                    continue
                active_spans = _merge_high_vram_spans(
                    active_spans,
                    frame_weights=weights,
                    chunk_frames=ref_cfg.chunk_frames,
                    overlap_frames=ref_cfg.overlap_frames,
                    temporal_spec=temporal_spec,
                    free_vram_bytes=free_vram_bytes,
                )
            else:
                active_spans = [(0, seg_len)]

            track_ran_diff = False
            for sp_s, sp_e in active_spans:
                sp_len = sp_e - sp_s
                sp_src = src_seg[sp_s:sp_e]
                sp_out = out_seg[sp_s:sp_e]
                sp_boxes = np.ascontiguousarray(boxes[sp_s:sp_e], dtype=np.float32)
                sp_rects = np.ascontiguousarray(rects[sp_s:sp_e], dtype=np.float32)
                sp_weights = np.ascontiguousarray(weights[sp_s:sp_e], dtype=np.float32)
                sp_rolls = np.ascontiguousarray(rolls[sp_s:sp_e], dtype=np.float32) if rolls is not None else None
                sp_alpha = alpha_t[sp_s:sp_e]
                sp_face_px = face_px[sp_s:sp_e]
                sp_active_px = sp_face_px[sp_alpha >= ADAPTIVE_SKIP_ALPHA]
                span_max_face_px = float(np.max(sp_active_px)) if sp_active_px.size > 0 else float(np.max(sp_face_px))
                span_canvas = _resolve_span_canvas_size(
                    ref_cfg.canvas_size,
                    span_max_face_px,
                    adaptive_denoise=ref_cfg.adaptive_denoise,
                    spatial_compression=spatial_compression,
                )

                chunks, eff_chunk, _eff_overlap, _stride = _plan_temporal_chunks(
                    sp_len,
                    chunk_frames=ref_cfg.chunk_frames,
                    overlap_frames=ref_cfg.overlap_frames,
                    temporal_spec=temporal_spec,
                    free_vram_bytes=free_vram_bytes,
                )

                frame_ran_diff = np.zeros((sp_len,), dtype=bool)
                if len(chunks) == 1:
                    w_s, w_e, t_lat_offset = chunks[0]
                    alpha_chunk = float(np.max(sp_alpha[w_s:w_e])) if ref_cfg.adaptive_denoise else 1.0
                    skip_chunk = ref_cfg.adaptive_denoise and (
                        alpha_chunk < ADAPTIVE_SKIP_ALPHA or (ref_cfg.denoise * alpha_chunk) < ADAPTIVE_SKIP_DENOISE
                    )
                    if skip_chunk:
                        if ref_cfg.de_shine <= 0.0:
                            continue
                        canvas_h, canvas_w, _ = _validate_aligned_canvas(
                            *backend.align_canvas(span_canvas, sp_len),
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
                        )
                        _stitch_region_native(
                            native_lib=native_lib,
                            out_seg=sp_out,
                            refined_crops=src_crops,
                            boxes=sp_boxes,
                            rects=sp_rects,
                            weights=sp_weights,
                            rolls=sp_rolls,
                            ref_cfg=ref_cfg,
                            stitch_flags=stitch_flags,
                            opts_bytes=seg_opts_bytes,
                        )
                        continue

                    canvas_h, canvas_w, pad_to_frames = _validate_aligned_canvas(
                        *backend.align_canvas(span_canvas, sp_len),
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
                    )
                    src_crops = np.ascontiguousarray(src_crops_padded[:sp_len], dtype=np.float32)
                    track_anchor = _get_resized_anchor(anchor_crop, canvas_h, canvas_w)
                    chunk_denoise = (
                        max(ADAPTIVE_MIN_ACTIVE_DENOISE, ref_cfg.denoise * alpha_chunk)
                        if ref_cfg.adaptive_denoise
                        else ref_cfg.denoise
                    )
                    lat = backend.encode_crops(src_crops_padded)
                    refined_lat = _call_backend_sample(
                        backend,
                        lat,
                        steps=ref_cfg.steps,
                        denoise=chunk_denoise,
                        seed=track_seed,
                        cfg=ref_cfg.cfg,
                        anchor_crop=track_anchor,
                        latent_frame_offset=t_lat_offset,
                    )
                    refined_crops = _decode_and_slice_chunk(
                        backend,
                        refined_lat,
                        expected_frames=sp_len,
                        canvas_h=canvas_h,
                        canvas_w=canvas_w,
                    )
                    frame_ran_diff[:] = True
                    ran_any_chunk = True
                else:
                    canvas_h, canvas_w, _ = _validate_aligned_canvas(
                        *backend.align_canvas(span_canvas, eff_chunk),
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
                    )
                    track_anchor = _get_resized_anchor(anchor_crop, canvas_h, canvas_w)
                    refined_crops = np.empty_like(src_crops)
                    prev_end = 0
                    ran_any_chunk = False
                    for ci, (w_s, w_e, t_lat_offset) in enumerate(chunks):
                        chunk_len = w_e - w_s
                        alpha_chunk = float(np.max(sp_alpha[w_s:w_e])) if ref_cfg.adaptive_denoise else 1.0
                        skip_chunk = ref_cfg.adaptive_denoise and (
                            alpha_chunk < ADAPTIVE_SKIP_ALPHA or (ref_cfg.denoise * alpha_chunk) < ADAPTIVE_SKIP_DENOISE
                        )
                        if skip_chunk:
                            chunk_out = src_crops[w_s:w_e]
                        else:
                            frame_ran_diff[w_s:w_e] = True
                            ran_any_chunk = True
                            ch_h, ch_w, ch_pad = _validate_aligned_canvas(
                                *backend.align_canvas(span_canvas, chunk_len),
                                num_frames=chunk_len,
                            )
                            if ch_h != canvas_h or ch_w != canvas_w:
                                raise ValueError(
                                    f"backend.align_canvas returned inconsistent spatial dims "
                                    f"({ch_h}, {ch_w}) vs ({canvas_h}, {canvas_w})"
                                )
                            chunk_in = np.ascontiguousarray(src_crops[w_s:w_e], dtype=np.float32)
                            if ch_pad > chunk_len:
                                pad_tail = np.repeat(chunk_in[-1:], ch_pad - chunk_len, axis=0)
                                chunk_in = np.ascontiguousarray(
                                    np.concatenate([chunk_in, pad_tail], axis=0),
                                    dtype=np.float32,
                                )
                            chunk_denoise = (
                                max(ADAPTIVE_MIN_ACTIVE_DENOISE, ref_cfg.denoise * alpha_chunk)
                                if ref_cfg.adaptive_denoise
                                else ref_cfg.denoise
                            )
                            lat = backend.encode_crops(chunk_in)
                            refined_lat = _call_backend_sample(
                                backend,
                                lat,
                                steps=ref_cfg.steps,
                                denoise=chunk_denoise,
                                seed=track_seed,
                                cfg=ref_cfg.cfg,
                                anchor_crop=track_anchor,
                                latent_frame_offset=t_lat_offset,
                            )
                            chunk_out = _decode_and_slice_chunk(
                                backend,
                                refined_lat,
                                expected_frames=chunk_len,
                                canvas_h=canvas_h,
                                canvas_w=canvas_w,
                            )
                        _blend_chunk_raised_cosine(
                            refined_crops,
                            chunk_out,
                            w_s=w_s,
                            w_e=w_e,
                            prev_end=prev_end,
                            is_first=(ci == 0),
                        )
                        prev_end = w_e

                if not ran_any_chunk:
                    if ref_cfg.de_shine <= 0.0:
                        continue
                    blended_crops = src_crops
                    stitch_weights = sp_weights
                else:
                    track_ran_diff = True
                    refined_crops = _apply_lighting_lock_5frame(src_crops, refined_crops, sp_rects)
                    if span_max_face_px < SMALL_FACE_UNSHARP_MAX_PX and bool(np.any(frame_ran_diff)):
                        if bool(np.all(frame_ran_diff)):
                            refined_crops = _apply_unsharp_3x3(refined_crops, strength=SMALL_FACE_UNSHARP_STRENGTH)
                        else:
                            refined_crops = np.array(refined_crops, dtype=np.float32, copy=True)
                            refined_crops[frame_ran_diff] = _apply_unsharp_3x3(
                                refined_crops[frame_ran_diff], strength=SMALL_FACE_UNSHARP_STRENGTH
                            )
                    if ref_cfg.adaptive_denoise:
                        if ref_cfg.de_shine <= 0.0:
                            m_w = _smoothstep(
                                sp_alpha, ADAPTIVE_SKIP_ALPHA, ADAPTIVE_STITCH_RAMP_TOP
                            ).astype(np.float32, copy=False)
                            m_w[~frame_ran_diff] = 0.0
                            blended_crops = np.ascontiguousarray(refined_crops, dtype=np.float32)
                            stitch_weights = np.ascontiguousarray(sp_weights * m_w, dtype=np.float32)
                        else:
                            m_w = _smoothstep(sp_alpha, 0.0, ADAPTIVE_STITCH_RAMP_TOP).astype(np.float32, copy=False)
                            m4 = m_w[:, None, None, None]
                            blended_crops = np.ascontiguousarray(
                                (1.0 - m4) * src_crops + m4 * refined_crops,
                                dtype=np.float32,
                            )
                            stitch_weights = sp_weights
                    else:
                        blended_crops = np.ascontiguousarray(refined_crops, dtype=np.float32)
                        stitch_weights = sp_weights

                _stitch_region_native(
                    native_lib=native_lib,
                    out_seg=sp_out,
                    refined_crops=blended_crops,
                    boxes=sp_boxes,
                    rects=sp_rects,
                    weights=stitch_weights,
                    rolls=sp_rolls,
                    ref_cfg=ref_cfg,
                    stitch_flags=stitch_flags,
                    opts_bytes=seg_opts_bytes,
                )

            if track_ran_diff:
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
    "LOW_VRAM_CHUNK_FRAMES",
    "MAX_CHUNK_FRAMES",
    "MAX_ONNX_MODEL_BYTES",
    "MAX_OVERLAP_FRAMES",
    "MAX_REGIONS",
    "MIN_CHUNK_FRAMES",
    "MIN_OVERLAP_FRAMES",
    "PROGRESSIVE_CURVE_PRESETS",
    "QF_ENHANCE_CURVE_CURVED_4STEP",
    "QF_ENHANCE_CURVE_FLEX_SHARP",
    "QF_ENHANCE_CURVE_FLEX_STD",
    "QF_ENHANCE_CURVE_SIMPLE",
    "QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL",
    "QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV",
    "QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS",
    "QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK",
    "QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE",
    "QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK",
    "QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK",
    "REF_IMAGES_MAX_COUNT",
    "REF_IMAGES_MAX_DIM",
    "REF_IMAGES_MAX_TOTAL_PIXELS",
    "REGION_TRACK_SCHEMA_VERSION",
    "REGION_TRACK_SCHEMA_VERSION_V2",
    "SUPPORTED_DETECTOR_EXTENSIONS",
    "SUPPORTED_REGION_TRACK_SCHEMA_VERSIONS",
    "VALID_MASK_MODES",
    "CallbackRefineBackend",
    "FaceDetectConfig",
    "FaceRefineConfig",
    "RegionDetection",
    "RegionRefineConfig",
    "RegionTrackBundle",
    "SdkRefineBackend",
    "ShotSegment",
    "bind_enhance_api",
    "clear_detector_cache",
    "decode_scrfd_outputs",
    "decode_yolo_onnx_outputs",
    "decode_yunet_outputs",
    "detect_face_tracks",
    "has_enhance_api",
    "plan_region_tracks_by_shots",
    "progressive_handoff_av",
    "refine_regions",
    "solve_progressive_sigmas",
    "try_detect_single_face_crops",
    "validate_detector_path",
]
