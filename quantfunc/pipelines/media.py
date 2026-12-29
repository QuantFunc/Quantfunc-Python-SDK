"""Media resolution mapping, zero-loop image conversion, and universal fast AV MP4 export.

Model-agnostic L4a helpers with zero top-level optional-dependency imports
(``av``, ``imageio_ffmpeg``, and ``PIL`` are imported lazily only when needed;
zero ``numpy`` and zero ``ctypes`` imports in L4).
"""

from __future__ import annotations

import io
import logging
import math
import ntpath
import os
import queue
import re
import secrets
import subprocess
import tempfile
import threading
import time
import wave
import weakref
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, NamedTuple

import torch

from quantfunc.core.memory import _read_host_ram_readonly, register_vram_cache_cleaner
from quantfunc.core.tensor_bytes import tensor_cpu_bytes_view

_log = logging.getLogger(__name__)

_OUTPUT_MULTIPLE: int = 64
_MIN_OUTPUT_DIM: int = 128
_STAGE1_MULTIPLE: int = 32
_UPSCALE_RATIO_MIN: float = 1.0
_UPSCALE_RATIO_MAX: float = 4.0

_VALID_NORMALIZE_MODES: tuple[str, ...] = ("neg1_pos1", "0_1", "none")
_VALID_EXPORT_BACKENDS: tuple[str, ...] = ("auto", "pyav", "ffmpeg")
_VALID_INPUT_RANGES: tuple[str, ...] = ("auto", "0_1", "neg1_pos1")
_VALID_PRESETS: tuple[str, ...] = (
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
)
_SAFE_CODEC_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_NEG1_POS1_THRESHOLD: float = -0.05
_INT16_DIVISOR: float = 32768.0
_PCM_INT16_SCALE: float = 32767.0
_AAC_FALLBACK_FRAME_SIZE: int = 1024
_AAC_VALID_SAMPLE_RATES: tuple[int, ...] = (
    8000,
    11025,
    12000,
    16000,
    22050,
    24000,
    32000,
    44100,
    48000,
    64000,
    88200,
    96000,
)
_AAC_MAX_SAMPLE_RATE: int = 96_000
_RATE_MAX_DENOMINATOR: int = 1_000_000
_MAX_CRF: int = 51
_MAX_STDERR_CHARS: int = 512
_STDERR_MAX_CAPTURE_BYTES: int = 65_536
_STDERR_READ_CHUNK_BYTES: int = 4096

_FRAME_CHUNK_SIZE: int = 16
_YUV_QUEUE_MAX: int = 2
_WRITER_JOIN_TIMEOUT_SEC: float = 2.0
_WRITER_POLL_TIMEOUT_SEC: float = 0.05
_ENCODE_MIN_TIMEOUT_SEC: float = 60.0
_ENCODE_TIMEOUT_PER_FRAME_SEC: float = 2.0
_PROCESS_WAIT_KILL_TIMEOUT_SEC: float = 10.0

_NVENC_MAX_DIM_PX: int = 4096
_NVENC_PROBE_SIZE: int = 256
_NVENC_PROBE_TIMEOUT_SEC: float = 5.0
_NVENC_NEG_CACHE_TTL_SEC: float = 60.0
_CPU_YUV_SLOT_BUDGET_BYTES: int = 56 * 1024 * 1024
_CPU_YUV_STRIP_WORK_BUDGET_BYTES: int = 32 * 1024 * 1024
_HOST_RAM_SLOT_BUDGET_FRAC: float = 0.04
_GPU_YUV_VRAM_BUDGET_FRAC: float = 0.25
_NVENC_VRAM_RESERVE_BPP: int = 32
_GPU_YUV_WORK_BPP: int = 40

_BT709_COLOR_CODE: int = 1
_BT709_Y_OFF: float = 16.0
_BT709_Y_SCALE: float = 219.0
_BT709_UV_OFF: float = 128.0
_BT709_UV_SCALE: float = 224.0
_BT709_KR: float = 0.2126
_BT709_KG: float = 0.7152
_BT709_KB: float = 0.0722
_BT709_Y_MIN: int = 16
_BT709_Y_MAX: int = 235
_BT709_UV_MIN: int = 16
_BT709_UV_MAX: int = 240

_POSIX_FALLBACK_FFMPEG_PATHS: tuple[str, ...] = (
    "/usr/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
    "/opt/homebrew/bin/ffmpeg",
)
_PYAV_NVENC_CACHE_TAG: str = "pyav:h264_nvenc"
_NVENC_PROBE_LOCK = threading.Lock()
# Key: (realpath_or_tag, mtime_ns, size, gpu_index) -> (supported, expires_at_monotonic_or_None)
_NVENC_PROBE_CACHE: dict[tuple[str, int, int, int], tuple[bool, float | None]] = {}


def _clear_nvenc_probe_cache() -> None:
    with _NVENC_PROBE_LOCK:
        _NVENC_PROBE_CACHE.clear()


register_vram_cache_cleaner(
    "media_nvenc_probe",
    lambda mode, dev_id: _clear_nvenc_probe_cache() if (mode == "release_all" and dev_id is None) else None,
)


VIDEO_RESOLUTION_TIERS: dict[str, int] = {
    "320p": 576 * 320,
    "480p": 832 * 480,
    "720p": 1280 * 720,
    "768p": 1344 * 768,
    "1080p": 1920 * 1080,
}

VIDEO_ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
    "21:9": (21, 9),
    "9:21": (9, 21),
}

_ASPECT_RATIO_ALIASES: dict[str, str] = {
    "16:9 (Widescreen)": "16:9",
    "9:16 (Portrait Widescreen)": "9:16",
    "1:1 (Square)": "1:1",
    "4:3 (Standard)": "4:3",
    "3:4 (Portrait Standard)": "3:4",
    "3:2 (Photo)": "3:2",
    "2:3 (Portrait Photo)": "2:3",
    "21:9 (Ultrawide)": "21:9",
    "9:21 (Portrait Ultrawide)": "9:21",
}


class VideoResolution(NamedTuple):
    """Constant-area grid-aligned Stage-1 and final video dimensions in pixels."""

    output_width: int
    output_height: int
    stage1_width: int
    stage1_height: int


def _round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def _stage1_dim(dim: int, ratio: float) -> int:
    if abs(ratio - 2.0) < 1e-9:
        return dim // 2
    if abs(ratio - 1.5) < 1e-9:
        return max(
            _STAGE1_MULTIPLE,
            ((2 * (dim // _STAGE1_MULTIPLE) + 1) // 3) * _STAGE1_MULTIPLE,
        )
    return max(
        _STAGE1_MULTIPLE,
        min(dim, _round_half_up((dim / ratio) / float(_STAGE1_MULTIPLE)) * _STAGE1_MULTIPLE),
    )


def resolve_video_resolution(
    resolution: str = "768p",
    aspect_ratio: str = "16:9",
    upscale_factor: float = 2.0,
) -> VideoResolution:
    """Resolve constant-area video output and Stage-1 pixel dimensions.

    Matches the universal resolution selector across all 5 tiers
    (``320p``/``480p``/``720p``/``768p``/``1080p``) and 9 aspect ratios (short
    tags such as ``"16:9"`` or full labels such as ``"16:9 (Widescreen)"``).
    """
    if not isinstance(resolution, str) or resolution not in VIDEO_RESOLUTION_TIERS:
        raise ValueError(
            f"resolution must be one of {list(VIDEO_RESOLUTION_TIERS)}, got {resolution!r}"
        )
    if not isinstance(aspect_ratio, str):
        raise ValueError(
            f"aspect_ratio must be one of {list(VIDEO_ASPECT_RATIOS)}, got {aspect_ratio!r}"
        )
    canonical_ratio = _ASPECT_RATIO_ALIASES.get(aspect_ratio, aspect_ratio)
    if canonical_ratio not in VIDEO_ASPECT_RATIOS:
        raise ValueError(
            f"aspect_ratio must be one of {list(VIDEO_ASPECT_RATIOS)}, got {aspect_ratio!r}"
        )

    if isinstance(upscale_factor, bool) or not isinstance(upscale_factor, int | float):
        raise ValueError(
            f"upscale_factor must be a number in [{_UPSCALE_RATIO_MIN}, {_UPSCALE_RATIO_MAX}], "
            f"got {upscale_factor!r}"
        )
    try:
        r_scale = float(upscale_factor)
    except OverflowError as exc:
        raise ValueError(
            f"upscale_factor out of range [{_UPSCALE_RATIO_MIN}, {_UPSCALE_RATIO_MAX}], "
            f"got {upscale_factor!r}"
        ) from exc
    if not math.isfinite(r_scale) or r_scale < _UPSCALE_RATIO_MIN or r_scale > _UPSCALE_RATIO_MAX:
        raise ValueError(
            f"upscale_factor must be in [{_UPSCALE_RATIO_MIN}, {_UPSCALE_RATIO_MAX}], "
            f"got {upscale_factor!r}"
        )

    w_ratio, h_ratio = VIDEO_ASPECT_RATIOS[canonical_ratio]
    target_pixels = VIDEO_RESOLUTION_TIERS[resolution]
    scale = math.sqrt(target_pixels / float(w_ratio * h_ratio))

    output_width = max(
        _MIN_OUTPUT_DIM,
        _round_half_up(w_ratio * scale / float(_OUTPUT_MULTIPLE)) * _OUTPUT_MULTIPLE,
    )
    output_height = max(
        _MIN_OUTPUT_DIM,
        _round_half_up(h_ratio * scale / float(_OUTPUT_MULTIPLE)) * _OUTPUT_MULTIPLE,
    )

    return VideoResolution(
        output_width=int(output_width),
        output_height=int(output_height),
        stage1_width=int(_stage1_dim(output_width, r_scale)),
        stage1_height=int(_stage1_dim(output_height, r_scale)),
    )


def _validate_size_pair(size: tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, str | bytes) or not isinstance(size, Sequence) or len(size) != 2:
        raise ValueError(f"size must be a (width, height) 2-tuple, got {size!r}")
    w, h = size[0], size[1]
    if isinstance(w, bool) or isinstance(h, bool) or not isinstance(w, int) or not isinstance(h, int):
        raise ValueError(f"size dimensions must be positive integers, got {size!r}")
    if w <= 0 or h <= 0:
        raise ValueError(f"size dimensions must be positive integers, got {size!r}")
    return int(w), int(h)


def _is_pil_like(obj: Any) -> bool:
    return (
        callable(getattr(obj, "convert", None))
        and callable(getattr(obj, "tobytes", None))
        and isinstance(getattr(obj, "size", None), tuple)
        and len(obj.size) == 2
    )


def _pil_rgb_to_uint8_hwc(rgb: Any) -> torch.Tensor:
    w_img, h_img = rgb.size
    if w_img <= 0 or h_img <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(w_img, h_img)}")
    raw_bytes = rgb.tobytes()
    expected = int(h_img) * int(w_img) * 3
    if len(raw_bytes) != expected:
        raise ValueError(f"Unexpected RGB byte length {len(raw_bytes)} for image size {(w_img, h_img)}")
    return torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).reshape(int(h_img), int(w_img), 3)


def pil_to_tensor(
    image: Any,
    *,
    size: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.float32,
    normalize: Literal["neg1_pos1", "0_1", "none"] = "neg1_pos1",
) -> torch.Tensor:
    """Convert a ``PIL.Image`` or image file path into a ``[1, 3, H, W]`` tensor without Python pixel loops."""
    if not isinstance(normalize, str) or normalize not in _VALID_NORMALIZE_MODES:
        raise ValueError(
            f"normalize must be one of {_VALID_NORMALIZE_MODES}, got {normalize!r}"
        )
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"dtype must be a torch.dtype, got {dtype!r}")
    if normalize != "none" and not dtype.is_floating_point:
        raise ValueError(f"normalize={normalize!r} requires a floating-point dtype, got {dtype}")

    target_size = _validate_size_pair(size) if size is not None else None

    if isinstance(image, str | os.PathLike):
        raw_path = os.fspath(image)
        if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
            raise ValueError("image path must be a non-empty string without NUL bytes")
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Pillow is required to load image paths. Install with `pip install pillow`."
            ) from exc
        with Image.open(os.path.expanduser(raw_path)) as opened:
            rgb = opened.convert("RGB")
            if target_size is not None and rgb.size != target_size:
                rgb = rgb.resize(target_size)
    elif _is_pil_like(image):
        rgb = image.convert("RGB")
        if target_size is not None and rgb.size != target_size:
            rgb = rgb.resize(target_size)
    else:
        raise TypeError(
            f"pil_to_tensor expected a PIL.Image or path, got {type(image).__name__}"
        )

    hwc = _pil_rgb_to_uint8_hwc(rgb)
    chw = hwc.permute(2, 0, 1).unsqueeze(0).contiguous()

    if normalize == "none":
        return chw.to(dtype=dtype)
    if normalize == "0_1":
        return (chw.to(dtype=torch.float32) / 255.0).to(dtype=dtype)
    return (chw.to(dtype=torch.float32) / 127.5 - 1.0).to(dtype=dtype)


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _require_even_dim(value: Any, name: str) -> int:
    dim = _require_pos_int(value, name)
    if (dim % 2) != 0:
        raise ValueError(f"{name} must be a positive even integer for yuv420p encoding, got {dim}")
    return dim


def _validate_video_codec(video_codec: Any) -> str:
    if (
        not isinstance(video_codec, str)
        or not video_codec
        or video_codec in (".", "..")
        or video_codec.startswith("-")
        or _SAFE_CODEC_RE.fullmatch(video_codec) is None
    ):
        raise ValueError(f"Invalid video_codec {video_codec!r}; expected [A-Za-z0-9_.-]+ without leading '-'")
    if video_codec == "nvenc":
        return "h264_nvenc"
    return video_codec


def _validate_preset(preset: Any) -> str:
    if not isinstance(preset, str) or preset not in _VALID_PRESETS:
        raise ValueError(f"preset must be one of {_VALID_PRESETS}, got {preset!r}")
    return preset


def _validate_output_path(output_path: Any) -> Path:
    if not isinstance(output_path, str | os.PathLike):
        raise ValueError(f"output_path must be a string or PathLike, got {type(output_path).__name__}")
    raw_out = os.fspath(output_path)
    if not isinstance(raw_out, str) or not raw_out.strip() or "\x00" in raw_out:
        raise ValueError("output_path must be a non-empty path without NUL bytes")
    dst = Path(os.path.abspath(os.path.expanduser(raw_out)))
    if dst.exists() and dst.is_dir():
        raise ValueError(f"output_path points to an existing directory: {dst}")
    return dst


def _validate_fps(fps: Any) -> float:
    if isinstance(fps, bool) or not isinstance(fps, int | float) or not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError(f"fps must be a positive finite number, got {fps!r}")
    return float(fps)


def _validate_crf(crf: Any) -> int:
    if isinstance(crf, bool) or not isinstance(crf, int) or not (0 <= crf <= _MAX_CRF):
        raise ValueError(f"crf must be an integer in [0, {_MAX_CRF}], got {crf!r}")
    return int(crf)


def _validate_backend(backend: Any) -> Literal["auto", "pyav", "ffmpeg"]:
    if not isinstance(backend, str) or backend not in _VALID_EXPORT_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_EXPORT_BACKENDS}, got {backend!r}")
    return backend  # type: ignore[return-value]


def _select_aac_sample_rate(sample_rate: Any, *, name: str = "audio_sample_rate") -> int:
    sr = _require_pos_int(sample_rate, name)
    if sr < _AAC_VALID_SAMPLE_RATES[0]:
        raise ValueError(f"{name} must be >= {_AAC_VALID_SAMPLE_RATES[0]} Hz for AAC, got {sr}")
    if sr in _AAC_VALID_SAMPLE_RATES:
        return sr
    if sr > _AAC_MAX_SAMPLE_RATE:
        return _AAC_MAX_SAMPLE_RATE
    return min(_AAC_VALID_SAMPLE_RATES, key=lambda r: (abs(r - sr), -r))


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes | memoryview:
    return tensor_cpu_bytes_view(tensor)


def _to_cpu_tensor(obj: Any, *, name: str) -> torch.Tensor:
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if hasattr(obj, "__array__"):
        return torch.as_tensor(obj).detach().cpu()
    raise ValueError(f"{name} must be a torch.Tensor or array-like, got {type(obj).__name__}")


def _to_tensor_keep_device(obj: Any, *, name: str) -> torch.Tensor:
    if torch.is_tensor(obj):
        return obj.detach()
    if hasattr(obj, "__array__"):
        return torch.as_tensor(obj).detach()
    raise ValueError(f"{name} must be a torch.Tensor or array-like, got {type(obj).__name__}")


def _cuda_masked_by_env() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return False
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    return not tokens or all(tok == "-1" for tok in tokens)


def _active_cuda_device_index() -> int:
    if _cuda_masked_by_env():
        return 0
    try:
        if torch.cuda.is_available():
            return max(0, int(torch.cuda.current_device()))
    except Exception:  # noqa: BLE001
        pass
    return 0


def _resolve_device_gpu_index(device: Any) -> int | None:
    if device is None:
        return None
    if isinstance(device, bool):
        raise ValueError(f"Invalid device: {device!r}")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"CUDA device index must be non-negative, got {device}")
        return int(device)
    if isinstance(device, str):
        dev = torch.device(device)
    elif isinstance(device, torch.device):
        dev = device
    else:
        raise ValueError(f"Unsupported device type: {type(device).__name__}")
    if dev.type == "cuda":
        return 0 if dev.index is None else max(0, int(dev.index))
    return None


def _is_cuda_oom_error(exc: BaseException) -> bool:
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return "out of memory" in str(exc).lower()


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, subprocess.TimeoutExpired) or isinstance(
        getattr(exc, "__cause__", None), subprocess.TimeoutExpired
    ):
        return True
    return "timed out" in str(exc).lower()


def _is_nvenc_hw_or_limit_error(exc: BaseException) -> bool:
    if _is_timeout_error(exc):
        return False
    msg_l = str(exc).lower()
    return any(
        tok in msg_l
        for tok in (
            "out of memory",
            "nv_enc_err_out_of_memory",
            "session limit",
            "maximum number of simultaneous",
            "incompatible client key",
            "exceeds maximum",
            "max width",
            "max height",
            "4096",
            "unsupported device",
            "no capable devices",
            "cannot load libcuda",
            "cannot load libnvidia-encode",
            "minimum required nvidia driver",
            "does not support",
            "hardware is not",
        )
    )


def _is_ffmpeg_missing_encoder_error(exc: BaseException, codec: str) -> bool:
    if _is_timeout_error(exc):
        return False
    stderr_l = str(exc).lower()
    codec_l = re.escape(codec.lower())
    return bool(
        re.search(
            rf"(?:unknown|no\s+such)\s+encoder\b"
            rf"|encoder\s+['\"]?{codec_l}['\"]?\s+(?:not\s+found|is\s+not\s+(?:available|supported)|unavailable)"
            rf"|encoder\s+not\s+found\b"
            rf"|unrecognized\s+option\s+['\"]?-?(?:crf|preset|x264-params)['\"]?",
            stderr_l,
        )
    )


_PYAV_MISSING_ENCODER_EXC_NAMES: frozenset[str] = frozenset(
    {"UnknownCodecError", "EncoderNotFoundError", "CodecNotFoundError"}
)


def _is_pyav_missing_encoder_error(exc: BaseException, codec: str) -> bool:
    if _is_timeout_error(exc):
        return False
    if isinstance(exc, ImportError):
        return True
    if any(cls.__name__ in _PYAV_MISSING_ENCODER_EXC_NAMES for cls in type(exc).__mro__):
        return True
    raw_l = str(exc).lower()
    codec_l = re.escape(codec.lower())
    return bool(
        re.search(
            rf"(?:unknown|no\s+such|invalid)\s+(?:codec|encoder)\b"
            rf"|(?:codec|encoder)\s+['\"]?{codec_l}['\"]?\s+(?:not\s+found|is\s+not\s+(?:available|supported)|unavailable)"
            rf"|cannot\s+find\s+(?:codec|encoder)\b",
            raw_l,
        )
    )


def _pyav_available() -> bool:
    try:
        import av  # noqa: PLC0415

        return av is not None
    except Exception:  # noqa: BLE001
        return False


def _is_safe_abs_dir(entry: str, *, is_win: bool) -> bool:
    if not entry:
        return False
    if is_win:
        if entry.startswith("\\") and not entry.startswith("\\\\"):
            return False
        return ntpath.isabs(entry)
    return os.path.isabs(entry)


def _iter_ffmpeg_executables() -> list[str]:
    """Return deduplicated absolute ffmpeg executable paths: system PATH -> POSIX std -> imageio_ffmpeg."""
    is_win = os.name == "nt"
    exe_name = "ffmpeg.exe" if is_win else "ffmpeg"
    raw_candidates: list[str] = []

    path_env = os.environ.get("PATH", "")
    for raw_entry in path_env.split(os.pathsep):
        entry = raw_entry.strip('"') if is_win else raw_entry
        if not _is_safe_abs_dir(entry, is_win=is_win):
            continue
        raw_candidates.append(os.path.join(entry, exe_name))

    if not is_win:
        raw_candidates.extend(_POSIX_FALLBACK_FFMPEG_PATHS)

    try:
        import imageio_ffmpeg  # noqa: PLC0415

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if isinstance(bundled, str) and bundled and _is_safe_abs_dir(bundled, is_win=is_win):
            raw_candidates.append(bundled)
    except Exception:  # noqa: BLE001
        pass

    found: list[str] = []
    seen: set[str] = set()
    for cand in raw_candidates:
        if not os.path.isfile(cand) or not os.access(cand, os.X_OK):
            continue
        key = os.path.normcase(os.path.realpath(cand))
        if key in seen:
            continue
        seen.add(key)
        found.append(cand)
    return found


def _resolve_ffmpeg_exe() -> str:
    cands = _iter_ffmpeg_executables()
    if cands:
        return cands[0]
    raise RuntimeError(
        "Neither PyAV ('av') nor 'imageio-ffmpeg'/'ffmpeg' is available for MP4 export. "
        "Install with `pip install quantfunc[video]`."
    )


def _nvenc_cache_key(ffmpeg_exe: str, gpu_index: int) -> tuple[str, int, int, int] | None:
    try:
        real = os.path.realpath(ffmpeg_exe)
        st = os.stat(real)
        return (real, int(st.st_mtime_ns), int(st.st_size), int(gpu_index))
    except OSError:
        return None


def _probe_pyav_nvenc(*, gpu_index: int | None = None) -> bool:
    """In-process 1-frame PyAV `h264_nvenc` dry-run via BytesIO (options={}; zero disk/NumPy)."""
    if _cuda_masked_by_env():
        return False
    eff_gpu = _active_cuda_device_index() if gpu_index is None else max(0, int(gpu_index))
    cache_key = (_PYAV_NVENC_CACHE_TAG, 0, 0, eff_gpu)
    now = time.monotonic()
    with _NVENC_PROBE_LOCK:
        cached = _NVENC_PROBE_CACHE.get(cache_key)
    if cached is not None:
        supported, expires_at = cached
        if expires_at is None or now < expires_at:
            return supported

    try:
        import av  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False

    supported = False
    buf = io.BytesIO()
    try:
        with av.open(buf, mode="w", format="mp4", options={}) as container:
            vstream = container.add_stream("h264_nvenc", rate=Fraction(25, 1))
            vstream.width = _NVENC_PROBE_SIZE
            vstream.height = _NVENC_PROBE_SIZE
            vstream.pix_fmt = "nv12"
            vstream.bit_rate = 0
            vstream.options = {
                "gpu": str(eff_gpu),
                "preset": "p5",
                "rc": "vbr",
                "cq": "23",
            }
            vstream.codec_context.open()
            frame = av.VideoFrame(_NVENC_PROBE_SIZE, _NVENC_PROBE_SIZE, "nv12")
            frame.planes[0].update(bytes([_BT709_Y_MIN]) * int(frame.planes[0].buffer_size))
            frame.planes[1].update(bytes([int(_BT709_UV_OFF)]) * int(frame.planes[1].buffer_size))
            frame.pts = 0
            pkts = 0
            for pkt in vstream.encode(frame):
                container.mux(pkt)
                pkts += 1
            for pkt in vstream.encode(None):
                container.mux(pkt)
                pkts += 1
        supported = pkts > 0 and buf.tell() > 0
    except Exception as exc:  # noqa: BLE001
        _log.debug("[qf_media] pyav h264_nvenc probe failed (gpu=%d): %s", eff_gpu, exc)
        supported = False

    expires_at = None if supported else (time.monotonic() + _NVENC_NEG_CACHE_TTL_SEC)
    with _NVENC_PROBE_LOCK:
        _NVENC_PROBE_CACHE[cache_key] = (supported, expires_at)
    return supported


def _probe_ffmpeg_nvenc(ffmpeg_exe: str, *, gpu_index: int | None = None) -> bool:
    """Run a binary/GPU-keyed 1-frame hardware dry-run for FFmpeg `h264_nvenc` (never caches timeouts)."""
    if _cuda_masked_by_env():
        return False
    eff_gpu = _active_cuda_device_index() if gpu_index is None else max(0, int(gpu_index))
    cache_key = _nvenc_cache_key(ffmpeg_exe, eff_gpu)
    now = time.monotonic()
    if cache_key is not None:
        with _NVENC_PROBE_LOCK:
            cached = _NVENC_PROBE_CACHE.get(cache_key)
        if cached is not None:
            supported, expires_at = cached
            if expires_at is None or now < expires_at:
                return supported

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s={_NVENC_PROBE_SIZE}x{_NVENC_PROBE_SIZE}:d=0.04:r=25",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-gpu",
        str(eff_gpu),
        "-f",
        "null",
        "-",
    ]
    supported = False
    timed_out = False
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=_NVENC_PROBE_TIMEOUT_SEC,
            shell=False,
            check=False,
        )
        supported = res.returncode == 0
    except subprocess.TimeoutExpired as exc:
        _log.debug("[qf_media] ffmpeg h264_nvenc probe timed out for %s (gpu=%d): %s", ffmpeg_exe, eff_gpu, exc)
        supported = False
        timed_out = True
    except (OSError, subprocess.SubprocessError) as exc:
        _log.debug("[qf_media] ffmpeg h264_nvenc probe failed for %s (gpu=%d): %s", ffmpeg_exe, eff_gpu, exc)
        supported = False

    if cache_key is not None and not timed_out:
        expires_at = None if supported else (time.monotonic() + _NVENC_NEG_CACHE_TTL_SEC)
        with _NVENC_PROBE_LOCK:
            _NVENC_PROBE_CACHE[cache_key] = (supported, expires_at)
    return supported


class _FrameSource:
    """Lazy bounded-chunk video frame provider preserving CUDA tensors on GPU."""

    __slots__ = (
        "num_frames",
        "height",
        "width",
        "dtype",
        "device",
        "is_neg1_pos1",
        "_getter",
        "_raw_getter",
        "_cpu_getter",
        "raw_layout",
    )

    def __init__(
        self,
        *,
        num_frames: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        is_neg1_pos1: bool,
        getter: Callable[[int, int], torch.Tensor],
        raw_getter: Callable[[int, int], torch.Tensor] | None = None,
        cpu_getter: Callable[[int, int], torch.Tensor] | None = None,
        raw_layout: Literal["thwc", "tchw", "cthw"] = "thwc",
    ) -> None:
        self.num_frames = int(num_frames)
        self.height = int(height)
        self.width = int(width)
        self.dtype = dtype
        self.device = device
        self.is_neg1_pos1 = bool(is_neg1_pos1)
        self._getter = getter
        self._raw_getter = raw_getter
        self._cpu_getter = cpu_getter
        self.raw_layout: Literal["thwc", "tchw", "cthw"] = raw_layout

    def get_chunk(self, start: int, end: int) -> torch.Tensor:
        return self._getter(start, end)

    def get_cpu_chunk(self, start: int, end: int) -> torch.Tensor:
        if self._cpu_getter is not None:
            return self._cpu_getter(start, end)
        return self._getter(start, end)

    def get_raw_chunk(self, start: int, end: int) -> tuple[torch.Tensor, Literal["thwc", "tchw", "cthw"]]:
        if self._raw_getter is not None:
            return self._raw_getter(start, end), self.raw_layout
        return self._getter(start, end), "thwc"

    @property
    def element_size_bytes(self) -> int:
        if self.dtype == torch.uint8:
            return 1
        if self.dtype in (torch.float16, torch.bfloat16):
            return 2
        if self.dtype == torch.float64:
            return 8
        return 4


def _prepare_video_frame_source(
    frames: Any,
    *,
    expected_hw: tuple[int, int] | None = None,
    input_range: str = "auto",
    scan_all_chunks: bool = True,
) -> _FrameSource:
    """Validate and wrap supported video inputs into a lazy `_FrameSource` without copying whole videos."""
    if frames is None or isinstance(frames, str | bytes | bool):
        raise ValueError(f"frames must be a non-empty tensor or frame sequence, got {type(frames).__name__}")

    num_frames: int
    h_dim: int
    w_dim: int
    dtype: torch.dtype
    device: torch.device
    getter: Callable[[int, int], torch.Tensor]
    raw_getter: Callable[[int, int], torch.Tensor] | None = None
    cpu_getter: Callable[[int, int], torch.Tensor] | None = None
    raw_layout: Literal["thwc", "tchw", "cthw"] = "thwc"
    scan_parts_getter: Callable[[int, int], Sequence[torch.Tensor]] | None = None

    if torch.is_tensor(frames) or hasattr(frames, "__array__"):
        t = _to_tensor_keep_device(frames, name="frames")
        if t.ndim == 5:
            if int(t.shape[0]) != 1:
                raise ValueError(f"Expected batch size 1 for 5D frames tensor, got {int(t.shape[0])}")
            t4 = t[0]
            if int(t4.shape[-1]) == 3:
                num_frames, h_dim, w_dim = int(t4.shape[0]), int(t4.shape[1]), int(t4.shape[2])
                getter = lambda s, e, _t=t4: _t[s:e]  # noqa: E731
                raw_getter = getter
                raw_layout = "thwc"
            elif int(t4.shape[1]) == 3:
                num_frames, h_dim, w_dim = int(t4.shape[0]), int(t4.shape[2]), int(t4.shape[3])
                getter = lambda s, e, _t=t4: _t[s:e].permute(0, 2, 3, 1)  # noqa: E731
                raw_getter = lambda s, e, _t=t4: _t[s:e]  # noqa: E731
                raw_layout = "tchw"
            elif int(t4.shape[0]) == 3:
                num_frames, h_dim, w_dim = int(t4.shape[1]), int(t4.shape[2]), int(t4.shape[3])
                getter = lambda s, e, _t=t4: _t[:, s:e].permute(1, 2, 3, 0)  # noqa: E731
                raw_getter = lambda s, e, _t=t4: _t[:, s:e]  # noqa: E731
                raw_layout = "cthw"
            else:
                raise ValueError(f"5D frames tensor must have 3 RGB channels, got shape {tuple(t.shape)}")
        elif t.ndim == 4:
            if int(t.shape[-1]) == 3:
                num_frames, h_dim, w_dim = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
                getter = lambda s, e, _t=t: _t[s:e]  # noqa: E731
                raw_getter = getter
                raw_layout = "thwc"
            elif int(t.shape[1]) == 3:
                num_frames, h_dim, w_dim = int(t.shape[0]), int(t.shape[2]), int(t.shape[3])
                getter = lambda s, e, _t=t: _t[s:e].permute(0, 2, 3, 1)  # noqa: E731
                raw_getter = lambda s, e, _t=t: _t[s:e]  # noqa: E731
                raw_layout = "tchw"
            else:
                raise ValueError(f"4D frames tensor must have 3 RGB channels, got shape {tuple(t.shape)}")
        else:
            raise ValueError(f"frames tensor must be 4D or 5D, got {t.ndim}D with shape {tuple(t.shape)}")
        dtype = t.dtype
        device = t.device
        scan_parts_getter = lambda s, e, _rg=raw_getter: (_rg(s, e),)  # noqa: E731
    elif isinstance(frames, Sequence):
        if not frames:
            raise ValueError("frames sequence must not be empty")
        seq: Sequence[Any] = frames
        first = seq[0]
        if (
            isinstance(first, Sequence)
            and not isinstance(first, str | bytes)
            and not torch.is_tensor(first)
            and not hasattr(first, "__array__")
        ):
            if len(seq) != 1:
                raise ValueError(f"Expected batch size 1 for nested frame sequences, got {len(seq)}")
            seq = first
            if not seq:
                raise ValueError("frames sequence must not be empty")
            first = seq[0]

        if _is_pil_like(first):
            expected_size: tuple[int, int] | None = None
            for idx, item in enumerate(seq):
                if not _is_pil_like(item):
                    raise ValueError(f"frames[{idx}] is not a PIL-compatible image")
                sz = (int(item.size[0]), int(item.size[1]))
                if expected_size is None:
                    expected_size = sz
                elif sz != expected_size:
                    raise ValueError(
                        f"All video frames must share identical dimensions; "
                        f"expected {expected_size}, got {sz} at frame {idx}"
                    )
            assert expected_size is not None
            w_dim, h_dim = expected_size
            num_frames = len(seq)
            dtype = torch.uint8
            device = torch.device("cpu")
            pil_items = list(seq)
            getter = lambda s, e, _items=pil_items: torch.stack(  # noqa: E731
                [_pil_rgb_to_uint8_hwc(it.convert("RGB")) for it in _items[s:e]], dim=0
            )
        elif torch.is_tensor(first) or hasattr(first, "__array__"):
            item_views: list[torch.Tensor] = []
            raw_item_views: list[torch.Tensor] = []
            expected_hwc: tuple[int, int, int] | None = None
            first_dtype: torch.dtype | None = None
            first_dev: torch.device | None = None
            for idx, item in enumerate(seq):
                ft = _to_tensor_keep_device(item, name=f"frames[{idx}]")
                if ft.ndim != 3:
                    raise ValueError(f"frames[{idx}] must be 3D [H,W,3] or [3,H,W], got shape {tuple(ft.shape)}")
                if int(ft.shape[-1]) == 3:
                    hwc = ft
                elif int(ft.shape[0]) == 3:
                    hwc = ft.permute(1, 2, 0)
                else:
                    raise ValueError(f"frames[{idx}] must have 3 RGB channels, got shape {tuple(ft.shape)}")
                if not (hwc.dtype == torch.uint8 or hwc.is_floating_point()):
                    raise ValueError(f"Unsupported video frames dtype: {hwc.dtype}")
                shape_t = (int(hwc.shape[0]), int(hwc.shape[1]), int(hwc.shape[2]))
                if expected_hwc is None:
                    expected_hwc = shape_t
                    first_dtype = hwc.dtype
                    first_dev = hwc.device
                else:
                    if shape_t != expected_hwc:
                        raise ValueError(
                            f"All video frames must share identical dimensions; "
                            f"expected {expected_hwc}, got {shape_t} at frame {idx}"
                        )
                    if hwc.dtype != first_dtype:
                        raise ValueError(
                            f"All video frames must share identical dtype; "
                            f"expected {first_dtype}, got {hwc.dtype} at frame {idx}"
                        )
                    if hwc.device != first_dev:
                        raise ValueError(
                            f"All video frames must reside on the same device; "
                            f"expected {first_dev}, got {hwc.device} at frame {idx}"
                        )
                item_views.append(hwc)
                raw_item_views.append(ft)
            assert expected_hwc is not None and first_dtype is not None and first_dev is not None
            h_dim, w_dim, _c = expected_hwc
            num_frames = len(item_views)
            dtype = first_dtype
            device = first_dev
            getter = lambda s, e, _views=item_views: torch.stack(_views[s:e], dim=0)  # noqa: E731
            cpu_getter = lambda s, e, _views=item_views: torch.stack(  # noqa: E731
                [v.to(device="cpu") for v in _views[s:e]], dim=0
            )
            scan_parts_getter = lambda s, e, _views=raw_item_views: _views[s:e]  # noqa: E731
        else:
            raise ValueError(f"Unsupported frame element type: {type(first).__name__}")
    else:
        raise ValueError(f"Unsupported frames input type: {type(frames).__name__}")

    if num_frames <= 0 or h_dim <= 0 or w_dim <= 0:
        raise ValueError(f"Invalid video frames shape {(num_frames, h_dim, w_dim, 3)}; expected non-empty [T, H, W, 3]")
    if (h_dim % 2) != 0 or (w_dim % 2) != 0:
        raise ValueError(
            f"Video dimensions must be positive even integers for yuv420p encoding, got {w_dim}x{h_dim}"
        )
    if expected_hw is not None and (h_dim, w_dim) != expected_hw:
        raise ValueError(
            f"Frame dimensions {w_dim}x{h_dim} do not match expected {expected_hw[1]}x{expected_hw[0]}"
        )
    if not (dtype == torch.uint8 or dtype.is_floating_point):
        raise ValueError(f"Unsupported video frames dtype: {dtype}")

    is_neg1_pos1 = False
    if dtype.is_floating_point:
        global_min = float("inf")
        if scan_all_chunks:
            with torch.no_grad():
                for start in range(0, num_frames, _FRAME_CHUNK_SIZE):
                    end = min(num_frames, start + _FRAME_CHUNK_SIZE)
                    parts = scan_parts_getter(start, end) if scan_parts_getter is not None else (getter(start, end),)
                    for raw_part in parts:
                        c_min_t, c_max_t = torch.aminmax(raw_part)
                        c_min = float(c_min_t.item())
                        c_max = float(c_max_t.item())
                        if not (math.isfinite(c_min) and math.isfinite(c_max)):
                            raise ValueError("Video frames contain NaN or Inf values")
                        if input_range == "auto" and c_min < global_min:
                            global_min = c_min
        if input_range == "neg1_pos1":
            is_neg1_pos1 = True
        elif input_range == "0_1":
            is_neg1_pos1 = False
        else:
            is_neg1_pos1 = global_min < _NEG1_POS1_THRESHOLD

    return _FrameSource(
        num_frames=num_frames,
        height=h_dim,
        width=w_dim,
        dtype=dtype,
        device=device,
        is_neg1_pos1=is_neg1_pos1,
        getter=getter,
        raw_getter=raw_getter,
        cpu_getter=cpu_getter,
        raw_layout=raw_layout,
    )


def _normalize_audio(audio: Any, default_sample_rate: int) -> tuple[torch.Tensor | None, int]:
    """Normalize supported audio inputs into ``(float32 [C, T] in [-1, 1], sample_rate)``."""
    eff_sr = _require_pos_int(default_sample_rate, "audio_sample_rate")
    if audio is None:
        return None, eff_sr

    raw_wav: Any
    if isinstance(audio, Mapping):
        if "waveform" not in audio:
            raise ValueError("audio mapping must include a 'waveform' entry")
        raw_wav = audio["waveform"]
        if audio.get("sample_rate") is not None:
            eff_sr = _require_pos_int(audio["sample_rate"], "audio['sample_rate']")
    elif (
        isinstance(audio, tuple)
        and len(audio) == 2
        and isinstance(audio[1], int)
        and not isinstance(audio[1], bool)
    ):
        raw_wav, sr_val = audio
        eff_sr = _require_pos_int(sr_val, "audio[1] (sample_rate)")
    else:
        raw_wav = audio

    _select_aac_sample_rate(eff_sr, name="audio sample_rate")

    wav = _to_cpu_tensor(raw_wav, name="audio")
    if wav.ndim == 1:
        wav_2d = wav.unsqueeze(0)
    elif wav.ndim == 2:
        c_dim, t_dim = int(wav.shape[0]), int(wav.shape[1])
        if c_dim > 2 and t_dim <= 2:
            raise ValueError(
                f"Ambiguous 2D audio shape {tuple(wav.shape)}; expected channels-first (C, T) with C in {{1, 2}}"
            )
        if c_dim not in (1, 2):
            raise ValueError(f"Expected 1 or 2 audio channels (C, T), got shape {tuple(wav.shape)}")
        wav_2d = wav
    elif wav.ndim == 3:
        if int(wav.shape[0]) != 1:
            raise ValueError(f"Expected audio batch size 1 for 3D tensor, got {int(wav.shape[0])}")
        wav_2d = wav[0]
        if int(wav_2d.shape[0]) not in (1, 2):
            raise ValueError(f"Expected 1 or 2 audio channels (B, C, T), got shape {tuple(wav.shape)}")
    else:
        raise ValueError(f"Audio tensor must be 1D, 2D, or 3D, got {wav.ndim}D with shape {tuple(wav.shape)}")

    if int(wav_2d.shape[1]) <= 0:
        raise ValueError("Audio waveform must not be empty")

    if wav_2d.dtype == torch.int16:
        wav_f32 = wav_2d.to(dtype=torch.float32) / _INT16_DIVISOR
    elif wav_2d.is_floating_point():
        wav_f32 = wav_2d.to(dtype=torch.float32)
        if not bool(torch.isfinite(wav_f32).all()):
            raise ValueError("Audio waveform contains NaN or Inf values")
    else:
        raise ValueError(f"Unsupported audio dtype: {wav_2d.dtype}")

    return wav_f32.clamp(-1.0, 1.0).contiguous(), eff_sr


def _rgb_float_to_bt709_yuv_planes(rgb_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact BT.709 TV-range conversion preserving FP32 order: y_lin -> 2x2 averages -> U/V."""
    n, enc_h, enc_w, _c = rgb_f.shape
    r = rgb_f[..., 0]
    g = rgb_f[..., 1]
    b = rgb_f[..., 2]
    y_lin = _BT709_KR * r + _BT709_KG * g + _BT709_KB * b
    y_u8 = (y_lin * _BT709_Y_SCALE + _BT709_Y_OFF).round_().clamp_(_BT709_Y_MIN, _BT709_Y_MAX).to(torch.uint8)
    y_2x2 = y_lin.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))
    b_2x2 = b.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))
    r_2x2 = r.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))
    cb = (b_2x2 - y_2x2) * (1.0 / (2.0 * (1.0 - _BT709_KB)))
    cr = (r_2x2 - y_2x2) * (1.0 / (2.0 * (1.0 - _BT709_KR)))
    u_u8 = (cb * _BT709_UV_SCALE + _BT709_UV_OFF).round_().clamp_(_BT709_UV_MIN, _BT709_UV_MAX).to(torch.uint8)
    v_u8 = (cr * _BT709_UV_SCALE + _BT709_UV_OFF).round_().clamp_(_BT709_UV_MIN, _BT709_UV_MAX).to(torch.uint8)
    return y_u8, u_u8, v_u8


def _prepare_rgb_float(
    rgb: torch.Tensor,
    *,
    is_neg1_pos1: bool,
    target_device: Any = None,
    layout: str = "thwc",
) -> torch.Tensor:
    if target_device is not None and rgb.device != torch.device(target_device):
        rgb = rgb.to(device=target_device)
    if layout == "tchw":
        rgb = rgb.permute(0, 2, 3, 1)
    elif layout == "cthw":
        rgb = rgb.permute(1, 2, 3, 0)
    if rgb.dtype == torch.uint8:
        return rgb.to(dtype=torch.float32) * (1.0 / 255.0)
    rgb_f = rgb.to(dtype=torch.float32)
    if is_neg1_pos1:
        return ((rgb_f + 1.0) * 0.5).clamp_(0.0, 1.0)
    return rgb_f.clamp(0.0, 1.0)


def _tensor_chunk_to_bt709_yuv(
    chunk: torch.Tensor,
    *,
    pix_fmt: str = "yuv420p",
    is_neg1_pos1: bool = False,
    target_device: Any = None,
    layout: str = "thwc",
) -> torch.Tensor:
    """Convert `[N, H, W, 3]` (or raw `tchw`/`cthw`) to flat BT.709 TV-range YUV `[N, 3*H*W//2]` uint8."""
    if pix_fmt not in ("nv12", "yuv420p"):
        raise ValueError(f"Unsupported YUV pix_fmt {pix_fmt!r}")
    rgb_f = _prepare_rgb_float(chunk, is_neg1_pos1=is_neg1_pos1, target_device=target_device, layout=layout)
    n = int(rgb_f.shape[0])
    y_u8, u_u8, v_u8 = _rgb_float_to_bt709_yuv_planes(rgb_f)
    if pix_fmt == "nv12":
        uv = torch.stack((u_u8, v_u8), dim=-1).reshape(n, -1)
        return torch.cat((y_u8.reshape(n, -1), uv), dim=1).contiguous()
    return torch.cat((y_u8.reshape(n, -1), u_u8.reshape(n, -1), v_u8.reshape(n, -1)), dim=1).contiguous()


def _convert_chunk_to_yuv_cpu_into(
    chunk: torch.Tensor,
    out_slot: torch.Tensor,
    *,
    pix_fmt: str,
    is_neg1_pos1: bool,
) -> None:
    """Convert `[N, H, W, 3]` on CPU by even-row strips (<= 32 MiB workspace) into flat `[N, yuv_bytes]`."""
    if pix_fmt not in ("nv12", "yuv420p"):
        raise ValueError(f"Unsupported YUV pix_fmt {pix_fmt!r}")
    cnt, enc_h, enc_w, _ = (int(d) for d in chunk.shape)
    y_bytes = enc_h * enc_w
    uv_plane_bytes = (enc_h // 2) * (enc_w // 2)
    frame_work = enc_h * enc_w * _GPU_YUV_WORK_BPP
    strip_h = max(2, (_CPU_YUV_STRIP_WORK_BUDGET_BYTES // max(1, enc_w * _GPU_YUV_WORK_BPP)) & ~1)

    with torch.no_grad():
        if frame_work <= _CPU_YUV_STRIP_WORK_BUDGET_BYTES:
            batch_n = max(1, _CPU_YUV_STRIP_WORK_BUDGET_BYTES // max(1, frame_work))
            for f0 in range(0, cnt, batch_n):
                f1 = min(cnt, f0 + batch_n)
                rgb_f = _prepare_rgb_float(chunk[f0:f1], is_neg1_pos1=is_neg1_pos1, target_device="cpu")
                y_u8, u_u8, v_u8 = _rgb_float_to_bt709_yuv_planes(rgb_f)
                n_b = f1 - f0
                out_slot[f0:f1, :y_bytes].copy_(y_u8.reshape(n_b, y_bytes))
                if pix_fmt == "nv12":
                    out_slot[f0:f1, y_bytes:].copy_(
                        torch.stack((u_u8, v_u8), dim=-1).reshape(n_b, 2 * uv_plane_bytes)
                    )
                else:
                    out_slot[f0:f1, y_bytes : y_bytes + uv_plane_bytes].copy_(u_u8.reshape(n_b, uv_plane_bytes))
                    out_slot[f0:f1, y_bytes + uv_plane_bytes :].copy_(v_u8.reshape(n_b, uv_plane_bytes))
            return

        for fi in range(cnt):
            y_out = out_slot[fi, :y_bytes].view(enc_h, enc_w)
            if pix_fmt == "nv12":
                uv_out = out_slot[fi, y_bytes:].view(enc_h // 2, enc_w)
            else:
                u_out = out_slot[fi, y_bytes : y_bytes + uv_plane_bytes].view(enc_h // 2, enc_w // 2)
                v_out = out_slot[fi, y_bytes + uv_plane_bytes :].view(enc_h // 2, enc_w // 2)

            for y0 in range(0, enc_h, strip_h):
                y1 = min(enc_h, y0 + strip_h)
                sub = chunk[fi : fi + 1, y0:y1, :, :]
                rgb_f = _prepare_rgb_float(sub, is_neg1_pos1=is_neg1_pos1, target_device="cpu")
                y_s, u_s, v_s = _rgb_float_to_bt709_yuv_planes(rgb_f)
                y_out[y0:y1].copy_(y_s[0])
                cy0, cy1 = y0 // 2, y1 // 2
                if pix_fmt == "nv12":
                    uv_out[cy0:cy1].copy_(torch.stack((u_s[0], v_s[0]), dim=-1).reshape(cy1 - cy0, enc_w))
                else:
                    u_out[cy0:cy1].copy_(u_s[0])
                    v_out[cy0:cy1].copy_(v_s[0])


def _get_effective_host_ram_bytes() -> int | None:
    try:
        info = _read_host_ram_readonly()
        val = info.get("effective_available_bytes") if isinstance(info, dict) else None
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
    except Exception:  # noqa: BLE001
        pass
    return None


def _plan_yuv_conversion(
    *,
    enc_w: int,
    enc_h: int,
    num_frames: int,
    gpu_index: int | None,
    src_on_cuda: bool = False,
    src_elem_bytes: int = 4,
) -> tuple[bool, int, bool]:
    """Dual-budget (Host-RAM + VRAM) planner returning `(use_gpu, chunk_frames, nvenc_vram_ok)`."""
    yuv_frame_bytes = (int(enc_h) * int(enc_w) * 3) // 2
    eff_host_ram = _get_effective_host_ram_bytes()
    if eff_host_ram is not None:
        slot_cap = min(
            _CPU_YUV_SLOT_BUDGET_BYTES,
            max(yuv_frame_bytes, int(eff_host_ram * _HOST_RAM_SLOT_BUDGET_FRAC)),
        )
    else:
        slot_cap = max(yuv_frame_bytes, _CPU_YUV_SLOT_BUDGET_BYTES)
    ram_capped_chunk = min(_FRAME_CHUNK_SIZE, max(1, int(num_frames)), max(1, slot_cap // max(1, yuv_frame_bytes)))

    if gpu_index is None or _cuda_masked_by_env():
        return False, ram_capped_chunk, False

    try:
        if not torch.cuda.is_available():
            return False, ram_capped_chunk, False
        free_vram, _total_vram = torch.cuda.mem_get_info(max(0, int(gpu_index)))
        free_vram_i = int(free_vram)
    except Exception:  # noqa: BLE001
        return False, ram_capped_chunk, False

    nvenc_reserve = int(enc_h) * int(enc_w) * _NVENC_VRAM_RESERVE_BPP
    nvenc_vram_ok = free_vram_i > nvenc_reserve
    h2d_bpp = 0 if src_on_cuda else (3 * int(src_elem_bytes))
    bpf = (h2d_bpp + _GPU_YUV_WORK_BPP) * int(enc_h) * int(enc_w)
    gpu_budget = max(0, int((free_vram_i - nvenc_reserve) * _GPU_YUV_VRAM_BUDGET_FRAC))
    gpu_fit = gpu_budget // max(1, bpf)

    eff_chunk = min(gpu_fit, ram_capped_chunk)
    if eff_chunk < min(int(num_frames), 2):
        return False, ram_capped_chunk, nvenc_vram_ok
    return True, eff_chunk, nvenc_vram_ok


def _update_video_plane(
    plane: Any,
    tensor_2d: torch.Tensor,
    stride_cache: dict[tuple[int, int, int, int], torch.Tensor] | None = None,
) -> None:
    """Copy 2D uint8 plane into PyAV VideoPlane via `tensor_cpu_bytes_view` (L4 zero-ctypes, zero-NumPy)."""
    h_p, w_p = int(tensor_2d.shape[0]), int(tensor_2d.shape[1])
    stride = int(plane.line_size)
    buf_size = int(plane.buffer_size)
    if stride < w_p:
        raise ValueError(f"Video plane line_size ({stride}) < plane width ({w_p})")
    src = tensor_2d.detach().to(device="cpu").contiguous()
    if stride == w_p and buf_size == h_p * w_p:
        raw = tensor_cpu_bytes_view(src)
        try:
            plane.update(raw)
        finally:
            if isinstance(raw, memoryview):
                raw.release()
        return

    rows = max(h_p, (buf_size + stride - 1) // max(1, stride))
    key = (rows, stride, h_p, w_p)
    padded = stride_cache.get(key) if stride_cache is not None else None
    if padded is None:
        padded = torch.zeros((rows, stride), dtype=torch.uint8)
        if stride_cache is not None:
            stride_cache[key] = padded
    padded[:h_p, :w_p].copy_(src)
    raw = tensor_cpu_bytes_view(padded)
    try:
        if len(raw) == buf_size:
            plane.update(raw)
        else:
            sub = raw[:buf_size]
            try:
                plane.update(sub)
            finally:
                if isinstance(sub, memoryview):
                    sub.release()
    finally:
        if isinstance(raw, memoryview):
            raw.release()


def _reap_process(proc: subprocess.Popen[bytes]) -> None:
    try:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=_PROCESS_WAIT_KILL_TIMEOUT_SEC)
    except Exception:  # noqa: BLE001
        pass


def _drain_pipe_bounded(pipe: Any, out_buf: bytearray, max_bytes: int = _STDERR_MAX_CAPTURE_BYTES) -> None:
    if pipe is None:
        return
    try:
        while True:
            chunk = pipe.read(_STDERR_READ_CHUNK_BYTES)
            if not chunk:
                break
            if len(out_buf) < max_bytes:
                take = min(len(chunk), max_bytes - len(out_buf))
                out_buf.extend(chunk[:take])
    except Exception:  # noqa: BLE001
        pass


def _drain_queue_nowait(q: queue.Queue[Any]) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return


def _run_async_yuv_pipeline(
    frame_source: _FrameSource,
    consumer_fn: Callable[[torch.Tensor, int], None],
    *,
    pix_fmt: str,
    use_gpu: bool,
    chunk_frames: int,
    gpu_index: int | None,
    timeout_sec: float | None = None,
    on_start: Callable[[], None] | None = None,
    on_finish: Callable[[], None] | None = None,
    on_cleanup: Callable[[], None] | None = None,
    on_timeout_or_error: Callable[[], None] | None = None,
    timed_out_ev: threading.Event | None = None,
    consumer_alive_out: list[bool] | None = None,
    thread_name: str = "qf-sdk-yuv-writer",
    allow_sync_single_chunk: bool = True,
    allow_broken_pipe: bool = False,
) -> bool:
    """Shared BT.709 YUV conversion & 2-slot async pipeline for PyAV and FFmpeg export."""
    num_frames = frame_source.num_frames
    width = frame_source.width
    height = frame_source.height
    eff_chunk = max(1, min(int(chunk_frames), num_frames))
    yuv_frame_bytes = (height * width * 3) // 2
    cuda_dev = torch.device("cuda", max(0, int(gpu_index or 0))) if use_gpu else None

    if allow_sync_single_chunk and num_frames <= eff_chunk:
        slot_cpu = torch.empty((num_frames, yuv_frame_bytes), dtype=torch.uint8, device="cpu")
        pipe_broken_sync = False
        try:
            if on_start is not None:
                on_start()
            used_cpu_fb = not use_gpu
            if use_gpu and cuda_dev is not None:
                raw_chunk: torch.Tensor | None = None
                try:
                    raw_chunk, raw_layout = frame_source.get_raw_chunk(0, num_frames)
                    with torch.no_grad():
                        yuv_kw: dict[str, Any] = {
                            "pix_fmt": pix_fmt,
                            "is_neg1_pos1": frame_source.is_neg1_pos1,
                            "target_device": cuda_dev,
                        }
                        if raw_layout != "thwc":
                            yuv_kw["layout"] = raw_layout
                        yuv_gpu = _tensor_chunk_to_bt709_yuv(raw_chunk, **yuv_kw)
                    slot_cpu.copy_(yuv_gpu.to(device="cpu"))
                    del yuv_gpu
                except Exception as exc:  # noqa: BLE001
                    if not _is_cuda_oom_error(exc):
                        raise
                    raw_chunk = None
                    used_cpu_fb = True
                    try:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
            if used_cpu_fb:
                chunk = frame_source.get_cpu_chunk(0, num_frames)
                _convert_chunk_to_yuv_cpu_into(
                    chunk, slot_cpu, pix_fmt=pix_fmt, is_neg1_pos1=frame_source.is_neg1_pos1
                )
            try:
                consumer_fn(slot_cpu, num_frames)
            except BrokenPipeError:
                if not allow_broken_pipe:
                    raise
                pipe_broken_sync = True
            if not pipe_broken_sync and on_finish is not None:
                on_finish()
        except BaseException:
            if on_timeout_or_error is not None:
                on_timeout_or_error()
            raise
        finally:
            if on_cleanup is not None:
                on_cleanup()
        return pipe_broken_sync

    use_pinned = False
    copy_stream = None
    if use_gpu and cuda_dev is not None:
        try:
            slot_tensors = [
                torch.empty((eff_chunk, yuv_frame_bytes), dtype=torch.uint8, device="cpu", pin_memory=True)
                for _ in range(_YUV_QUEUE_MAX)
            ]
            if torch.cuda.is_available() and callable(getattr(torch.cuda, "Stream", None)):
                copy_stream = torch.cuda.Stream(device=cuda_dev)
                use_pinned = True
        except Exception:  # noqa: BLE001
            slot_tensors = [
                torch.empty((eff_chunk, yuv_frame_bytes), dtype=torch.uint8, device="cpu")
                for _ in range(_YUV_QUEUE_MAX)
            ]
            copy_stream = None
    else:
        slot_tensors = [
            torch.empty((eff_chunk, yuv_frame_bytes), dtype=torch.uint8, device="cpu")
            for _ in range(_YUV_QUEUE_MAX)
        ]

    filled_q: queue.Queue[Any] = queue.Queue(maxsize=_YUV_QUEUE_MAX)
    free_q: queue.Queue[int] = queue.Queue(maxsize=_YUV_QUEUE_MAX)
    for idx in range(_YUV_QUEUE_MAX):
        free_q.put(idx)
    stop_event = threading.Event()
    started_event = threading.Event()
    pipe_broken = [False]
    consumer_err: list[BaseException] = []

    def _consumer_loop() -> None:
        try:
            if on_start is not None:
                on_start()
            started_event.set()
            while True:
                try:
                    item = filled_q.get(timeout=_WRITER_POLL_TIMEOUT_SEC)
                except queue.Empty:
                    if stop_event.is_set():
                        return
                    continue
                if item is None:
                    if not stop_event.is_set() and on_finish is not None:
                        on_finish()
                    return
                slot_idx, cnt, d2h_event = item
                try:
                    if stop_event.is_set():
                        return
                    if d2h_event is not None:
                        d2h_event.synchronize()
                    consumer_fn(slot_tensors[slot_idx][:cnt], cnt)
                except BrokenPipeError as exc:
                    if not allow_broken_pipe:
                        consumer_err.append(exc)
                    else:
                        pipe_broken[0] = True
                    stop_event.set()
                    _drain_queue_nowait(filled_q)
                    return
                except BaseException as exc:  # noqa: BLE001
                    consumer_err.append(exc)
                    stop_event.set()
                    _drain_queue_nowait(filled_q)
                    return
                finally:
                    try:
                        free_q.put_nowait(slot_idx)
                    except queue.Full:
                        pass
        except BrokenPipeError as exc:
            if not allow_broken_pipe:
                consumer_err.append(exc)
            else:
                pipe_broken[0] = True
            stop_event.set()
            _drain_queue_nowait(filled_q)
        except BaseException as exc:  # noqa: BLE001
            consumer_err.append(exc)
            stop_event.set()
            _drain_queue_nowait(filled_q)
        finally:
            started_event.set()
            if on_cleanup is not None:
                try:
                    on_cleanup()
                except BaseException as exc:  # noqa: BLE001
                    if not consumer_err:
                        consumer_err.append(exc)

    consumer_thread = threading.Thread(target=_consumer_loop, name=thread_name, daemon=True)
    consumer_thread.start()

    cpu_fallback = not use_gpu
    had_producer_exc = False
    flush_timed_out = False
    abort_called = [False]

    def _call_abort_once() -> None:
        if not abort_called[0] and on_timeout_or_error is not None:
            abort_called[0] = True
            on_timeout_or_error()

    eff_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else max(_ENCODE_MIN_TIMEOUT_SEC, float(num_frames) * _ENCODE_TIMEOUT_PER_FRAME_SEC)
    )
    deadline = time.monotonic() + eff_timeout
    try:
        if on_start is not None:
            while not started_event.is_set() and consumer_thread.is_alive():
                if (timed_out_ev is not None and timed_out_ev.is_set()) or time.monotonic() >= deadline:
                    flush_timed_out = True
                    stop_event.set()
                    break
                started_event.wait(timeout=_WRITER_POLL_TIMEOUT_SEC)

        for start in range(0, num_frames, eff_chunk):
            if stop_event.is_set() or not consumer_thread.is_alive():
                break
            slot_idx = None
            while slot_idx is None:
                if stop_event.is_set() or not consumer_thread.is_alive():
                    break
                if (timed_out_ev is not None and timed_out_ev.is_set()) or time.monotonic() >= deadline:
                    flush_timed_out = True
                    stop_event.set()
                    break
                try:
                    slot_idx = free_q.get(timeout=_WRITER_POLL_TIMEOUT_SEC)
                except queue.Empty:
                    continue
            if slot_idx is None:
                break

            end = min(num_frames, start + eff_chunk)
            cnt = end - start
            d2h_ev = None
            if not cpu_fallback and cuda_dev is not None:
                raw_chunk_m: torch.Tensor | None = None
                try:
                    raw_chunk_m, raw_layout = frame_source.get_raw_chunk(start, end)
                    with torch.no_grad():
                        yuv_kw_m: dict[str, Any] = {
                            "pix_fmt": pix_fmt,
                            "is_neg1_pos1": frame_source.is_neg1_pos1,
                            "target_device": cuda_dev,
                        }
                        if raw_layout != "thwc":
                            yuv_kw_m["layout"] = raw_layout
                        yuv_gpu = _tensor_chunk_to_bt709_yuv(raw_chunk_m, **yuv_kw_m)
                    if use_pinned and copy_stream is not None and getattr(yuv_gpu.device, "type", "cpu") == "cuda":
                        cur_ev = torch.cuda.Event()
                        cur_ev.record(torch.cuda.current_stream(device=cuda_dev))
                        with torch.cuda.stream(copy_stream):
                            copy_stream.wait_event(cur_ev)
                            if callable(getattr(yuv_gpu, "record_stream", None)):
                                yuv_gpu.record_stream(copy_stream)
                            slot_tensors[slot_idx][:cnt].copy_(yuv_gpu, non_blocking=True)
                            d2h_ev = torch.cuda.Event()
                            d2h_ev.record(copy_stream)
                    else:
                        slot_tensors[slot_idx][:cnt].copy_(yuv_gpu.to(device="cpu"))
                    del yuv_gpu
                except Exception as exc:  # noqa: BLE001
                    if not _is_cuda_oom_error(exc):
                        raise
                    raw_chunk_m = None
                    cpu_fallback = True
                    try:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
            if cpu_fallback:
                chunk = frame_source.get_cpu_chunk(start, end)
                _convert_chunk_to_yuv_cpu_into(
                    chunk,
                    slot_tensors[slot_idx][:cnt],
                    pix_fmt=pix_fmt,
                    is_neg1_pos1=frame_source.is_neg1_pos1,
                )
                d2h_ev = None

            enqueued = False
            while not enqueued:
                if stop_event.is_set() or not consumer_thread.is_alive():
                    break
                if (timed_out_ev is not None and timed_out_ev.is_set()) or time.monotonic() >= deadline:
                    flush_timed_out = True
                    stop_event.set()
                    break
                try:
                    filled_q.put((slot_idx, cnt, d2h_ev), timeout=_WRITER_POLL_TIMEOUT_SEC)
                    enqueued = True
                except queue.Full:
                    continue
            if not enqueued:
                break
    except BaseException:
        had_producer_exc = True
        stop_event.set()
        _drain_queue_nowait(filled_q)
        raise
    finally:
        if had_producer_exc or stop_event.is_set():
            stop_event.set()
            _drain_queue_nowait(filled_q)
            while consumer_thread.is_alive():
                try:
                    filled_q.put_nowait(None)
                    break
                except queue.Full:
                    _drain_queue_nowait(filled_q)
            if not flush_timed_out:
                consumer_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)
        else:
            sentinel_sent = False
            while not sentinel_sent and consumer_thread.is_alive() and not stop_event.is_set():
                if (timed_out_ev is not None and timed_out_ev.is_set()) or time.monotonic() >= deadline:
                    flush_timed_out = True
                    stop_event.set()
                    break
                try:
                    filled_q.put(None, timeout=_WRITER_POLL_TIMEOUT_SEC)
                    sentinel_sent = True
                except queue.Full:
                    continue
            if not flush_timed_out and not stop_event.is_set():
                join_timeout = (
                    max(0.0, deadline - time.monotonic())
                    if timeout_sec is not None
                    else max(_WRITER_JOIN_TIMEOUT_SEC, deadline - time.monotonic())
                )
                consumer_thread.join(timeout=join_timeout)
                if consumer_thread.is_alive():
                    flush_timed_out = True
                    stop_event.set()
            elif not flush_timed_out:
                consumer_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)

        if consumer_thread.is_alive() or flush_timed_out or had_producer_exc:
            _call_abort_once()
            _drain_queue_nowait(filled_q)
            if consumer_thread.is_alive():
                consumer_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)

        if copy_stream is not None:
            try:
                copy_stream.synchronize()
            except Exception:  # noqa: BLE001
                pass

        if consumer_thread.is_alive():
            if consumer_alive_out is not None:
                consumer_alive_out[0] = True
            if not had_producer_exc:
                raise RuntimeError("MP4 async encoder thread timed out and did not exit cleanly")
        if (flush_timed_out or (timed_out_ev is not None and timed_out_ev.is_set())) and not had_producer_exc:
            raise RuntimeError("MP4 async encoder timed out flushing queued frames")

    if consumer_err:
        raise consumer_err[0]
    return pipe_broken[0]


def _configure_pyav_video_stream(
    container: Any,
    *,
    width: int,
    height: int,
    fps: float,
    video_codec: str,
    crf: int,
    preset: str,
    gpu_index: int | None,
) -> tuple[Any, str]:
    pix_fmt = "nv12" if video_codec == "h264_nvenc" else "yuv420p"
    vstream = container.add_stream(
        video_codec,
        rate=Fraction(fps).limit_denominator(_RATE_MAX_DENOMINATOR),
    )
    vstream.width = int(width)
    vstream.height = int(height)
    vstream.pix_fmt = pix_fmt
    ctx = vstream.codec_context
    if video_codec == "h264_nvenc":
        eff_gpu = _active_cuda_device_index() if gpu_index is None else max(0, int(gpu_index))
        vstream.bit_rate = 0
        vstream.options = {
            "gpu": str(eff_gpu),
            "preset": "p5",
            "rc": "vbr",
            "cq": str(crf),
        }
    elif video_codec in ("libx264", "libx265"):
        vstream.options = {"crf": str(crf), "preset": preset}
        ctx.thread_type = "AUTO"

    for attr in ("color_primaries", "color_trc", "colorspace", "color_range"):
        if hasattr(ctx, attr):
            try:
                setattr(ctx, attr, _BT709_COLOR_CODE)
            except Exception:  # noqa: BLE001
                pass
    ctx.open()
    return vstream, pix_fmt


def _mux_pyav_audio_zero_numpy(
    av: Any,
    container: Any,
    astream: Any,
    audio_f32: torch.Tensor,
    sample_rate: int,
    *,
    target_sr: int,
) -> None:
    """Mux float32 `[C, S]` audio into PyAV AAC stream without NumPy or ctypes in L4."""
    channels, total_samples = int(audio_f32.shape[0]), int(audio_f32.shape[1])
    layout = "mono" if channels == 1 else "stereo"
    frame_size = int(getattr(astream.codec_context, "frame_size", 0) or _AAC_FALLBACK_FRAME_SIZE)
    resampler = (
        av.AudioResampler(format="fltp", layout=layout, rate=int(target_sr))
        if int(sample_rate) != int(target_sr)
        else None
    )
    in_tb = Fraction(1, int(sample_rate))
    out_tb = Fraction(1, int(target_sr))
    out_pts = 0

    for offset in range(0, total_samples, frame_size):
        chunk_len = min(frame_size, total_samples - offset)
        aframe = av.AudioFrame(format="fltp", layout=layout, samples=chunk_len)
        aframe.sample_rate = int(sample_rate)
        aframe.time_base = in_tb
        aframe.pts = offset
        for ch in range(channels):
            raw_ch = _tensor_to_bytes(audio_f32[ch, offset : offset + chunk_len])
            pl = aframe.planes[ch]
            try:
                if len(raw_ch) < pl.buffer_size:
                    pl.update(bytes(raw_ch).ljust(pl.buffer_size, b"\x00"))
                elif len(raw_ch) == pl.buffer_size:
                    pl.update(raw_ch)
                else:
                    sub_ch = raw_ch[: pl.buffer_size]
                    try:
                        pl.update(sub_ch)
                    finally:
                        if isinstance(sub_ch, memoryview):
                            sub_ch.release()
            finally:
                if isinstance(raw_ch, memoryview):
                    raw_ch.release()
        out_frames = list(resampler.resample(aframe)) if resampler is not None else [aframe]
        for rf in out_frames:
            rf.pts = out_pts
            rf.time_base = out_tb
            out_pts += int(rf.samples)
            for pkt in astream.encode(rf):
                container.mux(pkt)

    if resampler is not None:
        for rf in resampler.resample(None):
            rf.pts = out_pts
            rf.time_base = out_tb
            out_pts += int(rf.samples)
            for pkt in astream.encode(rf):
                container.mux(pkt)

    for pkt in astream.encode(None):
        container.mux(pkt)


def _encode_pyav_yuv_frame(
    av: Any,
    container: Any,
    vstream: Any,
    frame_flat: torch.Tensor,
    *,
    width: int,
    height: int,
    pix_fmt: str,
    pts: int,
    stride_cache: dict[tuple[int, int, int, int], torch.Tensor],
) -> None:
    y_bytes = width * height
    uv_plane_bytes = (height // 2) * (width // 2)
    vframe = av.VideoFrame(width, height, pix_fmt)
    if pix_fmt == "nv12":
        _update_video_plane(vframe.planes[0], frame_flat[:y_bytes].view(height, width), stride_cache)
        _update_video_plane(vframe.planes[1], frame_flat[y_bytes:].view(height // 2, width), stride_cache)
    else:
        _update_video_plane(vframe.planes[0], frame_flat[:y_bytes].view(height, width), stride_cache)
        _update_video_plane(
            vframe.planes[1],
            frame_flat[y_bytes : y_bytes + uv_plane_bytes].view(height // 2, width // 2),
            stride_cache,
        )
        _update_video_plane(
            vframe.planes[2],
            frame_flat[y_bytes + uv_plane_bytes :].view(height // 2, width // 2),
            stride_cache,
        )
    vframe.pts = pts
    for pkt in vstream.encode(vframe):
        container.mux(pkt)


def _export_pyav_mp4(
    frame_source: _FrameSource,
    audio_f32: torch.Tensor | None,
    *,
    tmp_mp4: Path,
    fps: float,
    sample_rate: int,
    video_codec: str,
    crf: int,
    preset: str,
    audio_bitrate: int,
    gpu_index: int | None = None,
    use_gpu: bool = False,
    chunk_frames: int = _FRAME_CHUNK_SIZE,
    consumer_alive_out: list[bool] | None = None,
) -> None:
    import av  # noqa: PLC0415

    width = frame_source.width
    height = frame_source.height
    pix_fmt = "nv12" if video_codec == "h264_nvenc" else "yuv420p"
    target_sr = _select_aac_sample_rate(sample_rate) if audio_f32 is not None else int(sample_rate)

    state: dict[str, Any] = {
        "container": None,
        "vstream": None,
        "astream": None,
        "pts": 0,
        "stride_cache": {},
    }

    def _on_start() -> None:
        container = av.open(str(tmp_mp4), mode="w", format="mp4", options={"movflags": "+faststart"})
        state["container"] = container
        vstream, _pf = _configure_pyav_video_stream(
            container,
            width=width,
            height=height,
            fps=fps,
            video_codec=video_codec,
            crf=crf,
            preset=preset,
            gpu_index=gpu_index,
        )
        state["vstream"] = vstream
        if audio_f32 is not None:
            channels = int(audio_f32.shape[0])
            astream = container.add_stream("aac", rate=target_sr)
            astream.layout = "mono" if channels == 1 else "stereo"
            astream.bit_rate = audio_bitrate
            state["astream"] = astream

    def _consume_chunk(slot_cpu: torch.Tensor, cnt: int) -> None:
        container = state["container"]
        vstream = state["vstream"]
        stride_cache = state["stride_cache"]
        for i in range(cnt):
            _encode_pyav_yuv_frame(
                av,
                container,
                vstream,
                slot_cpu[i],
                width=width,
                height=height,
                pix_fmt=pix_fmt,
                pts=state["pts"],
                stride_cache=stride_cache,
            )
            state["pts"] += 1

    def _on_finish() -> None:
        container = state["container"]
        vstream = state["vstream"]
        for pkt in vstream.encode(None):
            container.mux(pkt)
        astream = state["astream"]
        if astream is not None and audio_f32 is not None:
            _mux_pyav_audio_zero_numpy(
                av,
                container,
                astream,
                audio_f32,
                int(sample_rate),
                target_sr=target_sr,
            )

    def _on_cleanup() -> None:
        container = state["container"]
        state["container"] = None
        if container is not None:
            container.close()

    _run_async_yuv_pipeline(
        frame_source,
        _consume_chunk,
        pix_fmt=pix_fmt,
        use_gpu=use_gpu,
        chunk_frames=chunk_frames,
        gpu_index=gpu_index,
        on_start=_on_start,
        on_finish=_on_finish,
        on_cleanup=_on_cleanup,
        consumer_alive_out=consumer_alive_out,
        thread_name="qf-sdk-pyav-writer",
        allow_sync_single_chunk=True,
    )


def _write_temp_wav_closed(audio_f32: torch.Tensor, sample_rate: int, parent_dir: Path) -> Path:
    """Write 16-bit PCM WAV and strictly close the handle BEFORE returning (Windows sharing safety)."""
    channels = int(audio_f32.shape[0])
    pcm_i16 = (audio_f32.transpose(0, 1).clamp(-1.0, 1.0) * _PCM_INT16_SCALE).round().to(torch.int16)
    pcm_bytes = _tensor_to_bytes(pcm_i16)
    wav_path: Path | None = None
    try:
        fd, wav_name = tempfile.mkstemp(prefix=".tmp-wav-", suffix=".wav", dir=str(parent_dir))
        os.close(fd)
        wav_path = Path(wav_name)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm_bytes)
    except BaseException:
        if wav_path is not None:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        if isinstance(pcm_bytes, memoryview):
            pcm_bytes.release()
    return wav_path


def _build_ffmpeg_command(
    ffmpeg_exe: str,
    *,
    width: int,
    height: int,
    fps: float,
    video_codec: str,
    crf: int,
    preset: str,
    audio_bitrate: int,
    sample_rate: int,
    audio_channels: int,
    wav_path: Path | None,
    gpu_index: int | None,
    input_pix_fmt: str,
    tmp_mp4: Path,
) -> list[str]:
    cmd: list[str] = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        input_pix_fmt,
        "-s",
        f"{width}x{height}",
        "-r",
        repr(float(fps)),
        "-i",
        "-",
    ]
    if wav_path is not None:
        cmd.extend(["-i", str(wav_path)])
    if video_codec == "h264_nvenc":
        eff_gpu = _active_cuda_device_index() if gpu_index is None else max(0, int(gpu_index))
        cmd.extend([
            "-c:v", "h264_nvenc",
            "-gpu", str(eff_gpu),
            "-preset", "p5",
            "-rc", "vbr",
            "-cq", str(crf),
            "-b:v", "0",
        ])
    elif video_codec in ("libx264", "libx265"):
        cmd.extend([
            "-c:v", video_codec,
            "-preset", preset,
            "-crf", str(crf),
            "-threads", "0",
        ])
        if video_codec == "libx264":
            # Ensure SPS VUI primaries/trc/matrix/range match BT.709 limited range (e.g. bundled FFmpeg v9+ in imageio-ffmpeg 0.8.2+).
            cmd.extend([
                "-x264-params",
                "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
            ])
    else:
        cmd.extend(["-c:v", video_codec])

    cmd.extend([
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ])
    if wav_path is not None:
        target_sr = _select_aac_sample_rate(sample_rate)
        cmd.extend(["-c:a", "aac", "-b:a", str(audio_bitrate), "-ar", str(target_sr)])
        if audio_channels > 2:
            cmd.extend(["-ac", "2"])
    cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(tmp_mp4)])
    return cmd


def _export_ffmpeg_mp4(
    frame_source: _FrameSource,
    audio_f32: torch.Tensor | None,
    *,
    ffmpeg_exe: str,
    tmp_mp4: Path,
    fps: float,
    sample_rate: int,
    video_codec: str,
    crf: int,
    preset: str,
    audio_bitrate: int,
    gpu_index: int | None = None,
    use_gpu: bool = False,
    chunk_frames: int = _FRAME_CHUNK_SIZE,
    timeout_sec: float | None = None,
) -> None:
    width = frame_source.width
    height = frame_source.height
    num_frames = frame_source.num_frames
    input_pix_fmt = "nv12" if video_codec == "h264_nvenc" else "yuv420p"
    eff_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else max(_ENCODE_MIN_TIMEOUT_SEC, float(num_frames) * _ENCODE_TIMEOUT_PER_FRAME_SEC)
    )

    wav_path: Path | None = None
    try:
        audio_channels = 0
        if audio_f32 is not None:
            audio_channels = int(audio_f32.shape[0])
            wav_path = _write_temp_wav_closed(audio_f32, sample_rate, tmp_mp4.parent)

        cmd = _build_ffmpeg_command(
            ffmpeg_exe,
            width=width,
            height=height,
            fps=fps,
            video_codec=video_codec,
            crf=crf,
            preset=preset,
            audio_bitrate=audio_bitrate,
            sample_rate=sample_rate,
            audio_channels=audio_channels,
            wav_path=wav_path,
            gpu_index=gpu_index,
            input_pix_fmt=input_pix_fmt,
            tmp_mp4=tmp_mp4,
        )

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            shell=False,
        )
        stderr_buf = bytearray()
        stderr_thread = threading.Thread(
            target=_drain_pipe_bounded,
            args=(proc.stderr, stderr_buf),
            name="qf-sdk-ffmpeg-stderr",
            daemon=True,
        )
        stderr_thread.start()
        deadline = time.monotonic() + eff_timeout
        timed_out_ev = threading.Event()

        def _on_deadline() -> None:
            timed_out_ev.set()
            _reap_process(proc)

        watchdog = threading.Timer(eff_timeout, _on_deadline)
        watchdog.daemon = True
        watchdog.start()

        stdin_closed_flag = [False]

        def _abort_proc() -> None:
            _reap_process(proc)
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:  # noqa: BLE001
                    pass
            stdin_closed_flag[0] = True
            stderr_thread.join(timeout=min(_WRITER_JOIN_TIMEOUT_SEC, 0.75))
            if not stderr_thread.is_alive() and proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:  # noqa: BLE001
                    pass

        def _write_slot(slot_cpu: torch.Tensor, cnt: int) -> None:
            assert proc.stdin is not None
            for i in range(cnt):
                raw_f = _tensor_to_bytes(slot_cpu[i])
                try:
                    proc.stdin.write(raw_f)
                finally:
                    if isinstance(raw_f, memoryview):
                        raw_f.release()

        pipe_broken = False
        try:
            if proc.stdin is None:
                _reap_process(proc)
                raise RuntimeError("ffmpeg stdin pipe unavailable")
            try:
                pipe_broken = _run_async_yuv_pipeline(
                    frame_source,
                    _write_slot,
                    pix_fmt=input_pix_fmt,
                    use_gpu=use_gpu,
                    chunk_frames=chunk_frames,
                    gpu_index=gpu_index,
                    timeout_sec=max(0.0, deadline - time.monotonic()),
                    on_timeout_or_error=_abort_proc,
                    timed_out_ev=timed_out_ev,
                    thread_name="qf-sdk-ffmpeg-writer",
                    allow_sync_single_chunk=True,
                    allow_broken_pipe=True,
                )
            except OSError:
                if timed_out_ev.is_set() or time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, eff_timeout) from None
                pipe_broken = True
            except RuntimeError as rt_exc:
                if timed_out_ev.is_set() or _is_timeout_error(rt_exc):
                    raise subprocess.TimeoutExpired(cmd, eff_timeout) from rt_exc
                raise

            if timed_out_ev.is_set() or time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cmd, eff_timeout)
            if not stdin_closed_flag[0]:
                try:
                    proc.stdin.close()
                    stdin_closed_flag[0] = True
                except (BrokenPipeError, OSError):
                    stdin_closed_flag[0] = True
                    if timed_out_ev.is_set() or time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(cmd, eff_timeout) from None
                    pipe_broken = True
            remaining = deadline - time.monotonic()
            if timed_out_ev.is_set() or remaining <= 0.0:
                raise subprocess.TimeoutExpired(cmd, eff_timeout)
            rc = proc.wait(timeout=remaining)
            if timed_out_ev.is_set():
                raise subprocess.TimeoutExpired(cmd, eff_timeout)
        except subprocess.TimeoutExpired as exc:
            _reap_process(proc)
            stderr_thread.join(timeout=min(_WRITER_JOIN_TIMEOUT_SEC, 0.75))
            stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace").strip()
            snippet = stderr_text[-_MAX_STDERR_CHARS:] if stderr_text else "no stderr output"
            raise RuntimeError(f"ffmpeg timed out after {eff_timeout:.1f}s: {snippet}") from exc
        except BaseException:
            _reap_process(proc)
            stderr_thread.join(timeout=min(_WRITER_JOIN_TIMEOUT_SEC, 0.75))
            raise
        finally:
            watchdog.cancel()
            if proc.stdin is not None and not stdin_closed_flag[0]:
                try:
                    proc.stdin.close()
                except Exception:  # noqa: BLE001
                    pass
            if proc.stderr is not None and not stderr_thread.is_alive():
                try:
                    proc.stderr.close()
                except Exception:  # noqa: BLE001
                    pass

        stderr_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)
        if stderr_thread.is_alive():
            _reap_process(proc)
            stderr_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)
        if rc != 0 or pipe_broken:
            stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace").strip()
            snippet = stderr_text[-_MAX_STDERR_CHARS:] if stderr_text else "broken pipe"
            raise RuntimeError(f"ffmpeg exited with code {rc}: {snippet}")
    finally:
        if wav_path is not None:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass


def _run_codec_waterfall(
    *,
    video_codec: str,
    backend: Literal["auto", "pyav", "ffmpeg"],
    gpu_index: int | None,
    can_try_nvenc: bool,
    run_pyav: Callable[[str], None],
    run_ffmpeg: Callable[[str, str], None],
    is_consumer_alive: Callable[[], bool] = lambda: False,
) -> None:
    """Single-source 4-tier codec/backend waterfall shared by `export_av_mp4` and `StreamingVideoWriter.open`."""

    def _try_ff_candidates(codec_name: str, *, require_nvenc_probe: bool = False) -> tuple[bool, BaseException | None]:
        last_err: BaseException | None = None
        for exe in _iter_ffmpeg_executables():
            if require_nvenc_probe and not _probe_ffmpeg_nvenc(exe, gpu_index=gpu_index):
                continue
            try:
                run_ffmpeg(exe, codec_name)
                return True, None
            except Exception as exc:  # noqa: BLE001
                if _is_timeout_error(exc):
                    raise
                if require_nvenc_probe:
                    last_err = exc
                    if _is_nvenc_hw_or_limit_error(exc):
                        break
                    continue
                if _is_ffmpeg_missing_encoder_error(exc, codec_name):
                    last_err = exc
                    continue
                raise
        return False, last_err

    def _run_software_or_custom(codec_name: str) -> None:
        if backend == "pyav":
            try:
                run_pyav(codec_name)
            except ImportError as exc:
                raise RuntimeError("PyAV ('av') is not installed for backend='pyav'.") from exc
            return
        if backend == "ffmpeg":
            ok, last_ff_err = _try_ff_candidates(codec_name)
            if not ok:
                if last_ff_err is not None:
                    raise last_ff_err
                _resolve_ffmpeg_exe()
            return
        last_err: BaseException | None = None
        if _pyav_available():
            try:
                run_pyav(codec_name)
                return
            except Exception as exc:  # noqa: BLE001
                if (
                    is_consumer_alive()
                    or _is_timeout_error(exc)
                    or not _is_pyav_missing_encoder_error(exc, codec_name)
                ):
                    raise
                last_err = exc
        ok, last_ff_err = _try_ff_candidates(codec_name)
        if not ok:
            if last_ff_err is not None:
                raise last_ff_err
            if last_err is not None:
                raise last_err
            _resolve_ffmpeg_exe()

    if video_codec == "h264_nvenc":
        last_nv_err: BaseException | None = None
        if backend in ("auto", "pyav"):
            if not _pyav_available():
                if backend == "pyav":
                    raise RuntimeError("PyAV ('av') is not installed for backend='pyav'.")
            elif _probe_pyav_nvenc(gpu_index=gpu_index):
                try:
                    run_pyav("h264_nvenc")
                    return
                except Exception as exc:  # noqa: BLE001
                    if is_consumer_alive() or _is_timeout_error(exc) or backend == "pyav":
                        raise
                    last_nv_err = exc
        if backend in ("auto", "ffmpeg"):
            ok, ff_err = _try_ff_candidates("h264_nvenc", require_nvenc_probe=True)
            if ok:
                return
            if ff_err is not None:
                last_nv_err = ff_err
        if last_nv_err is not None:
            raise last_nv_err
        raise RuntimeError(
            "video_codec='h264_nvenc' requested, but h264_nvenc is unavailable on this system"
        )

    if video_codec == "auto":
        skip_tier2 = False
        if can_try_nvenc:
            if backend in ("auto", "pyav") and _pyav_available() and _probe_pyav_nvenc(gpu_index=gpu_index):
                try:
                    run_pyav("h264_nvenc")
                    return
                except Exception as exc:  # noqa: BLE001
                    if is_consumer_alive() or _is_timeout_error(exc):
                        raise
                    if _is_nvenc_hw_or_limit_error(exc):
                        skip_tier2 = True
            if not skip_tier2 and backend in ("auto", "ffmpeg"):
                ok, _ff_err = _try_ff_candidates("h264_nvenc", require_nvenc_probe=True)
                if ok:
                    return
        _run_software_or_custom("libx264")
        return

    _run_software_or_custom(video_codec)


def export_av_mp4(
    frames: Sequence[Any] | torch.Tensor,
    audio: Any | None = None,
    output_path: str | os.PathLike[str] = "output.mp4",
    *,
    fps: float = 24.0,
    audio_sample_rate: int = 32000,
    video_codec: str = "auto",
    crf: int = 18,
    preset: str = "fast",
    audio_bitrate: int = 192000,
    backend: Literal["auto", "pyav", "ffmpeg"] = "auto",
) -> Path:
    """Export video frames and optional audio waveform into a faststart BT.709 H.264/AAC MP4 file."""
    eff_codec = _validate_video_codec(video_codec)
    fps_f = _validate_fps(fps)
    raw_sr = _require_pos_int(audio_sample_rate, "audio_sample_rate")
    _select_aac_sample_rate(raw_sr, name="audio_sample_rate")
    crf_i = _validate_crf(crf)
    preset_s = _validate_preset(preset)
    bitrate_int = _require_pos_int(audio_bitrate, "audio_bitrate")
    backend_s = _validate_backend(backend)
    dst = _validate_output_path(output_path)

    frame_source = _prepare_video_frame_source(frames)
    audio_f32, eff_sr = _normalize_audio(audio, raw_sr)

    src_on_cuda = frame_source.device.type == "cuda"
    if src_on_cuda and frame_source.device.index is not None:
        gpu_index = max(0, int(frame_source.device.index))
    else:
        gpu_index = _active_cuda_device_index()

    use_gpu, chunk_frames, nvenc_vram_ok = _plan_yuv_conversion(
        enc_w=frame_source.width,
        enc_h=frame_source.height,
        num_frames=frame_source.num_frames,
        gpu_index=gpu_index,
        src_on_cuda=src_on_cuda,
        src_elem_bytes=frame_source.element_size_bytes,
    )
    nvenc_dim_ok = frame_source.width <= _NVENC_MAX_DIM_PX and frame_source.height <= _NVENC_MAX_DIM_PX

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4: Path | None = dst.parent / f".tmp-{os.getpid()}-{secrets.token_hex(6)}.mp4"
    consumer_alive = [False]

    def _run_pyav(codec_name: str) -> None:
        assert tmp_mp4 is not None
        _export_pyav_mp4(
            frame_source,
            audio_f32,
            tmp_mp4=tmp_mp4,
            fps=fps_f,
            sample_rate=eff_sr,
            video_codec=codec_name,
            crf=crf_i,
            preset=preset_s,
            audio_bitrate=bitrate_int,
            gpu_index=gpu_index,
            use_gpu=use_gpu,
            chunk_frames=chunk_frames,
            consumer_alive_out=consumer_alive,
        )

    def _run_ff(exe: str, codec_name: str) -> None:
        assert tmp_mp4 is not None
        _export_ffmpeg_mp4(
            frame_source,
            audio_f32,
            ffmpeg_exe=exe,
            tmp_mp4=tmp_mp4,
            fps=fps_f,
            sample_rate=eff_sr,
            video_codec=codec_name,
            crf=crf_i,
            preset=preset_s,
            audio_bitrate=bitrate_int,
            gpu_index=gpu_index,
            use_gpu=use_gpu,
            chunk_frames=chunk_frames,
        )

    try:
        _run_codec_waterfall(
            video_codec=eff_codec,
            backend=backend_s,
            gpu_index=gpu_index,
            can_try_nvenc=nvenc_vram_ok and nvenc_dim_ok and not _cuda_masked_by_env(),
            run_pyav=_run_pyav,
            run_ffmpeg=_run_ff,
            is_consumer_alive=lambda: consumer_alive[0],
        )

        if consumer_alive[0]:
            tmp_mp4 = None
            raise RuntimeError("MP4 async encoder thread still alive; refusing to publish output")
        assert tmp_mp4 is not None
        os.replace(tmp_mp4, dst)
        tmp_mp4 = None
    except BaseException:
        if consumer_alive[0]:
            tmp_mp4 = None
        raise
    finally:
        if tmp_mp4 is not None and not consumer_alive[0]:
            try:
                tmp_mp4.unlink(missing_ok=True)
            except OSError:
                pass
    return dst


def _finalize_streaming_writer_state(state: dict[str, Any]) -> None:
    """Non-blocking GC finalizer: kills orphan subprocess and cleans unpublished temp files."""
    if state.get("published"):
        return
    proc = state.get("proc")
    state["proc"] = None
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:  # noqa: BLE001
            pass
        for pipe in (getattr(proc, "stdin", None), getattr(proc, "stderr", None)):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001
                    pass
    container = state.get("container")
    state["container"] = None
    if container is not None:
        try:
            container.close()
        except Exception:  # noqa: BLE001
            pass
    for key in ("tmp_mp4", "wav_path"):
        p = state.get(key)
        state[key] = None
        if p is not None:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass


class StreamingVideoWriter:
    """Incremental chunked BT.709 MP4 writer supporting PyAV/FFmpeg 4-tier waterfall and atomic rollback."""

    def __init__(
        self,
        output_path: str | os.PathLike[str],
        *,
        width: int,
        height: int,
        fps: float = 24.0,
        audio: Any | None = None,
        audio_sample_rate: int = 32000,
        video_codec: str = "auto",
        crf: int = 18,
        preset: str = "fast",
        audio_bitrate: int = 192000,
        backend: Literal["auto", "pyav", "ffmpeg"] = "auto",
        input_range: Literal["auto", "0_1", "neg1_pos1"] = "auto",
        device: str | int | torch.device | None = None,
        write_timeout_sec: float | None = None,
    ) -> None:
        self._dst = _validate_output_path(output_path)
        self._width = _require_even_dim(width, "width")
        self._height = _require_even_dim(height, "height")
        self._fps = _validate_fps(fps)
        self._video_codec = _validate_video_codec(video_codec)
        self._crf = _validate_crf(crf)
        self._preset = _validate_preset(preset)
        self._audio_bitrate = _require_pos_int(audio_bitrate, "audio_bitrate")
        self._backend = _validate_backend(backend)
        if not isinstance(input_range, str) or input_range not in _VALID_INPUT_RANGES:
            raise ValueError(f"input_range must be one of {_VALID_INPUT_RANGES}, got {input_range!r}")
        self._input_range = input_range
        if write_timeout_sec is not None:
            if (
                isinstance(write_timeout_sec, bool)
                or not isinstance(write_timeout_sec, int | float)
                or not math.isfinite(float(write_timeout_sec))
                or float(write_timeout_sec) <= 0.0
            ):
                raise ValueError(f"write_timeout_sec must be a positive finite number, got {write_timeout_sec!r}")
            self._write_timeout_sec: float | None = float(write_timeout_sec)
        else:
            self._write_timeout_sec = None

        raw_sr = _require_pos_int(audio_sample_rate, "audio_sample_rate")
        _select_aac_sample_rate(raw_sr, name="audio_sample_rate")
        self._audio_f32, self._audio_sr = _normalize_audio(audio, raw_sr)
        self._explicit_device = device is not None
        self._gpu_index: int | None = _resolve_device_gpu_index(device) if device is not None else None

        self._opened = False
        self._closed = False
        self._aborted = False
        self._frames_written = 0
        self._latched_neg1_pos1: bool | None = (
            True if input_range == "neg1_pos1" else (False if input_range == "0_1" else None)
        )
        self._use_gpu = False
        self._chunk_frames = _FRAME_CHUNK_SIZE
        self._active_backend: str | None = None
        self._active_codec: str | None = None
        self._pix_fmt = "yuv420p"
        self._stride_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
        self._stderr_buf = bytearray()
        self._stderr_thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "container": None,
            "vstream": None,
            "astream": None,
            "proc": None,
            "tmp_mp4": None,
            "wav_path": None,
            "published": False,
        }
        self._finalizer: weakref.finalize | None = None

    @property
    def output_path(self) -> Path:
        return self._dst

    @property
    def frames_written(self) -> int:
        return self._frames_written

    @property
    def backend_used(self) -> str | None:
        return self._active_backend

    @property
    def codec_used(self) -> str | None:
        return self._active_codec

    @property
    def gpu_index(self) -> int | None:
        return self._gpu_index

    def _open_pyav_tier(self, codec_name: str, tmp_mp4: Path) -> None:
        import av  # noqa: PLC0415

        container = av.open(str(tmp_mp4), mode="w", format="mp4", options={"movflags": "+faststart"})
        try:
            vstream, pix_fmt = _configure_pyav_video_stream(
                container,
                width=self._width,
                height=self._height,
                fps=self._fps,
                video_codec=codec_name,
                crf=self._crf,
                preset=self._preset,
                gpu_index=self._gpu_index,
            )
            astream = None
            if self._audio_f32 is not None:
                channels = int(self._audio_f32.shape[0])
                target_sr = _select_aac_sample_rate(self._audio_sr)
                astream = container.add_stream("aac", rate=target_sr)
                astream.layout = "mono" if channels == 1 else "stereo"
                astream.bit_rate = self._audio_bitrate
        except BaseException:
            try:
                container.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                tmp_mp4.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._state["container"] = container
        self._state["vstream"] = vstream
        self._state["astream"] = astream
        self._state["tmp_mp4"] = tmp_mp4
        self._active_backend = "pyav"
        self._active_codec = codec_name
        self._pix_fmt = pix_fmt

    def _open_ffmpeg_tier(self, ffmpeg_exe: str, codec_name: str, tmp_mp4: Path) -> None:
        pix_fmt = "nv12" if codec_name == "h264_nvenc" else "yuv420p"
        self._state["tmp_mp4"] = tmp_mp4
        wav_path: Path | None = None
        audio_channels = 0
        if self._audio_f32 is not None:
            audio_channels = int(self._audio_f32.shape[0])
            wav_path = _write_temp_wav_closed(self._audio_f32, self._audio_sr, tmp_mp4.parent)
            self._state["wav_path"] = wav_path
        cmd = _build_ffmpeg_command(
            ffmpeg_exe,
            width=self._width,
            height=self._height,
            fps=self._fps,
            video_codec=codec_name,
            crf=self._crf,
            preset=self._preset,
            audio_bitrate=self._audio_bitrate,
            sample_rate=self._audio_sr,
            audio_channels=audio_channels,
            wav_path=wav_path,
            gpu_index=self._gpu_index,
            input_pix_fmt=pix_fmt,
            tmp_mp4=tmp_mp4,
        )
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                shell=False,
            )
            self._state["proc"] = proc
            if proc.stdin is None:
                raise RuntimeError("ffmpeg stdin pipe unavailable")
            self._stderr_buf = bytearray()
            self._stderr_thread = threading.Thread(
                target=_drain_pipe_bounded,
                args=(proc.stderr, self._stderr_buf),
                name="qf-sdk-stream-ffmpeg-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
        except BaseException:
            p = self._state.get("proc")
            self._state["proc"] = None
            if p is not None:
                _reap_process(p)
                for pipe in (getattr(p, "stdin", None), getattr(p, "stderr", None)):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:  # noqa: BLE001
                            pass
            wp = self._state.get("wav_path")
            self._state["wav_path"] = None
            if wp is not None:
                try:
                    Path(wp).unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        self._active_backend = "ffmpeg"
        self._active_codec = codec_name
        self._pix_fmt = pix_fmt

    def open(self, *, _src_on_cuda: bool = False, _src_elem_bytes: int = 4) -> StreamingVideoWriter:
        if self._aborted or self._closed:
            raise RuntimeError("StreamingVideoWriter is already closed or aborted")
        if self._opened:
            return self

        if self._gpu_index is None and not self._explicit_device:
            self._gpu_index = _active_cuda_device_index()

        use_gpu, chunk_frames, nvenc_vram_ok = _plan_yuv_conversion(
            enc_w=self._width,
            enc_h=self._height,
            num_frames=_FRAME_CHUNK_SIZE,
            gpu_index=self._gpu_index,
            src_on_cuda=_src_on_cuda,
            src_elem_bytes=_src_elem_bytes,
        )
        self._use_gpu = use_gpu
        self._chunk_frames = chunk_frames
        nvenc_dim_ok = self._width <= _NVENC_MAX_DIM_PX and self._height <= _NVENC_MAX_DIM_PX

        self._dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = self._dst.parent / f".tmp-{os.getpid()}-{secrets.token_hex(6)}.mp4"

        try:
            _run_codec_waterfall(
                video_codec=self._video_codec,
                backend=self._backend,
                gpu_index=self._gpu_index,
                can_try_nvenc=nvenc_vram_ok and nvenc_dim_ok and not _cuda_masked_by_env(),
                run_pyav=lambda codec_name: self._open_pyav_tier(codec_name, tmp_mp4),
                run_ffmpeg=lambda exe, codec_name: self._open_ffmpeg_tier(exe, codec_name, tmp_mp4),
            )
        except BaseException:
            self.abort()
            raise

        self._opened = True
        self._finalizer = weakref.finalize(self, _finalize_streaming_writer_state, self._state)
        return self

    def write_frames(self, frames: Sequence[Any] | torch.Tensor) -> int:
        """Convert and immediately encode a chunk of video frames to the active stream."""
        if self._aborted or self._closed:
            raise RuntimeError("StreamingVideoWriter is already closed or aborted")
        try:
            range_arg = (
                "neg1_pos1"
                if self._latched_neg1_pos1 is True
                else ("0_1" if self._latched_neg1_pos1 is False else self._input_range)
            )
            src = _prepare_video_frame_source(
                frames,
                expected_hw=(self._height, self._width),
                input_range=range_arg,
                scan_all_chunks=True,
            )
            if src.dtype.is_floating_point and self._latched_neg1_pos1 is None:
                self._latched_neg1_pos1 = src.is_neg1_pos1

            if not self._opened:
                if not self._explicit_device and src.device.type == "cuda" and src.device.index is not None:
                    self._gpu_index = max(0, int(src.device.index))
                self.open(_src_on_cuda=(src.device.type == "cuda"), _src_elem_bytes=src.element_size_bytes)

            eff_neg1 = bool(self._latched_neg1_pos1) if src.dtype.is_floating_point else False
            yuv_frame_bytes = (self._height * self._width * 3) // 2
            step = max(1, min(self._chunk_frames, src.num_frames))
            slot_cpu = torch.empty((step, yuv_frame_bytes), dtype=torch.uint8, device="cpu")
            cuda_dev = torch.device("cuda", max(0, int(self._gpu_index or 0))) if self._use_gpu else None

            deadline = (
                time.monotonic() + self._write_timeout_sec if self._write_timeout_sec is not None else None
            )
            timed_out_ev = threading.Event()
            watchdog: threading.Timer | None = None
            if self._write_timeout_sec is not None:
                def _on_write_timeout() -> None:
                    timed_out_ev.set()
                    proc = self._state.get("proc")
                    if proc is not None:
                        _reap_process(proc)

                watchdog = threading.Timer(self._write_timeout_sec, _on_write_timeout)
                watchdog.daemon = True
                watchdog.start()

            try:
                for start in range(0, src.num_frames, step):
                    if timed_out_ev.is_set() or (deadline is not None and time.monotonic() >= deadline):
                        raise RuntimeError(
                            f"StreamingVideoWriter.write_frames timed out after {self._write_timeout_sec}s"
                        )
                    end = min(src.num_frames, start + step)
                    cnt = end - start
                    used_cpu = not self._use_gpu
                    if self._use_gpu and cuda_dev is not None:
                        raw_chunk_s: torch.Tensor | None = None
                        try:
                            raw_chunk_s, raw_layout = src.get_raw_chunk(start, end)
                            with torch.no_grad():
                                yuv_kw_s: dict[str, Any] = {
                                    "pix_fmt": self._pix_fmt,
                                    "is_neg1_pos1": eff_neg1,
                                    "target_device": cuda_dev,
                                }
                                if raw_layout != "thwc":
                                    yuv_kw_s["layout"] = raw_layout
                                yuv_gpu = _tensor_chunk_to_bt709_yuv(raw_chunk_s, **yuv_kw_s)
                            slot_cpu[:cnt].copy_(yuv_gpu.to(device="cpu"))
                            del yuv_gpu
                        except Exception as exc:  # noqa: BLE001
                            if not _is_cuda_oom_error(exc):
                                raise
                            raw_chunk_s = None
                            self._use_gpu = False
                            used_cpu = True
                            try:
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            except Exception:  # noqa: BLE001
                                pass
                    if used_cpu:
                        chunk = src.get_cpu_chunk(start, end)
                        _convert_chunk_to_yuv_cpu_into(
                            chunk, slot_cpu[:cnt], pix_fmt=self._pix_fmt, is_neg1_pos1=eff_neg1
                        )

                    if self._active_backend == "pyav":
                        import av  # noqa: PLC0415

                        container = self._state["container"]
                        vstream = self._state["vstream"]
                        for i in range(cnt):
                            if timed_out_ev.is_set() or (deadline is not None and time.monotonic() >= deadline):
                                raise RuntimeError(
                                    f"StreamingVideoWriter.write_frames timed out after {self._write_timeout_sec}s"
                                )
                            _encode_pyav_yuv_frame(
                                av,
                                container,
                                vstream,
                                slot_cpu[i],
                                width=self._width,
                                height=self._height,
                                pix_fmt=self._pix_fmt,
                                pts=self._frames_written,
                                stride_cache=self._stride_cache,
                            )
                            self._frames_written += 1
                    else:
                        proc = self._state["proc"]
                        assert proc is not None and proc.stdin is not None
                        try:
                            for i in range(cnt):
                                raw_s = _tensor_to_bytes(slot_cpu[i])
                                try:
                                    proc.stdin.write(raw_s)
                                finally:
                                    if isinstance(raw_s, memoryview):
                                        raw_s.release()
                            proc.stdin.flush()
                        except (BrokenPipeError, OSError) as exc:
                            if timed_out_ev.is_set() or (deadline is not None and time.monotonic() >= deadline):
                                raise RuntimeError(
                                    f"StreamingVideoWriter.write_frames timed out after {self._write_timeout_sec}s"
                                ) from exc
                            raise RuntimeError(f"StreamingVideoWriter: ffmpeg pipe write failed: {exc}") from exc
                        self._frames_written += cnt
                    if timed_out_ev.is_set():
                        raise RuntimeError(
                            f"StreamingVideoWriter.write_frames timed out after {self._write_timeout_sec}s"
                        )
            finally:
                if watchdog is not None:
                    watchdog.cancel()
        except BaseException:
            self.abort()
            raise
        return self._frames_written

    def close(self) -> Path:
        """Flush streams, mux audio, and atomically publish the final MP4 file."""
        if self._aborted:
            raise RuntimeError("StreamingVideoWriter was aborted")
        if self._closed:
            return self._dst
        if self._frames_written <= 0 or not self._opened:
            self.abort()
            raise ValueError("StreamingVideoWriter: cannot close with 0 frames written")

        try:
            if self._active_backend == "pyav":
                import av  # noqa: PLC0415

                container = self._state["container"]
                vstream = self._state["vstream"]
                astream = self._state["astream"]
                for pkt in vstream.encode(None):
                    container.mux(pkt)
                if astream is not None and self._audio_f32 is not None:
                    _mux_pyav_audio_zero_numpy(
                        av,
                        container,
                        astream,
                        self._audio_f32,
                        int(self._audio_sr),
                        target_sr=_select_aac_sample_rate(self._audio_sr),
                    )
                container.close()
                self._state["container"] = None
            else:
                proc = self._state["proc"]
                assert proc is not None
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except (BrokenPipeError, OSError):
                        pass
                wait_timeout = (
                    self._write_timeout_sec
                    if self._write_timeout_sec is not None
                    else max(_ENCODE_MIN_TIMEOUT_SEC, float(self._frames_written) * _ENCODE_TIMEOUT_PER_FRAME_SEC)
                )
                try:
                    rc = proc.wait(timeout=wait_timeout)
                except subprocess.TimeoutExpired as exc:
                    _reap_process(proc)
                    raise RuntimeError(f"StreamingVideoWriter: ffmpeg close timed out after {wait_timeout:.1f}s") from exc
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)
                if proc.stderr is not None:
                    try:
                        proc.stderr.close()
                    except Exception:  # noqa: BLE001
                        pass
                self._state["proc"] = None
                if rc != 0:
                    stderr_text = bytes(self._stderr_buf).decode("utf-8", errors="replace").strip()
                    snippet = stderr_text[-_MAX_STDERR_CHARS:] if stderr_text else "no stderr output"
                    raise RuntimeError(f"ffmpeg exited with code {rc}: {snippet}")

            tmp_mp4 = self._state.get("tmp_mp4")
            if tmp_mp4 is None or not Path(tmp_mp4).is_file() or Path(tmp_mp4).stat().st_size <= 0:
                raise RuntimeError("StreamingVideoWriter: encoder produced an empty output file")
            os.replace(tmp_mp4, self._dst)
            self._state["published"] = True
            self._state["tmp_mp4"] = None
            wav_p = self._state.get("wav_path")
            self._state["wav_path"] = None
            if wav_p is not None:
                try:
                    Path(wav_p).unlink(missing_ok=True)
                except OSError:
                    pass
            self._closed = True
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
        except BaseException:
            self.abort()
            raise
        return self._dst

    def abort(self) -> None:
        """Idempotently cancel encoding, reap child processes/threads, and delete temp files."""
        self._aborted = True
        self._closed = True
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None

        proc = self._state.get("proc")
        self._state["proc"] = None
        if proc is not None:
            _reap_process(proc)
            for pipe in (getattr(proc, "stdin", None), getattr(proc, "stderr", None)):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:  # noqa: BLE001
                        pass
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)
            self._stderr_thread = None

        container = self._state.get("container")
        self._state["container"] = None
        if container is not None:
            try:
                container.close()
            except Exception:  # noqa: BLE001
                pass

        for key in ("tmp_mp4", "wav_path"):
            p = self._state.get(key)
            self._state[key] = None
            if p is not None and not self._state.get("published"):
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass

    def __enter__(self) -> StreamingVideoWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        if exc_type is not None:
            self.abort()
            return False
        if not self._closed and not self._aborted:
            self.close()
        return False


__all__ = [
    "StreamingVideoWriter",
    "VIDEO_ASPECT_RATIOS",
    "VIDEO_RESOLUTION_TIERS",
    "VideoResolution",
    "export_av_mp4",
    "pil_to_tensor",
    "resolve_video_resolution",
]
