"""Clean-room host-side condition mask providers and parallel execution helpers.

L1 model-agnostic module: zero top-level NumPy/PyTorch imports (all array/tensor
backends are lazily imported inside methods), zero model-specific names, and zero
external media binaries.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import threading
import zlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from typing import Any

from .cond_select import (
    DEFAULT_AUDIO_MAX_DROP_RATIO,
    MAX_COND_KEEP_TOKENS,
    NATIVE_AUDIO_ALGO_VERSION,
    NATIVE_MB_ALGO_VERSION,
    AudioCondKeepEntry,
    AudioSelectConfig,
    ConditionKeepPlan,
    ConditionMaskProvider,
    ConditionSelectConfig,
    CondKeepEntry,
    rescale_thresholds,
    unpack_keep_mask_b64,
)

_DEFAULT_PRIORITY_DROP_RATIO: float = 0.70
_IMAGE_RESIDUAL_SHORT_SIDE: int = 1024
_MB_SIZE: int = 16
_DCT_SIZE: int = 8
_MB_PIXELS: float = float(_MB_SIZE * _MB_SIZE)

# BT.601 luma coefficients (standard ITU-R BT.601-7 RGB -> Y).
_BT601_R: float = 0.299
_BT601_G: float = 0.587
_BT601_B: float = 0.114

# Execution device, VRAM budget, bounded streaming, and LRU cache policy constants.
_ENV_COND_SELECT_DEVICE: str = "QF_COND_SELECT_DEVICE"
_VALID_DEVICE_MODES: tuple[str, ...] = ("auto", "cuda", "cpu")
_GPU_PEAK_VRAM_CAP_BYTES: int = 128 * 1024 * 1024
_GPU_BUDGET_BASE_BYTES: int = 96 * 1024 * 1024
_GPU_MIN_FREE_VRAM_BYTES: int = 256 * 1024 * 1024
_GPU_FREE_VRAM_FRACTION: float = 0.25
_GPU_FRAME_BYTES_MULTIPLIER: int = 6
_DCT_MICRO_BATCH_BLOCKS: int = 16384
_RGB_BATCH_SCRATCH_BYTES: int = 64 * 1024 * 1024
_DIAMOND_TILE_SCRATCH_BYTES: int = 44 * 1024 * 1024
_STREAM_SLICE_MAX_BYTES: int = 32 * 1024 * 1024
_DIGEST_DIRECT_MAX_BYTES: int = 64 * 1024 * 1024
_CPU_MAX_WORKERS: int = 4
_DIGEST_CPU_MAX_WORKERS: int = 8
_DIGEST_PAR_SLICE_BYTES: int = _STREAM_SLICE_MAX_BYTES // _DIGEST_CPU_MAX_WORKERS
_LRU_MAX_ENTRIES: int = 16

_NATIVE_MB_CACHE_LOCK = threading.Lock()
_NATIVE_MB_SCORE_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, Any, int, int]] = OrderedDict()

# Native audio codec condition selection constants (strict <= 64 MiB streaming scratch).
_AUDIO_MIN_SAMPLE_RATE: float = 1000.0
_AUDIO_MAX_CHANNELS: int = 16
_AUDIO_SHORT_CLIP_FRAMES: int = 20
_AUDIO_N_BANDS: int = 24
_AUDIO_BAND_F_MIN_HZ: float = 60.0
_AUDIO_BAND_F_MAX_HZ: float = 12000.0
_AUDIO_BAND_NYQUIST_FRAC: float = 0.48
_AUDIO_FFT_MIN: int = 256
_AUDIO_FFT_MAX: int = 16384
_AUDIO_WINDOW_SECONDS: float = 0.040
_AUDIO_STREAM_SCRATCH_BYTES: int = 64 * 1024 * 1024
_AUDIO_SPAN_COPY_MAX_BYTES: int = 16 * 1024 * 1024
_AUDIO_FINITE_SLICE_BYTES: int = 16 * 1024 * 1024
_AUDIO_BYTES_PER_FRAME_FACTOR: int = 16
_AUDIO_LOG_EPS: float = 1e-10
_AUDIO_RMS_SQ_EPS: float = 1e-12
_AUDIO_DB_RMS_EPS: float = 1e-7
_AUDIO_ONSET_TAU_RATIO: float = 1.25
_AUDIO_SCORE_ONSET_WEIGHT: float = 1.5
_AUDIO_SCORE_ENERGY_WEIGHT: float = 0.25
_AUDIO_SCORE_PAD_BONUS: float = 0.1

_NATIVE_AUDIO_CACHE_LOCK = threading.Lock()
_NATIVE_AUDIO_SCORE_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, Any, Any]] = OrderedDict()

# Coarse-to-fine block matching search offsets.
_COARSE_OFFSETS_HALF: tuple[int, ...] = (-6, -4, -2, 0, 2, 4, 6)
_HALF_REFINE_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)
_HALF_REFINE_NONZERO: tuple[tuple[int, int], ...] = tuple(
    (oy, ox) for oy, ox in _HALF_REFINE_OFFSETS if oy != 0 or ox != 0
)
_DIAMOND_LARGE: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)
_DIAMOND_SMALL: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


def _import_numpy() -> Any:
    import numpy as np

    return np


def _try_import_torch() -> Any:
    try:
        import torch  # noqa: PLC0415

        return torch
    except ImportError:
        return None


def _is_torch_tensor(data: Any) -> bool:
    """Return True for PyTorch tensors (and duck-typed tensor proxies) without eager torch import."""
    return (
        callable(getattr(data, "is_contiguous", None))
        and callable(getattr(data, "element_size", None))
        and hasattr(data, "device")
        and callable(getattr(data, "to", None))
    )


def _tensor_is_cuda(data: Any) -> bool:
    dev = getattr(data, "device", None)
    return getattr(dev, "type", "cpu") == "cuda"


def _is_cuda_oom_error(exc: BaseException) -> bool:
    torch = sys.modules.get("torch")
    if torch is not None:
        oom_cls = getattr(torch, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    return "out of memory" in str(exc).lower()


def clear_native_mb_cache() -> None:
    """Clear the process-local bounded LRU cache for ``NativeMacroblockProvider`` token scores."""
    with _NATIVE_MB_CACHE_LOCK:
        _NATIVE_MB_SCORE_CACHE.clear()


def clear_native_audio_cache() -> None:
    """Clear the process-local bounded LRU cache for ``NativeAudioCodecProvider`` frame scores."""
    with _NATIVE_AUDIO_CACHE_LOCK:
        _NATIVE_AUDIO_SCORE_CACHE.clear()


def _release_cuda_cache_if_needed(cuda_touched: bool) -> None:
    """Return cached CUDA segments when temporary device scratch was allocated."""
    if not cuda_touched:
        return
    torch = _try_import_torch()
    if torch is not None:
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


@lru_cache(maxsize=2)
def _dct8_matrix() -> Any:
    """Construct the orthonormal 8x8 Type-II DCT basis matrix (float32)."""
    np = _import_numpy()
    n = _DCT_SIZE
    c = np.zeros((n, n), dtype=np.float32)
    for u in range(n):
        alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
        for x in range(n):
            c[u, x] = alpha * math.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * n))
    return c


def _to_numpy_array(data: Any, *, name: str = "input") -> Any:
    """Convert a PyTorch tensor, NumPy array, or nested Python sequence to an ndarray (lazy numpy import)."""
    np = _import_numpy()
    raw = data
    if hasattr(raw, "detach") and callable(raw.detach):
        raw = raw.detach()
    if hasattr(raw, "cpu") and callable(raw.cpu):
        raw = raw.cpu()
    if hasattr(raw, "numpy") and callable(raw.numpy):
        # Handle bfloat16 tensors gracefully without importing torch directly.
        dtype_str = str(getattr(raw, "dtype", ""))
        if "bfloat16" in dtype_str and hasattr(raw, "float") and callable(raw.float):
            raw = raw.float()
        arr = raw.numpy()
    else:
        arr = np.asarray(raw)
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(arr.shape)}")
    return arr


def _permute_layout_thwc(raw: Any, *, is_video: bool, is_tensor: bool) -> Any:
    """Zero-copy normalize a 2D..5D image/video array or tensor to ``[T, H, W, C]`` (dropping RGBA alpha)."""
    valid_ch = (1, 3, 4)
    sh = tuple(int(d) for d in raw.shape)
    nd = len(sh)

    def _perm(x: Any, axes: tuple[int, ...]) -> Any:
        return x.permute(*axes) if is_tensor else _import_numpy().transpose(x, axes)

    def _unsq(x: Any, dim: int) -> Any:
        if is_tensor:
            return x.unsqueeze(dim)
        return x[None, ...] if dim == 0 else x[..., None]

    if not is_video:
        if nd == 2:
            frames = _unsq(_unsq(raw, 0), -1)
        elif nd == 3:
            if sh[0] in valid_ch and sh[-1] not in valid_ch:
                frames = _unsq(_perm(raw, (1, 2, 0)), 0)
            elif sh[-1] in valid_ch:
                frames = _unsq(raw, 0)
            elif sh[0] in valid_ch:
                frames = _unsq(_perm(raw, (1, 2, 0)), 0)
            else:
                raise ValueError(f"Unsupported 3D image shape {sh}")
        elif nd == 4:
            if sh[0] != 1:
                raise ValueError(f"Single image expects batch=1, got shape {sh}")
            inner = raw[0]
            ish = tuple(int(d) for d in inner.shape)
            if ish[0] in valid_ch and ish[-1] not in valid_ch:
                frames = _unsq(_perm(inner, (1, 2, 0)), 0)
            elif ish[-1] in valid_ch:
                frames = _unsq(inner, 0)
            elif ish[0] in valid_ch:
                frames = _unsq(_perm(inner, (1, 2, 0)), 0)
            else:
                raise ValueError(f"Unsupported 4D image shape {sh}")
        elif nd == 5:
            if sh[0] != 1:
                raise ValueError(f"Single 5D image expects batch=1, got shape {sh}")
            if sh[1] in valid_ch and sh[2] == 1:
                frames = _perm(raw[0], (1, 2, 3, 0))
            elif sh[1] == 1 and sh[-1] in valid_ch:
                frames = raw[0]
            else:
                raise ValueError(f"Unsupported 5D image shape {sh}")
        else:
            raise ValueError(f"Image pixels must be 2D..5D, got {nd}D")
    else:
        if nd == 3:
            frames = _unsq(raw, -1)
        elif nd == 4:
            if sh[-1] in valid_ch:
                frames = raw
            elif sh[1] in valid_ch:
                frames = _perm(raw, (0, 2, 3, 1))
            elif sh[0] in valid_ch:
                frames = _perm(raw, (1, 2, 3, 0))
            else:
                raise ValueError(f"Unsupported 4D video shape {sh}")
        elif nd == 5:
            if sh[0] != 1:
                raise ValueError(f"Single 5D video expects batch=1, got shape {sh}")
            inner = raw[0]
            ish = tuple(int(d) for d in inner.shape)
            if ish[-1] in valid_ch:
                frames = inner
            elif ish[0] in valid_ch and ish[1] not in valid_ch:
                frames = _perm(inner, (1, 2, 3, 0))
            elif ish[1] in valid_ch and ish[0] not in valid_ch:
                frames = _perm(inner, (0, 2, 3, 1))
            elif ish[0] in valid_ch:
                frames = _perm(inner, (1, 2, 3, 0))
            else:
                raise ValueError(f"Unsupported 5D video shape {sh}")
        else:
            raise ValueError(f"Video pixels must be 3D..5D, got {nd}D")

    if int(frames.shape[-1]) == 4:
        frames = frames[..., :3]
    return frames


def _normalize_tensor_thwc(pixels_t: Any, *, is_video: bool) -> tuple[Any, int, int]:
    """Zero-copy normalize a PyTorch image/video tensor to ``[T, H, W, C]`` with ``C in {1, 3}``."""
    raw = pixels_t.detach() if callable(getattr(pixels_t, "detach", None)) else pixels_t
    if int(raw.ndim) == 0 or int(raw.numel()) == 0:
        raise ValueError(f"pixels must be non-empty, got shape {tuple(int(d) for d in raw.shape)}")
    dtype_str = str(getattr(raw, "dtype", ""))
    if dtype_str.endswith(".bool") or dtype_str == "bool":
        raise ValueError("pixels must be numeric (uint8 or floating-point), not bool")
    if getattr(raw.dtype, "is_complex", False):
        raise ValueError(f"Unsupported pixels dtype {raw.dtype}")

    frames = _permute_layout_thwc(raw, is_video=is_video, is_tensor=True)
    orig_h = int(frames.shape[1])
    orig_w = int(frames.shape[2])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"pixels spatial dimensions must be positive, got {(orig_h, orig_w)}")
    return frames, orig_h, orig_w


def _normalize_np_thwc(pixels: Any, *, is_video: bool) -> tuple[Any, int, int]:
    """Normalize a NumPy array or Python sequence into ``[T, H, W, C]`` with ``C in {1, 3}``."""
    np = _import_numpy()
    arr = _to_numpy_array(pixels, name="pixels")
    if arr.dtype == np.bool_:
        raise ValueError("pixels must be numeric (uint8 or floating-point), not bool")
    if not (
        arr.dtype == np.uint8
        or np.issubdtype(arr.dtype, np.floating)
        or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"Unsupported pixels dtype {arr.dtype}")

    frames = _permute_layout_thwc(arr, is_video=is_video, is_tensor=False)
    orig_h = int(frames.shape[1])
    orig_w = int(frames.shape[2])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"pixels spatial dimensions must be positive, got {(orig_h, orig_w)}")
    return frames, orig_h, orig_w


def _iter_bounded_slices(frames_thwc: Any, max_slice_bytes: int) -> list[Any]:
    """Partition ``[T, H, W, C]`` into deterministic slices each ``<= max_slice_bytes``."""
    t_len, h, w, c = (int(d) for d in frames_thwc.shape)
    itemsize = (
        int(frames_thwc.element_size())
        if callable(getattr(frames_thwc, "element_size", None))
        else int(frames_thwc.dtype.itemsize)
    )
    frame_bytes = max(1, h * w * c * itemsize)
    slices: list[Any] = []
    if frame_bytes <= max_slice_bytes:
        step = max(1, max_slice_bytes // frame_bytes)
        for t0 in range(0, t_len, step):
            slices.append(frames_thwc[t0 : min(t_len, t0 + step)])
    else:
        row_bytes = max(1, w * c * itemsize)
        row_step = max(1, max_slice_bytes // row_bytes)
        for t_idx in range(t_len):
            frame = frames_thwc[t_idx]
            for y0 in range(0, h, row_step):
                slices.append(frame[y0 : min(h, y0 + row_step)])
    return slices


def _scan_scale_mode_torch(frames_thwc: Any) -> str:
    """Streaming bounded (<=32 MiB) global min/max/isfinite scan across all frames of a tensor."""
    torch = _try_import_torch()
    assert torch is not None
    dtype = frames_thwc.dtype
    if dtype == torch.uint8:
        return "u8"
    if not getattr(dtype, "is_floating_point", False):
        return "int_clip"

    src_cuda = _tensor_is_cuda(frames_thwc)
    need_f32 = dtype == torch.float64
    slices: list[Any] | None = _iter_bounded_slices(frames_thwc, _STREAM_SLICE_MAX_BYTES)
    cuda_tmp_allocated = False

    def _scan_one(sl: Any) -> tuple[float, float]:
        nonlocal cuda_tmp_allocated
        s_chk: Any = None
        mn_t: Any = None
        mx_t: Any = None
        try:
            with torch.inference_mode():
                if need_f32:
                    s_chk = sl.to(dtype=torch.float32)
                    if src_cuda:
                        cuda_tmp_allocated = True
                else:
                    s_chk = sl
                # Single-pass aminmax propagates NaN and +/-Inf directly without an extra isfinite pass.
                if isinstance(s_chk, torch.Tensor):
                    mn_t, mx_t = torch.aminmax(s_chk)
                else:
                    mn_t = s_chk.min()
                    mx_t = s_chk.max()
                if src_cuda:
                    cuda_tmp_allocated = True
                s_min = float(mn_t.item())
                s_max = float(mx_t.item())
            if not (math.isfinite(s_min) and math.isfinite(s_max)):
                raise ValueError("pixels contain NaN or Inf values")
            return s_min, s_max
        finally:
            s_chk = mn_t = mx_t = None

    try:
        if not src_cuda and not need_f32 and len(slices) > 1:
            workers = min(_DIGEST_CPU_MAX_WORKERS, os.cpu_count() or 1, len(slices))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pairs = list(pool.map(_scan_one, slices))
            else:
                pairs = [_scan_one(sl) for sl in slices]
        else:
            pairs = [_scan_one(sl) for sl in slices]
    finally:
        slices = None
        _release_cuda_cache_if_needed(cuda_tmp_allocated)

    min_v = min(p[0] for p in pairs)
    max_v = max(p[1] for p in pairs)
    if min_v < -1e-4:
        return "neg1_1"
    if max_v <= 1.0 + 1e-4:
        return "0_1"
    return "0_255"


def _scan_scale_mode_np(frames_thwc: Any) -> str:
    """Streaming bounded (<=32 MiB) global min/max/isfinite scan across all frames of an ndarray."""
    np = _import_numpy()
    if frames_thwc.dtype == np.uint8:
        return "u8"
    if np.issubdtype(frames_thwc.dtype, np.integer):
        return "int_clip"
    if not np.issubdtype(frames_thwc.dtype, np.floating):
        raise ValueError(f"Unsupported pixels dtype {frames_thwc.dtype}")

    min_v = math.inf
    max_v = -math.inf
    for sl in _iter_bounded_slices(frames_thwc, _STREAM_SLICE_MAX_BYTES):
        s_chk = sl.astype(np.float32, copy=False)
        # ndarray.min()/max() propagate NaN and +/-Inf directly without an extra isfinite pass.
        s_min = float(s_chk.min())
        s_max = float(s_chk.max())
        if not (math.isfinite(s_min) and math.isfinite(s_max)):
            raise ValueError("pixels contain NaN or Inf values")
        if s_min < min_v:
            min_v = s_min
        if s_max > max_v:
            max_v = s_max
    if min_v < -1e-4:
        return "neg1_1"
    if max_v <= 1.0 + 1e-4:
        return "0_1"
    return "0_255"


def _canonical_dtype_name(dtype: Any) -> str:
    return str(dtype).removeprefix("torch.")


def _slice_to_u8_cpu_array(sl: Any, cuda_tmp_flag: list[bool] | None = None) -> Any:
    """Convert one bounded slice to a contiguous 1D CPU uint8 ndarray; flags any CUDA scratch immediately."""
    if _is_torch_tensor(sl):
        torch = _try_import_torch()
        assert torch is not None
        src_cuda = _tensor_is_cuda(sl)
        c_sl: Any = None
        u8: Any = None
        u8_cpu: Any = None
        try:
            if bool(sl.is_contiguous()):
                c_sl = sl
            else:
                if src_cuda and cuda_tmp_flag is not None:
                    cuda_tmp_flag[0] = True
                c_sl = sl.contiguous()
            u8 = c_sl.reshape(-1).view(torch.uint8)
            if src_cuda or getattr(getattr(u8, "device", None), "type", "cpu") != "cpu":
                if src_cuda and cuda_tmp_flag is not None:
                    cuda_tmp_flag[0] = True
                u8_cpu = u8.to("cpu")
                return u8_cpu.numpy()
            return u8.numpy()
        finally:
            c_sl = u8 = u8_cpu = None
    np = _import_numpy()
    return np.ascontiguousarray(sl).view(np.uint8).reshape(-1)


def _compute_pixels_content_digest(frames_thwc: Any) -> str:
    """Compute a unified bounded (<=32 MiB) full-byte content digest identical across CPU & CUDA.

    - Total bytes <= 64 MiB: direct streaming ``blake2b`` over <=32 MiB contiguous slices.
    - Total bytes > 64 MiB: ordered ``zlib.crc32`` over <=4 MiB contiguous slices (up to 8 CPU
      threads, single-slice sequential on CUDA to stay <=32 MiB peak) folded into ``blake2b``.
    """
    shape = tuple(int(d) for d in frames_thwc.shape)
    dtype_name = _canonical_dtype_name(frames_thwc.dtype)
    itemsize = (
        int(frames_thwc.element_size())
        if callable(getattr(frames_thwc, "element_size", None))
        else int(frames_thwc.dtype.itemsize)
    )
    numel = 1
    for dim in shape:
        numel *= dim
    total_bytes = numel * itemsize
    header = f"v{NATIVE_MB_ALGO_VERSION}|{shape}|{dtype_name}|{total_bytes}|".encode("ascii")

    cuda_tmp_flag: list[bool] = [False]
    slices: list[Any] | None = None
    sl: Any = None
    arr_u8: Any = None
    try:
        if total_bytes <= _DIGEST_DIRECT_MAX_BYTES:
            h = hashlib.blake2b(digest_size=16)
            h.update(b"d|")
            h.update(header)
            slices = _iter_bounded_slices(frames_thwc, _STREAM_SLICE_MAX_BYTES)
            for sl in slices:
                arr_u8 = _slice_to_u8_cpu_array(sl, cuda_tmp_flag)
                h.update(memoryview(arr_u8))
                arr_u8 = None
            return h.hexdigest()

        slices = _iter_bounded_slices(frames_thwc, _DIGEST_PAR_SLICE_BYTES)

        def _crc32_slice(chunk: Any) -> tuple[int, int]:
            u8_arr = _slice_to_u8_cpu_array(chunk, cuda_tmp_flag)
            mv = memoryview(u8_arr)
            return len(mv), zlib.crc32(mv) & 0xFFFFFFFF

        if _tensor_is_cuda(frames_thwc) or len(slices) <= 1:
            slice_crcs = [_crc32_slice(s) for s in slices]
        else:
            workers = min(_DIGEST_CPU_MAX_WORKERS, os.cpu_count() or 1, len(slices))
            if workers <= 1:
                slice_crcs = [_crc32_slice(s) for s in slices]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    slice_crcs = list(pool.map(_crc32_slice, slices))

        h = hashlib.blake2b(digest_size=16)
        h.update(b"p|")
        h.update(header)
        for slen, crc_val in slice_crcs:
            h.update(slen.to_bytes(8, "little"))
            h.update(crc_val.to_bytes(4, "little"))
        return h.hexdigest()
    finally:
        slices = sl = arr_u8 = None
        _release_cuda_cache_if_needed(cuda_tmp_flag[0])


def _np_frame_to_luma(frame_hwc: Any, scale_mode: str) -> Any:
    """Apply pre-scanned range scaling and BT.601 luma conversion to one ``[H, W, C]`` ndarray."""
    np = _import_numpy()
    f32 = frame_hwc.astype(np.float32, copy=False)
    if scale_mode == "neg1_1":
        f32 = np.clip((f32 + 1.0) * 0.5, 0.0, 1.0) * 255.0
    elif scale_mode == "0_1":
        f32 = np.clip(f32, 0.0, 1.0) * 255.0
    elif scale_mode in ("0_255", "int_clip"):
        f32 = np.clip(f32, 0.0, 255.0)
    if int(f32.shape[-1]) == 3:
        return (_BT601_R * f32[..., 0] + _BT601_G * f32[..., 1] + _BT601_B * f32[..., 2]).astype(
            np.float32, copy=False
        )
    return f32[..., 0].astype(np.float32, copy=False)


def _pad_luma_np(luma: Any, pad_h: int, pad_w: int) -> Any:
    """Reflect/edge-pad a 2D ``[H, W]`` or 3D ``[T, H, W]`` NumPy luma array on spatial axes."""
    if pad_h == 0 and pad_w == 0:
        return luma
    np = _import_numpy()
    h = int(luma.shape[-2])
    w = int(luma.shape[-1])
    mode_h = "reflect" if (h > 1 and pad_h < h) else "edge"
    mode_w = "reflect" if (w > 1 and pad_w < w) else "edge"
    prefix = ((0, 0),) * (luma.ndim - 2)
    out = luma
    if pad_h > 0:
        out = np.pad(out, prefix + ((0, pad_h), (0, 0)), mode=mode_h)
    if pad_w > 0:
        out = np.pad(out, prefix + ((0, 0), (0, pad_w)), mode=mode_w)
    return out


def _extract_luma_frames(pixels: Any, *, is_video: bool) -> tuple[Any, int, int]:
    """Normalize image/video pixels into float32 BT.601 luma ``[T, H, W]`` in ``[0.0, 255.0]``."""
    np = _import_numpy()
    frames, orig_h, orig_w = _normalize_np_thwc(pixels, is_video=is_video)
    scale_mode = _scan_scale_mode_np(frames)
    t_len = int(frames.shape[0])
    luma = np.empty((t_len, orig_h, orig_w), dtype=np.float32)
    for t_idx in range(t_len):
        luma[t_idx] = _np_frame_to_luma(frames[t_idx], scale_mode)
    return luma, orig_h, orig_w


def _compute_padded_hw(h: int, w: int, h_tok: int, w_tok: int) -> tuple[int, int, int, int]:
    """Compute macroblock-aligned padded spatial dimensions ``(target_h, target_w, pad_h, pad_w)``."""
    target_h = ((h + _MB_SIZE - 1) // _MB_SIZE) * _MB_SIZE
    target_w = ((w + _MB_SIZE - 1) // _MB_SIZE) * _MB_SIZE
    # When token grid aligns with 2x2 macroblocks (32px/token), pad cleanly to 2*tok*16.
    if h_tok * 2 * _MB_SIZE >= h and (h_tok * 2 * _MB_SIZE - h) < 2 * _MB_SIZE:
        target_h = h_tok * 2 * _MB_SIZE
    if w_tok * 2 * _MB_SIZE >= w and (w_tok * 2 * _MB_SIZE - w) < 2 * _MB_SIZE:
        target_w = w_tok * 2 * _MB_SIZE
    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    return target_h, target_w, pad_h, pad_w


def _pad_luma_for_grid(luma: Any, h_tok: int, w_tok: int) -> Any:
    """Reflect/edge-pad luma frames ``[T, H, W]`` to a clean multiple of 16x16 macroblocks."""
    np = _import_numpy()
    _, h, w = luma.shape
    _, _, pad_h, pad_w = _compute_padded_hw(int(h), int(w), h_tok, w_tok)
    if pad_h == 0 and pad_w == 0:
        return luma
    return np.ascontiguousarray(_pad_luma_np(luma, pad_h, pad_w))


def _dct_deadzone_energy(residual_blocks: Any, deadzone: float) -> tuple[Any, Any]:
    """Compute per-16x16 macroblock coded residual energy and dead-zone skip flags via 2D 8x8 DCT.

    Parameters
    ----------
    residual_blocks:
        Array of shape ``[mb_h, mb_w, 16, 16]`` (float32 pixel-domain residuals).
    deadzone:
        Non-negative transform-domain dead-zone threshold. Coefficients with
        ``|D| <= deadzone`` are quantized to zero; macroblocks whose coefficients
        all fall inside the dead-zone are marked ``skip = 1`` with zero energy.
    """
    np = _import_numpy()
    mb_h, mb_w = int(residual_blocks.shape[0]), int(residual_blocks.shape[1])
    # Partition each 16x16 macroblock into 2x2 sub-blocks of 8x8.
    sub = residual_blocks.reshape(mb_h, mb_w, 2, _DCT_SIZE, 2, _DCT_SIZE).transpose(0, 1, 2, 4, 3, 5)
    c = _dct8_matrix()
    # Forward 2D orthonormal DCT: D = C @ B @ C^T
    coeff = np.matmul(np.matmul(c, sub), c.T)
    if deadzone > 0.0:
        kept_mask = np.abs(coeff) > float(deadzone)
        coeff_q = np.where(kept_mask, coeff, 0.0)
        any_coded = kept_mask.any(axis=(2, 3, 4, 5))
        skip = (~any_coded).astype(np.uint8)
    else:
        coeff_q = coeff
        skip = np.zeros((mb_h, mb_w), dtype=np.uint8)

    # Inverse 2D orthonormal DCT back to pixel luma units (exact Parseval scale).
    recon = np.matmul(np.matmul(c.T, coeff_q), c)
    res_sum = np.abs(recon).sum(axis=(2, 3, 4, 5), dtype=np.float64).astype(np.float32)
    res_sum = np.where(skip == 0, res_sum, np.float32(0.0))
    return res_sum, skip


def _compute_intra_macroblock_signals(frame: Any, deadzone: float) -> tuple[Any, Any]:
    """Compute 16x16 Intra DC/H/V/Planar minimum-SAD residual followed by 8x8 DCT dead-zone energy."""
    np = _import_numpy()
    h, w = int(frame.shape[0]), int(frame.shape[1])
    mb_h = h // _MB_SIZE
    mb_w = w // _MB_SIZE
    blocks = frame.reshape(mb_h, _MB_SIZE, mb_w, _MB_SIZE).transpose(0, 2, 1, 3)

    # Causal top and left 1-pixel borders for Intra_16x16 prediction modes.
    top_border = np.empty((mb_h, mb_w, 1, _MB_SIZE), dtype=np.float32)
    left_border = np.empty((mb_h, mb_w, _MB_SIZE, 1), dtype=np.float32)

    if mb_h > 1:
        top_border[1:, :, 0, :] = blocks[:-1, :, -1, :]
    top_border[0, :, 0, :] = blocks[0, :, 0, :].mean(axis=-1, keepdims=True)

    if mb_w > 1:
        left_border[:, 1:, :, 0] = blocks[:, :-1, :, -1]
    left_border[:, 0, :, 0] = blocks[:, 0, :, 0].mean(axis=-1, keepdims=True)

    # DC predictor from available causal border pixels (top-left falls back to block mean).
    top_mean = top_border.mean(axis=-1, keepdims=True)
    left_mean = left_border.mean(axis=-2, keepdims=True)
    dc_val = 0.5 * (top_mean + left_mean)
    if mb_h > 0:
        dc_val[0, :, :, :] = left_mean[0, :, :, :]
    if mb_w > 0:
        dc_val[:, 0, :, :] = top_mean[:, 0, :, :]
    dc_val[0, 0, :, :] = blocks[0, 0].mean()

    pred_dc = np.broadcast_to(dc_val, blocks.shape)
    pred_v = np.broadcast_to(top_border, blocks.shape)
    pred_h = np.broadcast_to(left_border, blocks.shape)
    pred_planar = 0.5 * (pred_v + pred_h)

    res_dc = blocks - pred_dc
    res_v = blocks - pred_v
    res_h = blocks - pred_h
    res_p = blocks - pred_planar

    sad_dc = np.abs(res_dc).sum(axis=(-2, -1))
    sad_v = np.abs(res_v).sum(axis=(-2, -1))
    sad_h = np.abs(res_h).sum(axis=(-2, -1))
    sad_p = np.abs(res_p).sum(axis=(-2, -1))

    # Disable border modes where causal border is absent.
    inf_val = np.float32(1e30)
    sad_v[0, :] = inf_val
    sad_h[:, 0] = inf_val
    sad_p[0, :] = inf_val
    sad_p[:, 0] = inf_val

    sads = np.stack([sad_dc, sad_v, sad_h, sad_p], axis=0)
    best_mode = np.argmin(sads, axis=0)
    all_res = np.stack([res_dc, res_v, res_h, res_p], axis=0)
    iy, ix = np.ogrid[:mb_h, :mb_w]
    best_res = all_res[best_mode, iy, ix]

    return _dct_deadzone_energy(best_res, deadzone)


def _extract_shifted_blocks(
    ref_padded: Any,
    pad: int,
    dy: Any,
    dx: Any,
    mb_h: int,
    mb_w: int,
    block_size: int,
    *,
    ref_flat: Any = None,
    base_y_grid: Any = None,
    base_x_grid: Any = None,
    offs_flat: Any = None,
) -> Any:
    """Gather ``[mb_h, mb_w, block_size, block_size]`` shifted reference blocks via flat 1D ``np.take``."""
    np = _import_numpy()
    w_p = int(ref_padded.shape[1])
    if ref_flat is None:
        ref_flat = np.ascontiguousarray(ref_padded).reshape(-1)
    if base_y_grid is None:
        base_y_grid = (np.arange(mb_h, dtype=np.intp) * block_size + pad)[:, None]
    if base_x_grid is None:
        base_x_grid = (np.arange(mb_w, dtype=np.intp) * block_size + pad)[None, :]
    if offs_flat is None:
        offs = np.arange(block_size, dtype=np.intp)
        offs_flat = (offs[:, None] * w_p + offs[None, :]).reshape(1, 1, block_size * block_size)
    top_left = (base_y_grid + dy) * w_p + (base_x_grid + dx)
    flat_idx = top_left[:, :, None] + offs_flat
    return np.take(ref_flat, flat_idx).reshape(mb_h, mb_w, block_size, block_size)


def _compute_inter_macroblock_signals(
    cur_frame: Any,
    ref_frame: Any,
    *,
    skip_sad: float,
    intra_deadzone: float,
) -> tuple[Any, Any, Any]:
    """Compute P-frame 16x16 zero-MV SKIP, 2x coarse + +-2px diamond motion search, and residual energy."""
    np = _import_numpy()
    h, w = int(cur_frame.shape[0]), int(cur_frame.shape[1])
    mb_h = h // _MB_SIZE
    mb_w = w // _MB_SIZE

    cur_blocks = cur_frame.reshape(mb_h, _MB_SIZE, mb_w, _MB_SIZE).transpose(0, 2, 1, 3)
    ref_blocks0 = ref_frame.reshape(mb_h, _MB_SIZE, mb_w, _MB_SIZE).transpose(0, 2, 1, 3)

    # Zero-MV SKIP check (forces motion and residual strictly to 0 for static macroblocks).
    diff0 = np.abs(cur_blocks - ref_blocks0)
    sad0 = diff0.sum(axis=(-2, -1), dtype=np.float64).astype(np.float32)
    mad0 = sad0 / np.float32(_MB_PIXELS)
    zero_skip = mad0 <= float(skip_sad)

    if bool(zero_skip.all()):
        zeros_f = np.zeros((mb_h, mb_w), dtype=np.float32)
        ones_u8 = np.ones((mb_h, mb_w), dtype=np.uint8)
        return zeros_f, zeros_f.copy(), ones_u8

    # Stage 1 & 2: 2x average-pooled coarse block matching (8x8 blocks at half resolution).
    half_h = h // 2
    half_w = w // 2
    half_bs = _MB_SIZE // 2
    cur_half = cur_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    ref_half = ref_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    cur_half_blocks = cur_half.reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)

    pad_half = max(abs(o) for o in _COARSE_OFFSETS_HALF) + 2
    ref_half_pad = np.ascontiguousarray(
        np.pad(ref_half, ((pad_half, pad_half), (pad_half, pad_half)), mode="edge")
    )
    half_w_p = int(ref_half_pad.shape[1])
    ref_half_flat = ref_half_pad.reshape(-1)
    base_y_h = (np.arange(mb_h, dtype=np.intp) * half_bs + pad_half)[:, None]
    base_x_h = (np.arange(mb_w, dtype=np.intp) * half_bs + pad_half)[None, :]
    offs_h = np.arange(half_bs, dtype=np.intp)
    offs_half_flat = (offs_h[:, None] * half_w_p + offs_h[None, :]).reshape(1, 1, half_bs * half_bs)

    best_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)
    best_dy_h = np.zeros((mb_h, mb_w), dtype=np.int32)
    best_dx_h = np.zeros((mb_h, mb_w), dtype=np.int32)

    for sy in _COARSE_OFFSETS_HALF:
        for sx in _COARSE_OFFSETS_HALF:
            cand = ref_half_pad[
                pad_half + sy : pad_half + sy + half_h,
                pad_half + sx : pad_half + sx + half_w,
            ].reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)
            # Tiny deterministic preference for smaller MV magnitude on exact ties.
            mv_bias = np.float32(1e-3 * (sy * sy + sx * sx))
            cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_cost
            best_cost = np.where(better, cost, best_cost)
            best_dy_h = np.where(better, sy, best_dy_h)
            best_dx_h = np.where(better, sx, best_dx_h)

    # Half-res +-1 refinement around coarse winner.
    base_dy_h = best_dy_h.copy()
    base_dx_h = best_dx_h.copy()
    for oy, ox in _HALF_REFINE_OFFSETS:
        if oy == 0 and ox == 0:
            continue
        dy_c = base_dy_h + oy
        dx_c = base_dx_h + ox
        cand = _extract_shifted_blocks(
            ref_half_pad,
            pad_half,
            dy_c,
            dx_c,
            mb_h,
            mb_w,
            half_bs,
            ref_flat=ref_half_flat,
            base_y_grid=base_y_h,
            base_x_grid=base_x_h,
            offs_flat=offs_half_flat,
        )
        mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
        cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
        better = cost < best_cost
        best_cost = np.where(better, cost, best_cost)
        best_dy_h = np.where(better, dy_c, best_dy_h)
        best_dx_h = np.where(better, dx_c, best_dx_h)

    # Stage 3: Full-resolution +-2px diamond refinement.
    pad_full = (pad_half + 1) * 2 + 4
    ref_full_pad = np.ascontiguousarray(
        np.pad(ref_frame, ((pad_full, pad_full), (pad_full, pad_full)), mode="edge")
    )
    full_w_p = int(ref_full_pad.shape[1])
    ref_full_flat = ref_full_pad.reshape(-1)
    base_y_f = (np.arange(mb_h, dtype=np.intp) * _MB_SIZE + pad_full)[:, None]
    base_x_f = (np.arange(mb_w, dtype=np.intp) * _MB_SIZE + pad_full)[None, :]
    offs_f = np.arange(_MB_SIZE, dtype=np.intp)
    offs_full_flat = (offs_f[:, None] * full_w_p + offs_f[None, :]).reshape(1, 1, _MB_SIZE * _MB_SIZE)

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    best_full_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)

    for diamond in (_DIAMOND_LARGE, _DIAMOND_SMALL):
        seed_dy = best_dy.copy()
        seed_dx = best_dx.copy()
        for oy, ox in diamond:
            dy_c = seed_dy + oy
            dx_c = seed_dx + ox
            cand = _extract_shifted_blocks(
                ref_full_pad,
                pad_full,
                dy_c,
                dx_c,
                mb_h,
                mb_w,
                _MB_SIZE,
                ref_flat=ref_full_flat,
                base_y_grid=base_y_f,
                base_x_grid=base_x_f,
                offs_flat=offs_full_flat,
            )
            mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
            cost = np.abs(cur_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_full_cost
            best_full_cost = np.where(better, cost, best_full_cost)
            best_dy = np.where(better, dy_c, best_dy)
            best_dx = np.where(better, dx_c, best_dx)

    # Guarantee zero-MV wins whenever it is at least as good as the best searched candidate.
    zero_better = sad0 <= best_full_cost
    best_dy = np.where(zero_better | zero_skip, 0, best_dy)
    best_dx = np.where(zero_better | zero_skip, 0, best_dx)

    best_ref = _extract_shifted_blocks(
        ref_full_pad,
        pad_full,
        best_dy,
        best_dx,
        mb_h,
        mb_w,
        _MB_SIZE,
        ref_flat=ref_full_flat,
        base_y_grid=base_y_f,
        base_x_grid=base_x_f,
        offs_flat=offs_full_flat,
    )
    res_inter = cur_blocks - best_ref
    res_sum, dct_skip = _dct_deadzone_energy(res_inter, intra_deadzone)

    motion_sq = best_dy.astype(np.float32) ** 2 + best_dx.astype(np.float32) ** 2
    # A P-frame macroblock is skipped iff zero-MV SKIP triggered or both MV and coded residual are zero.
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).astype(np.uint8)
    motion_sq = np.where(skip == 0, motion_sq, np.float32(0.0))
    res_sum = np.where(skip == 0, res_sum, np.float32(0.0))
    return motion_sq, res_sum, skip


# ── Vectorized PyTorch GPU / Tensor Backend (<=128 MiB VRAM Cap, Pure IEEE FP32 FMA DCT) ──


def _resolve_device_mode() -> str:
    raw = os.environ.get(_ENV_COND_SELECT_DEVICE, "auto").strip().lower()
    return raw if raw in _VALID_DEVICE_MODES else "auto"


def _select_gpu_execution(
    t_len: int,
    h_pad: int,
    w_pad: int,
    frames_thwc: Any,
) -> tuple[Any, int]:
    """Return ``(torch.device('cuda', idx), b_chunk)`` if GPU fits strict <=128 MiB cap, else ``(None, 0)``."""
    mode = _resolve_device_mode()
    if mode == "cpu":
        return None, 0
    torch = _try_import_torch()
    if torch is None:
        return None, 0
    try:
        if not torch.cuda.is_available():
            return None, 0
        dev = getattr(frames_thwc, "device", None)
        if dev is not None and getattr(dev, "type", None) == "cuda" and getattr(dev, "index", None) is not None:
            dev_idx = int(dev.index)
        else:
            dev_idx = int(torch.cuda.current_device())
        free_vram, _total_vram = torch.cuda.mem_get_info(dev_idx)
    except Exception:  # noqa: BLE001
        return None, 0

    free_vram_i = int(free_vram)
    if free_vram_i < _GPU_MIN_FREE_VRAM_BYTES:
        return None, 0
    frame_bytes = int(h_pad) * int(w_pad) * 4
    per_frame_working = _GPU_FRAME_BYTES_MULTIPLIER * frame_bytes
    vram_budget = min(_GPU_BUDGET_BASE_BYTES, int(free_vram_i * _GPU_FREE_VRAM_FRACTION))
    if per_frame_working > _GPU_PEAK_VRAM_CAP_BYTES or per_frame_working > vram_budget:
        return None, 0
    raw_chunk = vram_budget // max(1, per_frame_working)
    if raw_chunk < 1:
        return None, 0
    b_chunk = min(int(raw_chunk), max(1, int(t_len) - 1))
    return torch.device("cuda", dev_idx), b_chunk


def _pad_luma_for_grid_torch(luma_bhw: Any, h_tok: int, w_tok: int) -> Any:
    """Pad ``[B, H, W]`` luma tensor using ``reflect`` or small-frame ``replicate`` fallback."""
    import torch.nn.functional as F  # noqa: PLC0415

    h = int(luma_bhw.shape[1])
    w = int(luma_bhw.shape[2])
    _, _, pad_h, pad_w = _compute_padded_hw(h, w, h_tok, w_tok)
    if pad_h == 0 and pad_w == 0:
        return luma_bhw.contiguous()
    x4 = luma_bhw.unsqueeze(1)
    if pad_h > 0:
        mode_h = "reflect" if (h > 1 and pad_h < h) else "replicate"
        x4 = F.pad(x4, (0, 0, 0, pad_h), mode=mode_h)
    if pad_w > 0:
        mode_w = "reflect" if (w > 1 and pad_w < w) else "replicate"
        x4 = F.pad(x4, (0, pad_w, 0, 0), mode=mode_w)
    return x4.squeeze(1).contiguous()


def _scale_and_luma_torch(f32: Any, scale_mode: str, *, owned_contig: bool) -> Any:
    """Apply pre-scanned range scale and BT.601 luma conversion to ``[..., H, W, C]`` float32 tensor.

    In-place ops are used only when ``owned_contig`` is True (freshly allocated contiguous buffer
    not aliasing caller input), cutting RGB conversion scratch without changing bit-level values.
    """
    if scale_mode == "neg1_1":
        if owned_contig:
            f32.add_(1.0).mul_(0.5).clamp_(0.0, 1.0).mul_(255.0)
        else:
            f32 = f32.add(1.0)
            f32.mul_(0.5).clamp_(0.0, 1.0).mul_(255.0)
            owned_contig = f32.is_contiguous()
    elif scale_mode == "0_1":
        if owned_contig:
            f32.clamp_(0.0, 1.0).mul_(255.0)
        else:
            f32 = f32.clamp(0.0, 1.0)
            f32.mul_(255.0)
            owned_contig = f32.is_contiguous()
    elif scale_mode in ("0_255", "int_clip"):
        if owned_contig:
            f32.clamp_(0.0, 255.0)
        else:
            f32 = f32.clamp(0.0, 255.0)
            owned_contig = f32.is_contiguous()

    if int(f32.shape[-1]) == 3:
        if owned_contig:
            luma = f32[..., 0].mul(_BT601_R)
            f32[..., 1].mul_(_BT601_G)
            luma.add_(f32[..., 1])
            f32[..., 2].mul_(_BT601_B)
            luma.add_(f32[..., 2])
            return luma
        return _BT601_R * f32[..., 0] + _BT601_G * f32[..., 1] + _BT601_B * f32[..., 2]
    return f32[..., 0]


def _frame_f32_to_luma_torch(f32: Any, scale_mode: str) -> Any:
    """Apply pre-scanned range scale and BT.601 luma conversion to a single ``[H, W, C]`` float32 tensor."""
    return _scale_and_luma_torch(f32, scale_mode, owned_contig=False)


def _transfer_slice_to_luma_pad_torch(
    raw_sl: Any,
    *,
    scale_mode: str,
    h_tok: int,
    w_tok: int,
    device: Any,
) -> Any:
    """Move a ``[B, H, W, C]`` slice onto ``device``, convert to BT.601 float32 luma, and pad."""
    torch = _try_import_torch()
    assert torch is not None
    if not _is_torch_tensor(raw_sl):
        np = _import_numpy()
        src = torch.from_numpy(np.ascontiguousarray(raw_sl))
    else:
        src = raw_sl

    src_dev = getattr(src, "device", None)
    need_move = getattr(src_dev, "type", None) != device.type or (
        device.type == "cuda" and getattr(src_dev, "index", None) != device.index
    )
    if src.dtype == torch.float64 and need_move:
        # Downcast float64 -> float32 on host first to halve PCIe transfer volume.
        f32 = src.to(dtype=torch.float32).to(device=device)
        owned_contig = f32.is_contiguous()
    elif need_move:
        # Transfer native compact dtype (e.g. uint8/fp16/bf16) over PCIe, then cast on device.
        moved = src.to(device=device)
        if moved.dtype != torch.float32:
            f32 = moved.to(dtype=torch.float32)
            del moved
        else:
            f32 = moved
        owned_contig = f32.is_contiguous()
    elif src.dtype != torch.float32:
        f32 = src.to(dtype=torch.float32)
        owned_contig = f32.is_contiguous()
    else:
        f32 = src
        owned_contig = False

    luma = _scale_and_luma_torch(f32, scale_mode, owned_contig=owned_contig)
    del f32
    return _pad_luma_for_grid_torch(luma, h_tok, w_tok)


def _frame_to_padded_luma_torch(
    frames_thwc: Any,
    t_idx: int,
    scale_mode: str,
    h_tok: int,
    w_tok: int,
    device: Any,
) -> Any:
    """Convert one frame ``frames_thwc[t_idx]`` to padded float32 BT.601 luma ``[h_pad, w_pad]`` on ``device``."""
    return _transfer_slice_to_luma_pad_torch(
        frames_thwc[t_idx : t_idx + 1],
        scale_mode=scale_mode,
        h_tok=h_tok,
        w_tok=w_tok,
        device=device,
    ).squeeze(0)


def _frames_slice_to_padded_luma_torch(
    frames_thwc: Any,
    start: int,
    end: int,
    scale_mode: str,
    h_tok: int,
    w_tok: int,
    h_pad: int,
    w_pad: int,
    device: Any,
) -> Any:
    """Convert frames ``[start, end)`` in bounded RGB batches into ``[B, h_pad, w_pad]`` float32 luma."""
    torch = _try_import_torch()
    assert torch is not None
    b_len = end - start
    if b_len <= 0:
        return torch.empty((0, h_pad, w_pad), dtype=torch.float32, device=device)
    orig_h = int(frames_thwc.shape[1])
    orig_w = int(frames_thwc.shape[2])
    c_dim = int(frames_thwc.shape[3])
    per_frame_rgb_bytes = max(1, orig_h * orig_w * c_dim * 4)
    rgb_step = max(1, _RGB_BATCH_SCRATCH_BYTES // per_frame_rgb_bytes)
    if rgb_step >= b_len:
        return _transfer_slice_to_luma_pad_torch(
            frames_thwc[start:end],
            scale_mode=scale_mode,
            h_tok=h_tok,
            w_tok=w_tok,
            device=device,
        )
    out = torch.empty((b_len, h_pad, w_pad), dtype=torch.float32, device=device)
    for off in range(0, b_len, rgb_step):
        sub_end = min(b_len, off + rgb_step)
        sub_luma = _transfer_slice_to_luma_pad_torch(
            frames_thwc[start + off : start + sub_end],
            scale_mode=scale_mode,
            h_tok=h_tok,
            w_tok=w_tok,
            device=device,
        )
        out[off:sub_end] = sub_luma
        del sub_luma
    return out


def _dct_deadzone_energy_torch(
    residual_blocks: Any,
    deadzone: float,
    dct_c: Any,
) -> tuple[Any, Any]:
    """Pure IEEE FP32 broadcast-FMA 8x8 DCT/IDCT dead-zone energy (<=32 MiB micro-batch, zero TF32)."""
    torch = _try_import_torch()
    assert torch is not None
    b_len = int(residual_blocks.shape[0])
    mb_h = int(residual_blocks.shape[1])
    mb_w = int(residual_blocks.shape[2])
    total_mb = b_len * mb_h * mb_w
    device = residual_blocks.device

    # Zero-copy view on leading MB axis; permute+reshape only per bounded micro-batch (avoids full copy).
    mb_flat = residual_blocks.reshape(total_mb, 2, _DCT_SIZE, 2, _DCT_SIZE)
    ct = dct_c.transpose(0, 1).contiguous()
    c_left = dct_c.view(1, _DCT_SIZE, _DCT_SIZE, 1)
    c_right = dct_c.view(1, 1, _DCT_SIZE, _DCT_SIZE)
    ct_left = ct.view(1, _DCT_SIZE, _DCT_SIZE, 1)
    ct_right = ct.view(1, 1, _DCT_SIZE, _DCT_SIZE)
    zero_f = dct_c.new_zeros(())

    res_out = torch.empty((total_mb,), dtype=torch.float32, device=device)
    skip_out = torch.empty((total_mb,), dtype=torch.uint8, device=device)
    max_blocks_budget = _STREAM_SLICE_MAX_BYTES // (_DCT_SIZE * _DCT_SIZE * _DCT_SIZE * 4)
    dct_blocks = max(4, min(_DCT_MICRO_BATCH_BLOCKS, max_blocks_budget))
    mb_step = max(1, dct_blocks // 4)
    dz = float(deadzone)

    for mb0 in range(0, total_mb, mb_step):
        mb1 = min(total_mb, mb0 + mb_step)
        cur_mb = mb1 - mb0
        x = mb_flat[mb0:mb1].permute(0, 1, 3, 2, 4).reshape(cur_mb * 4, _DCT_SIZE, _DCT_SIZE)
        # Forward 2D orthonormal DCT: D = C @ B @ C^T via pure FP32 broadcast FMA.
        tmp = (c_left * x.unsqueeze(1)).sum(dim=2)
        del x
        coeff = (tmp.unsqueeze(2) * c_right).sum(dim=3)
        del tmp

        if dz > 0.0:
            kept = coeff.abs() > dz
            not_kept = ~kept
            coeff.masked_fill_(not_kept, 0.0)
            del not_kept
            any_coded = kept.reshape(cur_mb, 4, _DCT_SIZE, _DCT_SIZE).any(dim=(1, 2, 3))
            skip_chunk = (~any_coded).to(dtype=torch.uint8)
            del kept, any_coded
        else:
            skip_chunk = torch.zeros((cur_mb,), dtype=torch.uint8, device=device)

        # Inverse 2D orthonormal DCT: R = C^T @ Q @ C via pure FP32 broadcast FMA.
        tmp_i = (ct_left * coeff.unsqueeze(1)).sum(dim=2)
        del coeff
        recon = (tmp_i.unsqueeze(2) * ct_right).sum(dim=3)
        del tmp_i

        recon.abs_()
        res_chunk = recon.reshape(cur_mb, 4 * _DCT_SIZE * _DCT_SIZE).sum(dim=1, dtype=torch.float64).to(
            dtype=torch.float32
        )
        del recon
        res_out[mb0:mb1] = torch.where(skip_chunk == 0, res_chunk, zero_f)
        skip_out[mb0:mb1] = skip_chunk
        del res_chunk, skip_chunk

    return res_out.reshape(b_len, mb_h, mb_w), skip_out.reshape(b_len, mb_h, mb_w)


def _compute_intra_macroblock_signals_torch(frame: Any, deadzone: float, dct_c: Any) -> tuple[Any, Any]:
    """PyTorch 16x16 Intra DC/V/H/Planar minimum-SAD residual (<=4x frame scratch) + 8x8 DCT energy."""
    torch = _try_import_torch()
    assert torch is not None
    h, w = int(frame.shape[0]), int(frame.shape[1])
    mb_h = h // _MB_SIZE
    mb_w = w // _MB_SIZE
    device = frame.device
    blocks = frame.reshape(mb_h, _MB_SIZE, mb_w, _MB_SIZE).permute(0, 2, 1, 3)

    top_border = torch.empty((mb_h, mb_w, 1, _MB_SIZE), dtype=torch.float32, device=device)
    left_border = torch.empty((mb_h, mb_w, _MB_SIZE, 1), dtype=torch.float32, device=device)

    if mb_h > 1:
        top_border[1:, :, 0, :] = blocks[:-1, :, -1, :]
    top_border[0, :, 0, :] = blocks[0, :, 0, :].mean(dim=-1, keepdim=True)

    if mb_w > 1:
        left_border[:, 1:, :, 0] = blocks[:, :-1, :, -1]
    left_border[:, 0, :, 0] = blocks[:, 0, :, 0].mean(dim=-1, keepdim=True)

    top_mean = top_border.mean(dim=-1, keepdim=True)
    left_mean = left_border.mean(dim=-2, keepdim=True)
    dc_val = 0.5 * (top_mean + left_mean)
    if mb_h > 0:
        dc_val[0, :, :, :] = left_mean[0, :, :, :]
    if mb_w > 0:
        dc_val[:, 0, :, :] = top_mean[:, 0, :, :]
    dc_val[0, 0, :, :] = blocks[0, 0].mean()
    del top_mean, left_mean

    inf_val = 1e30

    # Evaluate DC -> V -> H -> Planar sequentially with strict '<' and in-place out=best_res
    # so only 1 candidate residual is live at a time (caps 2048x2048/2560x1440 well below 128 MiB).
    best_res = blocks - dc_val.expand_as(blocks)
    del dc_val
    best_sad = best_res.abs().sum(dim=(-2, -1))

    res_v = blocks - top_border.expand_as(blocks)
    sad_v = res_v.abs().sum(dim=(-2, -1))
    sad_v[0, :] = inf_val
    better = sad_v < best_sad
    best_sad = torch.where(better, sad_v, best_sad)
    torch.where(better.unsqueeze(-1).unsqueeze(-1), res_v, best_res, out=best_res)
    del res_v, sad_v, better

    res_h = blocks - left_border.expand_as(blocks)
    sad_h = res_h.abs().sum(dim=(-2, -1))
    sad_h[:, 0] = inf_val
    better = sad_h < best_sad
    best_sad = torch.where(better, sad_h, best_sad)
    torch.where(better.unsqueeze(-1).unsqueeze(-1), res_h, best_res, out=best_res)
    del res_h, sad_h, better

    # Build planar residual in-place: -(0.5 * (top + left)) + blocks == blocks - 0.5 * (top + left).
    res_p = top_border + left_border
    del top_border, left_border
    res_p.mul_(0.5).neg_().add_(blocks)
    sad_p = res_p.abs().sum(dim=(-2, -1))
    sad_p[0, :] = inf_val
    sad_p[:, 0] = inf_val
    better = sad_p < best_sad
    torch.where(better.unsqueeze(-1).unsqueeze(-1), res_p, best_res, out=best_res)
    del res_p, sad_p, best_sad, better

    res_sum_b, skip_b = _dct_deadzone_energy_torch(best_res.unsqueeze(0), deadzone, dct_c)
    del best_res
    return res_sum_b.squeeze(0), skip_b.squeeze(0)


def _diamond_refine_patch_torch(
    ref_full_pad_flat: Any,
    full_w_p: int,
    cur_blocks: Any,
    seed_dy: Any,
    seed_dx: Any,
    best_full_cost: Any,
    best_dy: Any,
    best_dx: Any,
    *,
    diamond: tuple[tuple[int, int], ...],
    base_y_f: Any,
    base_x_f: Any,
    scratch_budget_bytes: int = _DIAMOND_TILE_SCRATCH_BYTES,
    out_best_ref: Any = None,
) -> tuple[Any, Any, Any]:
    """Patch-gathered, equalized mb_h-tiled diamond refinement preserving strict-`<` order.

    When ``out_best_ref`` is provided (Small Diamond pass), the winning shifted 16x16 block is
    assembled directly from each tile's gathered patch in-place, eliminating the final full gather.
    """
    torch = _try_import_torch()
    assert torch is not None
    b_len = int(cur_blocks.shape[0])
    mb_h = int(cur_blocks.shape[1])
    mb_w = int(cur_blocks.shape[2])
    device = cur_blocks.device

    k_len = len(diamond)
    radius = max(max(abs(oy), abs(ox)) for oy, ox in diamond)
    patch_s = _MB_SIZE + 2 * radius
    patch_px = patch_s * patch_s

    gather_bytes_per_mb = 12 * patch_px
    stack_bytes_per_mb = 4 * patch_px + 4 * _MB_SIZE * _MB_SIZE * k_len
    row_bytes = max(1, b_len * mb_w * max(gather_bytes_per_mb, stack_bytes_per_mb))
    eff_budget = max(16 * 1024 * 1024, int(scratch_budget_bytes))
    max_tile = max(1, eff_budget // row_bytes)
    n_tiles = (mb_h + max_tile - 1) // max_tile
    mb_tile = (mb_h + n_tiles - 1) // n_tiles

    # If a degenerate 1-row wide strip still exceeds eff_budget, split diamond offsets into sub-batches.
    one_tile_patch_bytes = b_len * mb_tile * mb_w * 4 * patch_px
    one_cand_bytes = max(1, b_len * mb_tile * mb_w * 4 * _MB_SIZE * _MB_SIZE)
    k_step = max(1, min(k_len, max(1, (eff_budget - one_tile_patch_bytes) // one_cand_bytes)))

    p_range = torch.arange(patch_s, device=device, dtype=torch.int64)
    offs_patch_flat = (p_range[:, None] * full_w_p + p_range[None, :]).reshape(1, 1, 1, patch_px)
    oy_t = torch.tensor([o[0] for o in diamond], device=device, dtype=torch.int64)
    ox_t = torch.tensor([o[1] for o in diamond], device=device, dtype=torch.int64)

    for r0 in range(0, mb_h, mb_tile):
        r1 = min(mb_h, r0 + mb_tile)
        th = r1 - r0
        s_dy = seed_dy[:, r0:r1, :]
        s_dx = seed_dx[:, r0:r1, :]
        top_left = (base_y_f[:, r0:r1, :] + s_dy - radius) * full_w_p + (base_x_f + s_dx - radius)
        flat_idx = (top_left.unsqueeze(-1) + offs_patch_flat).reshape(b_len, th * mb_w * patch_px)
        del top_left
        patch = torch.gather(ref_full_pad_flat, 1, flat_idx).reshape(b_len, th, mb_w, patch_s, patch_s)
        del flat_idx

        cur_tile_u0 = cur_blocks[:, r0:r1, :].unsqueeze(0)
        for k0 in range(0, k_len, k_step):
            k1 = min(k_len, k0 + k_step)
            sub_k = k1 - k0
            sub_offs = diamond[k0:k1]
            cands = torch.stack(
                [
                    patch[..., radius + oy : radius + oy + _MB_SIZE, radius + ox : radius + ox + _MB_SIZE]
                    for oy, ox in sub_offs
                ],
                dim=0,
            )
            cands.sub_(cur_tile_u0).abs_()
            sad = cands.reshape(sub_k, b_len, th, mb_w, _MB_SIZE * _MB_SIZE).sum(dim=-1)
            del cands

            sub_oy = oy_t[k0:k1]
            sub_ox = ox_t[k0:k1]
            dy_c = s_dy.unsqueeze(0) + sub_oy.view(sub_k, 1, 1, 1)
            dx_c = s_dx.unsqueeze(0) + sub_ox.view(sub_k, 1, 1, 1)
            mv_bias = (dy_c * dy_c + dx_c * dx_c).to(dtype=torch.float32).mul_(1e-3)
            del dy_c, dx_c
            cost = sad.add_(mv_bias)
            del mv_bias
            tile_min_cost, tile_min_idx = cost.min(dim=0)
            del cost, sad

            cur_best = best_full_cost[:, r0:r1, :]
            better = tile_min_cost < cur_best
            best_full_cost[:, r0:r1, :] = torch.where(better, tile_min_cost, cur_best)
            best_dy[:, r0:r1, :] = torch.where(better, s_dy + sub_oy[tile_min_idx], best_dy[:, r0:r1, :])
            best_dx[:, r0:r1, :] = torch.where(better, s_dx + sub_ox[tile_min_idx], best_dx[:, r0:r1, :])
            del tile_min_cost, tile_min_idx, better

        if out_best_ref is not None:
            rel_y = best_dy[:, r0:r1, :] - s_dy
            rel_x = best_dx[:, r0:r1, :] - s_dx
            tile_ref = out_best_ref[:, r0:r1, :]
            tile_ref.copy_(patch[..., radius : radius + _MB_SIZE, radius : radius + _MB_SIZE])
            for oy, ox in diamond:
                if oy == 0 and ox == 0:
                    continue
                sel = (rel_y == oy) & (rel_x == ox)
                torch.where(
                    sel.unsqueeze(-1).unsqueeze(-1),
                    patch[..., radius + oy : radius + oy + _MB_SIZE, radius + ox : radius + ox + _MB_SIZE],
                    tile_ref,
                    out=tile_ref,
                )
            del rel_y, rel_x

        del patch, cur_tile_u0

    return best_full_cost, best_dy, best_dx


def _compute_inter_macroblock_signals_torch(
    cur_batch: Any,
    ref_batch: Any,
    *,
    skip_sad: float,
    intra_deadzone: float,
    dct_c: Any,
) -> tuple[Any, Any, Any]:
    """Batched PyTorch P-frame zero-MV SKIP + 71-point motion search + 8x8 DCT residual energy."""
    torch = _try_import_torch()
    assert torch is not None
    import torch.nn.functional as F  # noqa: PLC0415

    b_len, h, w = (int(cur_batch.shape[0]), int(cur_batch.shape[1]), int(cur_batch.shape[2]))
    mb_h = h // _MB_SIZE
    mb_w = w // _MB_SIZE
    device = cur_batch.device

    cur_blocks = cur_batch.reshape(b_len, mb_h, _MB_SIZE, mb_w, _MB_SIZE).permute(0, 1, 3, 2, 4)
    ref_blocks0 = ref_batch.reshape(b_len, mb_h, _MB_SIZE, mb_w, _MB_SIZE).permute(0, 1, 3, 2, 4)

    diff0 = cur_blocks - ref_blocks0
    diff0.abs_()
    sad0 = diff0.reshape(b_len, mb_h, mb_w, _MB_SIZE * _MB_SIZE).sum(dim=-1, dtype=torch.float64).to(
        dtype=torch.float32
    )
    del diff0, ref_blocks0
    mad0 = sad0 / float(_MB_PIXELS)
    zero_skip = mad0 <= float(skip_sad)

    if bool(zero_skip.all().item()):
        zeros_f = torch.zeros((b_len, mb_h, mb_w), dtype=torch.float32, device=device)
        ones_u8 = torch.ones((b_len, mb_h, mb_w), dtype=torch.uint8, device=device)
        return zeros_f, zeros_f.clone(), ones_u8

    # Stage 1: 2x avg_pool2d coarse 49-point search folded into 7 zero-copy unfold row batches.
    half_h = h // 2
    half_w = w // 2
    half_bs = _MB_SIZE // 2
    cur_half = F.avg_pool2d(cur_batch.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    cur_half_blocks = cur_half.reshape(b_len, mb_h, half_bs, mb_w, half_bs).permute(0, 1, 3, 2, 4).contiguous()
    del cur_half
    ref_half = F.avg_pool2d(ref_batch.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)

    pad_half = max(abs(o) for o in _COARSE_OFFSETS_HALF) + 2
    ref_half_pad = (
        F.pad(ref_half.unsqueeze(1), (pad_half, pad_half, pad_half, pad_half), mode="replicate")
        .squeeze(1)
        .contiguous()
    )
    del ref_half
    half_w_p = int(ref_half_pad.shape[2])

    best_cost = torch.full((b_len, mb_h, mb_w), 1e30, dtype=torch.float32, device=device)
    best_dy_h = torch.zeros((b_len, mb_h, mb_w), dtype=torch.int64, device=device)
    best_dx_h = torch.zeros((b_len, mb_h, mb_w), dtype=torch.int64, device=device)

    n_sx = len(_COARSE_OFFSETS_HALF)
    sx_min = _COARSE_OFFSETS_HALF[0]
    sx_max = _COARSE_OFFSETS_HALF[-1]
    sx_step = _COARSE_OFFSETS_HALF[1] - _COARSE_OFFSETS_HALF[0]
    coarse_t = torch.tensor(_COARSE_OFFSETS_HALF, device=device, dtype=torch.int64)
    coarse_mv_bias = torch.tensor(
        [[float(1e-3 * (sy * sy + sx * sx)) for sx in _COARSE_OFFSETS_HALF] for sy in _COARSE_OFFSETS_HALF],
        device=device,
        dtype=torch.float32,
    )

    for sy_i, sy in enumerate(_COARSE_OFFSETS_HALF):
        y0 = pad_half + sy
        y1 = y0 + half_h
        row_cands = (
            ref_half_pad[:, y0:y1, pad_half + sx_min : pad_half + sx_max + half_w]
            .unfold(2, half_w, sx_step)
            .unflatten(1, (mb_h, half_bs))
            .unflatten(4, (mb_w, half_bs))
            .permute(3, 0, 1, 4, 2, 5)
        )
        diff_row = row_cands - cur_half_blocks.unsqueeze(0)
        del row_cands
        diff_row.abs_()
        sad_row = diff_row.reshape(n_sx, b_len, mb_h, mb_w, half_bs * half_bs).sum(dim=-1)
        del diff_row
        cost_row = sad_row.add_(coarse_mv_bias[sy_i].view(n_sx, 1, 1, 1))
        row_min_cost, row_min_idx = cost_row.min(dim=0)
        del cost_row, sad_row
        better = row_min_cost < best_cost
        best_cost = torch.where(better, row_min_cost, best_cost)
        best_dy_h = torch.where(better, coarse_t[sy_i], best_dy_h)
        best_dx_h = torch.where(better, coarse_t[row_min_idx], best_dx_h)
        del row_min_cost, row_min_idx, better

    # Stage 2: Half-resolution 8-neighbor refinement in 1 10x10 patch gather + batched SAD pass.
    ref_half_pad_flat = ref_half_pad.reshape(b_len, -1)
    base_y_h = (torch.arange(mb_h, device=device, dtype=torch.int64) * half_bs + pad_half).view(1, mb_h, 1)
    base_x_h = (torch.arange(mb_w, device=device, dtype=torch.int64) * half_bs + pad_half).view(1, 1, mb_w)
    half_patch_s = half_bs + 2
    half_patch_px = half_patch_s * half_patch_s
    p_h = torch.arange(half_patch_s, device=device, dtype=torch.int64)
    offs_half_patch = (p_h[:, None] * half_w_p + p_h[None, :]).reshape(1, 1, 1, half_patch_px)

    base_dy_h = best_dy_h.clone()
    base_dx_h = best_dx_h.clone()
    top_left_h = (base_y_h + base_dy_h - 1) * half_w_p + (base_x_h + base_dx_h - 1)
    flat_idx_h = (top_left_h.unsqueeze(-1) + offs_half_patch).reshape(b_len, mb_h * mb_w * half_patch_px)
    del top_left_h
    patch10 = torch.gather(ref_half_pad_flat, 1, flat_idx_h).reshape(b_len, mb_h, mb_w, half_patch_s, half_patch_s)
    del flat_idx_h, ref_half_pad_flat, ref_half_pad

    n_href = len(_HALF_REFINE_NONZERO)
    cands_h = torch.stack(
        [patch10[..., 1 + oy : 1 + oy + half_bs, 1 + ox : 1 + ox + half_bs] for oy, ox in _HALF_REFINE_NONZERO],
        dim=0,
    )
    del patch10
    cands_h.sub_(cur_half_blocks.unsqueeze(0)).abs_()
    del cur_half_blocks
    sad_h = cands_h.reshape(n_href, b_len, mb_h, mb_w, half_bs * half_bs).sum(dim=-1)
    del cands_h

    oy_h_t = torch.tensor([o[0] for o in _HALF_REFINE_NONZERO], device=device, dtype=torch.int64)
    ox_h_t = torch.tensor([o[1] for o in _HALF_REFINE_NONZERO], device=device, dtype=torch.int64)
    dy_h_c = base_dy_h.unsqueeze(0) + oy_h_t.view(n_href, 1, 1, 1)
    dx_h_c = base_dx_h.unsqueeze(0) + ox_h_t.view(n_href, 1, 1, 1)
    mv_bias_h = (dy_h_c * dy_h_c + dx_h_c * dx_h_c).to(dtype=torch.float32).mul_(1e-3)
    del dy_h_c, dx_h_c
    cost_h = sad_h.add_(mv_bias_h)
    del mv_bias_h
    min_cost_h, min_idx_h = cost_h.min(dim=0)
    del cost_h, sad_h
    better_h = min_cost_h < best_cost
    best_dy_h = torch.where(better_h, base_dy_h + oy_h_t[min_idx_h], best_dy_h)
    best_dx_h = torch.where(better_h, base_dx_h + ox_h_t[min_idx_h], best_dx_h)
    del base_dy_h, base_dx_h, best_cost, min_cost_h, min_idx_h, better_h

    # Stage 3: Full-resolution 9+5 diamond refinement via bounded patch-gather tiles.
    pad_full = (pad_half + 1) * 2 + 4
    ref_full_pad = (
        F.pad(ref_batch.unsqueeze(1), (pad_full, pad_full, pad_full, pad_full), mode="replicate")
        .squeeze(1)
        .contiguous()
    )
    full_w_p = int(ref_full_pad.shape[2])
    ref_full_pad_flat = ref_full_pad.reshape(b_len, -1)
    del ref_full_pad

    base_y_f = (torch.arange(mb_h, device=device, dtype=torch.int64) * _MB_SIZE + pad_full).view(1, mb_h, 1)
    base_x_f = (torch.arange(mb_w, device=device, dtype=torch.int64) * _MB_SIZE + pad_full).view(1, 1, mb_w)

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    del best_dy_h, best_dx_h
    best_full_cost = torch.full((b_len, mb_h, mb_w), 1e30, dtype=torch.float32, device=device)

    # Stage 3a: Large diamond (radius 2, 20x20 patch tiles).
    seed_dy = best_dy.clone()
    seed_dx = best_dx.clone()
    best_full_cost, best_dy, best_dx = _diamond_refine_patch_torch(
        ref_full_pad_flat,
        full_w_p,
        cur_blocks,
        seed_dy,
        seed_dx,
        best_full_cost,
        best_dy,
        best_dx,
        diamond=_DIAMOND_LARGE,
        base_y_f=base_y_f,
        base_x_f=base_x_f,
    )
    del seed_dy, seed_dx

    # Stage 3b: Small diamond (radius 1, 18x18 patch tiles) + direct in-tile best_ref assembly (no final gather!).
    best_ref = torch.empty((b_len, mb_h, mb_w, _MB_SIZE, _MB_SIZE), dtype=torch.float32, device=device)
    best_ref_bytes = b_len * mb_h * mb_w * _MB_SIZE * _MB_SIZE * 4
    seed_dy = best_dy.clone()
    seed_dx = best_dx.clone()
    best_full_cost, best_dy, best_dx = _diamond_refine_patch_torch(
        ref_full_pad_flat,
        full_w_p,
        cur_blocks,
        seed_dy,
        seed_dx,
        best_full_cost,
        best_dy,
        best_dx,
        diamond=_DIAMOND_SMALL,
        base_y_f=base_y_f,
        base_x_f=base_x_f,
        scratch_budget_bytes=max(16 * 1024 * 1024, _DIAMOND_TILE_SCRATCH_BYTES - best_ref_bytes),
        out_best_ref=best_ref,
    )
    del seed_dy, seed_dx, ref_full_pad_flat, base_y_f, base_x_f

    zero_i = torch.zeros((), dtype=torch.int64, device=device)
    zero_f = dct_c.new_zeros(())
    zero_mask = (sad0 <= best_full_cost) | zero_skip
    best_dy = torch.where(zero_mask, zero_i, best_dy)
    best_dx = torch.where(zero_mask, zero_i, best_dx)
    ref_blocks0 = ref_batch.reshape(b_len, mb_h, _MB_SIZE, mb_w, _MB_SIZE).permute(0, 1, 3, 2, 4)
    torch.where(zero_mask.unsqueeze(-1).unsqueeze(-1), ref_blocks0, best_ref, out=best_ref)
    del best_full_cost, zero_mask, ref_blocks0

    # In-place (-best_ref) + cur_blocks is bit-identical to cur_blocks - best_ref and saves 1 full chunk.
    best_ref.neg_().add_(cur_blocks)
    res_sum, dct_skip = _dct_deadzone_energy_torch(best_ref, intra_deadzone, dct_c)
    del best_ref

    motion_sq = best_dy.to(dtype=torch.float32).pow(2) + best_dx.to(dtype=torch.float32).pow(2)
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).to(dtype=torch.uint8)
    motion_sq = torch.where(skip == 0, motion_sq, zero_f)
    res_sum = torch.where(skip == 0, res_sum, zero_f)
    return motion_sq, res_sum, skip


def _compute_signals_torch(
    frames_thwc: Any,
    *,
    scale_mode: str,
    h_tok: int,
    w_tok: int,
    is_video: bool,
    config: ConditionSelectConfig,
    device: Any,
    b_chunk: int,
) -> tuple[Any, Any, Any] | None:
    """Chunked streaming PyTorch signal estimator with OOM auto-halve/CPU fallback and empty_cache."""
    torch = _try_import_torch()
    assert torch is not None
    np = _import_numpy()

    t_len = int(frames_thwc.shape[0])
    orig_h = int(frames_thwc.shape[1])
    orig_w = int(frames_thwc.shape[2])
    h_pad, w_pad, _, _ = _compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
    mb_h = h_pad // _MB_SIZE
    mb_w = w_pad // _MB_SIZE

    motion_sq_cpu = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    res_sum_cpu = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    skip_cpu = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

    cuda_used = getattr(device, "type", "cpu") == "cuda"
    dct_c: Any = None
    prev_luma_pad: Any = None
    r0: Any = None
    s0: Any = None
    all_luma: Any = None
    cur_batch: Any = None
    ref_batch: Any = None
    mt: Any = None
    rt: Any = None
    st: Any = None
    next_prev: Any = None

    try:
        with torch.inference_mode():
            dct_c = torch.from_numpy(_dct8_matrix()).to(device=device, dtype=torch.float32)
            intra_dz = float(config.video_intra_deadzone if is_video else config.image_deadzone)
            prev_luma_pad = _frame_to_padded_luma_torch(frames_thwc, 0, scale_mode, h_tok, w_tok, device)
            r0, s0 = _compute_intra_macroblock_signals_torch(prev_luma_pad, intra_dz, dct_c)
            res_sum_cpu[0] = r0.to("cpu").numpy()
            skip_cpu[0] = s0.to("cpu").numpy()
            r0 = s0 = None

            if is_video and t_len > 1:
                pos = 1
                cur_b_limit = max(1, int(b_chunk))
                skip_sad_val = float(config.skip_sad)
                video_dz_val = float(config.video_intra_deadzone)
                while pos < t_len:
                    cur_b = min(cur_b_limit, t_len - pos)
                    all_luma = cur_batch = ref_batch = mt = rt = st = next_prev = None
                    oom_hit = False
                    try:
                        cur_batch = _frames_slice_to_padded_luma_torch(
                            frames_thwc,
                            pos,
                            pos + cur_b,
                            scale_mode,
                            h_tok,
                            w_tok,
                            h_pad,
                            w_pad,
                            device,
                        )
                        if cur_b == 1:
                            ref_batch = prev_luma_pad.unsqueeze(0)
                        else:
                            # Share one [cur_b + 1, H, W] buffer across cur_batch & ref_batch views,
                            # releasing the standalone cur_batch copy before inter search.
                            all_luma = torch.cat([prev_luma_pad.unsqueeze(0), cur_batch], dim=0)
                            cur_batch = all_luma[1:]
                            ref_batch = all_luma[:-1]
                        mt, rt, st = _compute_inter_macroblock_signals_torch(
                            cur_batch,
                            ref_batch,
                            skip_sad=skip_sad_val,
                            intra_deadzone=video_dz_val,
                            dct_c=dct_c,
                        )
                        motion_sq_cpu[pos : pos + cur_b] = mt.to("cpu").numpy()
                        res_sum_cpu[pos : pos + cur_b] = rt.to("cpu").numpy()
                        skip_cpu[pos : pos + cur_b] = st.to("cpu").numpy()
                        next_prev = cur_batch[-1].clone()
                        all_luma = cur_batch = ref_batch = mt = rt = st = None
                        prev_luma_pad = next_prev
                        next_prev = None
                        pos += cur_b
                    except RuntimeError as exc:
                        if not _is_cuda_oom_error(exc):
                            raise
                        oom_hit = True
                    if oom_hit:
                        all_luma = cur_batch = ref_batch = mt = rt = st = next_prev = None
                        if cuda_used:
                            torch.cuda.empty_cache()
                        if cur_b_limit > 1:
                            cur_b_limit = max(1, cur_b_limit // 2)
                            continue
                        return None
    except RuntimeError as exc:
        if _is_cuda_oom_error(exc):
            return None
        raise
    finally:
        dct_c = prev_luma_pad = r0 = s0 = all_luma = cur_batch = ref_batch = mt = rt = st = next_prev = None
        _release_cuda_cache_if_needed(cuda_used)

    return motion_sq_cpu, res_sum_cpu, skip_cpu


def _frames_to_padded_luma_cpu(
    frames_thwc: Any,
    *,
    scale_mode: str,
    h_tok: int,
    w_tok: int,
) -> Any:
    """Stream ``[T, H, W, C]`` frames (tensor or ndarray) into padded float32 CPU luma without full RGB copies."""
    np = _import_numpy()
    t_len = int(frames_thwc.shape[0])
    orig_h = int(frames_thwc.shape[1])
    orig_w = int(frames_thwc.shape[2])
    h_pad, w_pad, pad_h, pad_w = _compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
    is_tensor = _is_torch_tensor(frames_thwc)
    torch = _try_import_torch() if is_tensor else None
    src_cuda = is_tensor and _tensor_is_cuda(frames_thwc)

    luma_pad = np.empty((t_len, h_pad, w_pad), dtype=np.float32)
    fr: Any = None
    try:
        for t_idx in range(t_len):
            if is_tensor and torch is not None:
                with torch.inference_mode():
                    fr = frames_thwc[t_idx]
                    if _tensor_is_cuda(fr) or getattr(getattr(fr, "device", None), "type", "cpu") != "cpu":
                        fr = fr.to("cpu")
                    luma_f = _frame_f32_to_luma_torch(fr.to(dtype=torch.float32), scale_mode).contiguous().numpy()
                    fr = None
            else:
                luma_f = _np_frame_to_luma(frames_thwc[t_idx], scale_mode)
            luma_pad[t_idx] = _pad_luma_np(luma_f, pad_h, pad_w)
    finally:
        fr = None
        _release_cuda_cache_if_needed(src_cuda)
    return luma_pad


def _build_frame_groups(
    num_frames: int,
    t_tok: int,
    temporal_grid: tuple[int, int | None] | None,
) -> list[list[int]]:
    """Map pixel frame indices ``0..num_frames-1`` into ``t_tok`` temporal token groups."""
    if t_tok <= 0 or num_frames <= 0:
        raise ValueError(f"num_frames ({num_frames}) and t_tok ({t_tok}) must be positive")
    if temporal_grid is not None:
        stride, clip_len = temporal_grid
        if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
            raise ValueError(f"temporal_grid stride must be positive int, got {stride!r}")
        if clip_len is not None and (isinstance(clip_len, bool) or not isinstance(clip_len, int) or clip_len <= 0):
            raise ValueError(f"temporal_grid clip_len must be positive int or None, got {clip_len!r}")
        groups: list[list[int]] = []
        pos = 0
        while pos < num_frames:
            clip_end = min(num_frames, pos + clip_len) if clip_len is not None else num_frames
            groups.append([pos])
            cur = pos + 1
            while cur < clip_end:
                nxt = min(clip_end, cur + stride)
                groups.append(list(range(cur, nxt)))
                cur = nxt
            pos = clip_end
        if len(groups) == t_tok:
            return groups
        # When VAE clip padding/token-drop yields a different latent temporal count
        # (e.g. 17f->2, 25f->7, 49f->12), fall through to deterministic proportional mapping.

    if t_tok == 1:
        return [list(range(num_frames))]
    if num_frames == t_tok:
        return [[t] for t in range(num_frames)]
    if num_frames == 1 + 4 * (t_tok - 1):
        out = [[0]]
        for k in range(t_tok - 1):
            start = 1 + 4 * k
            out.append(list(range(start, start + 4)))
        return out
    # General proportional partitioning ensuring every group is non-empty.
    if num_frames < t_tok:
        return [[min(num_frames - 1, (i * num_frames) // t_tok)] for i in range(t_tok)]
    out_gen: list[list[int]] = []
    for i in range(t_tok):
        s = (i * num_frames) // t_tok
        e = ((i + 1) * num_frames) // t_tok
        out_gen.append(list(range(s, max(s + 1, e))))
    return out_gen


def _aggregate_macroblocks_to_tokens(
    motion_sq: Any,
    res_sum: Any,
    skip: Any,
    *,
    orig_grid: tuple[int, int, int],
    frame_groups: Sequence[Sequence[int]],
) -> tuple[Any, Any]:
    """Aggregate ``[T, mb_h, mb_w]`` macroblock signals into ``[T_tok, H_tok, W_tok]`` token ``(M, R)``."""
    np = _import_numpy()
    t_tok, h_tok, w_tok = orig_grid
    _, mb_h, mb_w = motion_sq.shape

    coded = (skip == 0).astype(np.float32)
    m_coded = motion_sq * coded
    r_coded = res_sum * coded

    # Spatial reduction: fast vectorized path for exact 2x2 or 1x1 macroblock-per-token grids.
    if mb_h == 2 * h_tok and mb_w == 2 * w_tok:
        m_sp = m_coded.reshape(motion_sq.shape[0], h_tok, 2, w_tok, 2).max(axis=(2, 4))
        r_sp = r_coded.reshape(res_sum.shape[0], h_tok, 2, w_tok, 2).sum(axis=(2, 4)) / np.float32(
            4.0 * _MB_PIXELS
        )
    elif mb_h == h_tok and mb_w == w_tok:
        m_sp = m_coded
        r_sp = r_coded / np.float32(_MB_PIXELS)
    else:
        t_len = int(motion_sq.shape[0])
        m_sp = np.zeros((t_len, h_tok, w_tok), dtype=np.float32)
        r_sp = np.zeros((t_len, h_tok, w_tok), dtype=np.float32)
        for ty in range(h_tok):
            y0 = (ty * mb_h) // h_tok
            y1 = max(y0 + 1, ((ty + 1) * mb_h) // h_tok)
            for tx in range(w_tok):
                x0 = (tx * mb_w) // w_tok
                x1 = max(x0 + 1, ((tx + 1) * mb_w) // w_tok)
                area_px = float((y1 - y0) * (x1 - x0)) * _MB_PIXELS
                m_sp[:, ty, tx] = m_coded[:, y0:y1, x0:x1].max(axis=(1, 2))
                r_sp[:, ty, tx] = r_coded[:, y0:y1, x0:x1].sum(axis=(1, 2)) / np.float32(area_px)

    tok_m = np.zeros((t_tok, h_tok, w_tok), dtype=np.float32)
    tok_r = np.zeros((t_tok, h_tok, w_tok), dtype=np.float32)
    for g_idx, f_idxs in enumerate(frame_groups):
        idx_arr = list(f_idxs)
        tok_m[g_idx] = np.sqrt(np.maximum(0.0, m_sp[idx_arr].max(axis=0)))
        tok_r[g_idx] = r_sp[idx_arr].max(axis=0)
    return tok_m, tok_r


def _percentile_ranks(values_1d: Any) -> Any:
    """Compute deterministic mid-rank percentiles in ``[0.0, 1.0]`` for a 1D float array."""
    np = _import_numpy()
    n = int(values_1d.shape[0])
    if n <= 1:
        return np.ones((n,), dtype=np.float64) if n == 1 else np.zeros((0,), dtype=np.float64)
    if float(values_1d.max()) == float(values_1d.min()):
        return np.zeros((n,), dtype=np.float64)
    order = np.argsort(values_1d, kind="mergesort")
    sorted_v = values_1d[order]
    ranks = np.empty((n,), dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks / float(n - 1)


def _select_keep_mask_1d(
    m_flat: Any,
    r_flat: Any,
    *,
    tau_m: float,
    tau_r: float,
    config: ConditionSelectConfig,
) -> Any:
    """Apply threshold / priority / hybrid token selection with deterministic tie-breaking."""
    np = _import_numpy()
    n = int(r_flat.shape[0])
    min_keep = min(n, int(config.min_keep_tokens))
    idx = np.arange(n, dtype=np.int64)

    keep_thresh = (m_flat >= float(tau_m)) | (r_flat > float(tau_r))
    if int(keep_thresh.sum()) < min_keep:
        # Deterministic top-up by (-R, -M, index).
        thresh_order = np.lexsort((idx, -m_flat.astype(np.float64), -r_flat.astype(np.float64)))
        keep_thresh = keep_thresh.copy()
        for pos in thresh_order:
            if not keep_thresh[pos]:
                keep_thresh[pos] = True
                if int(keep_thresh.sum()) >= min_keep:
                    break

    if config.mode == "threshold":
        return keep_thresh

    # Priority score E_i = rank(R_i) * (1 + lambda * rank(M_i)), with pure-motion tie-break.
    r_bar = _percentile_ranks(r_flat.astype(np.float64))
    m_bar = _percentile_ranks(m_flat.astype(np.float64))
    score = r_bar * (1.0 + float(config.priority_lambda) * m_bar) + 1e-6 * m_bar

    eff_drop = config.effective_drop_ratio
    if eff_drop is None:
        eff_drop = _DEFAULT_PRIORITY_DROP_RATIO
    target_k = max(min_keep, min(n, int(round((1.0 - eff_drop) * n))))

    # Deterministic tie-break: (-E, -R, -M, index).
    order = np.lexsort((idx, -m_flat.astype(np.float64), -r_flat.astype(np.float64), -score))
    keep_prio = np.zeros((n,), dtype=bool)
    keep_prio[order[:target_k]] = True

    if config.mode == "priority":
        return keep_prio

    # Hybrid ("max" drop): prefer whichever branch keeps fewer tokens (both satisfy >= min_keep).
    if int(keep_thresh.sum()) <= target_k:
        return keep_thresh
    return keep_prio


def _validate_orig_grid(orig_grid: Any) -> tuple[int, int, int]:
    if not isinstance(orig_grid, tuple | list) or len(orig_grid) != 3:
        raise ValueError(f"orig_grid must be (T_tok, H_tok, W_tok), got {orig_grid!r}")
    t_tok, h_tok, w_tok = (int(orig_grid[0]), int(orig_grid[1]), int(orig_grid[2]))
    if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
        raise ValueError(f"orig_grid entries must be positive, got {orig_grid!r}")
    if t_tok * h_tok * w_tok > MAX_COND_KEEP_TOKENS:
        raise ValueError(
            f"orig_grid token count ({t_tok * h_tok * w_tok}) exceeds MAX_COND_KEEP_TOKENS"
        )
    return t_tok, h_tok, w_tok


class NativeMacroblockProvider:
    """Clean-room 16x16 macroblock + 8x8 DCT + coarse-to-fine motion condition mask provider.

    Supports bounded (<=128 MiB) PyTorch GPU batch execution, multi-threaded optimized CPU fallback,
    unified <=32 MiB bounded content-digest LRU caching, and zero-overhead bypass when disabled.
    """

    name: str = "native_mb"
    algo_version: int = NATIVE_MB_ALGO_VERSION

    def _compute_signals(
        self,
        luma_padded: Any,
        *,
        is_video: bool,
        config: ConditionSelectConfig,
    ) -> tuple[Any, Any, Any]:
        np = _import_numpy()
        t_len, h_pad, w_pad = luma_padded.shape
        mb_h = h_pad // _MB_SIZE
        mb_w = w_pad // _MB_SIZE

        motion_sq = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
        res_sum = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
        skip = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

        intra_dz = float(config.video_intra_deadzone if is_video else config.image_deadzone)
        r0, s0 = _compute_intra_macroblock_signals(luma_padded[0], intra_dz)
        res_sum[0] = r0
        skip[0] = s0

        if is_video and t_len > 1:
            skip_sad_val = float(config.skip_sad)
            video_dz_val = float(config.video_intra_deadzone)
            workers = min(_CPU_MAX_WORKERS, os.cpu_count() or 1, t_len - 1)
            if workers <= 1:
                for t in range(1, t_len):
                    mt, rt, st = _compute_inter_macroblock_signals(
                        luma_padded[t],
                        luma_padded[t - 1],
                        skip_sad=skip_sad_val,
                        intra_deadzone=video_dz_val,
                    )
                    motion_sq[t] = mt
                    res_sum[t] = rt
                    skip[t] = st
            else:

                def _run_inter(t_idx: int) -> tuple[int, Any, Any, Any]:
                    mt, rt, st = _compute_inter_macroblock_signals(
                        luma_padded[t_idx],
                        luma_padded[t_idx - 1],
                        skip_sad=skip_sad_val,
                        intra_deadzone=video_dz_val,
                    )
                    return t_idx, mt, rt, st

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for t_idx, mt, rt, st in pool.map(_run_inter, range(1, t_len)):
                        motion_sq[t_idx] = mt
                        res_sum[t_idx] = rt
                        skip[t_idx] = st
        return motion_sq, res_sum, skip

    def _compute_token_scores_np(
        self,
        pixels: Any,
        *,
        orig_grid: tuple[int, int, int],
        config: ConditionSelectConfig,
        is_video: bool,
        temporal_grid: tuple[int, int | None] | None,
    ) -> tuple[Any, Any, int, int]:
        t_tok, h_tok, w_tok = orig_grid
        is_tensor = _is_torch_tensor(pixels)
        if is_tensor:
            frames_thwc, orig_h, orig_w = _normalize_tensor_thwc(pixels, is_video=is_video)
        else:
            frames_thwc, orig_h, orig_w = _normalize_np_thwc(pixels, is_video=is_video)

        t_len = int(frames_thwc.shape[0])
        h_pad, w_pad, _, _ = _compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
        gpu_device, b_chunk = _select_gpu_execution(t_len, h_pad, w_pad, frames_thwc)
        backend_tag = "cuda" if gpu_device is not None else "cpu"

        norm_tgrid = tuple(temporal_grid) if isinstance(temporal_grid, list | tuple) else temporal_grid
        intra_dz = float(config.video_intra_deadzone if is_video else config.image_deadzone)
        video_dz = float(config.video_intra_deadzone) if is_video else 0.0
        skip_sad_val = float(config.skip_sad) if is_video else 0.0
        digest = _compute_pixels_content_digest(frames_thwc)

        cache_key = (
            NATIVE_MB_ALGO_VERSION,
            digest,
            (t_tok, h_tok, w_tok),
            bool(is_video),
            norm_tgrid,
            intra_dz,
            video_dz,
            skip_sad_val,
            backend_tag,
            id(_compute_intra_macroblock_signals),
            id(_compute_inter_macroblock_signals),
        )
        with _NATIVE_MB_CACHE_LOCK:
            cached = _NATIVE_MB_SCORE_CACHE.get(cache_key)
            if cached is not None:
                _NATIVE_MB_SCORE_CACHE.move_to_end(cache_key)
                c_m, c_r, c_h, c_w = cached
                return c_m.copy(), c_r.copy(), c_h, c_w

        scale_mode = _scan_scale_mode_torch(frames_thwc) if is_tensor else _scan_scale_mode_np(frames_thwc)

        signals: tuple[Any, Any, Any] | None = None
        if gpu_device is not None:
            signals = _compute_signals_torch(
                frames_thwc,
                scale_mode=scale_mode,
                h_tok=h_tok,
                w_tok=w_tok,
                is_video=is_video,
                config=config,
                device=gpu_device,
                b_chunk=b_chunk,
            )

        if signals is None:
            luma_pad = _frames_to_padded_luma_cpu(
                frames_thwc,
                scale_mode=scale_mode,
                h_tok=h_tok,
                w_tok=w_tok,
            )
            signals = self._compute_signals(luma_pad, is_video=is_video, config=config)

        motion_sq, res_sum, skip = signals
        groups = _build_frame_groups(t_len, t_tok, norm_tgrid)
        tok_m, tok_r = _aggregate_macroblocks_to_tokens(
            motion_sq,
            res_sum,
            skip,
            orig_grid=(t_tok, h_tok, w_tok),
            frame_groups=groups,
        )

        with _NATIVE_MB_CACHE_LOCK:
            _NATIVE_MB_SCORE_CACHE[cache_key] = (tok_m.copy(), tok_r.copy(), orig_h, orig_w)
            _NATIVE_MB_SCORE_CACHE.move_to_end(cache_key)
            while len(_NATIVE_MB_SCORE_CACHE) > _LRU_MAX_ENTRIES:
                _NATIVE_MB_SCORE_CACHE.popitem(last=False)

        return tok_m.copy(), tok_r.copy(), orig_h, orig_w

    def compute_token_scores(
        self,
        pixels: Any,
        orig_grid: tuple[int, int, int],
        *,
        config: ConditionSelectConfig | None = None,
        is_video: bool | None = None,
        temporal_grid: tuple[int, int | None] | None = None,
    ) -> tuple[Any, Any, tuple[int, int]]:
        """Return cloned ``(motion_mag, res_energy, (orig_h, orig_w))`` token scores for ``orig_grid``."""
        t_tok, h_tok, w_tok = _validate_orig_grid(orig_grid)
        eff_cfg = config if config is not None else ConditionSelectConfig(enabled=True)
        if not eff_cfg.enabled:
            torch = _try_import_torch()
            if torch is not None:
                return (
                    torch.zeros((t_tok, h_tok, w_tok), dtype=torch.float32),
                    torch.zeros((t_tok, h_tok, w_tok), dtype=torch.float32),
                    (0, 0),
                )
            np = _import_numpy()
            return (
                np.zeros((t_tok, h_tok, w_tok), dtype=np.float32),
                np.zeros((t_tok, h_tok, w_tok), dtype=np.float32),
                (0, 0),
            )
        eff_is_video = (t_tok > 1) if is_video is None else bool(is_video)
        tok_m, tok_r, orig_h, orig_w = self._compute_token_scores_np(
            pixels,
            orig_grid=(t_tok, h_tok, w_tok),
            config=eff_cfg,
            is_video=eff_is_video,
            temporal_grid=temporal_grid,
        )
        torch = _try_import_torch()
        if torch is not None:
            return torch.from_numpy(tok_m).clone(), torch.from_numpy(tok_r).clone(), (orig_h, orig_w)
        return tok_m.copy(), tok_r.copy(), (orig_h, orig_w)

    def compute_entry(
        self,
        pixels: Any,
        *,
        cond_index: int,
        orig_grid: tuple[int, int, int],
        config: ConditionSelectConfig,
        is_video: bool = False,
        temporal_grid: tuple[int, int | None] | None = None,
    ) -> CondKeepEntry:
        """Compute a ``CondKeepEntry`` from pixel image or video frames."""
        t_tok, h_tok, w_tok = _validate_orig_grid(orig_grid)
        if not config.enabled:
            full_keep = (True,) * (t_tok * h_tok * w_tok)
            return CondKeepEntry(
                cond_index=cond_index,
                orig_grid=(t_tok, h_tok, w_tok),
                keep_mask=full_keep,
                vlm_keep_mask=full_keep if config.select_vlm_vision else None,
            )

        tok_m, tok_r, orig_h, orig_w = self._compute_token_scores_np(
            pixels,
            orig_grid=(t_tok, h_tok, w_tok),
            config=config,
            is_video=is_video,
            temporal_grid=temporal_grid,
        )

        if is_video:
            tau_m, tau_r = rescale_thresholds(
                orig_h, orig_w, config.tau_m, config.tau_r, residual_short_side=None
            )
        else:
            tau_m, tau_r = rescale_thresholds(
                orig_h,
                orig_w,
                config.tau_m,
                config.image_tau_r,
                residual_short_side=_IMAGE_RESIDUAL_SHORT_SIDE,
            )

        m_flat = tok_m.reshape(-1)
        r_flat = tok_r.reshape(-1)
        keep_1d = _select_keep_mask_1d(m_flat, r_flat, tau_m=tau_m, tau_r=tau_r, config=config)
        keep_tuple = tuple(bool(v) for v in keep_1d.tolist())

        vlm_keep_tuple: tuple[bool, ...] | None = None
        if config.select_vlm_vision:
            if not is_video:
                vlm_tau_r = float(config.vlm_image_tau_scale) * tau_r
                vlm_loose = (m_flat >= float(tau_m)) | (r_flat > vlm_tau_r)
                vlm_or = keep_1d | vlm_loose
                vlm_keep_tuple = tuple(bool(v) for v in vlm_or.tolist())
            else:
                vlm_keep_tuple = keep_tuple

        return CondKeepEntry(
            cond_index=cond_index,
            orig_grid=(t_tok, h_tok, w_tok),
            keep_mask=keep_tuple,
            vlm_keep_mask=vlm_keep_tuple,
        )

    def compute_plan(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        config: ConditionSelectConfig,
    ) -> ConditionKeepPlan:
        """Compute a ``ConditionKeepPlan`` over a sequence of condition descriptors."""
        return compute_condition_masks_parallel(items, config=config, provider=self)


class CustomMaskProvider:
    """Provider consuming caller-supplied boolean masks, RFC 4648 base64 bitsets, or float priority maps."""

    name: str = "custom_mask"

    def _resolve_raw_mask(
        self,
        pixels_or_mask: Any,
        *,
        cond_index: int,
        config: ConditionSelectConfig,
    ) -> Any:
        if pixels_or_mask is not None:
            return pixels_or_mask
        cm = config.custom_masks
        if cm is None:
            raise ValueError(
                f"CustomMaskProvider requires an explicit mask for cond_index={cond_index} "
                "(pass mask directly or set config.custom_masks)"
            )
        if isinstance(cm, Mapping):
            if cond_index not in cm:
                raise ValueError(f"config.custom_masks missing entry for cond_index={cond_index}")
            return cm[cond_index]
        if isinstance(cm, Sequence) and not isinstance(cm, str | bytes | bytearray):
            if cond_index >= len(cm):
                raise ValueError(
                    f"config.custom_masks length ({len(cm)}) does not cover cond_index={cond_index}"
                )
            return cm[cond_index]
        raise ValueError(
            f"config.custom_masks must be a mapping or sequence, got {type(cm).__name__}"
        )

    def compute_entry(
        self,
        pixels: Any,
        *,
        cond_index: int,
        orig_grid: tuple[int, int, int],
        config: ConditionSelectConfig,
        is_video: bool = False,
        temporal_grid: tuple[int, int | None] | None = None,
    ) -> CondKeepEntry:
        """Validate and materialize a caller-supplied mask or priority score map into ``CondKeepEntry``."""
        _ = (is_video, temporal_grid)
        if not isinstance(orig_grid, tuple | list) or len(orig_grid) != 3:
            raise ValueError(f"orig_grid must be (T_tok, H_tok, W_tok), got {orig_grid!r}")
        grid = (int(orig_grid[0]), int(orig_grid[1]), int(orig_grid[2]))
        if grid[0] <= 0 or grid[1] <= 0 or grid[2] <= 0:
            raise ValueError(f"orig_grid entries must be positive, got {orig_grid!r}")
        expected = grid[0] * grid[1] * grid[2]
        if expected > MAX_COND_KEEP_TOKENS:
            raise ValueError(f"orig_grid token count ({expected}) exceeds MAX_COND_KEEP_TOKENS")

        raw = self._resolve_raw_mask(pixels, cond_index=cond_index, config=config)

        # Case 1: Canonical RFC 4648 base64 bitset string.
        if isinstance(raw, str):
            bits = unpack_keep_mask_b64(raw, expected, max_tokens=MAX_COND_KEEP_TOKENS)
            return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=bits)

        np = _import_numpy()
        arr = _to_numpy_array(raw, name="custom_mask")

        # Validate shape strictly: either 1D (expected,) or 3D matching grid (or 2D matching (H,W) when T==1).
        valid_shapes: set[tuple[int, ...]] = {(expected,), grid}
        if grid[0] == 1:
            valid_shapes.add((grid[1], grid[2]))
        if tuple(int(d) for d in arr.shape) not in valid_shapes:
            raise ValueError(
                f"custom_mask shape {tuple(int(d) for d in arr.shape)} does not match "
                f"orig_grid={grid} (expected {expected} tokens)"
            )

        flat = arr.reshape(-1)
        if arr.dtype == np.bool_:
            bits_list = [bool(v) for v in flat.tolist()]
            if not any(bits_list):
                raise ValueError("custom_mask must retain at least 1 token (all-zero mask rejected)")
            return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=bits_list)

        if np.issubdtype(arr.dtype, np.integer):
            vals = flat.tolist()
            if any(v not in (0, 1) for v in vals):
                raise ValueError("Integer custom_mask entries must be 0 or 1")
            bits_list = [bool(v) for v in vals]
            if not any(bits_list):
                raise ValueError("custom_mask must retain at least 1 token (all-zero mask rejected)")
            return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=bits_list)

        if np.issubdtype(arr.dtype, np.floating):
            f64 = flat.astype(np.float64, copy=False)
            if not bool(np.isfinite(f64).all()):
                raise ValueError("Floating-point custom_mask contains NaN or Inf values")
            eff_drop = config.effective_drop_ratio
            if config.mode in ("priority", "hybrid") or eff_drop is not None:
                drop = eff_drop if eff_drop is not None else _DEFAULT_PRIORITY_DROP_RATIO
                min_keep = min(expected, int(config.min_keep_tokens))
                target_k = max(min_keep, min(expected, int(round((1.0 - drop) * expected))))
                idx = np.arange(expected, dtype=np.int64)
                order = np.lexsort((idx, -f64))
                keep = [False] * expected
                for pos in order[:target_k]:
                    keep[int(pos)] = True
                return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=keep)
            bits_list = [bool(v > 0.0) for v in f64.tolist()]
            if not any(bits_list):
                raise ValueError(
                    "Floating-point custom_mask has zero positive entries (all-zero mask rejected)"
                )
            return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=bits_list)

        raise ValueError(f"Unsupported custom_mask dtype {arr.dtype}")

    def compute_plan(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        config: ConditionSelectConfig,
    ) -> ConditionKeepPlan:
        return compute_condition_masks_parallel(items, config=config, provider=self)


def resolve_mask_provider(config: ConditionSelectConfig) -> ConditionMaskProvider:
    """Instantiate the configured clean-room host mask provider."""
    if config.provider == "native_mb":
        return NativeMacroblockProvider()
    if config.provider == "custom_mask":
        return CustomMaskProvider()
    raise ValueError(f"Unsupported condition mask provider {config.provider!r}")


def _compute_one_item(
    provider: ConditionMaskProvider,
    item: Mapping[str, Any],
    config: ConditionSelectConfig,
) -> CondKeepEntry:
    cond_index = int(item["cond_index"])
    orig_grid = tuple(int(d) for d in item["orig_grid"])
    if len(orig_grid) != 3:
        raise ValueError(f"orig_grid must have length 3, got {orig_grid!r}")
    pixels = item.get("mask") if config.provider == "custom_mask" and "mask" in item else item.get("pixels")
    if pixels is None and "mask" in item:
        pixels = item["mask"]
    return provider.compute_entry(
        pixels,
        cond_index=cond_index,
        orig_grid=(orig_grid[0], orig_grid[1], orig_grid[2]),
        config=config,
        is_video=bool(item.get("is_video", False)),
        temporal_grid=item.get("temporal_grid"),
    )


def submit_condition_masks(
    executor: ThreadPoolExecutor,
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig,
    provider: ConditionMaskProvider | None = None,
) -> list[Future[CondKeepEntry]]:
    """Submit per-condition mask jobs onto an existing ``ThreadPoolExecutor`` to overlap with GPU encoding."""
    if not config.enabled:
        return []
    eff_provider = provider if provider is not None else resolve_mask_provider(config)
    return [executor.submit(_compute_one_item, eff_provider, item, config) for item in items]


def compute_condition_masks_parallel(
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig,
    provider: ConditionMaskProvider | None = None,
) -> ConditionKeepPlan:
    """Compute a ``ConditionKeepPlan`` across ``items`` using a bounded ``ThreadPoolExecutor``."""
    if not config.enabled:
        return ConditionKeepPlan(
            provider="off",
            entries=(),
            schedule=config.resolved_schedule,
        )
    eff_provider = provider if provider is not None else resolve_mask_provider(config)
    if not items:
        return ConditionKeepPlan(
            provider=eff_provider.name,
            entries=(),
            schedule=config.resolved_schedule,
        )

    workers = min(len(items), max(1, min(2, int(config.max_workers))))
    if workers <= 1:
        entries = tuple(_compute_one_item(eff_provider, item, config) for item in items)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = submit_condition_masks(pool, items, config=config, provider=eff_provider)
            entries = tuple(f.result() for f in futures)

    return ConditionKeepPlan(
        provider=eff_provider.name,
        entries=entries,
        schedule=config.resolved_schedule,
    )


# ── Native Audio Codec Streaming Provider (Pure PyTorch rfft, <= 64 MiB Scratch) ──


def _validate_audio_sample_rate(sample_rate: Any) -> float:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int | float):
        raise ValueError(f"sample_rate must be a finite number >= {_AUDIO_MIN_SAMPLE_RATE}, got {sample_rate!r}")
    sr = float(sample_rate)
    if not math.isfinite(sr) or sr < _AUDIO_MIN_SAMPLE_RATE:
        raise ValueError(f"sample_rate must be finite and >= {_AUDIO_MIN_SAMPLE_RATE} Hz, got {sample_rate!r}")
    return sr


def _validate_audio_orig_frames(orig_frames: Any) -> int:
    if isinstance(orig_frames, bool) or not isinstance(orig_frames, int):
        raise ValueError(f"orig_frames must be an integer, got {orig_frames!r}")
    if orig_frames < 1 or orig_frames > MAX_COND_KEEP_TOKENS:
        raise ValueError(
            f"orig_frames ({orig_frames}) must be in [1, {MAX_COND_KEEP_TOKENS}]"
        )
    return int(orig_frames)


def _compute_audio_n_fft(sample_rate: float) -> int:
    """Compute adaptive ~40ms power-of-two FFT window size clamped to ``[256, 16384]``."""
    raw_n = max(_AUDIO_FFT_MIN, int(round(_AUDIO_WINDOW_SECONDS * float(sample_rate))))
    pow2 = 1 << (raw_n - 1).bit_length()
    return max(_AUDIO_FFT_MIN, min(_AUDIO_FFT_MAX, pow2))


@lru_cache(maxsize=16)
def _build_audio_log_filterbank_np(sample_rate: float, n_fft: int) -> Any:
    """Build 24 log-spaced triangular filters over ``[60 Hz, min(12000 Hz, 0.48 * sr)]`` with nearest-bin fallback."""
    np = _import_numpy()
    n_bins = n_fft // 2 + 1
    df = float(sample_rate) / float(n_fft)
    f_min = _AUDIO_BAND_F_MIN_HZ
    f_max = min(_AUDIO_BAND_F_MAX_HZ, _AUDIO_BAND_NYQUIST_FRAC * float(sample_rate))
    edges = f_min * np.power(f_max / f_min, np.linspace(0.0, 1.0, _AUDIO_N_BANDS + 2, dtype=np.float64))
    freqs = np.arange(n_bins, dtype=np.float64) * df
    fb = np.zeros((_AUDIO_N_BANDS, n_bins), dtype=np.float32)
    for b in range(_AUDIO_N_BANDS):
        f_lo = float(edges[b])
        f_mid = float(edges[b + 1])
        f_hi = float(edges[b + 2])
        row = np.zeros((n_bins,), dtype=np.float64)
        if f_mid > f_lo:
            up = (freqs > f_lo) & (freqs <= f_mid)
            row[up] = (freqs[up] - f_lo) / (f_mid - f_lo)
        if f_hi > f_mid:
            dn = (freqs > f_mid) & (freqs < f_hi)
            row[dn] = (f_hi - freqs[dn]) / (f_hi - f_mid)
        if float(row.sum()) <= 0.0:
            nearest_k = max(0, min(n_bins - 1, int(round(f_mid / df))))
            row[nearest_k] = 1.0
        fb[b] = row.astype(np.float32)
    return fb


def _normalize_audio_waveform_cl(waveform: Any) -> tuple[Any, bool]:
    """Zero-copy normalize a 1D..3D audio waveform into ``[C, L]`` with ``1 <= C <= 16`` and ``L >= 1``."""
    if _is_torch_tensor(waveform):
        raw = waveform.detach() if callable(getattr(waveform, "detach", None)) else waveform
        nd = int(raw.ndim)
        if nd == 0 or int(raw.numel()) == 0:
            raise ValueError(f"audio waveform must be non-empty, got shape {tuple(int(d) for d in raw.shape)}")
        dtype_str = str(getattr(raw, "dtype", ""))
        if dtype_str.endswith(".bool") or dtype_str == "bool":
            raise ValueError("audio waveform must be numeric, not bool")
        if getattr(raw.dtype, "is_complex", False):
            raise ValueError(f"Unsupported audio waveform dtype {raw.dtype}")
        if nd == 1:
            wf = raw.unsqueeze(0)
        elif nd == 2:
            wf = raw
        elif nd == 3:
            if int(raw.shape[0]) != 1:
                raise ValueError(f"3D audio waveform expects batch=1, got shape {tuple(int(d) for d in raw.shape)}")
            wf = raw[0]
        else:
            raise ValueError(f"audio waveform must be 1D..3D, got {nd}D")
        c_dim, l_dim = int(wf.shape[0]), int(wf.shape[1])
        if c_dim < 1 or c_dim > _AUDIO_MAX_CHANNELS:
            raise ValueError(
                f"audio waveform channels ({c_dim}) must be in [1, {_AUDIO_MAX_CHANNELS}]"
            )
        if l_dim < 1:
            raise ValueError(f"audio waveform sample length must be >= 1, got {l_dim}")
        return wf, True

    np = _import_numpy()
    arr = _to_numpy_array(waveform, name="waveform")
    if arr.dtype == np.bool_:
        raise ValueError("audio waveform must be numeric, not bool")
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"Unsupported audio waveform dtype {arr.dtype}")
    if arr.ndim == 1:
        wf = arr[None, :]
    elif arr.ndim == 2:
        wf = arr
    elif arr.ndim == 3:
        if int(arr.shape[0]) != 1:
            raise ValueError(f"3D audio waveform expects batch=1, got shape {tuple(int(d) for d in arr.shape)}")
        wf = arr[0]
    else:
        raise ValueError(f"audio waveform must be 1D..3D, got {arr.ndim}D")
    c_dim, l_dim = int(wf.shape[0]), int(wf.shape[1])
    if c_dim < 1 or c_dim > _AUDIO_MAX_CHANNELS:
        raise ValueError(f"audio waveform channels ({c_dim}) must be in [1, {_AUDIO_MAX_CHANNELS}]")
    if l_dim < 1:
        raise ValueError(f"audio waveform sample length must be >= 1, got {l_dim}")
    return wf, False


def _scan_audio_finite(wf_cl: Any, *, is_tensor: bool) -> None:
    """Bounded streaming (<= 16 MiB) finiteness scan across the full ``[C, L]`` audio waveform."""
    c_dim, l_dim = int(wf_cl.shape[0]), int(wf_cl.shape[1])
    if is_tensor:
        torch = _try_import_torch()
        assert torch is not None
        if not getattr(wf_cl.dtype, "is_floating_point", False):
            return
        itemsize = max(1, int(wf_cl.element_size()))
        step = max(1, _AUDIO_FINITE_SLICE_BYTES // max(1, c_dim * itemsize))
        with torch.inference_mode():
            for s0 in range(0, l_dim, step):
                sl = wf_cl[:, s0 : min(l_dim, s0 + step)]
                if not bool(torch.isfinite(sl).all().item()):
                    raise ValueError("audio waveform contains NaN or Inf values")
        return

    np = _import_numpy()
    if not np.issubdtype(wf_cl.dtype, np.floating):
        return
    itemsize = max(1, int(wf_cl.dtype.itemsize))
    step = max(1, _AUDIO_FINITE_SLICE_BYTES // max(1, c_dim * itemsize))
    for s0 in range(0, l_dim, step):
        sl = wf_cl[:, s0 : min(l_dim, s0 + step)]
        if not bool(np.isfinite(sl).all()):
            raise ValueError("audio waveform contains NaN or Inf values")


def _compute_audio_content_digest(wf_cl: Any, sample_rate: float) -> str:
    """Compute a unified bounded (<= 32 MiB) content digest for ``[C, L]`` audio identical across CPU & CUDA."""
    shape = (int(wf_cl.shape[0]), int(wf_cl.shape[1]))
    dtype_name = _canonical_dtype_name(wf_cl.dtype)
    itemsize = (
        int(wf_cl.element_size())
        if callable(getattr(wf_cl, "element_size", None))
        else int(wf_cl.dtype.itemsize)
    )
    total_bytes = shape[0] * shape[1] * itemsize
    sr_repr = f"{float(sample_rate):.6f}"
    header = f"av{NATIVE_AUDIO_ALGO_VERSION}|{shape}|{dtype_name}|{total_bytes}|{sr_repr}|".encode("ascii")

    c_dim, l_dim = shape
    cuda_tmp_flag: list[bool] = [False]
    h = hashlib.blake2b(digest_size=16)
    h.update(header)
    step = max(1, _STREAM_SLICE_MAX_BYTES // max(1, c_dim * itemsize))
    try:
        for s0 in range(0, l_dim, step):
            sl = wf_cl[:, s0 : min(l_dim, s0 + step)]
            u8_arr = _slice_to_u8_cpu_array(sl, cuda_tmp_flag)
            h.update(memoryview(u8_arr))
        return h.hexdigest()
    finally:
        _release_cuda_cache_if_needed(cuda_tmp_flag[0])


def _select_audio_execution_device(wf_cl: Any, estimated_chunk_bytes: int) -> Any:
    """Choose CUDA or CPU device for audio STFT while respecting ``QF_COND_SELECT_DEVICE`` and VRAM headroom."""
    torch = _try_import_torch()
    assert torch is not None
    mode = _resolve_device_mode()
    if mode == "cpu":
        return torch.device("cpu")
    try:
        if not torch.cuda.is_available():
            return torch.device("cpu")
        dev = getattr(wf_cl, "device", None)
        if dev is not None and getattr(dev, "type", None) == "cuda" and getattr(dev, "index", None) is not None:
            dev_idx = int(dev.index)
        else:
            dev_idx = int(torch.cuda.current_device())
        free_vram, _total_vram = torch.cuda.mem_get_info(dev_idx)
    except Exception:  # noqa: BLE001
        return torch.device("cpu")
    if int(free_vram) < _GPU_MIN_FREE_VRAM_BYTES or estimated_chunk_bytes > _AUDIO_STREAM_SCRATCH_BYTES:
        return torch.device("cpu")
    return torch.device("cuda", dev_idx)


def _audio_slice_to_f32_device(sl: Any, *, is_tensor: bool, device: Any) -> Any:
    torch = _try_import_torch()
    assert torch is not None
    if is_tensor:
        return sl.to(device=device, dtype=torch.float32)
    np = _import_numpy()
    return torch.from_numpy(np.ascontiguousarray(sl, dtype=np.float32)).to(device=device)


def _compute_audio_scores_torch(
    wf_cl: Any,
    *,
    is_tensor: bool,
    sample_rate: float,
    orig_frames: int,
    device: Any,
) -> tuple[Any, Any, Any] | None:
    """Streaming chunked (<= 64 MiB scratch) pure-PyTorch ``rfft`` audio frame score estimator.

    Returns CPU float32 NumPy arrays ``(R_a, O_a, E_db)`` each of shape ``[orig_frames]``,
    or ``None`` if CUDA OOM occurred so caller can cleanly retry on CPU.
    """
    torch = _try_import_torch()
    if torch is None:
        raise RuntimeError("NativeAudioCodecProvider requires PyTorch for torch.fft.rfft")

    c_dim, l_dim = int(wf_cl.shape[0]), int(wf_cl.shape[1])
    n_fft = _compute_audio_n_fft(sample_rate)
    half = n_fft // 2
    bytes_per_frame = max(1, c_dim * n_fft * _AUDIO_BYTES_PER_FRAME_FACTOR)
    chunk_frames = max(1, min(orig_frames, _AUDIO_STREAM_SCRATCH_BYTES // bytes_per_frame))

    cuda_used = getattr(device, "type", "cpu") == "cuda"
    hann: Any = None
    w_fb_t: Any = None
    log_bands: Any = None
    rms_all: Any = None
    frames_buf: Any = None
    wf_sub: Any = None
    spec: Any = None
    power: Any = None
    power_max: Any = None
    band_e: Any = None

    try:
        with torch.inference_mode():
            hann = torch.hann_window(n_fft, periodic=True, dtype=torch.float32, device=device)
            w_fb_t = (
                torch.from_numpy(_build_audio_log_filterbank_np(sample_rate, n_fft))
                .to(device=device, dtype=torch.float64)
                .T.contiguous()
            )
            log_bands = torch.empty((orig_frames, _AUDIO_N_BANDS), dtype=torch.float32, device=device)
            rms_all = torch.empty((orig_frames,), dtype=torch.float32, device=device)

            pos = 0
            cur_limit = chunk_frames
            while pos < orig_frames:
                t1 = min(orig_frames, pos + cur_limit)
                cur_b = t1 - pos
                oom_hit = False
                try:
                    frames_buf = torch.zeros((cur_b, c_dim, n_fft), dtype=torch.float32, device=device)
                    c_first = ((2 * pos + 1) * l_dim) // (2 * orig_frames)
                    c_last = ((2 * (t1 - 1) + 1) * l_dim) // (2 * orig_frames)
                    span_start = max(0, c_first - half)
                    span_end = min(l_dim, c_last - half + n_fft)
                    span_len = max(0, span_end - span_start)
                    use_span_copy = span_len > 0 and (c_dim * span_len * 4) <= _AUDIO_SPAN_COPY_MAX_BYTES

                    if use_span_copy:
                        wf_sub = _audio_slice_to_f32_device(
                            wf_cl[:, span_start:span_end], is_tensor=is_tensor, device=device
                        )
                        for idx_in_chunk, t_idx in enumerate(range(pos, t1)):
                            c_t = ((2 * t_idx + 1) * l_dim) // (2 * orig_frames)
                            s_t = c_t - half
                            e_t = s_t + n_fft
                            vs = max(0, s_t)
                            ve = min(l_dim, e_t)
                            if ve > vs:
                                dst0 = vs - s_t
                                frames_buf[idx_in_chunk, :, dst0 : dst0 + (ve - vs)] = wf_sub[
                                    :, vs - span_start : ve - span_start
                                ]
                        wf_sub = None
                    else:
                        for idx_in_chunk, t_idx in enumerate(range(pos, t1)):
                            c_t = ((2 * t_idx + 1) * l_dim) // (2 * orig_frames)
                            s_t = c_t - half
                            e_t = s_t + n_fft
                            vs = max(0, s_t)
                            ve = min(l_dim, e_t)
                            if ve > vs:
                                dst0 = vs - s_t
                                frames_buf[idx_in_chunk, :, dst0 : dst0 + (ve - vs)] = _audio_slice_to_f32_device(
                                    wf_cl[:, vs:ve], is_tensor=is_tensor, device=device
                                )

                    rms_c = frames_buf.square().mean(dim=-1).add_(_AUDIO_RMS_SQ_EPS).sqrt()
                    rms_all[pos:t1] = rms_c.max(dim=1).values
                    del rms_c

                    frames_buf.mul_(hann)
                    # Compute rfft & power in float64 to guarantee <=1e-6 CPU/CUDA parity on near-floor bins.
                    spec = torch.fft.rfft(frames_buf.to(dtype=torch.float64), n=n_fft, dim=-1)
                    frames_buf = None
                    power = spec.real.square().add_(spec.imag.square())
                    spec = None
                    power_max = power.max(dim=1).values
                    power = None
                    band_e = torch.matmul(power_max, w_fb_t).to(dtype=torch.float32)
                    power_max = None
                    log_bands[pos:t1] = band_e.add_(_AUDIO_LOG_EPS).log()
                    band_e = None
                    pos = t1
                except RuntimeError as exc:
                    if not _is_cuda_oom_error(exc):
                        raise
                    oom_hit = True
                if oom_hit:
                    frames_buf = wf_sub = spec = power = power_max = band_e = None
                    if cuda_used:
                        torch.cuda.empty_cache()
                    if cur_limit > 1:
                        cur_limit = max(1, cur_limit // 2)
                        continue
                    return None

            e_db = 20.0 * torch.log10(rms_all.add(_AUDIO_DB_RMS_EPS))
            r_a = torch.zeros((orig_frames,), dtype=torch.float32, device=device)
            o_a = torch.zeros((orig_frames,), dtype=torch.float32, device=device)
            if orig_frames > 1:
                diff = log_bands[1:] - log_bands[:-1]
                r_a[1:] = diff.abs().mean(dim=-1)
                o_a[1:] = diff.clamp_min(0.0).mean(dim=-1)
            return (
                r_a.to("cpu").numpy().copy(),
                o_a.to("cpu").numpy().copy(),
                e_db.to("cpu").numpy().copy(),
            )
    except RuntimeError as exc:
        if _is_cuda_oom_error(exc):
            return None
        raise
    finally:
        hann = w_fb_t = log_bands = rms_all = frames_buf = wf_sub = spec = power = power_max = band_e = None
        _release_cuda_cache_if_needed(cuda_used)


def _compute_audio_selection_signals(
    r_a_np: Any,
    o_a_np: Any,
    e_db_np: Any,
    *,
    aud_cfg: AudioSelectConfig,
) -> tuple[Any, Any, Any]:
    """Compute ``(keep_thresh_t, anchor_t, score_t)`` CPU tensors with guaranteed finite NaN-free scores."""
    torch = _try_import_torch()
    if torch is None:
        raise RuntimeError("NativeAudioCodecProvider requires PyTorch")
    import torch.nn.functional as F  # noqa: PLC0415

    np = _import_numpy()
    ta = int(r_a_np.shape[0])
    r_a = torch.from_numpy(np.ascontiguousarray(r_a_np, dtype=np.float32))
    o_a = torch.from_numpy(np.ascontiguousarray(o_a_np, dtype=np.float32))
    e_db = torch.from_numpy(np.ascontiguousarray(e_db_np, dtype=np.float32))

    p95_db = torch.quantile(e_db, 0.95)
    e_rel = e_db - p95_db
    m_db = float(aud_cfg.silence_db_margin)
    silent = (e_db < float(aud_cfg.silence_db_floor)) | (e_rel < -m_db)

    anchor = torch.zeros((ta,), dtype=torch.bool)
    anchor[0] = True
    anchor[ta - 1] = True
    anchor[int(torch.argmax(e_db).item())] = True
    stride_mask = torch.zeros((ta,), dtype=torch.bool)
    stride_mask[:: int(aud_cfg.anchor_stride)] = True
    anchor |= (~silent) & stride_mask

    tau_ar = float(aud_cfg.tau_r)
    core = (~silent) & ((r_a > tau_ar) | (o_a > _AUDIO_ONSET_TAU_RATIO * tau_ar) | anchor)

    transitions = torch.zeros((ta,), dtype=torch.bool)
    if ta > 1:
        edge = silent[1:] != silent[:-1]
        transitions[1:] |= edge
        transitions[:-1] |= edge

    seed = core | transitions
    pad_r = int(aud_cfg.boundary_pad)
    if pad_r > 0:
        pad_mask = (
            F.max_pool1d(
                seed.to(dtype=torch.float32).view(1, 1, ta),
                kernel_size=2 * pad_r + 1,
                stride=1,
                padding=pad_r,
            ).view(ta)
            > 0.5
        )
    else:
        pad_mask = seed

    keep_thresh = pad_mask | anchor
    e_norm = ((e_rel + m_db) / m_db).clamp(0.0, 1.0)
    zero_t = torch.zeros_like(r_a)
    score = torch.where(
        ~silent,
        r_a + _AUDIO_SCORE_ONSET_WEIGHT * o_a + _AUDIO_SCORE_ENERGY_WEIGHT * e_norm,
        zero_t,
    ) + torch.where(pad_mask, torch.full_like(r_a, _AUDIO_SCORE_PAD_BONUS), zero_t)
    return keep_thresh, anchor, score


def _select_audio_keep_mask_1d(
    r_a_np: Any,
    o_a_np: Any,
    e_db_np: Any,
    *,
    aud_cfg: AudioSelectConfig,
) -> tuple[bool, ...]:
    """Apply conservative threshold/priority/hybrid selection over audio frame signals."""
    np = _import_numpy()
    ta = int(r_a_np.shape[0])
    if ta < _AUDIO_SHORT_CLIP_FRAMES:
        return (True,) * ta

    keep_thresh_t, anchor_t, score_t = _compute_audio_selection_signals(
        r_a_np, o_a_np, e_db_np, aud_cfg=aud_cfg
    )

    d_max = float(aud_cfg.max_drop_ratio)
    k_min = min(ta, max(int(aud_cfg.min_keep_frames), int(math.ceil((1.0 - d_max) * ta))))

    score_f64 = score_t.numpy().astype(np.float64, copy=False)
    idx = np.arange(ta, dtype=np.int64)
    order = np.lexsort((idx, -score_f64))

    keep_t = keep_thresh_t.numpy().copy()
    cur_kept = int(keep_t.sum())
    if cur_kept < k_min:
        for pos in order:
            if not keep_t[pos]:
                keep_t[pos] = True
                cur_kept += 1
                if cur_kept >= k_min:
                    break

    if aud_cfg.mode == "threshold":
        return tuple(bool(v) for v in keep_t.tolist())

    eff_drop = d_max if aud_cfg.target_drop_ratio is None else min(d_max, float(aud_cfg.target_drop_ratio))
    target_k = max(k_min, min(ta, int(math.ceil((1.0 - eff_drop) * ta))))
    keep_p = anchor_t.numpy().copy()
    p_kept = int(keep_p.sum())
    if p_kept < target_k:
        for pos in order:
            if not keep_p[pos]:
                keep_p[pos] = True
                p_kept += 1
                if p_kept >= target_k:
                    break

    if aud_cfg.mode == "priority":
        return tuple(bool(v) for v in keep_p.tolist())

    if int(keep_t.sum()) <= int(keep_p.sum()):
        return tuple(bool(v) for v in keep_t.tolist())
    return tuple(bool(v) for v in keep_p.tolist())


def _resolve_audio_select_config(
    config: ConditionSelectConfig | AudioSelectConfig | None,
    *,
    default_enabled: bool = False,
) -> tuple[bool, AudioSelectConfig]:
    if config is None:
        return default_enabled, AudioSelectConfig(enabled=default_enabled)
    if isinstance(config, AudioSelectConfig):
        return bool(config.enabled), config
    if isinstance(config, ConditionSelectConfig):
        if not config.enabled or config.audio is None:
            return False, AudioSelectConfig(enabled=False)
        assert isinstance(config.audio, AudioSelectConfig)
        return bool(config.audio.enabled), config.audio
    raise TypeError(
        f"config must be ConditionSelectConfig, AudioSelectConfig, or None, got {type(config).__name__}"
    )


class NativeAudioCodecProvider:
    """Streaming pure-PyTorch ``rfft`` reference-audio condition mask provider (<= 64 MiB scratch).

    Uses 24 log-spaced triangular bands over ``[60 Hz, min(12000 Hz, 0.48 * sr)]``,
    channel-max stereo preservation, adaptive ~40ms FFT window, silence/onset/flux
    scoring with guaranteed finite NaN-free ranking, 200ms anchors, +-50ms guard
    padding, and conservative default ``max_drop_ratio=0.35``.
    """

    name: str = "native_audio"
    algo_version: int = NATIVE_AUDIO_ALGO_VERSION

    def _compute_frame_scores_np(
        self,
        waveform: Any,
        *,
        sample_rate: float,
        orig_frames: int,
    ) -> tuple[Any, Any, Any]:
        sr = _validate_audio_sample_rate(sample_rate)
        ta = _validate_audio_orig_frames(orig_frames)
        wf_cl, is_tensor = _normalize_audio_waveform_cl(waveform)
        _scan_audio_finite(wf_cl, is_tensor=is_tensor)

        c_dim = int(wf_cl.shape[0])
        n_fft = _compute_audio_n_fft(sr)
        bytes_per_frame = max(1, c_dim * n_fft * _AUDIO_BYTES_PER_FRAME_FACTOR)
        chunk_frames = max(1, min(ta, _AUDIO_STREAM_SCRATCH_BYTES // bytes_per_frame))
        est_chunk_bytes = chunk_frames * bytes_per_frame
        exec_dev = _select_audio_execution_device(wf_cl, est_chunk_bytes)
        backend_tag = "cuda" if getattr(exec_dev, "type", "cpu") == "cuda" else "cpu"

        digest = _compute_audio_content_digest(wf_cl, sr)
        cache_key = (
            NATIVE_AUDIO_ALGO_VERSION,
            digest,
            ta,
            float(sr),
            backend_tag,
            id(_compute_audio_scores_torch),
        )
        with _NATIVE_AUDIO_CACHE_LOCK:
            cached = _NATIVE_AUDIO_SCORE_CACHE.get(cache_key)
            if cached is not None:
                _NATIVE_AUDIO_SCORE_CACHE.move_to_end(cache_key)
                c_r, c_o, c_e = cached
                return c_r.copy(), c_o.copy(), c_e.copy()

        scores = _compute_audio_scores_torch(
            wf_cl,
            is_tensor=is_tensor,
            sample_rate=sr,
            orig_frames=ta,
            device=exec_dev,
        )
        if scores is None:
            torch = _try_import_torch()
            assert torch is not None
            scores = _compute_audio_scores_torch(
                wf_cl,
                is_tensor=is_tensor,
                sample_rate=sr,
                orig_frames=ta,
                device=torch.device("cpu"),
            )
            assert scores is not None

        r_a, o_a, e_db = scores
        with _NATIVE_AUDIO_CACHE_LOCK:
            _NATIVE_AUDIO_SCORE_CACHE[cache_key] = (r_a.copy(), o_a.copy(), e_db.copy())
            _NATIVE_AUDIO_SCORE_CACHE.move_to_end(cache_key)
            while len(_NATIVE_AUDIO_SCORE_CACHE) > _LRU_MAX_ENTRIES:
                _NATIVE_AUDIO_SCORE_CACHE.popitem(last=False)
        return r_a.copy(), o_a.copy(), e_db.copy()

    def compute_frame_scores(
        self,
        waveform: Any,
        sample_rate: float,
        orig_frames: int,
        *,
        config: ConditionSelectConfig | AudioSelectConfig | None = None,
    ) -> tuple[Any, Any, Any]:
        """Return cloned ``(R_a, O_a, E_db)`` per-frame audio scores of shape ``[orig_frames]``."""
        ta = _validate_audio_orig_frames(orig_frames)
        active, _ = _resolve_audio_select_config(config, default_enabled=True)
        if not active:
            torch = _try_import_torch()
            if torch is not None:
                return (
                    torch.zeros((ta,), dtype=torch.float32),
                    torch.zeros((ta,), dtype=torch.float32),
                    torch.zeros((ta,), dtype=torch.float32),
                )
            np = _import_numpy()
            return (
                np.zeros((ta,), dtype=np.float32),
                np.zeros((ta,), dtype=np.float32),
                np.zeros((ta,), dtype=np.float32),
            )
        r_a, o_a, e_db = self._compute_frame_scores_np(
            waveform,
            sample_rate=sample_rate,
            orig_frames=ta,
        )
        torch = _try_import_torch()
        if torch is not None:
            return (
                torch.from_numpy(r_a).clone(),
                torch.from_numpy(o_a).clone(),
                torch.from_numpy(e_db).clone(),
            )
        return r_a.copy(), o_a.copy(), e_db.copy()

    def compute_entry(
        self,
        waveform: Any,
        *,
        cond_index: int,
        orig_frames: int,
        sample_rate: float,
        config: ConditionSelectConfig | AudioSelectConfig,
        audio_slot: int | None = None,
    ) -> AudioCondKeepEntry:
        """Compute an ``AudioCondKeepEntry`` from raw audio waveform and sample rate."""
        ta = _validate_audio_orig_frames(orig_frames)
        active, aud_cfg = _resolve_audio_select_config(config, default_enabled=False)
        if not active:
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=(True,) * ta,
                audio_slot=audio_slot,
            )

        r_a, o_a, e_db = self._compute_frame_scores_np(
            waveform,
            sample_rate=sample_rate,
            orig_frames=ta,
        )
        keep_tuple = _select_audio_keep_mask_1d(r_a, o_a, e_db, aud_cfg=aud_cfg)
        return AudioCondKeepEntry(
            cond_index=cond_index,
            orig_frames=ta,
            keep_mask=keep_tuple,
            audio_slot=audio_slot,
        )


class CustomAudioMaskProvider:
    """Provider consuming caller-supplied 1D audio boolean masks, RFC 4648 base64 bitsets, or float priority maps."""

    name: str = "custom_mask"

    def _resolve_raw_mask(
        self,
        mask: Any,
        *,
        cond_index: int,
        audio_slot: int | None,
        aud_cfg: AudioSelectConfig,
    ) -> Any:
        if mask is not None:
            return mask
        cm = aud_cfg.custom_masks
        if cm is None:
            raise ValueError(
                f"CustomAudioMaskProvider requires an explicit audio mask for cond_index={cond_index} "
                "(pass mask directly or set config.audio.custom_masks)"
            )
        if isinstance(cm, Mapping):
            if cond_index in cm:
                return cm[cond_index]
            if audio_slot is not None and audio_slot in cm:
                return cm[audio_slot]
            raise ValueError(f"audio.custom_masks missing entry for cond_index={cond_index}")
        if isinstance(cm, Sequence) and not isinstance(cm, str | bytes | bytearray):
            slot = audio_slot if audio_slot is not None else cond_index
            if slot < 0 or slot >= len(cm):
                raise ValueError(
                    f"audio.custom_masks length ({len(cm)}) does not cover slot={slot}"
                )
            return cm[slot]
        raise ValueError(
            f"audio.custom_masks must be a mapping or sequence, got {type(cm).__name__}"
        )

    def compute_entry(
        self,
        mask: Any,
        *,
        cond_index: int,
        orig_frames: int,
        config: ConditionSelectConfig | AudioSelectConfig | None = None,
        sample_rate: float | None = None,
        audio_slot: int | None = None,
    ) -> AudioCondKeepEntry:
        """Validate and materialize a caller-supplied 1D audio mask or priority map into ``AudioCondKeepEntry``."""
        _ = sample_rate
        ta = _validate_audio_orig_frames(orig_frames)
        if isinstance(config, AudioSelectConfig):
            aud_cfg = config
        elif isinstance(config, ConditionSelectConfig):
            aud_cfg = config.audio if isinstance(config.audio, AudioSelectConfig) else AudioSelectConfig()
        elif config is None:
            aud_cfg = AudioSelectConfig()
        else:
            raise TypeError(
                f"config must be ConditionSelectConfig, AudioSelectConfig, or None, got {type(config).__name__}"
            )

        raw = self._resolve_raw_mask(mask, cond_index=cond_index, audio_slot=audio_slot, aud_cfg=aud_cfg)

        if isinstance(raw, str):
            bits = unpack_keep_mask_b64(raw, ta, max_tokens=MAX_COND_KEEP_TOKENS)
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=bits,
                audio_slot=audio_slot,
            )

        np = _import_numpy()
        arr = _to_numpy_array(raw, name="custom_audio_mask")
        valid_shapes: set[tuple[int, ...]] = {(ta,), (1, ta), (ta, 1), (1, 1, ta)}
        arr_shape = tuple(int(d) for d in arr.shape)
        if arr_shape not in valid_shapes:
            raise ValueError(
                f"custom_audio_mask shape {arr_shape} is invalid for orig_frames={ta} "
                f"(expected one of {(ta,)}, {(1, ta)}, {(ta, 1)}, {(1, 1, ta)})"
            )

        flat = arr.reshape(-1)
        if arr.dtype == np.bool_:
            bits_list = [bool(v) for v in flat.tolist()]
            if not any(bits_list):
                raise ValueError("custom_audio_mask must retain at least 1 frame (all-zero mask rejected)")
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=bits_list,
                audio_slot=audio_slot,
            )

        if np.issubdtype(arr.dtype, np.integer):
            vals = flat.tolist()
            if any(v not in (0, 1) for v in vals):
                raise ValueError("Integer custom_audio_mask entries must be 0 or 1")
            bits_list = [bool(v) for v in vals]
            if not any(bits_list):
                raise ValueError("custom_audio_mask must retain at least 1 frame (all-zero mask rejected)")
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=bits_list,
                audio_slot=audio_slot,
            )

        if np.issubdtype(arr.dtype, np.floating):
            f64 = flat.astype(np.float64, copy=False)
            if not bool(np.isfinite(f64).all()):
                raise ValueError("Floating-point custom_audio_mask contains NaN or Inf values")
            d_max = float(aud_cfg.max_drop_ratio)
            eff_drop = (
                None
                if aud_cfg.target_drop_ratio is None
                else min(d_max, float(aud_cfg.target_drop_ratio))
            )
            if aud_cfg.mode in ("priority", "hybrid") or eff_drop is not None:
                drop = eff_drop if eff_drop is not None else d_max
                if not math.isfinite(drop):
                    drop = DEFAULT_AUDIO_MAX_DROP_RATIO
                target_k = max(1, min(ta, int(math.ceil((1.0 - drop) * ta))))
                idx = np.arange(ta, dtype=np.int64)
                order = np.lexsort((idx, -f64))
                keep = [False] * ta
                for pos in order[:target_k]:
                    keep[int(pos)] = True
                return AudioCondKeepEntry(
                    cond_index=cond_index,
                    orig_frames=ta,
                    keep_mask=keep,
                    audio_slot=audio_slot,
                )
            bits_list = [bool(v > 0.0) for v in f64.tolist()]
            if not any(bits_list):
                raise ValueError(
                    "Floating-point custom_audio_mask has zero positive entries (all-zero mask rejected)"
                )
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=bits_list,
                audio_slot=audio_slot,
            )

        raise ValueError(f"Unsupported custom_audio_mask dtype {arr.dtype}")


def resolve_audio_mask_provider(
    config: ConditionSelectConfig,
) -> NativeAudioCodecProvider | CustomAudioMaskProvider:
    """Instantiate the configured host audio condition mask provider."""
    if config.provider == "native_mb":
        return NativeAudioCodecProvider()
    if config.provider == "custom_mask":
        return CustomAudioMaskProvider()
    raise ValueError(f"Unsupported condition mask provider {config.provider!r}")


def _compute_one_audio_item(
    provider: Any,
    item: Mapping[str, Any],
    config: ConditionSelectConfig,
) -> AudioCondKeepEntry:
    cond_index = int(item["cond_index"])
    orig_frames = _validate_audio_orig_frames(item["orig_frames"])
    audio_slot = item.get("audio_slot")
    if isinstance(provider, CustomAudioMaskProvider) or (
        config.provider == "custom_mask" and "mask" in item
    ):
        raw_mask = item.get("mask", item.get("audio_keep_mask"))
        return provider.compute_entry(
            raw_mask,
            cond_index=cond_index,
            orig_frames=orig_frames,
            config=config,
            audio_slot=audio_slot,
        )
    waveform = item.get("waveform")
    if waveform is None:
        waveform = item.get("audio_waveform")
    if waveform is None and isinstance(item.get("audio"), Mapping):
        waveform = item["audio"].get("waveform")
    sample_rate = item.get("sample_rate")
    if sample_rate is None:
        sample_rate = item.get("audio_sample_rate")
    if sample_rate is None and isinstance(item.get("audio"), Mapping):
        sample_rate = item["audio"].get("sample_rate")
    if waveform is None or sample_rate is None:
        raise ValueError(
            f"Audio condition item cond_index={cond_index} requires 'waveform' and 'sample_rate'"
        )
    return provider.compute_entry(
        waveform,
        cond_index=cond_index,
        orig_frames=orig_frames,
        sample_rate=sample_rate,
        config=config,
        audio_slot=audio_slot,
    )


def submit_audio_condition_masks(
    executor: ThreadPoolExecutor,
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig,
    provider: Any | None = None,
) -> list[Future[AudioCondKeepEntry]]:
    """Submit per-condition audio mask jobs onto an existing ``ThreadPoolExecutor``."""
    active, _ = _resolve_audio_select_config(config, default_enabled=False)
    if not active or not items:
        return []
    eff_provider = provider if provider is not None else resolve_audio_mask_provider(config)
    return [executor.submit(_compute_one_audio_item, eff_provider, item, config) for item in items]


def compute_audio_condition_masks_parallel(
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig,
    provider: Any | None = None,
) -> tuple[AudioCondKeepEntry, ...]:
    """Compute ``AudioCondKeepEntry`` tuples across ``items`` using a bounded ``ThreadPoolExecutor``."""
    active, _ = _resolve_audio_select_config(config, default_enabled=False)
    if not active or not items:
        return ()
    eff_provider = provider if provider is not None else resolve_audio_mask_provider(config)
    workers = min(len(items), max(1, min(2, int(config.max_workers))))
    if workers <= 1:
        return tuple(_compute_one_audio_item(eff_provider, item, config) for item in items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = submit_audio_condition_masks(pool, items, config=config, provider=eff_provider)
        return tuple(f.result() for f in futures)


__all__ = [
    "NATIVE_MB_ALGO_VERSION",
    "NATIVE_AUDIO_ALGO_VERSION",
    "NativeMacroblockProvider",
    "CustomMaskProvider",
    "NativeAudioCodecProvider",
    "CustomAudioMaskProvider",
    "clear_native_mb_cache",
    "clear_native_audio_cache",
    "resolve_mask_provider",
    "resolve_audio_mask_provider",
    "submit_condition_masks",
    "submit_audio_condition_masks",
    "compute_condition_masks_parallel",
    "compute_audio_condition_masks_parallel",
]
