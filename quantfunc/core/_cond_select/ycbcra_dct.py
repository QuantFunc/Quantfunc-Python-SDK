"""L1 4-ch YCbCrA DCT energy, 4-ch RGBA digest, 4:2:0 compact video provenance & O(1) 2D latent fingerprint."""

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

from ..cond_select import (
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


_BT601_R: float = 0.299


_BT601_G: float = 0.587


_BT601_B: float = 0.114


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


from quantfunc.core.memory import register_vram_cache_cleaner as _register_vram_cache_cleaner

_register_vram_cache_cleaner(
    "cond_select_native_mb",
    lambda mode, dev_id: clear_native_mb_cache() if (mode == "release_all" and dev_id is None) else None,
)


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

    return frames


def _normalize_tensor_thwc(pixels_t: Any, *, is_video: bool) -> tuple[Any, int, int]:
    """Zero-copy normalize a PyTorch image/video tensor to ``[T, H, W, C]`` with ``C in {1, 3, 4}``."""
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
    """Normalize a NumPy array or Python sequence into ``[T, H, W, C]`` with ``C in {1, 3, 4}``."""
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


def _np_frame_to_ycbcra(frame_hwc: Any, scale_mode: str) -> tuple[Any, Any | None, Any | None, Any | None]:
    """Convert one ``[H, W, C]`` frame into neutral-gray alpha-premultiplied ``(Y, Cb, Cr, A)`` float32 planes."""
    np = _import_numpy()
    if _is_torch_tensor(frame_hwc):
        arr = frame_hwc.detach().to("cpu", dtype=_try_import_torch().float32).numpy()
    else:
        arr = frame_hwc.astype(np.float32, copy=False)
    if scale_mode == "neg1_1":
        f32 = np.clip((arr + 1.0) * 0.5, 0.0, 1.0) * 255.0
    elif scale_mode == "0_1":
        f32 = np.clip(arr, 0.0, 1.0) * 255.0
    elif scale_mode in ("0_255", "int_clip"):
        f32 = np.clip(arr, 0.0, 255.0)
    else:
        f32 = arr

    ch = int(f32.shape[-1])
    if ch == 1:
        return f32[..., 0].astype(np.float32, copy=False), None, None, None

    r = f32[..., 0]
    g = f32[..., 1]
    b = f32[..., 2]
    a_plane: Any | None = None
    if ch == 4:
        a_plane = np.clip(f32[..., 3], 0.0, 255.0).astype(np.float32, copy=False)
        alpha = np.clip(a_plane / 255.0, 0.0, 1.0)
        bg = (1.0 - alpha) * 127.5
        r = alpha * r + bg
        g = alpha * g + bg
        b = alpha * b + bg

    y_plane = (_BT601_R * r + _BT601_G * g + _BT601_B * b).astype(np.float32, copy=False)
    cb_plane = (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b).astype(np.float32, copy=False)
    cr_plane = (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b).astype(np.float32, copy=False)
    return y_plane, cb_plane, cr_plane, a_plane


def _np_frame_to_luma(frame_hwc: Any, scale_mode: str) -> Any:
    """Apply pre-scanned range scaling, neutral-gray RGBA premultiply, and BT.601 luma conversion."""
    y_plane, _, _, _ = _np_frame_to_ycbcra(frame_hwc, scale_mode)
    return y_plane


def _compute_intra_ycbcra_macroblock_signals(
    frame_hwc: Any,
    scale_mode: str,
    h_tok: int,
    w_tok: int,
    deadzone: float,
) -> tuple[Any, Any]:
    """Compute neutral-gray alpha-premultiplied ``YCbCrA`` intra DCT energy:
    ``E_MB = E_DCT(Y) + 0.5 * (E_DCT(Cb) + E_DCT(Cr)) + E_DCT(A)``.
    """
    np = _import_numpy()
    y_p, cb_p, cr_p, a_p = _np_frame_to_ycbcra(frame_hwc, scale_mode)
    h, w = int(y_p.shape[0]), int(y_p.shape[1])
    _, _, pad_h, pad_w = _compute_padded_hw(h, w, h_tok, w_tok)

    def _pad2d(plane: Any) -> Any:
        return np.ascontiguousarray(_pad_luma_np(plane, pad_h, pad_w))

    r_y, s_y = _compute_intra_macroblock_signals(_pad2d(y_p), deadzone)
    total_r = r_y.astype(np.float32, copy=True)
    total_skip = s_y.astype(np.uint8, copy=True)

    if cb_p is not None and cr_p is not None:
        r_cb, s_cb = _compute_intra_macroblock_signals(_pad2d(cb_p), deadzone)
        r_cr, s_cr = _compute_intra_macroblock_signals(_pad2d(cr_p), deadzone)
        total_r = total_r + np.float32(0.5) * (r_cb + r_cr)
        total_skip = (total_skip & s_cb & s_cr).astype(np.uint8, copy=False)

    if a_p is not None:
        r_a, s_a = _compute_intra_macroblock_signals(_pad2d(a_p), deadzone)
        total_r = total_r + r_a
        total_skip = (total_skip & s_a).astype(np.uint8, copy=False)

    return total_r, total_skip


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

    ch = int(f32.shape[-1])
    if ch == 4:
        alpha = (f32[..., 3] / 255.0).clamp(0.0, 1.0)
        bg = (1.0 - alpha) * 127.5
        r = alpha * f32[..., 0] + bg
        g = alpha * f32[..., 1] + bg
        b = alpha * f32[..., 2] + bg
        return _BT601_R * r + _BT601_G * g + _BT601_B * b
    if ch == 3:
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


def _compute_intra_ycbcra_macroblock_signals_torch(
    frames_thwc: Any,
    t_idx: int,
    scale_mode: str,
    h_tok: int,
    w_tok: int,
    deadzone: float,
    dct_c: Any,
    device: Any,
) -> tuple[Any, Any, Any]:
    """Pure-GPU neutral-gray alpha-premultiplied ``YCbCrA`` intra DCT energy (zero full-frame D2H copy).

    Returns ``(y_pad, res_sum, skip)`` on *device*, where ``y_pad`` is directly reusable as
    ``prev_luma_pad`` for inter-frame motion search.
    """
    torch = _try_import_torch()
    assert torch is not None
    src = frames_thwc[t_idx]
    if not _is_torch_tensor(src):
        np = _import_numpy()
        src = torch.from_numpy(np.ascontiguousarray(src))
    src_dev = getattr(src, "device", None)
    eff_dev = device if isinstance(device, torch.device) else getattr(dct_c, "device", torch.device("cpu"))
    need_move = getattr(src_dev, "type", None) != eff_dev.type or (
        eff_dev.type == "cuda" and getattr(src_dev, "index", None) != eff_dev.index
    )
    if src.dtype == torch.float64 and need_move:
        f32 = src.to(dtype=torch.float32).to(device=eff_dev)
    elif need_move:
        moved = src.to(device=eff_dev)
        f32 = moved.to(dtype=torch.float32) if moved.dtype != torch.float32 else moved
    elif src.dtype != torch.float32:
        f32 = src.to(dtype=torch.float32)
    else:
        f32 = src

    if scale_mode == "neg1_1":
        f32 = ((f32 + 1.0) * 0.5).clamp_(0.0, 1.0).mul_(255.0)
    elif scale_mode == "0_1":
        f32 = f32.clamp(0.0, 1.0).mul_(255.0)
    elif scale_mode in ("0_255", "int_clip"):
        f32 = f32.clamp(0.0, 255.0)

    ch = int(f32.shape[-1])
    if ch == 1:
        y_pad = _pad_luma_for_grid_torch(f32[..., 0].unsqueeze(0), h_tok, w_tok).squeeze(0)
        r_y, s_y = _compute_intra_macroblock_signals_torch(y_pad, deadzone, dct_c)
        return y_pad, r_y, s_y

    r = f32[..., 0]
    g = f32[..., 1]
    b = f32[..., 2]
    a_plane: Any | None = None
    if ch == 4:
        a_plane = f32[..., 3].clamp(0.0, 255.0)
        alpha = (a_plane / 255.0).clamp(0.0, 1.0)
        bg = (1.0 - alpha) * 127.5
        r = alpha * r + bg
        g = alpha * g + bg
        b = alpha * b + bg

    y_p = _BT601_R * r + _BT601_G * g + _BT601_B * b
    cb_p = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr_p = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    del f32, r, g, b

    y_pad = _pad_luma_for_grid_torch(y_p.unsqueeze(0), h_tok, w_tok).squeeze(0)
    del y_p
    r_y, s_y = _compute_intra_macroblock_signals_torch(y_pad, deadzone, dct_c)
    total_r = r_y
    total_skip = s_y

    cb_pad = _pad_luma_for_grid_torch(cb_p.unsqueeze(0), h_tok, w_tok).squeeze(0)
    del cb_p
    r_cb, s_cb = _compute_intra_macroblock_signals_torch(cb_pad, deadzone, dct_c)
    del cb_pad

    cr_pad = _pad_luma_for_grid_torch(cr_p.unsqueeze(0), h_tok, w_tok).squeeze(0)
    del cr_p
    r_cr, s_cr = _compute_intra_macroblock_signals_torch(cr_pad, deadzone, dct_c)
    del cr_pad

    total_r = total_r + 0.5 * (r_cb + r_cr)
    total_skip = total_skip & s_cb & s_cr
    del r_cb, s_cb, r_cr, s_cr

    if a_plane is not None:
        a_pad = _pad_luma_for_grid_torch(a_plane.unsqueeze(0), h_tok, w_tok).squeeze(0)
        del a_plane
        r_a, s_a = _compute_intra_macroblock_signals_torch(a_pad, deadzone, dct_c)
        del a_pad
        total_r = total_r + r_a
        total_skip = total_skip & s_a
        del r_a, s_a

    return y_pad, total_r, total_skip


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


_PROVENANCE_MAX_ENTRY_BYTES: int = 256 * 1024 * 1024
_PROVENANCE_MAX_TOTAL_BYTES: int = 512 * 1024 * 1024
_IMAGE_LATENT_FP_SAMPLES: int = 1024


class ProvenancePayload:
    """Dual-format compact CPU pixel provenance payload (4-ch image RGBA or 1.5 B/px 4:2:0 video)."""

    __slots__ = ("orig_t", "orig_h", "orig_w", "orig_c", "rgba_u8", "luma_u8", "cbcr_u8", "nbytes")

    def __init__(
        self,
        *,
        orig_t: int,
        orig_h: int,
        orig_w: int,
        orig_c: int,
        rgba_u8: Any | None = None,
        luma_u8: Any | None = None,
        cbcr_u8: Any | None = None,
    ) -> None:
        self.orig_t = int(orig_t)
        self.orig_h = int(orig_h)
        self.orig_w = int(orig_w)
        self.orig_c = int(orig_c)
        self.rgba_u8 = rgba_u8
        self.luma_u8 = luma_u8
        self.cbcr_u8 = cbcr_u8
        nb = 0
        if rgba_u8 is not None:
            nb += int(rgba_u8.nbytes)
        if luma_u8 is not None:
            nb += int(luma_u8.nbytes)
        if cbcr_u8 is not None:
            nb += int(cbcr_u8.nbytes)
        self.nbytes = nb


def estimate_compact_provenance_bytes(t: int, h: int, w: int, c: int = 3) -> int:
    """Return exact compact provenance byte size: 4-ch/3-ch u8 for T==1, 1.5 B/px 4:2:0 for T>1."""
    if int(t) <= 1:
        return int(h) * int(w) * max(1, min(4, int(c)))
    return int(t) * (int(h) * int(w) + max(1, int(h) // 2) * max(1, int(w) // 2) * 2)


def encode_compact_provenance_payload(pixels: Any, *, is_video: bool | None = None) -> ProvenancePayload | None:
    """Encode image/video pixels into compact CPU provenance (<= 256 MiB per entry)."""
    np = _import_numpy()
    is_tensor = _is_torch_tensor(pixels)
    if is_video is not None:
        inferred_vid = bool(is_video)
    else:
        ndim = int(getattr(pixels, "ndim", 0))
        sh = tuple(int(d) for d in getattr(pixels, "shape", ()))
        if ndim == 5:
            # Support both [B, C, T, H, W] and [B, T, H, W, C] / [B, T, C, H, W]
            if sh[1] in (1, 3, 4):
                inferred_vid = sh[2] > 1
            elif sh[-1] in (1, 3, 4) or sh[2] in (1, 3, 4):
                inferred_vid = sh[1] > 1
            else:
                inferred_vid = max(sh[1], sh[2]) > 1
        elif ndim == 4:
            inferred_vid = sh[0] > 1
        else:
            inferred_vid = False
    if is_tensor:
        frames, h, w = _normalize_tensor_thwc(pixels, is_video=inferred_vid)
        scale_mode = _scan_scale_mode_torch(frames)
    else:
        frames, h, w = _normalize_np_thwc(pixels, is_video=inferred_vid)
        scale_mode = _scan_scale_mode_np(frames)

    t_len = int(frames.shape[0])
    c_dim = int(frames.shape[-1])
    est_bytes = estimate_compact_provenance_bytes(t_len, h, w, c_dim)
    if est_bytes > _PROVENANCE_MAX_ENTRY_BYTES:
        return None

    if t_len == 1:
        fr = frames[0]
        if is_tensor:
            arr = fr.detach().to("cpu", dtype=_try_import_torch().float32).numpy()
        else:
            arr = fr.astype(np.float32, copy=False)
        if scale_mode == "neg1_1":
            u8 = np.clip((arr + 1.0) * 127.5, 0.0, 255.0).round().astype(np.uint8)
        elif scale_mode == "0_1":
            u8 = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
        else:
            u8 = np.clip(arr, 0.0, 255.0).round().astype(np.uint8)
        return ProvenancePayload(
            orig_t=1,
            orig_h=h,
            orig_w=w,
            orig_c=c_dim,
            rgba_u8=np.ascontiguousarray(u8[None, ...]),
        )

    # T > 1: compact 4:2:0 Y [T, H, W, 1] + 2x2 subsampled CbCr [T, H//2, W//2, 2] = 1.5 B/px
    h2 = max(1, h // 2)
    w2 = max(1, w // 2)
    luma_u8 = np.empty((t_len, h, w, 1), dtype=np.uint8)
    cbcr_u8 = np.empty((t_len, h2, w2, 2), dtype=np.uint8)
    for ti in range(t_len):
        y_p, cb_p, cr_p, _ = _np_frame_to_ycbcra(frames[ti], scale_mode)
        luma_u8[ti, :, :, 0] = np.clip(y_p, 0.0, 255.0).round().astype(np.uint8)
        if cb_p is not None and cr_p is not None:
            cb_sub = cb_p[: h2 * 2 : 2, : w2 * 2 : 2]
            cr_sub = cr_p[: h2 * 2 : 2, : w2 * 2 : 2]
            cbcr_u8[ti, :, :, 0] = np.clip(cb_sub, 0.0, 255.0).round().astype(np.uint8)
            cbcr_u8[ti, :, :, 1] = np.clip(cr_sub, 0.0, 255.0).round().astype(np.uint8)
        else:
            cbcr_u8[ti, :, :, :] = 128
    return ProvenancePayload(
        orig_t=t_len,
        orig_h=h,
        orig_w=w,
        orig_c=c_dim,
        luma_u8=luma_u8,
        cbcr_u8=cbcr_u8,
    )


def compute_image_latent_fingerprint(latent: Any) -> str | None:
    """Compute an O(1) 1,024-sample strided blake2b-16B fingerprint for 2D image latents (.clone()/.to() safe)."""
    if not _is_torch_tensor(latent):
        return None
    try:
        flat = latent.detach().reshape(-1)
        n = int(flat.numel())
        if n == 0:
            return None
        stride = max(1, n // _IMAGE_LATENT_FP_SAMPLES)
        sample = flat[::stride][:_IMAGE_LATENT_FP_SAMPLES].to("cpu", dtype=_try_import_torch().float32).contiguous()
        h = hashlib.blake2b(digest_size=16)
        h.update(f"imgfp|{tuple(int(d) for d in latent.shape)}|".encode("ascii"))
        h.update(memoryview(sample.numpy().view(_import_numpy().uint8)))
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


class ProvenanceRegistry:
    """Bounded (256 MiB/entry, 512 MiB total) LRU provenance registry with id() + O(1) 2D content_fp lookup."""

    def __init__(
        self,
        *,
        max_entry_bytes: int = _PROVENANCE_MAX_ENTRY_BYTES,
        max_total_bytes: int = _PROVENANCE_MAX_TOTAL_BYTES,
    ) -> None:
        self._max_entry_bytes = int(max_entry_bytes)
        self._max_total_bytes = int(max_total_bytes)
        self._lock = threading.Lock()
        self._by_id: OrderedDict[int, tuple[ProvenancePayload, str | None]] = OrderedDict()
        self._by_fp: OrderedDict[str, ProvenancePayload] = OrderedDict()
        self._fp_refcounts: dict[str, int] = {}
        self._total_bytes: int = 0

    def _unlink_fp_locked(self, fp: str | None) -> None:
        if fp is None:
            return
        cnt = self._fp_refcounts.get(fp, 0) - 1
        if cnt <= 0:
            self._fp_refcounts.pop(fp, None)
            self._by_fp.pop(fp, None)
        else:
            self._fp_refcounts[fp] = cnt

    def record(self, latent: Any, payload: ProvenancePayload) -> bool:
        if payload.nbytes > min(self._max_entry_bytes, self._max_total_bytes):
            return False
        fp = compute_image_latent_fingerprint(latent) if payload.orig_t == 1 else None
        lid = id(latent)
        with self._lock:
            old = self._by_id.pop(lid, None)
            if old is not None:
                old_pl, old_fp = old
                self._total_bytes = max(0, self._total_bytes - old_pl.nbytes)
                self._unlink_fp_locked(old_fp)
            while self._by_id and (self._total_bytes + payload.nbytes) > self._max_total_bytes:
                _, (ev_pl, ev_fp) = self._by_id.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - ev_pl.nbytes)
                self._unlink_fp_locked(ev_fp)
            self._by_id[lid] = (payload, fp)
            self._total_bytes += payload.nbytes
            if fp is not None:
                self._by_fp[fp] = payload
                self._by_fp.move_to_end(fp)
                self._fp_refcounts[fp] = self._fp_refcounts.get(fp, 0) + 1
        return True

    def lookup(self, latent: Any) -> ProvenancePayload | None:
        lid = id(latent)
        with self._lock:
            hit = self._by_id.get(lid)
            if hit is not None:
                self._by_id.move_to_end(lid)
                return hit[0]
        fp = compute_image_latent_fingerprint(latent)
        if fp is None:
            return None
        with self._lock:
            hit_fp = self._by_fp.get(fp)
            if hit_fp is not None:
                self._by_fp.move_to_end(fp)
            return hit_fp

    def clear(self) -> None:
        with self._lock:
            self._by_id.clear()
            self._by_fp.clear()
            self._fp_refcounts.clear()
            self._total_bytes = 0


