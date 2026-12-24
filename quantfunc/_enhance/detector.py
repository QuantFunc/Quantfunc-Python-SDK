"""L3 enhance ONNX face detector cache, decoders, and SAHI pass-2."""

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

from quantfunc.core import memory as _memory
from quantfunc.native import capi, loader
from quantfunc.native.capi import QF_DTYPE_FP32
from quantfunc.native.errors import UnsupportedError, raise_for_status

from . import abi as _abi


_DETECTOR_CACHE: OrderedDict[tuple[str, int, int, str], Any] = OrderedDict()

_DETECTOR_CACHE_LOCK = threading.Lock()

_MAX_DETECTOR_CACHE_ENTRIES: int = 4


def _canonical_detector_device_key(device: str | None) -> str:
    if device is None:
        return "auto"
    tok = str(device).strip().lower()
    if not tok:
        return "auto"
    if tok == "cuda":
        torch_mod = sys.modules.get("torch")
        cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
        is_init = getattr(cuda_mod, "is_initialized", None)
        cur_fn = getattr(cuda_mod, "current_device", None)
        if callable(is_init) and is_init() and callable(cur_fn):
            try:
                return f"cuda:{int(cur_fn())}"
            except Exception:  # noqa: BLE001
                return "cuda"
    return tok


def clear_detector_cache(device_id: int | None = None) -> None:
    """Release cached detector runtime sessions (optionally filtered to one CUDA device index)."""
    eff_dev = _memory._validate_device_id(device_id)
    with _DETECTOR_CACHE_LOCK:
        if eff_dev is None:
            _DETECTOR_CACHE.clear()
            return
        for key in list(_DETECTOR_CACHE.keys()):
            tok = str(key[3]).strip().lower()
            if tok == f"cuda:{eff_dev}" or (eff_dev == 0 and tok == "cuda"):
                _DETECTOR_CACHE.pop(key, None)


_memory.register_vram_cache_cleaner(
    "enhance_detector",
    lambda _mode, dev_id: clear_detector_cache(device_id=dev_id),
)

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
            f"(recommended: {_abi.DEFAULT_DETECTOR_FILENAME}) and pass `FaceDetectConfig(detector=...)`."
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
            f"(e.g. {_abi.DEFAULT_DETECTOR_FILENAME}) on disk; automatic downloading is disabled."
        )
    try:
        st = os.stat(real_path)
    except OSError as exc:
        raise ValueError(f"Cannot stat detector file {raw!r}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"detector path is not a regular file: {raw!r}")

    ext = os.path.splitext(real_path)[1].lower()
    if ext not in _abi.SUPPORTED_DETECTOR_EXTENSIONS:
        raise ValueError(
            f"Unsupported detector extension {ext!r} for {raw!r}; expected one of {_abi.SUPPORTED_DETECTOR_EXTENSIONS}."
        )
    if ext == ".onnx":
        if st.st_size <= 0 or st.st_size > _abi.MAX_ONNX_MODEL_BYTES:
            raise ValueError(
                f"ONNX detector file size {st.st_size} bytes is outside allowed range "
                f"(1..{_abi.MAX_ONNX_MODEL_BYTES} bytes) for {raw!r}."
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
    iou_thresh: float = _abi._DEFAULT_NMS_IOU,
) -> list[int]:
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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

    xmin = float(x0) - _abi.KPTS_BBOX_MARGIN * bw
    xmax = float(x1) + _abi.KPTS_BBOX_MARGIN * bw
    ymin = float(y0) - _abi.KPTS_BBOX_MARGIN * bh
    ymax = float(y1) + _abi.KPTS_BBOX_MARGIN * bh
    for idx in range(0, 10, 2):
        px, py = pts[idx], pts[idx + 1]
        if px < xmin or px > xmax or py < ymin or py > ymax:
            return None

    le_x, le_y, re_x, re_y, nose_x, nose_y, lm_x, lm_y, rm_x, rm_y = pts
    _ = nose_x, lm_x, rm_x
    if re_x <= le_x:
        return None
    d_eye = math.hypot(re_x - le_x, re_y - le_y)
    if d_eye < max(_abi.KPTS_MIN_EYE_PX, _abi.KPTS_MIN_EYE_RATIO * bw):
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
    spike_deg: float = _abi.KPTS_ROLL_SPIKE_DEG,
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
            out[det_idx] = _abi.RegionDetection(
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    hist_thresh: float = _abi.SHOT_CUT_HIST_THRESH,
    pixel_thresh: float = _abi.SHOT_CUT_PIXEL_THRESH,
    hist_pure_thresh: float = _abi.SHOT_CUT_HIST_PURE_THRESH,
    mad_k: float = _abi.SHOT_CUT_MAD_K,
    min_shot_frames: int = _abi.SHOT_CUT_MIN_FRAMES,
) -> list[tuple[int, int]]:
    """O(N) 2x2-grid soft 16-bin RGB histogram + pixel L1 (lag-1 & lag-2) hard/blended cut detector.

    When given a ``torch.Tensor`` (CPU or CUDA), downsamples directly on the source device to
    ``<= ~64px`` short-side before transferring to CPU NumPy (avoids copying multi-GB full videos).
    Computes soft quadrant histograms in a single vectorized pass (GPU ``scatter_add_`` when CUDA
    has ``>= 256 MiB`` free, otherwise CPU flattened ``np.bincount``).
    """
    np = _abi._require_numpy()
    num_frames, height, width, _ = (int(d) for d in frames_rgb_f32.shape)
    if num_frames < 2 * min_shot_frames:
        return [(0, int(num_frames))]

    pre_stride = 2 if (height >= 256 and width >= 256) else 1
    work_h = (height + pre_stride - 1) // pre_stride
    work_w = (width + pre_stride - 1) // pre_stride
    step = max(1, min(work_h, work_w) // 64)
    total_step = pre_stride * step

    free_vram = _abi._get_free_vram_bytes()
    gpu_shotcut_ok = free_vram is not None and free_vram >= _abi._GPU_SHOTCUT_MIN_FREE_VRAM_BYTES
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
    t_eff = max(base_thresh, med + float(mad_k) * max(mad, _abi.SHOT_CUT_MAD_FLOOR))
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
    np = _abi._require_numpy()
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

    keep_idx = _nms_numpy(b_sel, s_sel, _abi._DEFAULT_NMS_IOU)
    dets: list[_abi.RegionDetection] = []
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
            det_conf = max(det_conf, _abi.SMALL_FACE_FALLBACK_CONF_FLOOR)
        dets.append(
            _abi.RegionDetection(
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

    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
            specs.append(("CUDAExecutionProvider", dict(_abi._ORT_CUDA_PROVIDER_OPTIONS)))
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
    return (_abi._DEFAULT_ONNX_INPUT_SIZE, _abi._DEFAULT_ONNX_INPUT_SIZE)

def _load_cached_detector(
    real_path: str,
    ext: str,
    device: str | None,
) -> tuple[str, Any]:
    st = os.stat(real_path)
    dev_key = _canonical_detector_device_key(device)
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

                        yn = cv2.FaceDetectorYN.create(real_path, "", (640, 640), 0.35, _abi._DEFAULT_NMS_IOU, 5000)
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
                f"Prefer an ONNX detector ({_abi.DEFAULT_DETECTOR_FILENAME}) or install `ultralytics`."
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
        free_vram = _abi._get_free_vram_bytes(dev_idx)
        if free_vram is None or free_vram < _abi._GPU_DETECT_MIN_FREE_VRAM_BYTES:
            return (False, 0, 1, None)
        chunk_sz = _abi.ONNX_BATCH_SIZE_CUDA if free_vram >= _abi._GPU_DETECT_HIGH_VRAM_BYTES else 16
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
    upload_budget_bytes: int = _abi._GPU_DETECT_UPLOAD_BUDGET_BYTES,
) -> tuple[Any, float, float, float]:
    """Batch-preprocess sampled frames into a contiguous ``[B, 3, in_h, in_w]`` FP32 ``torch.Tensor``.

    Uploads high-resolution source frames in ``<= upload_budget_bytes`` (default 96 MiB) micro-batches
    and immediately frees each high-res micro-batch after resizing into the preallocated output blob
    so 1080p/4K video stays strictly bounded under 6 GB VRAM cards.
    """
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
        np = _abi._require_numpy()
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
        return _abi._validate_choice(env_mode, "QF_FACE_DETECT_SAHI_MODE", _abi.VALID_SMALL_FACE_MODES)
    return config.small_face_mode

def _compute_sahi_tile_grid(
    src_w: int,
    src_h: int,
    *,
    in_w: int = _abi.SAHI_TILE_INPUT_SIZE,
    in_h: int = _abi.SAHI_TILE_INPUT_SIZE,
    overlap: float = _abi.SAHI_OVERLAP_FRAC,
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
    upload_budget_bytes: int = _abi._GPU_PREP_MAX_UPLOAD_BYTES,
) -> tuple[int, int]:
    """Compute ``(tile_batch_size, src_upload_micro_batch)`` strictly capped at ``upload_budget_bytes``."""
    budget = max(1, int(upload_budget_bytes))
    in_b = max(1, int(tile_in_bytes))
    src_b = max(1, int(tile_src_bytes))
    tile_batch = min(_abi.SAHI_TILE_MAX_BATCH, max(_abi.SAHI_TILE_MIN_BATCH, budget // in_b))
    if free_vram_bytes is not None and free_vram_bytes < _abi.LOW_VRAM_THRESHOLD_BYTES:
        tile_batch = min(tile_batch, _abi.SAHI_TILE_LOW_VRAM_MAX_BATCH)
    tile_batch = min(tile_batch, max(1, budget // in_b))
    src_micro = max(1, min(tile_batch, budget // src_b))
    return int(tile_batch), int(src_micro)

def _count_primary_ge48_frames(detections: Sequence[RegionDetection]) -> int:
    frames: set[int] = set()
    for d in detections:
        bw = max(0.0, float(d.x1) - float(d.x0))
        bh = max(0.0, float(d.y1) - float(d.y0))
        if math.sqrt(bw * bh) >= _abi.SAHI_PRIMARY_FACE_PX:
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
    has_primary_ge48 = ge48_frames > _abi.SAHI_PRIMARY_FRAME_FRAC * float(max(1, num_sampled_frames))
    enable_distant = explicit_low_min_px or (max(int(width), int(height)) >= _abi.SAHI_MIN_TRIGGER_DIM and not has_primary_ge48)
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
    return _abi.RegionDetection(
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
    by_frame_pass1: dict[int, list[_abi.RegionDetection]] = {}
    for d in pass1_dets:
        by_frame_pass1.setdefault(int(d.frame_index), []).append(d)

    flagged: list[tuple[_abi.RegionDetection, bool, int]] = []
    by_frame_all: dict[int, list[tuple[int, _abi.RegionDetection, bool]]] = {}
    for idx, (det, tile) in enumerate(tile_candidates):
        tx0, ty0, tx1, ty1, (tl, tt, tr, tb) = tile
        touches_inner = (
            (not tl and (float(det.x0) - float(tx0)) < _abi.SAHI_SEAM_MARGIN_PX)
            or (not tt and (float(det.y0) - float(ty0)) < _abi.SAHI_SEAM_MARGIN_PX)
            or (not tr and (float(tx1) - float(det.x1)) < _abi.SAHI_SEAM_MARGIN_PX)
            or (not tb and (float(ty1) - float(det.y1)) < _abi.SAHI_SEAM_MARGIN_PX)
        )
        flagged.append((det, touches_inner, idx))
        by_frame_all.setdefault(int(det.frame_index), []).append((idx, det, touches_inner))

    kept: list[_abi.RegionDetection] = []
    for det, touches_inner, idx in flagged:
        if not touches_inner:
            kept.append(det)
            continue
        fidx = int(det.frame_index)
        d_area = max(0.0, float(det.x1) - float(det.x0)) * max(0.0, float(det.y1) - float(det.y0))
        covered = any(_box_ios(det, ref) >= _abi.SAHI_SEAM_IOS_THRESH for ref in by_frame_pass1.get(fidx, ()))
        if not covered:
            for other_idx, other, other_seam in by_frame_all.get(fidx, ()):
                if other_idx == idx:
                    continue
                o_area = max(0.0, float(other.x1) - float(other.x0)) * max(0.0, float(other.y1) - float(other.y0))
                if (not other_seam or o_area > d_area * 1.05) and _box_ios(det, other) >= _abi.SAHI_SEAM_IOS_THRESH:
                    covered = True
                    break
        if not covered:
            kept.append(det)
    return kept

def _merge_frame_detections_nms(
    pass1_dets: Sequence[RegionDetection],
    pass2_dets: Sequence[RegionDetection],
    *,
    iou_thresh: float = _abi._DEFAULT_NMS_IOU,
) -> list[RegionDetection]:
    """Merge multi-scale detections across Pass 1 and Pass 2 using per-frame NMS."""
    if not pass2_dets:
        return list(pass1_dets)
    if not pass1_dets:
        pass1_dets = ()
    np = _abi._require_numpy()
    by_frame: dict[int, list[_abi.RegionDetection]] = {}
    for d in pass1_dets:
        by_frame.setdefault(int(d.frame_index), []).append(d)
    for d in pass2_dets:
        by_frame.setdefault(int(d.frame_index), []).append(d)
    merged: list[_abi.RegionDetection] = []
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
    upload_budget_bytes: int = _abi._GPU_PREP_MAX_UPLOAD_BYTES,
) -> tuple[Any, float, float, float]:
    """Assemble and resize a bounded streaming batch of uniform SAHI tiles ``[B, 3, in_h, in_w]``."""
    np = _abi._require_numpy()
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
    upload_budget_bytes: int = _abi._GPU_PREP_MAX_UPLOAD_BYTES,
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
    in_h, in_w = _abi.SAHI_TILE_INPUT_SIZE, _abi.SAHI_TILE_INPUT_SIZE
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
            free_vram = _abi._get_free_vram_bytes(gpu_dev_idx)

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
        tile_np = _abi._require_numpy().ascontiguousarray(frame_np[ty0:ty1, tx0:tx1, :3], dtype=np.float32)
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

    tile_candidates: list[tuple[_abi.RegionDetection, tuple[int, int, int, int, tuple[bool, bool, bool, bool]]]] = []
    if runtime_kind != "onnxruntime":
        for fidx, tile in jobs:
            for d_glob in _run_tile_single(fidx, tile):
                tile_candidates.append((d_glob, tile))
        return _suppress_inner_seam_fragments(tile_candidates, pass1_dets)

    np = _abi._require_numpy()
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
    all_dets: list[_abi.RegionDetection] = []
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
            batch_size = _abi.ONNX_BATCH_SIZE_CUDA if using_cuda else _abi.ONNX_BATCH_SIZE_CPU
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
        np = _abi._require_numpy()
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
                _abi._soft_empty_cuda_cache()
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
        np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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

def _lazy_fid():
    from . import face_id
    return face_id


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
    np = _abi._require_numpy()
    num_refs = int(ref_images_nhwc_f32.shape[0])
    has_non_transparent = False
    valid_refs: list[int] = []
    for r_idx in range(num_refs):
        img = ref_images_nhwc_f32[r_idx]
        if img.shape[-1] == 4:
            if float(np.mean(img[..., 3] > _abi.REF_IMAGES_ALPHA_MIN)) < _abi.REF_IMAGES_MIN_ALPHA_COVERAGE:
                continue
        has_non_transparent = True
        valid_refs.append(r_idx)
    if not has_non_transparent:
        return []

    entry = _get_cached_detector_entry(detector_name)
    if entry is None:
        return None
    real_path, runtime_kind, runtime_obj, onnx_input_name, onnx_input_hw = entry

    entries: list[_fid.RefFaceEntry] = []
    for r_idx in valid_refs:
        img = ref_images_nhwc_f32[r_idx]
        h, w = int(img.shape[0]), int(img.shape[1])
        alpha_r = np.ascontiguousarray(img[..., 3], dtype=np.float32) if img.shape[-1] == 4 else None
        rgb_src = np.ascontiguousarray(img[..., :3], dtype=np.float32)
        rgb_det = (
            np.ascontiguousarray(np.where(alpha_r[..., None] > _abi.REF_IMAGES_ALPHA_MIN, rgb_src, 0.5), dtype=np.float32)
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
            torso = _lazy_fid().compute_torso_oklab_256(rgb_src, bbox=None, alpha_mask=alpha_r)
            entries.append(
                _lazy_fid().RefFaceEntry(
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
            torso = _lazy_fid().compute_torso_oklab_256(rgb_src, bbox=(d.x0, d.y0, d.x1, d.y1), alpha_mask=alpha_r)
            entries.append(
                _lazy_fid().RefFaceEntry(
                    ref_index=int(r_idx),
                    bbox=(float(d.x0), float(d.y0), float(d.x1), float(d.y1)),
                    crop=crop,
                    kpts=crop_kpts,
                    confidence=float(d.confidence),
                    torso_oklab=torso,
                )
            )
    return entries
