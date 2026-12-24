"""L3 enhance face identity prototype bank, ONNX safety checks, and Hungarian matching."""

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

from . import abi as _abi
from . import detector as _det
from . import tracker as _trk


def _lazy_ref():
    from . import region_refine
    return region_refine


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
            f"No FaceID ONNX model path provided (recommended: {_abi.FACE_ID_ONNX_FILENAME})."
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
    if st.st_size <= 0 or st.st_size > _abi.MAX_FACE_ID_ONNX_BYTES:
        raise ValueError(
            f"FaceID ONNX file size {st.st_size} bytes is outside allowed range (1..{_abi.MAX_FACE_ID_ONNX_BYTES})"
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
        cand = os.path.join(d_path, _abi.FACE_ID_ONNX_FILENAME)
        eff_roots = allowed_roots if allowed_roots is not None else [d_path]
        try:
            return validate_face_id_model_path(cand, allowed_roots=eff_roots)
        except FileNotFoundError:
            continue

    log_fn = _abi._logger.warning if warn_missing else _abi._logger.debug
    log_fn(
        "Optional FaceID model %s not found; degrading gracefully to 256-D OKLab Torso + Hungarian matching.",
        _abi.FACE_ID_ONNX_FILENAME,
    )
    return None

def _validate_and_normalize_ref_images(ref_images: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Fail-closed validation of ``ref_images`` BEFORE copying to CPU FP32 (blocks Host RAM OOM DoS).

    Strict pre-copy order:
    ``ndim == 4 -> is_floating_point() -> channels in (3, 4) -> 1 <= R <= 8 ->
    16 <= H_r, W_r <= 16384 -> R * H_r * W_r <= 64_000_000 -> .cpu().float() -> isfinite``.
    """
    np = _abi._require_numpy()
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
    if r_cnt < 1 or r_cnt > _abi.REF_IMAGES_MAX_COUNT:
        raise ValueError(f"ref_images count R={r_cnt} must be in [1, {_abi.REF_IMAGES_MAX_COUNT}]")
    if h_r < _abi._MIN_FRAME_DIM or h_r > _abi.REF_IMAGES_MAX_DIM or w_r < _abi._MIN_FRAME_DIM or w_r > _abi.REF_IMAGES_MAX_DIM:
        raise ValueError(
            f"ref_images spatial dims ({h_r}, {w_r}) must be in [{_abi._MIN_FRAME_DIM}, {_abi.REF_IMAGES_MAX_DIM}]"
        )
    total_pixels = r_cnt * h_r * w_r
    if total_pixels > _abi.REF_IMAGES_MAX_TOTAL_PIXELS:
        raise ValueError(
            f"ref_images total pixel count {total_pixels} exceeds safety cap {_abi.REF_IMAGES_MAX_TOTAL_PIXELS}"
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
    h, w = int(img_hwc_f32.shape[0]), int(img_hwc_f32.shape[1])
    if h < 1 or w < 1:
        return None
    eff_alpha = alpha_mask
    if eff_alpha is None and img_hwc_f32.shape[-1] == 4:
        eff_alpha = img_hwc_f32[..., 3]
    if eff_alpha is not None and float(np.mean(eff_alpha > _abi.REF_IMAGES_ALPHA_MIN)) < _abi.REF_IMAGES_MIN_ALPHA_COVERAGE:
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
        roi_valid = eff_alpha[ty0:ty1, tx0:tx1] > _abi.REF_IMAGES_ALPHA_MIN
        if bool(np.any(roi_valid)):
            sel_rgb = roi_rgb[roi_valid]
        else:
            all_valid = eff_alpha > _abi.REF_IMAGES_ALPHA_MIN
            if not bool(np.any(all_valid)):
                return None
            sel_rgb = np.ascontiguousarray(img_hwc_f32[..., :3][all_valid], dtype=np.float32)
    else:
        sel_rgb = roi_rgb.reshape(-1, 3)

    if sel_rgb.size == 0:
        return None
    ok_l, ok_a, ok_b = _srgb_to_oklab_np(sel_rgb)
    bins_l, bins_a, bins_b = _abi.TORSO_OKLAB_BINS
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    providers = _det._select_ort_providers(device)
    avail_fn = getattr(ort, "get_available_providers", None)
    if callable(avail_fn):
        avail = set(avail_fn())
        filtered = [p for p in providers if p in avail]
        providers = filtered or ["CPUExecutionProvider"]
    provider_specs = _det._build_ort_provider_specs(providers)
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
        _abi._soft_empty_cuda_cache()

def _l2_normalize_vec(vec: np.ndarray | None) -> np.ndarray | None:
    np = _abi._require_numpy()
    if vec is None:
        return None
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8 or not math.isfinite(norm):
        return None
    return np.ascontiguousarray((vec / norm).astype(np.float32), dtype=np.float32)

def _build_prototype_banks(entries: Sequence[RefFaceEntry]) -> list[PrototypeBank]:
    """Cluster multi-view reference entries (``cos >= 0.55``) while forbidding same-image merges."""
    np = _abi._require_numpy()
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
                if sim >= _abi.FACE_ID_BANK_MERGE_COS and sim > best_sim:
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
    np = _abi._require_numpy()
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
    if float(face_px) >= _abi.FACE_ID_ARC_FULL_PX:
        return 1.0
    t = (float(face_px) - _abi.FACE_ID_ARC_MIN_PX) / max(_abi.FACE_ID_ARC_FULL_PX - _abi.FACE_ID_ARC_MIN_PX, 1e-6)
    return max(_abi.FACE_ID_ARC_MIN_WEIGHT, min(1.0, _abi.FACE_ID_ARC_MIN_WEIGHT + (1.0 - _abi.FACE_ID_ARC_MIN_WEIGHT) * t))

def _compute_combined_pair_similarity(
    *,
    face_px: float,
    track_arc: np.ndarray | None,
    track_torso: np.ndarray | None,
    bank_arc: np.ndarray | None,
    bank_torso: np.ndarray | None,
) -> float:
    np = _abi._require_numpy()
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
    ambiguity_margin: float = _abi.ANCHOR_AMBIGUITY_MARGIN,
    excluded_bank_track_ids: Mapping[int, tuple[int, int]] | None = None,
    min_bank_px_for_track: Mapping[tuple[int, int], float] | None = None,
    bank_face_px: Mapping[int, float] | None = None,
) -> dict[tuple[int, int], PrototypeBank]:
    """Run scale-adaptive similarity + Hungarian 1:1 + ``0.06`` ambiguity guard for one track group."""
    np = _abi._require_numpy()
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
            if mutual < _abi.ANCHOR_DISTINCT_SIM_CAP and (s_best - s_other) < float(ambiguity_margin):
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
    np = _abi._require_numpy()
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
    top_k = scored_frames[: min(_abi.FACE_ID_TOP_K_FRAMES, len(scored_frames))]

    top_112: list[np.ndarray] = []
    top_w: list[float] = []
    torso_vecs: list[np.ndarray] = []
    best_crop_1hwc: np.ndarray | None = None

    for rank_i, (q_val, lf) in enumerate(top_k):
        box_1 = np.ascontiguousarray(boxes[lf : lf + 1], dtype=np.float32)
        roll_1 = np.ascontiguousarray(rolls[lf : lf + 1], dtype=np.float32) if rolls is not None else None
        crop_1 = _lazy_ref()._crop_region_native(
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
    np = _abi._require_numpy()
    anchors_out: dict[tuple[int, int], np.ndarray | None] = {}

    env_match = os.environ.get("QF_FACE_REF_MATCH_MODE", "").strip().lower()
    eff_match_mode = ref_cfg.ref_match_mode
    if ref_cfg.face_id_model in ("left_to_right", "by_track_order"):
        eff_match_mode = str(ref_cfg.face_id_model)
    elif eff_match_mode == "auto" and env_match in _abi.VALID_REF_MATCH_MODES:
        eff_match_mode = env_match

    # Build Layer-1 external RefFaceEntry list (handles RGBA masks & group photos).
    ext_entries: list[RefFaceEntry] = []
    if ref_rgb is not None:
        ref_in = (
            np.concatenate([ref_rgb, ref_alpha[..., None]], axis=-1) if ref_alpha is not None else ref_rgb
        )
        det_entries = _det.try_detect_all_face_crops(ref_in, detector_name=bundle_meta.get("detector"))
        if det_entries is None:
            det_entries = []
            for r_idx in range(int(ref_in.shape[0])):
                img_r = ref_in[r_idx]
                if img_r.shape[-1] == 4 and float(np.mean(img_r[..., 3] > _abi.REF_IMAGES_ALPHA_MIN)) < _abi.REF_IMAGES_MIN_ALPHA_COVERAGE:
                    continue
                rgb_r = np.ascontiguousarray(img_r[..., :3], dtype=np.float32)
                alpha_r = np.ascontiguousarray(img_r[..., 3], dtype=np.float32) if img_r.shape[-1] == 4 else None
                crop_r = _det._extract_portrait_crop(img_r)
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
        will_diff = (not ref_cfg.adaptive_denoise) or (float(np.max(alpha_t)) >= _abi.ADAPTIVE_SKIP_ALPHA)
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
                thresh=_abi.ANCHOR_EXT_SIM_THRESH,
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
            min_px_req = {tid: _abi.ANCHOR_MIN_SCALE_GAIN * track_reps[tid].rep_face_px for tid in unmatched_tids}
            reid_matches = _match_track_group_against_banks(
                unmatched_tids,
                track_arc,
                track_torso,
                track_px,
                self_banks,
                thresh=_abi.ANCHOR_SELF_SIM_THRESH,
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
                    rep.best_face_px >= _abi.ANCHOR_MIN_SCALE_GAIN * p25_px
                    and rep.best_face_px >= _abi.ANCHOR_MIN_FACE_PX
                    and rep.best_sharp >= _abi.ANCHOR_MIN_SHARP
                ):
                    anchors_out[tid] = rep.best_crop_1hwc

    return anchors_out
