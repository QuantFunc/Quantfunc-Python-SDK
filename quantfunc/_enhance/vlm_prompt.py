"""L3 enhance VLM prompt/ref conditioning, temporal chunking, and repaint/blending helpers."""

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
from . import face_id as _fid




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
    nf = _abi._validate_int_range(num_frames, "num_frames", 1, _abi._MAX_NUM_FRAMES)
    cf = _abi._validate_int_range(chunk_frames, "chunk_frames", _abi.MIN_CHUNK_FRAMES, _abi.MAX_CHUNK_FRAMES)
    ov = _abi._validate_int_range(overlap_frames, "overlap_frames", _abi.MIN_OVERLAP_FRAMES, _abi.MAX_OVERLAP_FRAMES)
    if ov >= cf:
        raise ValueError(f"overlap_frames ({ov}) must be strictly less than chunk_frames ({cf})")
    p, init_f, p_lat = _abi._validate_temporal_chunk_spec(temporal_spec)

    if p == 1:
        return [(0, nf, 0)], nf, 0, nf

    if free_vram_bytes is not None and free_vram_bytes < _abi.LOW_VRAM_THRESHOLD_BYTES:
        chunk_budget = min(cf, _abi.LOW_VRAM_CHUNK_FRAMES)
    elif free_vram_bytes is not None and free_vram_bytes < _abi.MID_VRAM_THRESHOLD_BYTES:
        chunk_budget = min(cf, _abi.MID_VRAM_CHUNK_FRAMES)
    elif free_vram_bytes is not None and free_vram_bytes < _abi.HIGH_VRAM_THRESHOLD_BYTES:
        chunk_budget = min(cf, _abi.HIGH_VRAM_CHUNK_FRAMES)
    else:
        chunk_budget = cf
    q_min = max(0, math.ceil((_abi.MIN_OVERLAP_FRAMES - init_f) / p))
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
    skip_alpha: float = _abi.ADAPTIVE_SKIP_ALPHA,
    pad_frames: int = _abi.ACTIVE_SPAN_PAD_FRAMES,
    merge_gap: int = _abi.ACTIVE_SPAN_MERGE_GAP,
    frame_weights: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Extract merged disjoint ``[s, e)`` active spans where ``alpha_t >= skip_alpha`` (and visible).

    Merges raw active runs separated by ``<= merge_gap`` BEFORE padding up to ``+-pad_frames``,
    and stops padding immediately at invisible ghost frames (``frame_weights <= 1e-4``).
    """
    np = _abi._require_numpy()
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
    max_gap: int = _abi.HIGH_VRAM_SPAN_MERGE_MAX_GAP,
) -> list[tuple[int, int]]:
    """Merge adjacent visible short-gap spans on high-VRAM (>= 22 GiB) GPUs when combined length fits in 1 chunk.

    Preserves exact original spans on 2D backends (``period == 1``), low/mid VRAM (``< 22 GiB``),
    small explicit chunk budgets (``chunk_frames < 129``), long crisp gaps (``> max_gap``, default 48),
    or whenever any intermediate gap frame is an invisible ghost frame (``frame_weights <= 1e-4``).
    """
    out_in = [(int(s), int(e)) for s, e in spans]
    if len(out_in) <= 1:
        return out_in
    p, _init_f, _p_lat = _abi._validate_temporal_chunk_spec(temporal_spec)
    if p <= 1:
        return out_in
    if free_vram_bytes is not None and free_vram_bytes < _abi.HIGH_VRAM_THRESHOLD_BYTES:
        return out_in
    if int(chunk_frames) < _abi.HIGH_VRAM_CHUNK_FRAMES:
        return out_in

    np = _abi._require_numpy()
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
    mode = _abi._validate_choice(refine_mode, "refine_mode", _abi.VALID_REFINE_MODES)
    if mode == "redraw":
        return "redraw"
    if mode == "refine":
        return "refine"
    if float(span_max_face_px) < _abi.REDRAW_FACE_PX_THRESH and int(base_canvas) >= 128:
        return "redraw"
    return "refine"

def _resolve_span_canvas_size(
    base_canvas: int,
    span_max_face_px: float,
    *,
    adaptive_denoise: bool,
    spatial_compression: int = _abi.DEFAULT_SPATIAL_COMPRESSION,
    refine_mode: str = "auto",
) -> int:
    """Adapt per-span canvas size: preserve ``384``/``320`` on ``refine``; enforce ``>=512`` on ``redraw``."""
    c = int(base_canvas)
    eff_mode = _resolve_track_refine_mode(refine_mode, span_max_face_px, c)
    if eff_mode == "redraw":
        return max(c, _abi.REDRAW_MIN_CANVAS_PX)
    floor_px = (
        _abi.ADAPTIVE_CANVAS_MID_PX
        if int(spatial_compression) >= _abi.HIGH_SPATIAL_COMPRESSION_RATIO
        else _abi.ADAPTIVE_CANVAS_SMALL_PX
    )
    if not adaptive_denoise or c <= floor_px:
        return c
    if float(span_max_face_px) < _abi.ADAPTIVE_CANVAS_SMALL_FACE_PX:
        return min(c, floor_px)
    if float(span_max_face_px) < _abi.ADAPTIVE_CANVAS_MID_FACE_PX:
        return min(c, _abi.ADAPTIVE_CANVAS_MID_PX)
    return c

def build_refine_sigmas(steps: int, denoise: float, *, mode: str = "refine") -> list[float]:
    """Compute linear de-inflated ``refine`` or boosted ``redraw`` sampler sigmas."""
    eff_mode = _abi._validate_choice(mode, "mode", ("refine", "redraw"))
    steps_i = _abi._validate_int_range(steps, "steps", 0, _abi._MAX_STEPS)
    den_f = _abi._validate_float_range(denoise, "denoise", 0.0, 1.0)
    if steps_i == 0 or den_f <= 0.0:
        return []
    if eff_mode == "refine":
        sigma_0 = min(_abi.REFINE_SIGMA_MAX, max(_abi.REFINE_SIGMA_MIN, den_f))
    else:
        sigma_0 = max(_abi.REDRAW_SIGMA_0, den_f)
    return [float(sigma_0 * float(steps_i - i) / float(steps_i)) for i in range(steps_i)] + [0.0]

def build_latent_repaint_mask(
    region_rects_norm: np.ndarray,
    latent_hw: tuple[int, int],
    *,
    dilation_frac: float = 0.08,
    feather_frac: float = 0.14,
) -> np.ndarray:
    """Build smooth feathered elliptical RePaint mask ``[H_l, W_l]`` FP32 ``[0, 1]`` from face rects."""
    np = _abi._require_numpy()
    lh = _abi._validate_int_range(latent_hw[0], "latent_hw[0]", 1, _abi._MAX_FRAME_DIM)
    lw = _abi._validate_int_range(latent_hw[1], "latent_hw[1]", 1, _abi._MAX_FRAME_DIM)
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
    np = _abi._require_numpy()
    m_np = np.asarray(repaint_mask, dtype=np.float32)
    if _det._is_torch_tensor(x_next):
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
    return (int(base_seed) + int(track_idx)) & _abi._UINT64_MAX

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
    np = _abi._require_numpy()
    p_period, p_init, p_lat = temporal_spec
    sp_len = int(sp_e - sp_s)
    if p_period <= 1 or p_init < 1 or sp_len < (2 * p_period + p_init):
        return [_SubSpanPlan(sp_s, sp_e, 0, False, 0, 0, "max")]

    sub_alpha = alpha_t[sp_s:sp_e]
    sub_w = weights[sp_s:sp_e]
    vis = (sub_w > 1e-4) & (sub_alpha >= _abi.ADAPTIVE_SKIP_ALPHA)
    if float(np.mean(vis)) < 0.50:
        return [_SubSpanPlan(sp_s, sp_e, 0, False, 0, 0, "max")]
    act = sub_alpha[vis]
    if act.size < 2 or (float(np.max(act)) - float(np.min(act))) <= _abi.ZOOM_ALPHA_SPLIT_DELTA:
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
    np = _abi._require_numpy()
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
    strength: float = _abi.SMALL_FACE_UNSHARP_STRENGTH,
) -> np.ndarray:
    """Apply mild separable 3x3 Gaussian unsharp mask ``clip(x + s * (x - blur(x)), 0, 1)`` (<1ms)."""
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    delta_sm = _trk._smooth_reflect_1d(delta, _trk._COLOR_LOCK_KERNEL_5)
    correction = (delta_sm - delta)[:, None, None, :]
    return np.ascontiguousarray(np.clip(refined_crops + correction, 0.0, 1.0), dtype=np.float32)

_DEFAULT_VLM_POS_TEXT: str = "high quality natural detail, preserve subject identity"


def resolve_ref_vlm_prompt(
    eff_mode: str,
    user_prompt: str | None = None,
    ref_vlm_encode: str = "auto",
) -> tuple[bool, str]:
    """Return ``(use_vlm_ref_pair, prompt_text)`` preserving user prompt text on both refine & redraw."""
    env_mode = os.environ.get("QF_ENHANCE_REF_VLM_ENCODE", "").strip().lower()
    mode_eff = env_mode if env_mode in _abi.VALID_REF_VLM_ENCODE_MODES else str(ref_vlm_encode).strip().lower()
    use_vlm_ref = mode_eff != "off" and str(eff_mode).strip().lower() in ("refine", "redraw")
    cleaned = str(user_prompt).strip() if isinstance(user_prompt, str) else ""
    base_prompt = cleaned if cleaned else _DEFAULT_VLM_POS_TEXT
    if use_vlm_ref and "<Picture" not in base_prompt:
        return True, f"<Picture 1> {base_prompt}"
    return use_vlm_ref, base_prompt

