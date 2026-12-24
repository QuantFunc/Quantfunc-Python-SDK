"""L3 enhance frame normalization, shot-aware region tracking, and sharpness."""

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


def _validate_frames_meta_nhwc(frames: Any) -> tuple[int, int, int, int, bool]:
    """Validate 4D ``[N, H, W, C]`` metadata & dtype WITHOUT triggering a full-tensor DtoH copy."""
    np = _abi._require_numpy()
    is_torch = _det._is_torch_tensor(frames)
    if not is_torch and not isinstance(frames, np.ndarray):
        raise TypeError(f"frames must be a 4D numpy.ndarray or torch.Tensor, got {type(frames).__name__}")

    shape = getattr(frames, "shape", None)
    if shape is None or len(shape) != 4:
        raise ValueError(f"frames must be 4D [N, H, W, C], got shape {shape}")
    n, h, w, c = (int(d) for d in shape)
    if n < 1 or n > _abi._MAX_NUM_FRAMES:
        raise ValueError(f"frames N={n} must be in [1, {_abi._MAX_NUM_FRAMES}]")
    if h < _abi._MIN_FRAME_DIM or h > _abi._MAX_FRAME_DIM or w < _abi._MIN_FRAME_DIM or w > _abi._MAX_FRAME_DIM:
        raise ValueError(
            f"frames spatial dims ({h}, {w}) must be in [{_abi._MIN_FRAME_DIM}, {_abi._MAX_FRAME_DIM}]"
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
    np = _abi._require_numpy()
    if type(frames).__module__.startswith("torch") and hasattr(frames, "detach"):
        arr = frames.detach().cpu().numpy()
    elif isinstance(frames, np.ndarray):
        arr = frames
    else:
        raise TypeError(f"frames must be a 4D numpy.ndarray or torch.Tensor, got {type(frames).__name__}")

    if arr.ndim != 4:
        raise ValueError(f"frames must be 4D [N, H, W, C], got shape {arr.shape}")
    n, h, w, c = (int(d) for d in arr.shape)
    if n < 1 or n > _abi._MAX_NUM_FRAMES:
        raise ValueError(f"frames N={n} must be in [1, {_abi._MAX_NUM_FRAMES}]")
    if h < _abi._MIN_FRAME_DIM or h > _abi._MAX_FRAME_DIM or w < _abi._MIN_FRAME_DIM or w > _abi._MAX_FRAME_DIM:
        raise ValueError(
            f"frames spatial dims ({h}, {w}) must be in [{_abi._MIN_FRAME_DIM}, {_abi._MAX_FRAME_DIM}]"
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
    dets_by_frame: dict[int, list[_abi.RegionDetection]] = {}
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
            best_det: _abi.RegionDetection | None = None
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
                if ed is not None and ed < _abi.KPTS_MIN_ROLL_EYE_PX:
                    roll_val = 0.0
                raw_norm_seq[lf] = _transform_kpts_to_crop_norm(best_det.kpts, seg.crop_boxes[t, lf], roll_val)

        if eye_dists:
            sorted_ed = sorted(eye_dists)
            med_ed = sorted_ed[len(sorted_ed) // 2]
            if med_ed < _abi.KPTS_MIN_ROLL_EYE_PX and rolls is not None:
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
        seg = _abi.ShotSegment(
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
    np = _abi._require_numpy()
    det_cls = capi.QFRegionDet
    plan_cls = capi.QFEnhancePlanRegionsParams
    filtered_dets = _det._filter_roll_spikes_per_shot(detections)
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
    params.smooth_pos_window = _abi._DEFAULT_SMOOTH_POS_WINDOW
    params.smooth_size_window = _abi._DEFAULT_SMOOTH_SIZE_WINDOW
    params.smooth_weight_window = _abi._DEFAULT_SMOOTH_WEIGHT_WINDOW
    params.flags = int(plan_flags)
    params.options_json = opts_bytes
    params.out_crop_boxes = _abi._field_ptr(plan_cls, "out_crop_boxes", out_crop_boxes)
    params.out_crop_boxes_capacity = int(out_crop_boxes.nbytes)
    params.out_region_rects_norm = _abi._field_ptr(plan_cls, "out_region_rects_norm", out_region_rects)
    params.out_region_rects_capacity = int(out_region_rects.nbytes)
    params.out_frame_weights = _abi._field_ptr(plan_cls, "out_frame_weights", out_frame_weights)
    params.out_frame_weights_capacity = int(out_frame_weights.nbytes)
    params.out_roll_angles = _abi._field_ptr(plan_cls, "out_roll_angles", out_roll_angles)
    params.out_roll_angles_capacity = int(out_roll_angles.nbytes) if out_roll_angles is not None else 0
    params.out_track_areas = _abi._field_ptr(plan_cls, "out_track_areas", out_track_areas)
    params.out_track_areas_capacity = int(out_track_areas.nbytes)
    params.out_num_tracks = ctypes.pointer(out_num_tracks)

    st = native_lib.qf_enhance_plan_regions(ctypes.byref(params))
    raise_for_status(st, context="qf_enhance_plan_regions", detail=_abi._safe_last_err(native_lib))

    k_tracks = int(out_num_tracks.value)
    if k_tracks < 0 or k_tracks > max_r:
        raise RuntimeError(f"qf_enhance_plan_regions returned invalid track count {k_tracks} (max={max_r})")

    seg = _abi.ShotSegment(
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
    if isinstance(config, _abi.FaceRefineConfig):
        det_cfg = config.to_detect_config()
    elif isinstance(config, _abi.FaceDetectConfig):
        det_cfg = config
    else:
        raise TypeError(f"config must be FaceDetectConfig or FaceRefineConfig, got {type(config).__name__}")

    total_frames = _abi._validate_int_range(num_frames, "num_frames", 1, _abi._MAX_NUM_FRAMES)
    sw, sh = (int(src_size[0]), int(src_size[1]))
    _abi._validate_int_range(sw, "src_size[0]", _abi._MIN_FRAME_DIM, _abi._MAX_FRAME_DIM)
    _abi._validate_int_range(sh, "src_size[1]", _abi._MIN_FRAME_DIM, _abi._MAX_FRAME_DIM)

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

    native_lib = _abi._require_enhance_lib(lib)
    v2_supported = _abi._supports_enhance_v2_extensions(native_lib)
    plan_flags = _abi.QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL if det_cfg.align_face else 0
    plan_opts: dict[str, Any] = {
        "smooth_roll_window": _abi.KPTS_ROLL_SMOOTH_WINDOW,
        "max_roll_deg": _abi.KPTS_MAX_ROLL_DEG,
    }
    if v2_supported:
        plan_flags |= _abi.QF_ENHANCE_PLAN_FLAG_V2_TRACKER
        env_min_t = os.environ.get("QF_FACE_DETECT_MIN_TRACK_FRAMES", "").strip()
        min_track_val = int(env_min_t) if env_min_t else int(det_cfg.min_track_frames)
        min_track_val = max(1, min(64, min_track_val))
        plan_opts.update(
            {
                "min_track_frames": 1 if total_frames == 1 else min_track_val,
                "single_frame_conf_floor": float(det_cfg.single_frame_conf_floor),
                "max_scale_ratio": _abi.DEFAULT_MAX_SCALE_RATIO,
                "reach_frame_floor_frac": _abi.DEFAULT_REACH_FRAME_FLOOR_FRAC,
                "min_roll_eye_px": _abi.KPTS_MIN_ROLL_EYE_PX,
                "rep_area_p90_weight": _abi.DEFAULT_REP_AREA_P90_WEIGHT,
                "small_face_crop_px": _abi.DEFAULT_SMALL_FACE_CROP_PX,
                "small_face_crop_factor": _abi.DEFAULT_SMALL_FACE_CROP_FACTOR,
            }
        )
    if options is not None:
        if not isinstance(options, Mapping):
            raise ValueError(f"options must be a mapping or None, got {type(options).__name__}")
        plan_opts.update(dict(options))
    opts_bytes = _abi._encode_options_json(plan_opts)

    eff_min_px = float(det_cfg.min_face_px if effective_min_face_px is None else effective_min_face_px)
    planned: list[_abi.ShotSegment] = []
    shot_track_kpts: list[list[list[list[float] | None]]] = []
    for seg_s, seg_e in segs_norm:
        seg_dets = [
            _abi.RegionDetection(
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
        return _abi.RegionTrackBundle(
            schema_version=_abi.REGION_TRACK_SCHEMA_VERSION,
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

    return _abi.RegionTrackBundle(
        schema_version=_abi.REGION_TRACK_SCHEMA_VERSION_V2,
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
    if isinstance(config, _abi.FaceRefineConfig):
        det_cfg = config.to_detect_config()
    elif isinstance(config, _abi.FaceDetectConfig):
        det_cfg = config
    else:
        raise TypeError(f"config must be FaceDetectConfig or FaceRefineConfig, got {type(config).__name__}")

    num_frames, height, width, _channels, is_torch_in = _validate_frames_meta_nhwc(frames)
    # Keep torch.Tensor inputs on-device (zero full-tensor DtoH copy); normalize NumPy arrays once.
    detect_src: Any = frames if is_torch_in else _normalize_frames_nhwc(frames)[0]
    native_lib = _abi._require_enhance_lib(lib)

    if det_cfg.shot_cut_detect and num_frames >= 2 * _abi.SHOT_CUT_MIN_FRAMES:
        shot_segments = _det._detect_shot_cuts(detect_src)
    else:
        shot_segments = [(0, int(num_frames))]

    stride = 1 if num_frames == 1 else det_cfg.detect_stride
    sample_set: set[int] = set()
    for seg_s, seg_e in shot_segments:
        seg_stride = 1 if (seg_e - seg_s) == 1 else stride
        sample_set.update(range(seg_s, seg_e, seg_stride))
        sample_set.add(seg_e - 1)
    sample_indices = sorted(sample_set)

    detections, backend_tag, detector_name = _det._run_detector_on_frames(
        detect_src,
        sample_indices,
        det_cfg,
        allowed_roots=allowed_detector_roots,
    )
    enable_distant_recall, run_sahi, sahi_mode = _det._should_enable_distant_recall(
        det_cfg,
        detections,
        num_sampled_frames=len(sample_indices),
        width=int(width),
        height=int(height),
    )
    if run_sahi:
        pass2_dets = _det._run_sahi_pass2_on_frames(
            detect_src,
            sample_indices,
            det_cfg,
            pass1_dets=detections,
            allowed_roots=allowed_detector_roots,
        )
        detections = _det._merge_frame_detections_nms(detections, pass2_dets)
    eff_min_face_px = (
        float(min(det_cfg.min_face_px, _abi.SAHI_MIN_RECALL_FACE_PX))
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

def _reflect_pad_1d(arr: np.ndarray, pad: int) -> np.ndarray:
    """Symmetric reflect padding along axis 0 that safely handles any length ``L >= 1``."""
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
    denom = max(float(edge1) - float(edge0), 1e-12)
    u = np.clip((x - float(edge0)) / denom, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)

def _compute_roi_sharpness(
    src_seg_rgb_f32: np.ndarray,
    boxes: np.ndarray,
    rects: np.ndarray,
) -> np.ndarray:
    """Compute normalized local Laplacian sharpness ``S(t) = std(lap(Y)) / (std(Y) + 0.03)`` per frame."""
    np = _abi._require_numpy()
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
    np = _abi._require_numpy()
    _seg_len, src_h, src_w, _ = src_seg_rgb_f32.shape
    face_w = rects[:, 2] * boxes[:, 2]
    face_h = rects[:, 3] * boxes[:, 3]
    face_px = np.sqrt(np.maximum(1.0, face_w * face_h)).astype(np.float32)

    eff_sharp_px = max(
        _abi.ADAPTIVE_MIN_EFF_SHARP_PX,
        min(_abi.ADAPTIVE_SHARP_FACE_PX, _abi.ADAPTIVE_MAX_FRAME_RATIO * float(min(src_h, src_w))),
    )
    u_s = np.clip((face_px - _abi.ADAPTIVE_SMALL_FACE_PX) / max(eff_sharp_px - _abi.ADAPTIVE_SMALL_FACE_PX, 1e-6), 0.0, 1.0)
    alpha_scale = (1.0 - (3.0 * u_s * u_s - 2.0 * u_s * u_s * u_s)).astype(np.float32)

    sharp = _compute_roi_sharpness(src_seg_rgb_f32, boxes, rects)
    # Tiny far-shot faces (<= ADAPTIVE_SMALL_FACE_PX) have inflated discrete pixel-grid
    # Laplacian solely from low pixel count; attenuate sharpness discount by (1 - alpha_scale).
    alpha_sharp = (
        1.0 - 0.70 * (1.0 - alpha_scale) * _smoothstep(sharp, _abi.ADAPTIVE_SHARP_BLUR, _abi.ADAPTIVE_SHARP_CRISP)
    ).astype(np.float32)
    blur_rescue = (
        _abi.ADAPTIVE_RESCUE_MAX * (1.0 - _smoothstep(sharp, _abi.ADAPTIVE_RESCUE_BLUR_LO, _abi.ADAPTIVE_RESCUE_BLUR_HI))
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
