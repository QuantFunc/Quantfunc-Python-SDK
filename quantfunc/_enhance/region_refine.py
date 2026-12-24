"""L3 enhance native crop/flow-lock/stitch and multi-GPU region refinement engine."""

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
from . import progressive as _prg
from . import vlm_prompt as _vlm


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
    np = _abi._require_numpy()
    crop_cls = capi.QFEnhanceCropRegionsParams
    src_contig = np.ascontiguousarray(src_frames_f32, dtype=np.float32)
    n_frames, src_h, src_w, _ = src_contig.shape
    out_n = int(pad_to_frames) if int(pad_to_frames) > 0 else int(n_frames)
    crops = np.empty((out_n, int(canvas_h), int(canvas_w), 3), dtype=np.float32)

    crop_params = crop_cls()
    crop_params.struct_size = ctypes.sizeof(crop_params)
    crop_params.src_frames = _abi._field_ptr(crop_cls, "src_frames", src_contig)
    crop_params.src_frames_bytes = int(src_contig.nbytes)
    crop_params.num_frames = int(n_frames)
    crop_params.src_height = int(src_h)
    crop_params.src_width = int(src_w)
    crop_params.dtype = QF_DTYPE_FP32
    crop_params.crop_boxes = _abi._field_ptr(crop_cls, "crop_boxes", boxes)
    crop_params.roll_angles = _abi._field_ptr(crop_cls, "roll_angles", rolls)
    crop_params.canvas_height = int(canvas_h)
    crop_params.canvas_width = int(canvas_w)
    crop_params.pad_to_frames = int(pad_to_frames)
    crop_params.out_crops = _abi._field_ptr(crop_cls, "out_crops", crops)
    crop_params.out_crops_capacity = int(crops.nbytes)
    crop_params.flags = int(crop_flags)
    crop_params.options_json = opts_bytes

    st_crop = native_lib.qf_enhance_crop_regions(ctypes.byref(crop_params))
    raise_for_status(st_crop, context="qf_enhance_crop_regions", detail=_abi._safe_last_err(native_lib))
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
    np = _abi._require_numpy()
    fl_cls = _abi.QFEnhanceFlowLockParams
    src_c = np.ascontiguousarray(src_crops_f32, dtype=np.float32)
    ref_c = np.ascontiguousarray(refined_crops_f32, dtype=np.float32)
    w_c = (
        np.ascontiguousarray(frame_weights, dtype=np.float32)
        if frame_weights is not None
        else None
    )
    out_c = np.empty_like(ref_c)

    flags = (
        _abi.QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST
        | _abi.QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST
        | _abi.QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST
    )
    if w_c is not None:
        flags |= _abi.QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST
    if fb_consistency:
        flags |= _abi.QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY
    if force_host:
        flags |= _abi.QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST

    n_f, h_c, w_px, _ = ref_c.shape
    p = fl_cls()
    p.struct_size = ctypes.sizeof(p)
    p.flags = int(flags)
    p.device_id = int(device_id)
    p.dtype = QF_DTYPE_FP32
    p.num_frames = int(n_f)
    p.height = int(h_c)
    p.width = int(w_px)
    p.src_crops = _abi._field_ptr(fl_cls, "src_crops", src_c)
    p.src_crops_bytes = int(src_c.nbytes)
    p.refined_crops = _abi._field_ptr(fl_cls, "refined_crops", ref_c)
    p.refined_crops_bytes = int(ref_c.nbytes)
    p.frame_weights = _abi._field_ptr(fl_cls, "frame_weights", w_c)
    p.frame_weights_bytes = int(w_c.nbytes) if w_c is not None else 0
    p.out_crops = _abi._field_ptr(fl_cls, "out_crops", out_c)
    p.out_crops_capacity = int(out_c.nbytes)
    p.blend_strength = float(blend_strength)
    p.fb_threshold_px = float(fb_threshold_px)
    p.color_reject_thresh = float(color_reject_thresh)
    p.pyramid_levels = int(pyramid_levels)
    p.lk_window_radius = int(lk_window_radius)
    p.lk_iters = int(lk_iters)
    p.options_json = opts_bytes

    st = native_lib.qf_enhance_flow_lock(ctypes.byref(p))
    raise_for_status(st, context="qf_enhance_flow_lock", detail=_abi._safe_last_err(native_lib))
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
    blend_strength: float = _abi.FLOW_LOCK_DEFAULT_STRENGTH,
    fb_threshold_px: float = _abi.FLOW_LOCK_DEFAULT_FB_THRESH_PX,
    color_reject_thresh: float = _abi.FLOW_LOCK_DEFAULT_COLOR_REJECT,
    pyramid_levels: int = _abi.FLOW_LOCK_DEFAULT_PYR_LEVELS,
    lk_window_radius: int = _abi.FLOW_LOCK_DEFAULT_LK_RADIUS,
    lk_iters: int = _abi.FLOW_LOCK_DEFAULT_LK_ITERS,
    lib: Any = None,
) -> np.ndarray:
    """Run native 4-level PyrLK Flow Lock (``#83 qf_enhance_flow_lock``) with strict bounds checks."""
    np = _abi._require_numpy()
    src_a = _prg._as_contiguous_f32_array(src_crops, "src_crops", _abi._MAX_VIDEO_NUMEL)
    ref_a = _prg._as_contiguous_f32_array(refined_crops, "refined_crops", _abi._MAX_VIDEO_NUMEL)
    if src_a.ndim != 4 or src_a.shape[3] != 3:
        raise ValueError(f"src_crops must be [N, H, W, 3], got {src_a.shape}")
    if ref_a.shape != src_a.shape:
        raise ValueError(f"refined_crops shape {ref_a.shape} != src_crops shape {src_a.shape}")
    nf, ch, cw, _ = src_a.shape
    _abi._validate_int_range(nf, "num_frames", 1, _abi._MAX_NUM_FRAMES)
    _abi._validate_int_range(ch, "height", 16, 4096)
    _abi._validate_int_range(cw, "width", 16, 4096)

    w_a: np.ndarray | None = None
    if frame_weights is not None:
        w_a = np.asarray(frame_weights, dtype=np.float32).reshape(-1)
        if w_a.shape != (nf,):
            raise ValueError(f"frame_weights length {w_a.shape} != num_frames {nf}")
        if not bool(np.isfinite(w_a).all()) or bool(np.any((w_a < 0.0) | (w_a > 1.0))):
            raise ValueError("frame_weights must contain finite values in [0, 1]")

    b_str = _abi._validate_float_range(blend_strength, "blend_strength", 0.0, 0.95)
    fb_t = _abi._validate_float_range(fb_threshold_px, "fb_threshold_px", 0.0, 32.0, strict_lo=True)
    col_t = _abi._validate_float_range(color_reject_thresh, "color_reject_thresh", 0.0, 1.0, strict_lo=True)
    pyr = _abi._validate_int_range(pyramid_levels, "pyramid_levels", 1, 5)
    lkr = _abi._validate_int_range(lk_window_radius, "lk_window_radius", 2, 5)
    lki = _abi._validate_int_range(lk_iters, "lk_iters", 1, 10)
    fh = _abi._validate_bool(force_host, "force_host")
    fb = _abi._validate_bool(fb_consistency, "fb_consistency")

    opts_bytes: bytes | None = None
    if shot_cut_frames is not None:
        if isinstance(shot_cut_frames, str | bytes) or not isinstance(shot_cut_frames, Sequence):
            raise ValueError("shot_cut_frames must be a sequence of frame indices")
        cuts = [_abi._validate_int_range(v, "shot_cut_frames[]", 0, nf - 1) for v in shot_cut_frames]
        opts_bytes = _abi._encode_options_json({"shot_cut_frames": cuts})

    native_lib = _abi._require_enhance_lib(lib)
    if not _abi.has_native_flow_lock_api(native_lib):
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
    np = _abi._require_numpy()
    stitch_cls = capi.QFEnhanceStitchRegionsParams
    n_frames, height, width, _ = out_seg.shape
    canvas_h, canvas_w = int(refined_crops.shape[1]), int(refined_crops.shape[2])
    ref_contig = np.ascontiguousarray(refined_crops, dtype=np.float32)

    stitch_params = stitch_cls()
    stitch_params.struct_size = ctypes.sizeof(stitch_params)
    stitch_params.base_frames = _abi._field_ptr(stitch_cls, "base_frames", out_seg)
    stitch_params.base_frames_bytes = int(out_seg.nbytes)
    stitch_params.refined_crops = _abi._field_ptr(stitch_cls, "refined_crops", ref_contig)
    stitch_params.refined_crops_bytes = int(ref_contig.nbytes)
    stitch_params.out_frames = _abi._field_ptr(stitch_cls, "out_frames", out_seg)
    stitch_params.out_frames_capacity = int(out_seg.nbytes)
    stitch_params.num_frames = int(n_frames)
    stitch_params.frame_height = int(height)
    stitch_params.frame_width = int(width)
    stitch_params.canvas_height = int(canvas_h)
    stitch_params.canvas_width = int(canvas_w)
    stitch_params.dtype = QF_DTYPE_FP32
    stitch_params.crop_boxes = _abi._field_ptr(stitch_cls, "crop_boxes", boxes)
    stitch_params.region_rects_norm = _abi._field_ptr(stitch_cls, "region_rects_norm", rects)
    stitch_params.frame_weights = _abi._field_ptr(stitch_cls, "frame_weights", weights)
    stitch_params.roll_angles = _abi._field_ptr(stitch_cls, "roll_angles", rolls)
    stitch_params.mask_dilation_px = int(ref_cfg.mask_dilation_px)
    stitch_params.feather_px = int(ref_cfg.feather_px)
    stitch_params.color_match = float(ref_cfg.color_match)
    stitch_params.blend = float(ref_cfg.blend)
    stitch_params.de_shine_strength = float(ref_cfg.de_shine)
    stitch_params.flags = int(stitch_flags)
    stitch_params.options_json = opts_bytes

    st_stitch = native_lib.qf_enhance_stitch_regions(ctypes.byref(stitch_params))
    raise_for_status(st_stitch, context="qf_enhance_stitch_regions", detail=_abi._safe_last_err(native_lib))

def _call_backend_decode(backend: Any, refined_latent: Any, num_frames: int) -> Any:
    decode_fn = backend.decode_crops
    if isinstance(backend, _abi.CallbackRefineBackend) or _abi._callable_accepts_two_positional(decode_fn):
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
    np = _abi._require_numpy()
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
    ch = _abi._validate_int_range(canvas_h, "canvas_h", 1, _abi._MAX_FRAME_DIM)
    cw = _abi._validate_int_range(canvas_w, "canvas_w", 1, _abi._MAX_FRAME_DIM)
    if isinstance(pad_to_frames, bool) or not isinstance(pad_to_frames, int):
        raise ValueError(f"pad_to_frames must be an int, got {pad_to_frames!r}")
    if pad_to_frames != 0 and (pad_to_frames < num_frames or pad_to_frames > _abi._MAX_NUM_FRAMES):
        raise ValueError(
            f"pad_to_frames={pad_to_frames} must be 0 or in [{num_frames}, {_abi._MAX_NUM_FRAMES}]"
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
    raw_head = stitch_opts.get("seam_fade_head", _abi.DEFAULT_SEAM_FADE_FRAMES)
    raw_tail = stitch_opts.get("seam_fade_tail", _abi.DEFAULT_SEAM_FADE_FRAMES)
    if isinstance(raw_head, bool) or not isinstance(raw_head, int):
        raise ValueError(f"seam_fade_head must be an int, got {raw_head!r}")
    if isinstance(raw_tail, bool) or not isinstance(raw_tail, int):
        raise ValueError(f"seam_fade_tail must be an int, got {raw_tail!r}")
    seg_len = seg.num_frames
    if seg.is_video_start or seg.is_cut_start or total_frames == 1 or seg_len < _abi.MIN_SEAM_FADE_TRACK_FRAMES:
        seam_head = 0
    else:
        seam_head = max(0, int(raw_head))
    if seg.is_video_end or seg.is_cut_end or total_frames == 1 or seg_len < _abi.MIN_SEAM_FADE_TRACK_FRAMES:
        seam_tail = 0
    else:
        seam_tail = max(0, int(raw_tail))
    stitch_opts["seam_fade_head"] = seam_head
    stitch_opts["seam_fade_tail"] = seam_tail
    if v2_supported:
        stitch_opts.setdefault("core_protect_ratio", _abi.DEFAULT_CORE_PROTECT_RATIO)
        if kpts_norm_slice is not None and (expected_len is None or len(kpts_norm_slice) == int(expected_len)):
            if any(item is not None for item in kpts_norm_slice):
                stitch_opts["kpts_norm"] = [list(item) if item is not None else None for item in kpts_norm_slice]
    else:
        stitch_opts.pop("core_protect_ratio", None)
        stitch_opts.pop("kpts_norm", None)
        stitch_opts.pop("kpts_q15", None)
    return _abi._encode_options_json(stitch_opts)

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
        return _abi._validate_choice(env_mode, "QF_ENHANCE_FLOW_LOCK", _abi.VALID_FLOW_LOCK_MODES)
    return ref_cfg.flow_lock

def _compute_box_jitter_ratio(boxes: np.ndarray) -> float:
    np = _abi._require_numpy()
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
    if int(sp_len) < _abi.FLOW_LOCK_MIN_FRAMES or mode == "off":
        return (False, False)
    if not _abi.has_native_flow_lock_api(lib):
        return (False, False)
    cuda_ok = _is_torch_cuda_available()
    if mode == "host":
        return (True, True)
    if mode == "on":
        return (True, not cuda_ok)
    jitter = _compute_box_jitter_ratio(boxes)
    is_distant_or_jitter = (
        float(span_max_face_px) < _abi.REDRAW_FACE_PX_THRESH
        or refine_mode_eff == "redraw"
        or jitter >= _abi.FLOW_LOCK_JITTER_RATIO_THRESH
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
    _abi._soft_empty_cuda_cache()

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
    be_devices = _abi._get_backend_parallel_devices(backend) if backend is not None else (0,)
    pc = ref_cfg.parallel_config
    cfg_devices = _abi._validate_parallel_devices(getattr(pc, "devices", None)) if pc is not None else None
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
    strategy = str(getattr(pc, "strategy", "") or _abi._get_backend_parallel_strategy(backend)).strip().lower()
    if strategy == "stage_split":
        return (devices, "layer_b_stage_split")
    if num_active_tracks <= 1:
        if (
            ref_cfg.cfg <= 1.0
            and max_seq_tokens < _abi._SHORT_SEQUENCE_RANK0_TOKENS
            and _abi._backend_supports_rank_local(backend)
        ):
            return ((devices[0],), "layer_b_rank0_shortcircuit")
        return (devices, f"layer_b_{strategy}")
    if _abi._backend_supports_rank_local(backend):
        return (devices, "layer_a_track_parallel")
    return (devices, f"layer_b_{strategy}")

@dataclass(frozen=True)
class _StitchSubSpanPayload:
    plan: _vlm._SubSpanPlan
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
    sub_spans: tuple[_vlm._SubSpanPlan, ...]
    kpts_norm_full: list[list[float] | None] | None

@dataclass(frozen=True)
class _TrackDiffResult:
    tid: tuple[int, int]
    ran_any_diff: bool
    payloads: tuple[_StitchSubSpanPayload, ...]

_DEFAULT_REFINE_CONFIG = _abi.RegionRefineConfig()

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
        if lifecycle["any_diffused"] and (free_vram is None or free_vram >= _abi.MID_VRAM_THRESHOLD_BYTES):
            _abi._soft_empty_cuda_cache()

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
    elif isinstance(config, _abi.FaceRefineConfig):
        ref_cfg = config.to_refine_config()
    elif isinstance(config, _abi.RegionRefineConfig):
        ref_cfg = config
    else:
        raise TypeError(f"config must be RegionRefineConfig or FaceRefineConfig, got {type(config).__name__}")

    if not ref_cfg.enabled:
        return frames

    if options is not None and not isinstance(options, Mapping):
        raise ValueError(f"options must be a mapping or None, got {type(options).__name__}")

    np = _abi._require_numpy()

    # Validate ref_images BEFORE any large copy or native call (fail-closed OOM DoS guard).
    ref_rgb: np.ndarray | None = None
    ref_alpha: np.ndarray | None = None
    if ref_images is not None:
        ref_rgb, ref_alpha = _fid._validate_and_normalize_ref_images(ref_images)

    rgb, alpha = _trk._normalize_frames_nhwc(frames)
    num_frames, height, width, _ = rgb.shape

    if region_track is None:
        raise ValueError("region_track must be provided when refinement is enabled")
    bundle = (
        region_track
        if isinstance(region_track, _abi.RegionTrackBundle)
        else _abi.RegionTrackBundle.from_dict(region_track)
    )
    bundle.validate(expected_num_frames=int(num_frames), expected_src_size=(int(width), int(height)))

    if bundle.num_tracks == 0:
        return frames

    run_diffusion = ref_cfg.steps > 0 and ref_cfg.denoise > 0.0
    if run_diffusion:
        if not _abi._is_valid_refine_backend(backend):
            raise TypeError("backend must implement SdkRefineBackend when steps > 0 and denoise > 0")
    elif backend is not None and not callable(getattr(backend, "align_canvas", None)):
        raise TypeError("backend must implement SdkRefineBackend or be None when steps == 0")

    native_lib = _abi._require_enhance_lib(lib)

    v2_supported = _abi._supports_enhance_v2_extensions(native_lib)
    crop_flags = _abi.QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE if v2_supported else 0
    stitch_flags = 0
    if ref_cfg.mask_mode == "face_ellipse":
        stitch_flags |= _abi.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
    elif ref_cfg.mask_mode == "full_crop":
        stitch_flags |= _abi.QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK
    elif ref_cfg.mask_mode == "anatomical_5pt":
        if v2_supported:
            stitch_flags |= _abi.QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK
        else:
            stitch_flags |= _abi.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
    if ref_cfg.de_shine > 0.0:
        stitch_flags |= _abi.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE
    if v2_supported:
        stitch_flags |= _abi.QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE | _abi.QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE
        if ref_cfg.color_match > 0.0:
            stitch_flags |= _abi.QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH

    if ref_cfg.temporal_period_tuple is not None:
        temporal_spec = ref_cfg.temporal_period_tuple
    elif run_diffusion and backend is not None:
        temporal_spec = _abi._get_backend_temporal_chunk_spec(backend)
    else:
        temporal_spec = (1, 1, 1)
    spatial_compression = (
        _abi._get_backend_spatial_compression(backend)
        if (run_diffusion and backend is not None)
        else _abi.DEFAULT_SPATIAL_COMPRESSION
    )
    free_vram_bytes = _abi._get_free_vram_bytes() if run_diffusion else None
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
        resized = np.ascontiguousarray(_fid._resize_hwc_bilinear(anchor_1hwc[0], dst_h, dst_w)[None], dtype=np.float32)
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
            alpha_t, face_px, sharp = _trk._compute_adaptive_alpha(src_seg, boxes, rects, weights=weights)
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
                and float(face_px[t_star]) >= _abi.ANCHOR_MIN_FACE_PX
                and float(sharp[t_star]) >= _abi.ANCHOR_MIN_SHARP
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
        anchors_by_tid = _fid._resolve_face_id_anchors_for_bundle(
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
            track_seed = _vlm.derive_refine_seed(ref_cfg.seed, global_track_idx)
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
            if ref_cfg.adaptive_denoise and max_alpha < _abi.ADAPTIVE_SKIP_ALPHA:
                if ref_cfg.de_shine > 0.0:
                    skip_deshine_tracks.append((seg_idx, track_idx, boxes, rects, weights, rolls, k_seq))
                continue

            if ref_cfg.adaptive_denoise and ref_cfg.de_shine <= 1e-6:
                raw_spans = _vlm._extract_active_spans(alpha_t, frame_weights=weights)
                if not raw_spans:
                    continue
                raw_spans = _vlm._merge_high_vram_spans(
                    raw_spans,
                    frame_weights=weights,
                    chunk_frames=ref_cfg.chunk_frames,
                    overlap_frames=ref_cfg.overlap_frames,
                    temporal_spec=temporal_spec,
                    free_vram_bytes=free_vram_bytes,
                )
            else:
                raw_spans = [(0, seg_len)]

            expanded_plans: list[_vlm._SubSpanPlan] = []
            work_cost = 0.0
            for sp_s, sp_e in raw_spans:
                for sub_p in _vlm._plan_zoom_alpha_split(sp_s, sp_e, alpha_t, weights, temporal_spec):
                    expanded_plans.append(sub_p)
                    sub_alpha = alpha_t[sub_p.sp_s : sub_p.sp_e]
                    sub_px = face_px[sub_p.sp_s : sub_p.sp_e]
                    act_px = sub_px[sub_alpha >= _abi.ADAPTIVE_SKIP_ALPHA]
                    sp_max_px = float(np.max(act_px)) if act_px.size > 0 else float(np.max(sub_px))
                    sp_mode = _vlm._resolve_track_refine_mode(ref_cfg.refine_mode, sp_max_px, ref_cfg.canvas_size)
                    sp_can = _vlm._resolve_span_canvas_size(
                        ref_cfg.canvas_size,
                        sp_max_px,
                        adaptive_denoise=ref_cfg.adaptive_denoise,
                        spatial_compression=spatial_compression,
                        refine_mode=ref_cfg.refine_mode,
                    )
                    sp_steps = max(ref_cfg.steps, _abi.REDRAW_STEPS) if sp_mode == "redraw" else ref_cfg.steps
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
            sp_active_px = sp_face_px[sp_alpha >= _abi.ADAPTIVE_SKIP_ALPHA]
            span_max_face_px = float(np.max(sp_active_px)) if sp_active_px.size > 0 else float(np.max(sp_face_px))

            eff_mode = _vlm._resolve_track_refine_mode(ref_cfg.refine_mode, span_max_face_px, ref_cfg.canvas_size)
            eff_steps = max(ref_cfg.steps, _abi.REDRAW_STEPS) if eff_mode == "redraw" else ref_cfg.steps
            eff_base_denoise = max(ref_cfg.denoise, _abi.REDRAW_SIGMA_0) if eff_mode == "redraw" else ref_cfg.denoise
            span_canvas = _vlm._resolve_span_canvas_size(
                ref_cfg.canvas_size,
                span_max_face_px,
                adaptive_denoise=ref_cfg.adaptive_denoise,
                spatial_compression=spatial_compression,
                refine_mode=ref_cfg.refine_mode,
            )

            chunks, eff_chunk, _eff_overlap, _stride = _vlm._plan_temporal_chunks(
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
                    act = slice_alpha[slice_alpha >= _abi.ADAPTIVE_SKIP_ALPHA]
                    return float(np.percentile(act, _abi.ZOOM_ALPHA_P85_PERCENTILE)) if act.size > 0 else float(np.max(slice_alpha))
                return float(np.max(slice_alpha))

            frame_ran_diff = np.zeros((sp_len,), dtype=bool)
            ran_any_chunk = False
            if len(chunks) == 1:
                w_s, w_e, t_lat_offset = chunks[0]
                alpha_chunk = _agg_alpha(sp_alpha[w_s:w_e])
                skip_chunk = ref_cfg.adaptive_denoise and (
                    alpha_chunk < _abi.ADAPTIVE_SKIP_ALPHA or (eff_base_denoise * alpha_chunk) < _abi.ADAPTIVE_SKIP_DENOISE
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
                    max(_abi.ADAPTIVE_MIN_ACTIVE_DENOISE, eff_base_denoise * alpha_chunk)
                    if ref_cfg.adaptive_denoise
                    else eff_base_denoise
                )
                if eff_mode == "redraw":
                    chunk_denoise = max(chunk_denoise, _abi.REDRAW_SIGMA_0)
                sigmas_arr = np.asarray(_vlm.build_refine_sigmas(eff_steps, chunk_denoise, mode=eff_mode), dtype=np.float32)
                repaint_mask_lat = (
                    _vlm.build_latent_repaint_mask(
                        sp_rects,
                        (max(1, canvas_h // spatial_compression), max(1, canvas_w // spatial_compression)),
                    )
                    if eff_mode == "redraw"
                    else None
                )
                lat = exec_backend.encode_crops(src_crops_padded)
                refined_lat = _abi._call_backend_sample(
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
                        alpha_chunk < _abi.ADAPTIVE_SKIP_ALPHA or (eff_base_denoise * alpha_chunk) < _abi.ADAPTIVE_SKIP_DENOISE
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
                            max(_abi.ADAPTIVE_MIN_ACTIVE_DENOISE, eff_base_denoise * alpha_chunk)
                            if ref_cfg.adaptive_denoise
                            else eff_base_denoise
                        )
                        if eff_mode == "redraw":
                            chunk_denoise = max(chunk_denoise, _abi.REDRAW_SIGMA_0)
                        sigmas_arr = np.asarray(_vlm.build_refine_sigmas(eff_steps, chunk_denoise, mode=eff_mode), dtype=np.float32)
                        repaint_mask_lat = (
                            _vlm.build_latent_repaint_mask(
                                sp_rects[w_s:w_e],
                                (max(1, canvas_h // spatial_compression), max(1, canvas_w // spatial_compression)),
                            )
                            if eff_mode == "redraw"
                            else None
                        )
                        lat = exec_backend.encode_crops(chunk_in)
                        refined_lat = _abi._call_backend_sample(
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
                    _vlm._blend_chunk_raised_cosine(
                        refined_crops, chunk_out, w_s=w_s, w_e=w_e, prev_end=prev_end, is_first=(ci == 0)
                    )
                    prev_end = w_e

            if not ran_any_chunk:
                if ref_cfg.de_shine > 0.0:
                    payloads.append(_StitchSubSpanPayload(sub_p, src_crops, sp_weights, sp_boxes, sp_rects, sp_rolls, sp_kpts))
                continue

            ran_any_diff = True
            refined_crops = _vlm._apply_lighting_lock_5frame(src_crops, refined_crops, sp_rects)
            if span_max_face_px < _abi.SMALL_FACE_UNSHARP_MAX_PX and bool(np.any(frame_ran_diff)):
                if bool(np.all(frame_ran_diff)):
                    refined_crops = _vlm._apply_unsharp_3x3(refined_crops, strength=_abi.SMALL_FACE_UNSHARP_STRENGTH)
                else:
                    refined_crops = np.array(refined_crops, dtype=np.float32, copy=True)
                    refined_crops[frame_ran_diff] = _vlm._apply_unsharp_3x3(
                        refined_crops[frame_ran_diff], strength=_abi.SMALL_FACE_UNSHARP_STRENGTH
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
                    m_w = _trk._smoothstep(sp_alpha, _abi.ADAPTIVE_SKIP_ALPHA, _abi.ADAPTIVE_STITCH_RAMP_TOP).astype(np.float32, copy=False)
                    m_w[~frame_ran_diff] = 0.0
                    blended_crops = np.ascontiguousarray(refined_crops, dtype=np.float32)
                    stitch_weights = np.ascontiguousarray(sp_weights * m_w, dtype=np.float32)
                else:
                    m_w = _trk._smoothstep(sp_alpha, 0.0, _abi.ADAPTIVE_STITCH_RAMP_TOP).astype(np.float32, copy=False)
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
            rank_backends = {r: _abi._pin_backend_rank(backend, r) for r in devices}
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
                _abi._soft_empty_cuda_cache()
                raise

            # Secondary rank OOM fallback executes failed tracks cleanly on Rank 0 after draining & clearing caches.
            for fb_job in fallback_jobs:
                results_by_tid[fb_job.tid] = _run_track_job(
                    fb_job, exec_backend=rank_backends[primary_rank], exec_rank=primary_rank
                )
        elif exec_mode == "layer_b_rank0_shortcircuit":
            pinned0 = _abi._pin_backend_rank(backend, devices[0])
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
                    out_seg[ov_s:ov_e] = _vlm._blend_zoom_overlap_cosine(out_left, out_right)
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
            if free_vram_bytes is not None and free_vram_bytes < _abi.MID_VRAM_THRESHOLD_BYTES:
                _abi._soft_empty_cuda_cache()

    if alpha is not None:
        return np.ascontiguousarray(np.concatenate([out_rgb, alpha], axis=-1), dtype=np.float32)
    return out_rgb
