"""SDK Layer-3 enhance unit, security, heterogeneous-backend, and mutation tests (pure CPU)."""

from __future__ import annotations

import ast
import ctypes
import json
import math
import os
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from conftest import FakeQFLib

import quantfunc.enhance as enh
from quantfunc.native import capi, loader
from quantfunc.native.capi import QF_DTYPE_FP32, QF_ERR_INVALID_ARG, QF_OK
from quantfunc.native.errors import AuthError, UnsupportedError
from quantfunc.pipelines._common import (
    patchify_flux2_latents,
    unpatchify_flux2_latents,
    vae_bn_stats,
)

# ── Pure-Python 57-Symbol Mock Enhance C-API Simulator ───────────────────────


def _deref(arg: Any) -> Any:
    return arg._obj if hasattr(arg, "_obj") else arg.contents


def _ptr_addr(field_val: Any) -> int:
    if field_val is None:
        return 0
    if isinstance(field_val, int):
        return field_val
    val = getattr(field_val, "value", None)
    if isinstance(val, int):
        return val
    return int(ctypes.cast(field_val, ctypes.c_void_p).value or 0)


def _f32_view(field_val: Any, shape: tuple[int, ...]) -> np.ndarray:
    addr = _ptr_addr(field_val)
    assert addr != 0, "Expected non-NULL float buffer pointer"
    total = int(math.prod(shape))
    buf = (ctypes.c_float * total).from_address(addr)
    return np.ctypeslib.as_array(buf).reshape(shape)


def _time_snr_shift(shift: float, q: float) -> float:
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    return (shift * q) / (1.0 + (shift - 1.0) * q)


class _MockEnhanceLib:
    """In-memory 57-symbol mock native library validating all enhance struct/capacity contracts."""

    def __init__(self, *, omit: tuple[str, ...] = ()) -> None:
        self._last_error: bytes = b""
        self.plan_calls: list[dict[str, Any]] = []
        self.crop_calls: list[dict[str, Any]] = []
        self.stitch_calls: list[dict[str, Any]] = []
        self.progressive_calls: list[dict[str, Any]] = []
        for sym in omit:
            setattr(self, sym, None)

    def qf_last_error(self) -> bytes:
        return self._last_error

    def qf_enhance_plan_regions(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        if int(p.struct_size) != ctypes.sizeof(p):
            self._last_error = b"struct_size mismatch"
            return QF_ERR_INVALID_ARG
        n = int(p.num_frames)
        w = int(p.frame_width)
        h = int(p.frame_height)
        max_r = int(p.max_regions)
        align_roll = bool(int(p.flags) & enh.QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL)

        req_boxes = max_r * n * 4 * 4
        req_rects = max_r * n * 4 * 4
        req_weights = max_r * n * 4
        req_areas = max_r * 4
        req_rolls = (max_r * n * 4) if align_roll else 0
        if (
            int(p.out_crop_boxes_capacity) < req_boxes
            or int(p.out_region_rects_capacity) < req_rects
            or int(p.out_frame_weights_capacity) < req_weights
            or int(p.out_track_areas_capacity) < req_areas
            or (align_roll and (int(p.out_roll_angles_capacity) < req_rolls or _ptr_addr(p.out_roll_angles) == 0))
        ):
            self._last_error = b"insufficient output capacity"
            return QF_ERR_INVALID_ARG

        det_cls = capi.QFRegionDet
        det_addr = _ptr_addr(p.detections)
        plan_opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else None
        raw_dets: list[tuple[float, float, float, float, float, int, int, tuple[float, ...]]] = []
        det_has_kpts: list[int] = []
        if int(p.num_detections) > 0:
            if det_addr == 0:
                self._last_error = b"NULL detections with num_detections > 0"
                return QF_ERR_INVALID_ARG
            arr = ctypes.cast(det_addr, ctypes.POINTER(det_cls))
            for i in range(int(p.num_detections)):
                d = arr[i]
                det_has_kpts.append(int(d.has_kpts))
                bw = float(d.x1 - d.x0)
                bh = float(d.y1 - d.y0)
                if float(d.confidence) < float(p.min_confidence):
                    continue
                if min(bw, bh) < float(p.min_region_px):
                    continue
                if float(p.max_region_ratio) < 1.0 and (bh / float(h)) > float(p.max_region_ratio):
                    continue
                kpts = tuple(float(d.kpts[j]) for j in range(10)) if int(d.has_kpts) else ()
                raw_dets.append(
                    (float(d.x0), float(d.y0), float(d.x1), float(d.y1), float(d.confidence), int(d.frame_index), int(d.has_kpts), kpts)
                )

        # Group observations into synthetic tracks by approximate horizontal position and sort area-descending
        clusters: list[list[tuple[float, float, float, float, float, int, int, tuple[float, ...]]]] = []
        for det in raw_dets:
            cx = 0.5 * (det[0] + det[2])
            placed = False
            for cl in clusters:
                ref_cx = 0.5 * (cl[0][0] + cl[0][2])
                if abs(cx - ref_cx) <= max(40.0, 0.5 * (cl[0][2] - cl[0][0])):
                    cl.append(det)
                    placed = True
                    break
            if not placed:
                clusters.append([det])

        tracks_info: list[tuple[float, float, float, float, float, float]] = []
        for cl in clusters:
            xs0 = [d[0] for d in cl]
            ys0 = [d[1] for d in cl]
            xs1 = [d[2] for d in cl]
            ys1 = [d[3] for d in cl]
            fw = float(np.median([b - a for a, b in zip(xs0, xs1, strict=False)]))
            fh = float(np.median([b - a for a, b in zip(ys0, ys1, strict=False)]))
            cx = float(np.median([0.5 * (a + b) for a, b in zip(xs0, xs1, strict=False)]))
            cy = float(np.median([0.5 * (a + b) for a, b in zip(ys0, ys1, strict=False)]))
            area = fw * fh
            roll = 0.0
            for d in cl:
                if d[6] == 1 and len(d[7]) == 10:
                    roll = math.atan2(d[7][3] - d[7][1], d[7][2] - d[7][0])
                    break
            tracks_info.append((area, cx, cy, fw, fh, roll))

        tracks_info.sort(key=lambda t: (-t[0], t[1]))
        tracks_info = tracks_info[:max_r]
        k = len(tracks_info)

        boxes_out = _f32_view(p.out_crop_boxes, (max_r, n, 4))
        rects_out = _f32_view(p.out_region_rects_norm, (max_r, n, 4))
        weights_out = _f32_view(p.out_frame_weights, (max_r, n))
        areas_out = _f32_view(p.out_track_areas, (max_r,))
        rolls_out = _f32_view(p.out_roll_angles, (max_r, n)) if _ptr_addr(p.out_roll_angles) != 0 else None

        for idx, (area, cx, cy, fw, fh, roll) in enumerate(tracks_info):
            side = max(max(fw, fh) * float(p.crop_factor), 1.0)
            boxes_out[idx, :, 0] = cx - 0.5 * side
            boxes_out[idx, :, 1] = cy - 0.5 * side
            boxes_out[idx, :, 2] = side
            boxes_out[idx, :, 3] = side
            rects_out[idx, :, 0] = 0.5 - 0.5 * (fw / side)
            rects_out[idx, :, 1] = 0.5 - 0.5 * (fh / side)
            rects_out[idx, :, 2] = fw / side
            rects_out[idx, :, 3] = fh / side
            weights_out[idx, :] = 1.0
            areas_out[idx] = area
            if rolls_out is not None:
                rolls_out[idx, :] = roll

        ctypes.cast(_ptr_addr(p.out_num_tracks), ctypes.POINTER(ctypes.c_int32))[0] = k
        self.plan_calls.append(
            {
                "num_frames": n,
                "src_size": (w, h),
                "num_detections": int(p.num_detections),
                "max_regions": max_r,
                "max_region_ratio": float(p.max_region_ratio),
                "flags": int(p.flags),
                "num_tracks": k,
                "options": plan_opts,
                "det_has_kpts": det_has_kpts,
            }
        )
        return QF_OK

    def qf_enhance_crop_regions(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        if int(p.struct_size) != ctypes.sizeof(p) or int(p.dtype) != QF_DTYPE_FP32:
            self._last_error = b"invalid crop params"
            return QF_ERR_INVALID_ARG
        n = int(p.num_frames)
        sh = int(p.src_height)
        sw = int(p.src_width)
        ch = int(p.canvas_height)
        cw = int(p.canvas_width)
        pad_n = int(p.pad_to_frames)
        out_n = pad_n if pad_n > 0 else n
        src = _f32_view(p.src_frames, (n, sh, sw, 3))
        out = _f32_view(p.out_crops, (out_n, ch, cw, 3))
        boxes = _f32_view(p.crop_boxes, (n, 4))

        for fi in range(n):
            bx0 = float(boxes[fi, 0])
            by0 = float(boxes[fi, 1])
            bw = max(1.0, float(boxes[fi, 2]))
            bh = max(1.0, float(boxes[fi, 3]))
            ys = np.clip(np.round(np.linspace(by0, by0 + bh - 1.0, ch)).astype(np.int32), 0, sh - 1)
            xs = np.clip(np.round(np.linspace(bx0, bx0 + bw - 1.0, cw)).astype(np.int32), 0, sw - 1)
            out[fi] = src[fi][ys[:, None], xs[None, :]]
        for fi in range(n, out_n):
            out[fi] = out[n - 1]

        self.crop_calls.append(
            {
                "num_frames": n,
                "canvas_hw": (ch, cw),
                "pad_to_frames": pad_n,
                "out_n": out_n,
                "src_frames_ptr": _ptr_addr(p.src_frames),
            }
        )
        return QF_OK

    def qf_enhance_stitch_regions(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        if int(p.struct_size) != ctypes.sizeof(p) or int(p.dtype) != QF_DTYPE_FP32:
            self._last_error = b"invalid stitch params"
            return QF_ERR_INVALID_ARG
        n = int(p.num_frames)
        fh = int(p.frame_height)
        fw = int(p.frame_width)
        ch = int(p.canvas_height)
        cw = int(p.canvas_width)
        expected_ref_bytes = n * ch * cw * 3 * 4
        if int(p.refined_crops_bytes) < expected_ref_bytes:
            self._last_error = b"refined_crops_bytes too small"
            return QF_ERR_INVALID_ARG

        stitch_opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else None
        base = _f32_view(p.base_frames, (n, fh, fw, 3))
        refined = _f32_view(p.refined_crops, (n, ch, cw, 3))
        out = _f32_view(p.out_frames, (n, fh, fw, 3))
        boxes = _f32_view(p.crop_boxes, (n, 4))
        fweights = (
            _f32_view(p.frame_weights, (n,))
            if _ptr_addr(p.frame_weights) != 0
            else np.ones((n,), dtype=np.float32)
        )

        if _ptr_addr(p.out_frames) != _ptr_addr(p.base_frames):
            out[:] = base
        for fi in range(n):
            w_f = float(fweights[fi])
            if w_f < 1e-4:
                continue
            x0 = max(0, int(round(boxes[fi, 0])))
            y0 = max(0, int(round(boxes[fi, 1])))
            x1 = min(fw, int(round(boxes[fi, 0] + boxes[fi, 2])))
            y1 = min(fh, int(round(boxes[fi, 1] + boxes[fi, 3])))
            if x1 > x0 and y1 > y0:
                ys = np.clip(np.round(np.linspace(0, ch - 1, y1 - y0)).astype(np.int32), 0, ch - 1)
                xs = np.clip(np.round(np.linspace(0, cw - 1, x1 - x0)).astype(np.int32), 0, cw - 1)
                patch = refined[fi][ys[:, None], xs[None, :]].copy()
                if int(p.flags) & enh.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE:
                    patch = np.clip(patch * (1.0 - 0.1 * float(p.de_shine_strength)), 0.0, 1.0)
                if w_f < 1.0:
                    out[fi, y0:y1, x0:x1] = (1.0 - w_f) * out[fi, y0:y1, x0:x1] + w_f * patch
                else:
                    out[fi, y0:y1, x0:x1] = patch

        self.stitch_calls.append(
            {
                "num_frames": n,
                "canvas_hw": (ch, cw),
                "refined_crops_bytes": int(p.refined_crops_bytes),
                "flags": int(p.flags),
                "de_shine_strength": float(p.de_shine_strength),
                "in_place": _ptr_addr(p.out_frames) == _ptr_addr(p.base_frames),
                "options": stitch_opts,
                "frame_weights": [float(fweights[fi]) for fi in range(n)],
                "refined_frame_means": [float(refined[fi].mean()) for fi in range(n)],
            }
        )
        return QF_OK

    def qf_enhance_progressive_step(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        if int(p.struct_size) != ctypes.sizeof(p):
            self._last_error = b"struct_size mismatch"
            return QF_ERR_INVALID_ARG
        mode = int(p.mode)
        if mode == enh.QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS:
            steps = int(p.num_steps)
            if int(p.sigmas_capacity) < steps + 1:
                self._last_error = b"sigmas_capacity too small"
                return QF_ERR_INVALID_ARG
            presets = {
                enh.QF_ENHANCE_CURVE_SIMPLE: [1.0, 0.75, 0.5, 0.25, 0.0],
                enh.QF_ENHANCE_CURVE_CURVED_4STEP: [1.0, 0.72, 0.38, 0.12, 0.0],
                enh.QF_ENHANCE_CURVE_FLEX_STD: [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0],
                enh.QF_ENHANCE_CURVE_FLEX_SHARP: [1.0, 0.8, 0.6, 0.42, 0.15, 0.03, 0.0],
            }
            anchors = presets[int(p.curve_preset)]
            if p.options_json:
                opts = json.loads(p.options_json.decode("utf-8"))
                if "custom_anchors" in opts:
                    anchors = list(opts["custom_anchors"])
            out_v = _f32_view(p.out_video_sigmas, (steps + 1,))
            out_a = _f32_view(p.out_audio_sigmas, (steps + 1,))
            m = len(anchors) - 1
            for i in range(steps + 1):
                idx, rem = divmod(i * m, steps)
                q = anchors[idx] if rem == 0 else (1.0 - rem / steps) * anchors[idx] + (rem / steps) * anchors[idx + 1]
                out_v[i] = _time_snr_shift(float(p.shift_video), q)
                out_a[i] = _time_snr_shift(float(p.shift_audio), q)
            self.progressive_calls.append({"mode": "solve_sigmas", "steps": steps, "preset": int(p.curve_preset)})
            return QF_OK

        if mode == enh.QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV:
            skm1 = float(p.sigma_km1)
            sk = float(p.sigma_k)
            ns = float(p.noise_scale)
            asc = float(p.audio_scale)
            if not math.isfinite(asc) or asc <= 0.0 or skm1 <= sk or sk <= 0.0 or sk > 1.0 - 1e-5:
                self._last_error = b"invalid handoff scalars"
                return QF_ERR_INVALID_ARG
            v_n = int(p.video_numel)
            v_x0 = _f32_view(p.video_x0_high, (v_n,))
            v_noise = _f32_view(p.video_noise_high, (v_n,))
            v_out = _f32_view(p.out_video_resume, (v_n,))
            v_xk = sk * ns * v_noise + (1.0 - sk) * v_x0
            v_out[:] = v_xk / (1.0 - sk)

            a_n = int(p.audio_numel)
            if a_n > 0:
                a_x = _f32_view(p.audio_x_km1, (a_n,))
                a_x0 = _f32_view(p.audio_x0_km1, (a_n,))
                a_out = _f32_view(p.out_audio_resume, (a_n,))
                a_xk = a_x + ((sk - skm1) / skm1) * (a_x - a_x0)
                a_out[:] = a_xk / ((1.0 - sk) * asc)
            self.progressive_calls.append(
                {"mode": "handoff_av", "sigma_km1": skm1, "sigma_k": sk, "audio_scale": asc, "audio_numel": a_n}
            )
            return QF_OK

        self._last_error = b"unknown mode"
        return QF_ERR_INVALID_ARG


def _make_fake_ort_module(run_fn: Any, *, input_hw: tuple[int, int] = (640, 640)) -> types.ModuleType:
    mod = types.ModuleType("onnxruntime")
    mod.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]

    class _FakeSess:
        def __init__(self, path: str, providers: list[str] | None = None) -> None:
            self.path = path
            self.providers = providers or []

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="input", shape=[1, 3, input_hw[0], input_hw[1]])]

        def run(self, _out_names: Any, feed: dict[str, Any]) -> Any:
            return run_fn(self.path, feed)

    mod.InferenceSession = _FakeSess  # type: ignore[attr-defined]
    return mod


# ── S01: Optional 4-Symbol Enhance Binding & 53-Symbol Legacy Fail-Closed ────


def test_optional_enhance_binding(fake_qf_lib: FakeQFLib, tmp_path: Path) -> None:
    # Required core C-API signature count stays strictly frozen at 25
    assert len(capi._CAPI_SIGNATURES) == 25
    assert len(enh.ENHANCE_CAPI_SYMBOL_NAMES) == 4
    assert len(capi._OPTIONAL_ENHANCE_CAPI_SIGNATURES) == 4
    assert enh.ENHANCE_CAPI_SYMBOL_NAMES == tuple(
        name for name, _, _ in capi._OPTIONAL_ENHANCE_CAPI_SIGNATURES
    )
    for removed in (
        "_FallbackQFRegionDet",
        "_FallbackQFEnhancePlanRegionsParams",
        "_FallbackQFEnhanceCropRegionsParams",
        "_FallbackQFEnhanceStitchRegionsParams",
        "_FallbackQFEnhanceProgressiveStepParams",
        "_resolve_capi_structs",
        "_optional_enhance_signatures",
    ):
        assert not hasattr(enh, removed), f"Redundant fallback symbol {removed!r} must stay deleted"
    assert enh.bind_enhance_api(None) is False

    # Legacy 53-symbol library binds cleanly via loader._bind, but has_enhance_api is False
    bound_legacy = loader._bind(fake_qf_lib)
    assert bound_legacy is fake_qf_lib
    assert enh.has_enhance_api(bound_legacy) is False
    assert enh.bind_enhance_api(bound_legacy) is False

    # Partial 56-symbol library also fails closed
    partial_lib = _MockEnhanceLib(omit=("qf_enhance_progressive_step",))
    assert enh.bind_enhance_api(partial_lib) is False
    assert enh.has_enhance_api(partial_lib) is False

    # Full 57-symbol mock library binds all 4 optional symbols cleanly
    lib57 = _MockEnhanceLib()
    assert enh.bind_enhance_api(lib57) is True
    assert enh.has_enhance_api(lib57) is True

    frames = np.full((2, 64, 64, 3), 0.5, dtype=np.float32)
    dummy_onnx = tmp_path / "2.5g_bnkps.onnx"
    dummy_onnx.write_bytes(b"fake-onnx")

    # Legacy 53-symbol library MUST fail closed with UnsupportedError on every active enhance entry
    with pytest.raises(UnsupportedError, match="quantfunc update"):
        enh.detect_face_tracks(frames, enh.FaceDetectConfig(detector=dummy_onnx), lib=bound_legacy)

    track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=2,
        src_size=(64, 64),
        num_tracks=1,
        crop_boxes=np.array([[[8.0, 8.0, 32.0, 32.0], [8.0, 8.0, 32.0, 32.0]]], dtype=np.float32),
        region_rects_norm=np.array([[[0.25, 0.25, 0.5, 0.5], [0.25, 0.25, 0.5, 0.5]]], dtype=np.float32),
        frame_weights=np.ones((1, 2), dtype=np.float32),
        roll_angles=None,
        track_areas=(256.0,),
    )
    noop_backend = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 0),
        encode_crops=lambda c: c,
        sample_crops=lambda lat, **_kw: lat,
        decode_crops=lambda lat: lat,
    )
    with pytest.raises(UnsupportedError, match="quantfunc update"):
        enh.refine_regions(
            frames,
            track,
            backend=noop_backend,
            config=enh.RegionRefineConfig(enabled=True, canvas_size=64, steps=1),
            lib=bound_legacy,
        )
    with pytest.raises(UnsupportedError, match="quantfunc update"):
        enh.solve_progressive_sigmas(4, lib=bound_legacy)
    with pytest.raises(UnsupportedError, match="quantfunc update"):
        enh.progressive_handoff_av(
            np.zeros((1, 4), dtype=np.float32),
            np.ones((1, 4), dtype=np.float32),
            sigma_km1=0.9,
            sigma_k=0.6,
            lib=bound_legacy,
        )

    # Disabled refinement on legacy library is zero-copy and never touches native symbols
    out_disabled = enh.refine_regions(
        frames,
        None,
        backend=None,
        config=enh.RegionRefineConfig(enabled=False),
        lib=bound_legacy,
    )
    assert out_disabled is frames


# ── S02: Config Defaults & Strict Boundary Validation ────────────────────────


def test_enhance_configs_validation() -> None:
    det_default = enh.FaceDetectConfig()
    assert det_default.detector == "2.5g_bnkps.onnx"
    assert det_default.detector == enh.DEFAULT_DETECTOR_FILENAME
    assert det_default.max_faces == 4
    assert det_default.detect_stride == 4
    assert det_default.confidence == pytest.approx(0.35)
    assert det_default.crop_factor == pytest.approx(2.0)
    assert det_default.align_face is True
    assert det_default.min_face_px == 24
    assert det_default.max_face_ratio == pytest.approx(1.0)
    assert det_default.device is None
    assert det_default.shot_cut_detect is True

    ref_default = enh.RegionRefineConfig()
    assert ref_default.enabled is True
    assert ref_default.canvas_size == 512
    assert ref_default.steps == 2
    assert ref_default.denoise == pytest.approx(0.35)
    assert ref_default.de_shine == pytest.approx(0.0)
    assert ref_default.color_match == pytest.approx(0.85)
    assert ref_default.mask_mode == "face_ellipse"
    assert ref_default.cfg == pytest.approx(1.0)
    assert ref_default.seed == 0
    assert ref_default.adaptive_denoise is True
    assert ref_default.identity_anchor is True
    assert ref_default.chunk_frames == 260
    assert ref_default.overlap_frames == 9

    combo = enh.FaceRefineConfig()
    assert combo.enabled is True
    assert combo.shot_cut_detect is True
    assert combo.adaptive_denoise is True
    assert combo.identity_anchor is True
    assert combo.chunk_frames == 260
    assert combo.overlap_frames == 9
    assert combo.detector == "2.5g_bnkps.onnx"
    assert combo.to_detect_config() == det_default
    assert combo.to_refine_config() == ref_default
    assert enh.FaceRefineConfig.from_configs(det_default, ref_default) == combo

    # Explicit enabled=False stays backward compatible
    assert enh.RegionRefineConfig(enabled=False).enabled is False
    assert enh.FaceRefineConfig(enabled=False).enabled is False

    # Boundary valid values
    assert enh.FaceDetectConfig(detector=None, max_faces=1, detect_stride=1, min_face_px=0, max_face_ratio=10.0).max_faces == 1
    assert enh.FaceDetectConfig(max_faces=16, detect_stride=16, min_face_px=2048, align_face=False, shot_cut_detect=False).max_faces == 16
    assert (
        enh.RegionRefineConfig(
            enabled=True,
            canvas_size=64,
            steps=0,
            denoise=0.0,
            de_shine=1.0,
            mask_mode="full_crop",
            adaptive_denoise=False,
            identity_anchor=False,
            chunk_frames=17,
            overlap_frames=5,
        ).steps
        == 0
    )
    assert enh.RegionRefineConfig(chunk_frames=365, overlap_frames=64).chunk_frames == 365

    # Negative FaceDetectConfig checks
    for bad_mf in (0, -1, 17, True, 2.5):
        with pytest.raises(ValueError, match="max_faces"):
            enh.FaceDetectConfig(max_faces=bad_mf)  # type: ignore[arg-type]
    for bad_st in (0, -2, 17, True, 4.0):
        with pytest.raises(ValueError, match="detect_stride"):
            enh.FaceDetectConfig(detect_stride=bad_st)  # type: ignore[arg-type]
    for bad_conf in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="confidence"):
            enh.FaceDetectConfig(confidence=bad_conf)  # type: ignore[arg-type]
    for bad_cf in (1.0, 6.5, float("nan"), True):
        with pytest.raises(ValueError, match="crop_factor"):
            enh.FaceDetectConfig(crop_factor=bad_cf)  # type: ignore[arg-type]
    for bad_ratio in (0.0, -0.5, 10.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_face_ratio"):
            enh.FaceDetectConfig(max_face_ratio=bad_ratio)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="align_face"):
        enh.FaceDetectConfig(align_face=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_face_px"):
        enh.FaceDetectConfig(min_face_px=-4)
    with pytest.raises(ValueError, match="detector"):
        enh.FaceDetectConfig(detector="bad\x00.onnx")
    with pytest.raises(ValueError, match="device"):
        enh.FaceDetectConfig(device=" ")
    with pytest.raises(ValueError, match="shot_cut_detect"):
        enh.FaceDetectConfig(shot_cut_detect=1)  # type: ignore[arg-type]

    # Negative RegionRefineConfig & FaceRefineConfig checks
    for bad_dn in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="denoise"):
            enh.RegionRefineConfig(denoise=bad_dn)  # type: ignore[arg-type]
    for bad_ds in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="de_shine"):
            enh.RegionRefineConfig(de_shine=bad_ds)
    for bad_cm in (-0.1, 1.1, float("inf")):
        with pytest.raises(ValueError, match="color_match"):
            enh.RegionRefineConfig(color_match=bad_cm)
    with pytest.raises(ValueError, match="mask_mode"):
        enh.RegionRefineConfig(mask_mode="triangle")
    with pytest.raises(ValueError, match="cfg"):
        enh.RegionRefineConfig(cfg=0.5)
    with pytest.raises(ValueError, match="canvas_size"):
        enh.RegionRefineConfig(canvas_size=32)
    with pytest.raises(ValueError, match="steps"):
        enh.RegionRefineConfig(steps=-1)
    with pytest.raises(ValueError, match="seed"):
        enh.RegionRefineConfig(seed=-1)
    with pytest.raises(ValueError, match="adaptive_denoise"):
        enh.RegionRefineConfig(adaptive_denoise=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="identity_anchor"):
        enh.RegionRefineConfig(identity_anchor=0)  # type: ignore[arg-type]
    for bad_cf in (16, 366, True, 65.0):
        with pytest.raises(ValueError, match="chunk_frames"):
            enh.RegionRefineConfig(chunk_frames=bad_cf)  # type: ignore[arg-type]
    for bad_ov in (3, 4, 65, True, 9.0):
        with pytest.raises(ValueError, match="overlap_frames"):
            enh.RegionRefineConfig(overlap_frames=bad_ov)  # type: ignore[arg-type]
    for cf_v, ov_v in ((20, 20), (20, 25), (64, 64)):
        with pytest.raises(ValueError, match="overlap_frames"):
            enh.RegionRefineConfig(chunk_frames=cf_v, overlap_frames=ov_v)
    with pytest.raises(ValueError, match="max_faces"):
        enh.FaceRefineConfig(max_faces=0)


# ── S03: Decoupled Detection, 3 ONNX Backends (Zero ultralytics), & 4 Heterogeneous SdkRefineBackends ─


def test_sdk_decoupled_detect_and_heterogeneous_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enh.clear_detector_cache()
    lib57 = _MockEnhanceLib()

    # Block ultralytics completely to prove ONNX detectors have ZERO ultralytics dependency
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    frames_9 = np.full((9, 128, 128, 3), 0.25, dtype=np.float32)

    # (1) SCRFD-2.5G ONNX (default 2.5g_bnkps.onnx) strided detection + 5-pt keypoints
    scrfd_path = tmp_path / "2.5g_bnkps.onnx"
    scrfd_path.write_bytes(b"mock-scrfd-onnx")
    scrfd_frames_seen: list[int] = []

    def _mock_scrfd_run(_path: str, _feed: dict[str, Any]) -> list[np.ndarray]:
        scrfd_frames_seen.append(1)
        # Strides 8, 16, 32 on 64x64 input with 2 anchors/cell -> cells 64, 16, 4 -> M=128, 32, 8
        sc8 = np.zeros((128, 1), dtype=np.float32)
        bb8 = np.zeros((128, 4), dtype=np.float32)
        kp8 = np.zeros((128, 10), dtype=np.float32)
        # Put a strong tilted face at grid cell (gx=4, gy=4) -> center (32, 32) in 64x64 space
        idx_big = (4 * 8 + 4) * 2
        sc8[idx_big, 0] = 0.92
        bb8[idx_big] = [2.0, 2.0, 2.0, 2.0]  # box [16..48] -> [32..96] in 128x128
        kp8[idx_big] = [-0.5, -0.4, 0.5, -0.2, 0.0, 0.0, -0.4, 0.4, 0.4, 0.5]
        return [
            sc8,
            np.zeros((32, 1), dtype=np.float32),
            np.zeros((8, 1), dtype=np.float32),
            bb8,
            np.zeros((32, 4), dtype=np.float32),
            np.zeros((8, 4), dtype=np.float32),
            kp8,
            np.zeros((32, 10), dtype=np.float32),
            np.zeros((8, 10), dtype=np.float32),
        ]

    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_mock_scrfd_run, input_hw=(64, 64)))
    bundle_scrfd = enh.detect_face_tracks(
        frames_9,
        enh.FaceDetectConfig(detector=scrfd_path, detect_stride=4, max_faces=4, align_face=True),
        lib=lib57,
    )
    # N=9, stride=4 -> sampled frames {0, 4, 8} => exactly 3 detector invocations
    assert len(scrfd_frames_seen) == 3
    assert bundle_scrfd.schema_version == 1
    assert bundle_scrfd.kind == "face"
    assert bundle_scrfd.num_frames == 9
    assert bundle_scrfd.src_size == (128, 128)
    assert bundle_scrfd.num_tracks == 1
    assert bundle_scrfd.roll_angles is not None
    assert bundle_scrfd.meta["backend"] == "onnx_scrfd"
    assert bundle_scrfd.meta["has_kpts"] is True
    assert sys.modules.get("ultralytics") is None
    # Dict schema isomorphism roundtrip
    as_dict = bundle_scrfd.to_dict()
    rebuilt = enh.RegionTrackBundle.from_dict(as_dict)
    assert rebuilt.num_tracks == 1 and rebuilt.src_size == (128, 128)

    # (2) YuNet ONNX (12-tensor raw output + 5-pt keypoints)
    yunet_path = tmp_path / "face_detection_yunet_2023mar.onnx"
    yunet_path.write_bytes(b"mock-yunet-onnx")

    def _mock_yunet_run(_path: str, _feed: dict[str, Any]) -> list[np.ndarray]:
        cls8 = np.zeros((1, 64, 1), dtype=np.float32)
        obj8 = np.zeros((1, 64, 1), dtype=np.float32)
        box8 = np.zeros((1, 64, 4), dtype=np.float32)
        kps8 = np.zeros((1, 64, 10), dtype=np.float32)
        cell = 4 * 8 + 4
        cls8[0, cell, 0] = 0.9
        obj8[0, cell, 0] = 0.9
        box8[0, cell] = [0.0, 0.0, math.log(3.0), math.log(3.0)]
        kps8[0, cell] = [-0.5, -0.3, 0.5, -0.3, 0.0, 0.0, -0.3, 0.4, 0.3, 0.4]
        return [
            cls8,
            np.zeros((1, 16, 1), dtype=np.float32),
            np.zeros((1, 4, 1), dtype=np.float32),
            obj8,
            np.zeros((1, 16, 1), dtype=np.float32),
            np.zeros((1, 4, 1), dtype=np.float32),
            box8,
            np.zeros((1, 16, 4), dtype=np.float32),
            np.zeros((1, 4, 4), dtype=np.float32),
            kps8,
            np.zeros((1, 16, 10), dtype=np.float32),
            np.zeros((1, 4, 10), dtype=np.float32),
        ]

    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_mock_yunet_run, input_hw=(64, 64)))
    bundle_yunet = enh.detect_face_tracks(
        frames_9[:1],
        enh.FaceDetectConfig(detector=yunet_path, max_faces=2),
        lib=lib57,
    )
    assert bundle_yunet.num_tracks == 1
    assert bundle_yunet.meta["backend"] == "onnx_yunet"
    assert bundle_yunet.meta["has_kpts"] is True
    assert sys.modules.get("ultralytics") is None

    # (3) YOLOv11-face-5kp ONNX ([1, 20, N] head with 5-pt keypoints)
    yolo_path = tmp_path / "yolov11n-face-5kp.onnx"
    yolo_path.write_bytes(b"mock-yolo-onnx")

    def _mock_yolo_run(_path: str, _feed: dict[str, Any]) -> list[np.ndarray]:
        out = np.zeros((1, 20, 5), dtype=np.float32)
        out[0, :, 0] = [
            32.0, 32.0, 24.0, 24.0, 0.88,
            26.0, 28.0, 0.99, 38.0, 28.0, 0.99, 32.0, 33.0, 0.99, 28.0, 38.0, 0.99, 36.0, 38.0, 0.99,
        ]
        return [out]

    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_mock_yolo_run, input_hw=(64, 64)))
    bundle_yolo = enh.detect_face_tracks(
        frames_9[:1],
        enh.FaceDetectConfig(detector=yolo_path, max_faces=2),
        lib=lib57,
    )
    assert bundle_yolo.num_tracks == 1
    assert bundle_yolo.meta["backend"] == "onnx_yolo"
    assert bundle_yolo.meta["has_kpts"] is True
    assert sys.modules.get("ultralytics") is None

    # (4) Heterogeneous SdkRefineBackend A: AutoencoderKLFlux2 (BN + 2x2 patchify/unpatchify, 2D B=1)
    fake_flux2_vae = SimpleNamespace(
        bn=SimpleNamespace(
            running_mean=torch.linspace(-0.2, 0.2, 128, dtype=torch.float32),
            running_var=torch.full((128,), 1.44, dtype=torch.float32),
            eps=1e-4,
        ),
        config=SimpleNamespace(batch_norm_eps=1e-4),
    )
    bn_stats = vae_bn_stats(fake_flux2_vae)
    assert bn_stats is not None
    bn_mean, bn_var, bn_eps = bn_stats
    bn_std = torch.sqrt(bn_var + bn_eps).view(1, 128, 1, 1)
    bn_mean_v = bn_mean.view(1, 128, 1, 1)
    flux2_log: list[tuple[str, tuple[int, ...]]] = []

    def _flux2_encode(crops: np.ndarray) -> list[torch.Tensor]:
        # Strict B=1 frame-by-frame encoding with 2x2 patchify + BN normalization
        latents: list[torch.Tensor] = []
        for fi in range(crops.shape[0]):
            # Synthetic 32-ch VAE spatial encode (downscale 8x -> [1, 32, H/8, W/8])
            c_t = torch.from_numpy(crops[fi : fi + 1]).permute(0, 3, 1, 2)
            base_val = (
                c_t.mean(dim=(1, 2, 3), keepdim=True)
                .expand(1, 32, c_t.shape[2] // 8, c_t.shape[3] // 8)
                .contiguous()
            )
            patched = patchify_flux2_latents(base_val)  # [1, 128, H/16, W/16]
            normed = (patched - bn_mean_v) / bn_std
            flux2_log.append(("encode_b1", tuple(normed.shape)))
            latents.append(normed)
        return latents

    def _flux2_sample(lats: list[torch.Tensor], *, steps: int, denoise: float, seed: int, cfg: float) -> list[torch.Tensor]:
        assert steps == 2 and denoise == pytest.approx(0.30) and cfg == pytest.approx(1.0) and seed >= 0
        return [lat + 0.25 for lat in lats]

    def _flux2_decode(lats: list[torch.Tensor]) -> np.ndarray:
        outs: list[np.ndarray] = []
        for lat in lats:
            denorm = lat * bn_std + bn_mean_v
            unpatched = unpatchify_flux2_latents(denorm)  # [1, 32, H/8, W/8]
            flux2_log.append(("decode_b1", tuple(unpatched.shape)))
            h_px, w_px = unpatched.shape[2] * 8, unpatched.shape[3] * 8
            pix = np.full((1, h_px, w_px, 3), float(unpatched.mean().item()), dtype=np.float32)
            outs.append(np.clip(pix, 0.0, 1.0))
        return np.concatenate(outs, axis=0)

    flux2_backend = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (((sz + 15) // 16) * 16, ((sz + 15) // 16) * 16, 0),
        encode_crops=_flux2_encode,
        sample_crops=_flux2_sample,
        decode_crops=_flux2_decode,
        name="flux2_bn_patchify",
    )
    assert isinstance(flux2_backend, enh.SdkRefineBackend)
    rgba_2f = np.full((2, 128, 128, 4), 0.25, dtype=np.float32)
    rgba_2f[..., 3] = np.linspace(0.1, 0.9, 128, dtype=np.float32)[None, :, None]
    track_2f = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=2,
        src_size=(128, 128),
        num_tracks=1,
        crop_boxes=bundle_scrfd.crop_boxes[:, :2],
        region_rects_norm=bundle_scrfd.region_rects_norm[:, :2],
        frame_weights=bundle_scrfd.frame_weights[:, :2],
        roll_angles=bundle_scrfd.roll_angles[:, :2] if bundle_scrfd.roll_angles is not None else None,
        track_areas=bundle_scrfd.track_areas,
    )
    out_rgba = enh.refine_regions(
        rgba_2f,
        track_2f,
        backend=flux2_backend,
        config=enh.RegionRefineConfig(enabled=True, canvas_size=64, steps=2, denoise=0.30),
        lib=lib57,
    )
    assert out_rgba.shape == (2, 128, 128, 4)
    # RGBA alpha preserved losslessly bit-for-bit!
    assert np.array_equal(out_rgba[..., 3], rgba_2f[..., 3])
    assert any(tag == "encode_b1" and shp == (1, 128, 4, 4) for tag, shp in flux2_log)
    assert any(tag == "decode_b1" and shp == (1, 32, 8, 8) for tag, shp in flux2_log)

    # (5) Heterogeneous SdkRefineBackend B: Wan-style (latents_mean/std + 4k+1 pad_to_frames -> strict [:N] slice)
    wan_mean = np.linspace(-0.3, 0.3, 16, dtype=np.float32).reshape(1, 16, 1, 1, 1)
    wan_std = np.full((1, 16, 1, 1, 1), 1.25, dtype=np.float32)
    wan_seen_pad: list[int] = []

    wan_backend = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (((sz + 15) // 16) * 16, ((sz + 15) // 16) * 16, ((n - 1 + 3) // 4) * 4 + 1),
        encode_crops=lambda crops: (
            wan_seen_pad.append(crops.shape[0])
            or (np.full((1, 16, crops.shape[0], 4, 4), float(crops.mean()), dtype=np.float32) - wan_mean) / wan_std
        ),
        sample_crops=lambda lat, **_kw: lat + 0.1,
        # Intentionally returns all padded frames (5) to prove refine_regions slices [:N] (=3) before stitch!
        decode_crops=lambda lat: np.clip(
            np.full((lat.shape[2], 64, 64, 3), float((lat * wan_std + wan_mean).mean()), dtype=np.float32),
            0.0,
            1.0,
        ),
        name="wan_4k1",
    )
    track_3f = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=3,
        src_size=(128, 128),
        num_tracks=1,
        crop_boxes=bundle_scrfd.crop_boxes[:, :3],
        region_rects_norm=bundle_scrfd.region_rects_norm[:, :3],
        frame_weights=bundle_scrfd.frame_weights[:, :3],
        roll_angles=None,
        track_areas=bundle_scrfd.track_areas,
    )
    out_wan = enh.refine_regions(
        frames_9[:3],
        track_3f,
        backend=wan_backend,
        config=enh.RegionRefineConfig(enabled=True, canvas_size=64, steps=2, denoise=0.30),
        lib=lib57,
    )
    assert wan_seen_pad == [5]  # N=3 padded to 4k+1 = 5
    assert out_wan.shape == (3, 128, 128, 3)
    assert lib57.stitch_calls[-1]["refined_crops_bytes"] == 3 * 64 * 64 * 3 * 4
    assert lib57.stitch_calls[-1]["in_place"] is True

    # (6) Heterogeneous SdkRefineBackend C & D: H3-style AV placeholder & LTX-style 8k+1 alignment
    av_calls: list[dict[str, Any]] = []

    def _av_encode(crops: np.ndarray) -> dict[str, Any]:
        return {"video": crops.copy(), "audio_placeholder": np.zeros((1, 8, 4), dtype=np.float32)}

    def _av_sample(lat: dict[str, Any], **kw: Any) -> dict[str, Any]:
        av_calls.append({"has_audio_placeholder": "audio_placeholder" in lat, **kw})
        return {"video": np.clip(lat["video"] + 0.2, 0.0, 1.0), "audio_placeholder": lat["audio_placeholder"]}

    def _av_decode(lat: dict[str, Any], n_frames: int) -> np.ndarray:
        return lat["video"][:n_frames]

    ltx_backend = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (((sz + 31) // 32) * 32, ((sz + 31) // 32) * 32, ((n - 1 + 7) // 8) * 8 + 1),
        encode_crops=_av_encode,
        sample_crops=_av_sample,
        decode_crops=_av_decode,
        name="ltx_av_8k1",
    )
    out_ltx = enh.refine_regions(
        frames_9,
        bundle_scrfd,
        backend=ltx_backend,
        config=enh.RegionRefineConfig(enabled=True, canvas_size=64, steps=2, denoise=0.30, de_shine=0.4),
        lib=lib57,
    )
    assert out_ltx.shape == (9, 128, 128, 3)
    assert av_calls[-1]["has_audio_placeholder"] is True
    assert lib57.crop_calls[-1]["pad_to_frames"] == 9  # 8*1 + 1 = 9
    assert bool(lib57.stitch_calls[-1]["flags"] & enh.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE) is True

    # (7) Zero-diffusion steps=0 pure de-shine mode: 0 backend encode/sample/decode calls
    zero_step_calls: list[str] = []
    spy_backend = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: zero_step_calls.append("encode") or c,
        sample_crops=lambda lat, **_kw: zero_step_calls.append("sample") or lat,
        decode_crops=lambda lat: zero_step_calls.append("decode") or lat,
    )
    out_deshine = enh.refine_regions(
        frames_9[:2],
        track_2f,
        backend=spy_backend,
        config=enh.RegionRefineConfig(enabled=True, canvas_size=64, steps=0, de_shine=0.5),
        lib=lib57,
    )
    assert out_deshine.shape == (2, 128, 128, 3)
    assert zero_step_calls == []
    assert bool(lib57.stitch_calls[-1]["flags"] & enh.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE) is True

    # (8) Empty track (num_tracks=0) zero-copy passthrough
    empty_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=2,
        src_size=(128, 128),
        num_tracks=0,
        crop_boxes=np.empty((0, 2, 4), dtype=np.float32),
        region_rects_norm=np.empty((0, 2, 4), dtype=np.float32),
        frame_weights=np.empty((0, 2), dtype=np.float32),
        roll_angles=None,
        track_areas=(),
    )
    frames_2 = frames_9[:2]
    out_empty = enh.refine_regions(
        frames_2,
        empty_track,
        backend=spy_backend,
        config=enh.RegionRefineConfig(enabled=True, canvas_size=64, steps=2),
        lib=lib57,
    )
    assert out_empty is frames_2
    assert zero_step_calls == []

    # (9) Progressive sigmas + audio_scale=4.0 zero-restart handoff & mutation arm
    v_sig, a_sig = enh.solve_progressive_sigmas(4, curve_preset="curved_4step", shift_video=12.0, shift_audio=3.0, lib=lib57)
    assert v_sig == pytest.approx([1.0, 0.968610, 0.880309, 0.620690, 0.0], abs=1e-5)
    assert a_sig == pytest.approx([1.0, 0.885246, 0.647727, 0.290323, 0.0], abs=1e-5)

    rng = np.random.default_rng(2027)
    v_x0 = rng.standard_normal((1, 24, 4, 8, 8)).astype(np.float32)
    v_noise_a = rng.standard_normal((1, 24, 4, 8, 8)).astype(np.float32)
    v_noise_b = rng.standard_normal((1, 24, 4, 8, 8)).astype(np.float32)
    a_x = rng.standard_normal((1, 8, 16)).astype(np.float32)
    a_x0 = rng.standard_normal((1, 8, 16)).astype(np.float32)

    sigma_km1, sigma_k, audio_scale = 0.885246, 0.647727, 4.0
    v_res_a, a_res_a = enh.progressive_handoff_av(
        v_x0,
        v_noise_a,
        sigma_km1=sigma_km1,
        sigma_k=sigma_k,
        audio_x_km1=a_x,
        audio_x0_km1=a_x0,
        audio_scale=audio_scale,
        lib=lib57,
    )
    _, a_res_b = enh.progressive_handoff_av(
        v_x0,
        v_noise_b,
        sigma_km1=sigma_km1,
        sigma_k=sigma_k,
        audio_x_km1=a_x,
        audio_x0_km1=a_x0,
        audio_scale=audio_scale,
        lib=lib57,
    )
    assert a_res_a is not None and a_res_b is not None
    # Changing video noise leaves resumed audio bit-for-bit identical (zero audio restart)
    assert np.array_equal(a_res_a, a_res_b)
    # Downstream process_latent_in(*audio_scale) + noise_scaling(*(1 - sigma_k)) recovers exact Euler audio_x_k
    expected_a_xk = a_x + ((sigma_k - sigma_km1) / sigma_km1) * (a_x - a_x0)
    restored_a_xk = a_res_a * audio_scale * (1.0 - sigma_k)
    assert np.max(np.abs(restored_a_xk - expected_a_xk)) < 1e-5

    # Video-only handoff (audio=None) succeeds cleanly
    v_only, a_only = enh.progressive_handoff_av(v_x0, v_noise_a, sigma_km1=sigma_km1, sigma_k=sigma_k, lib=lib57)
    assert v_only.shape == v_x0.shape and a_only is None

    # Mutation arm: forgetting audio_scale=4.0 (hardcoding 1.0) MUST fail exact restoration by 4x!
    _, a_res_mut = enh.progressive_handoff_av(
        v_x0,
        v_noise_a,
        sigma_km1=sigma_km1,
        sigma_k=sigma_k,
        audio_x_km1=a_x,
        audio_x0_km1=a_x0,
        audio_scale=1.0,
        lib=lib57,
    )
    assert a_res_mut is not None
    with pytest.raises(AssertionError):
        assert np.max(np.abs(a_res_mut * audio_scale * (1.0 - sigma_k) - expected_a_xk)) < 1e-5

    enh.clear_detector_cache()


# ── S03b: Negative Track Mismatches, Malformed ONNX, Oversized .onnx, Path & Layering Guards ─


def test_sdk_mismatch_track_malformed_onnx_and_oversize_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib57 = _MockEnhanceLib()
    frames = np.full((4, 64, 64, 3), 0.5, dtype=np.float32)
    noop_backend = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c,
        sample_crops=lambda lat, **_kw: lat,
        decode_crops=lambda lat: lat,
    )

    valid_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=4,
        src_size=(64, 64),
        num_tracks=1,
        crop_boxes=np.tile(np.array([[[8.0, 8.0, 32.0, 32.0]]], dtype=np.float32), (1, 4, 1)),
        region_rects_norm=np.tile(np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32), (1, 4, 1)),
        frame_weights=np.ones((1, 4), dtype=np.float32),
        roll_angles=None,
        track_areas=(256.0,),
    )

    # (1) region_track mismatches & schema errors rejected BEFORE touching native C-API
    with pytest.raises(ValueError, match="region_track"):
        enh.refine_regions(frames, None, backend=noop_backend, config=enh.RegionRefineConfig(enabled=True), lib=lib57)

    # Mismatched num_frames (track has 4, frames has 2)
    with pytest.raises(ValueError, match="num_frames"):
        enh.refine_regions(
            frames[:2], valid_track, backend=noop_backend, config=enh.RegionRefineConfig(enabled=True), lib=lib57
        )

    # Mismatched src_size (track has 64x64, frames has 96x64)
    frames_wrong_sz = np.full((4, 96, 64, 3), 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match="src_size"):
        enh.refine_regions(
            frames_wrong_sz, valid_track, backend=noop_backend, config=enh.RegionRefineConfig(enabled=True), lib=lib57
        )

    # Wrong schema_version (3) / v2 malformed segments / NaN crop_boxes / bw < 1.0 / out-of-range weights / non-descending areas
    bad_schema = valid_track.to_dict()
    bad_schema["schema_version"] = 3
    with pytest.raises(ValueError, match="schema_version"):
        enh.RegionTrackBundle.from_dict(bad_schema)

    bad_v2_missing_segs = valid_track.to_dict()
    bad_v2_missing_segs["schema_version"] = 2
    with pytest.raises(ValueError, match="segments"):
        enh.RegionTrackBundle.from_dict(bad_v2_missing_segs)

    bad_nan = valid_track.to_dict()
    bad_nan["crop_boxes"] = valid_track.crop_boxes.copy()
    bad_nan["crop_boxes"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        enh.RegionTrackBundle.from_dict(bad_nan)

    bad_bw = valid_track.to_dict()
    bad_bw["crop_boxes"] = valid_track.crop_boxes.copy()
    bad_bw["crop_boxes"][0, 0, 2] = 0.5
    with pytest.raises(ValueError, match="width/height"):
        enh.RegionTrackBundle.from_dict(bad_bw)

    bad_w = valid_track.to_dict()
    bad_w["frame_weights"] = np.full((1, 4), 1.5, dtype=np.float32)
    with pytest.raises(ValueError, match="frame_weights"):
        enh.RegionTrackBundle.from_dict(bad_w)

    with pytest.raises(ValueError, match="non-increasing"):
        enh.RegionTrackBundle(
            schema_version=1,
            kind="face",
            num_frames=1,
            src_size=(64, 64),
            num_tracks=2,
            crop_boxes=np.tile(np.array([[[8.0, 8.0, 32.0, 32.0]]], dtype=np.float32), (2, 1, 1)),
            region_rects_norm=np.tile(np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32), (2, 1, 1)),
            frame_weights=np.ones((2, 1), dtype=np.float32),
            roll_angles=None,
            track_areas=(100.0, 400.0),
        )
    assert lib57.crop_calls == [] and lib57.stitch_calls == []

    # (2) Malformed ONNX outputs: wrong rank, NaN boxes, negative width/height
    with pytest.raises(ValueError, match="2D or 3D"):
        enh.decode_yolo_onnx_outputs(
            [np.zeros((1, 1, 5, 10), dtype=np.float32)],
            confidence=0.3,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            src_w=64,
            src_h=64,
            frame_index=0,
        )
    with pytest.raises(ValueError, match="NaN or Inf"):
        enh.decode_yolo_onnx_outputs(
            [np.array([[[32.0, 32.0, float("nan"), 10.0, 0.9]]], dtype=np.float32)],
            confidence=0.3,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            src_w=64,
            src_h=64,
            frame_index=0,
        )
    with pytest.raises(ValueError, match="negative width or height"):
        enh.decode_yolo_onnx_outputs(
            [np.array([[[32.0, 32.0, -10.0, 10.0, 0.9]]], dtype=np.float32)],
            confidence=0.3,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            src_w=64,
            src_h=64,
            frame_index=0,
        )
    with pytest.raises(ValueError, match="negative width or height"):
        enh.decode_yunet_outputs(
            [np.array([[10.0, 10.0, 20.0, -5.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.9]], dtype=np.float32)],
            input_hw=(64, 64),
            confidence=0.3,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            src_w=64,
            src_h=64,
            frame_index=0,
        )
    with pytest.raises(ValueError, match="NaN or Inf"):
        bad_scrfd_sc = np.full((128, 1), float("nan"), dtype=np.float32)
        enh.decode_scrfd_outputs(
            [
                bad_scrfd_sc,
                np.zeros((32, 1), dtype=np.float32),
                np.zeros((8, 1), dtype=np.float32),
                np.zeros((128, 4), dtype=np.float32),
                np.zeros((32, 4), dtype=np.float32),
                np.zeros((8, 4), dtype=np.float32),
            ],
            input_hw=(64, 64),
            confidence=0.3,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            src_w=64,
            src_h=64,
            frame_index=0,
        )

    # (3) Oversized .onnx (> 512 MiB), missing file, broken symlink, symlink escape, bad ext
    big_onnx = tmp_path / "huge.onnx"
    big_onnx.write_bytes(b"hdr")
    real_stat = os.stat
    big_real = os.path.realpath(str(big_onnx))

    def _fake_stat(p: Any, *a: Any, **kw: Any) -> Any:
        st = real_stat(p, *a, **kw)
        if os.path.realpath(os.fspath(p)) == big_real:
            return os.stat_result(
                (st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid, enh.MAX_ONNX_MODEL_BYTES + 1, st.st_atime, st.st_mtime, st.st_ctime)
            )
        return st

    with monkeypatch.context() as mp:
        mp.setattr(os, "stat", _fake_stat)
        with pytest.raises(ValueError, match="size"):
            enh.validate_detector_path(big_onnx)

    with pytest.raises(FileNotFoundError, match="automatic downloading is disabled"):
        enh.validate_detector_path(tmp_path / "missing.onnx")

    broken = tmp_path / "broken.onnx"
    broken.symlink_to(tmp_path / "nope.onnx")
    with pytest.raises(ValueError, match="broken symlink"):
        enh.validate_detector_path(broken)

    bad_ext = tmp_path / "weights.bin"
    bad_ext.write_bytes(b"123")
    with pytest.raises(ValueError, match="Unsupported detector extension"):
        enh.validate_detector_path(bad_ext)

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside = tmp_path / "outside.onnx"
    outside.write_bytes(b"123")
    escaped_link = allowed_dir / "escape.onnx"
    escaped_link.symlink_to(outside)
    with pytest.raises(ValueError, match="outside allowed roots"):
        enh.validate_detector_path(escaped_link, allowed_roots=[allowed_dir])

    # (4) progressive_handoff_av negative validation (audio_scale <= 0, NaN, bad sigmas, half audio)
    v_ok = np.ones((1, 4), dtype=np.float32)
    for bad_asc in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="audio_scale"):
            enh.progressive_handoff_av(v_ok, v_ok, sigma_km1=0.9, sigma_k=0.5, audio_scale=bad_asc, lib=lib57)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sigma_k"):
        enh.progressive_handoff_av(v_ok, v_ok, sigma_km1=1.0, sigma_k=1.0, lib=lib57)
    with pytest.raises(ValueError, match="sigma_km1"):
        enh.progressive_handoff_av(v_ok, v_ok, sigma_km1=0.4, sigma_k=0.5, lib=lib57)
    with pytest.raises(ValueError, match="audio_x_km1 and audio_x0_km1"):
        enh.progressive_handoff_av(v_ok, v_ok, sigma_km1=0.9, sigma_k=0.5, audio_x_km1=v_ok, lib=lib57)
    bad_v = v_ok.copy()
    bad_v[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        enh.progressive_handoff_av(bad_v, v_ok, sigma_km1=0.9, sigma_k=0.5, lib=lib57)


# ── S01 (Rev 1.2): Default enabled=True, v1/v2/bad-v3 Schema & Chunk/6GB Clamp ─


def test_enhance_configs_v1_v2_v3_and_bounds() -> None:
    # Default enabled=True for both standalone configs; explicit enabled=False stays zero-copy compatible
    assert enh.RegionRefineConfig().enabled is True
    assert enh.FaceRefineConfig().enabled is True
    assert enh.RegionRefineConfig(enabled=False).enabled is False
    assert enh.FaceRefineConfig(enabled=False).enabled is False

    frames_4 = np.full((4, 64, 64, 3), 0.4, dtype=np.float32)
    lib57 = _MockEnhanceLib()
    assert enh.refine_regions(frames_4, None, config=enh.RegionRefineConfig(enabled=False), lib=lib57) is frames_4
    assert lib57.crop_calls == [] and lib57.stitch_calls == []

    # Valid v2 multi-shot bundle: Shot 0 (smaller face) -> Shot 1 (0 faces empty) -> Shot 2 (larger face!)
    # Proves per-segment track_areas non-increasing validation (NOT broken global cross-shot sort).
    seg0 = enh.ShotSegment(
        frame_start=0,
        frame_end=12,
        num_tracks=2,
        crop_boxes=np.tile(np.array([[[4.0, 4.0, 24.0, 24.0]], [[32.0, 4.0, 20.0, 20.0]]], dtype=np.float32), (1, 12, 1)),
        region_rects_norm=np.tile(np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32), (2, 12, 1)),
        frame_weights=np.ones((2, 12), dtype=np.float32),
        roll_angles=None,
        track_areas=(144.0, 100.0),
    )
    seg1_empty = enh.ShotSegment(
        frame_start=12,
        frame_end=24,
        num_tracks=0,
        crop_boxes=np.empty((0, 12, 4), dtype=np.float32),
        region_rects_norm=np.empty((0, 12, 4), dtype=np.float32),
        frame_weights=np.empty((0, 12), dtype=np.float32),
        roll_angles=None,
        track_areas=(),
    )
    seg2_larger = enh.ShotSegment(
        frame_start=24,
        frame_end=36,
        num_tracks=2,
        crop_boxes=np.tile(np.array([[[2.0, 2.0, 40.0, 40.0]], [[20.0, 2.0, 32.0, 32.0]]], dtype=np.float32), (1, 12, 1)),
        region_rects_norm=np.tile(np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32), (2, 12, 1)),
        frame_weights=np.ones((2, 12), dtype=np.float32),
        roll_angles=None,
        track_areas=(400.0, 256.0),
    )
    bundle_v2 = enh.RegionTrackBundle(
        schema_version=2,
        kind="face",
        num_frames=36,
        src_size=(64, 64),
        num_tracks=4,
        segments=(seg0, seg1_empty, seg2_larger),
    )
    assert bundle_v2.schema_version == 2
    assert bundle_v2.shot_segments == ((0, 12), (12, 24), (24, 36))
    segs = bundle_v2.iter_segments()
    assert len(segs) == 3
    assert (segs[0].is_video_start, segs[0].is_cut_start, segs[0].is_cut_end, segs[0].is_video_end) == (True, False, True, False)
    assert (segs[1].is_video_start, segs[1].is_cut_start, segs[1].is_cut_end, segs[1].is_video_end) == (False, True, True, False)
    assert (segs[2].is_video_start, segs[2].is_cut_start, segs[2].is_cut_end, segs[2].is_video_end) == (False, True, False, True)
    rebuilt_v2 = enh.RegionTrackBundle.from_dict(bundle_v2.to_dict())
    assert rebuilt_v2.schema_version == 2 and rebuilt_v2.num_tracks == 4 and len(rebuilt_v2.segments) == 3

    # Negative v2 & v3 schema checks
    bad_v3 = bundle_v2.to_dict()
    bad_v3["schema_version"] = 3
    with pytest.raises(ValueError, match="schema_version"):
        enh.RegionTrackBundle.from_dict(bad_v3)

    # Gap between segments rejected
    seg_gap = enh.ShotSegment(
        frame_start=14,
        frame_end=36,
        num_tracks=0,
        crop_boxes=np.empty((0, 22, 4), dtype=np.float32),
        region_rects_norm=np.empty((0, 22, 4), dtype=np.float32),
        frame_weights=np.empty((0, 22), dtype=np.float32),
        roll_angles=None,
        track_areas=(),
    )
    with pytest.raises(ValueError, match="contiguous partition"):
        enh.RegionTrackBundle(
            schema_version=2,
            kind="face",
            num_frames=36,
            src_size=(64, 64),
            num_tracks=2,
            segments=(seg0, seg_gap),
        )

    # Ascending track_areas WITHIN a single segment still rejected
    with pytest.raises(ValueError, match="non-increasing"):
        enh.ShotSegment(
            frame_start=0,
            frame_end=12,
            num_tracks=2,
            crop_boxes=seg0.crop_boxes,
            region_rects_norm=seg0.region_rects_norm,
            frame_weights=seg0.frame_weights,
            roll_angles=None,
            track_areas=(100.0, 200.0),
        )

    # Chunk / overlap bounds and 6 GB low-VRAM m-then-q clamping math
    for bad_cf in (16, 366):
        with pytest.raises(ValueError, match="chunk_frames"):
            enh.RegionRefineConfig(chunk_frames=bad_cf)
    for bad_ov in (3, 65):
        with pytest.raises(ValueError, match="overlap_frames"):
            enh.RegionRefineConfig(overlap_frames=bad_ov)
    with pytest.raises(ValueError, match="overlap_frames"):
        enh.RegionRefineConfig(chunk_frames=30, overlap_frames=30)

    # Period (17, 5, 5): standard 65/9 -> 56/5/51; L=75 -> [(0,56,0), (51,75,15)]
    w_17, c_17, o_17, s_17 = enh._plan_temporal_chunks(75, chunk_frames=65, overlap_frames=9, temporal_spec=(17, 5, 5))
    assert (c_17, o_17, s_17) == (56, 5, 51)
    assert w_17 == [(0, 56, 0), (51, 75, 15)]

    # Period (17, 5, 5) on 6 GB (5 GiB free) with high overlap=45: m computed FIRST -> eff_chunk strictly <= 39!
    _, c_6g_17, o_6g_17, s_6g_17 = enh._plan_temporal_chunks(
        100, chunk_frames=65, overlap_frames=45, temporal_spec=(17, 5, 5), free_vram_bytes=5 * 1024**3
    )
    assert c_6g_17 == 39 and c_6g_17 <= 39 and o_6g_17 == 22 and s_6g_17 == 17

    # Period (4, 1, 1) standard & 6 GB high overlap
    _, c_4, o_4, s_4 = enh._plan_temporal_chunks(80, chunk_frames=65, overlap_frames=9, temporal_spec=(4, 1, 1))
    assert (c_4, o_4, s_4) == (65, 9, 56)
    _, c_6g_4, _, _ = enh._plan_temporal_chunks(
        80, chunk_frames=65, overlap_frames=45, temporal_spec=(4, 1, 1), free_vram_bytes=5 * 1024**3
    )
    assert c_6g_4 == 37 and c_6g_4 <= 39

    # Period (8, 1, 1) standard & 6 GB high overlap; L=70 -> [(0,65,0), (56,70,7)]
    w_8, c_8, o_8, s_8 = enh._plan_temporal_chunks(70, chunk_frames=65, overlap_frames=9, temporal_spec=(8, 1, 1))
    assert (c_8, o_8, s_8) == (65, 9, 56)
    assert w_8 == [(0, 65, 0), (56, 70, 7)]
    _, c_6g_8, _, _ = enh._plan_temporal_chunks(
        80, chunk_frames=65, overlap_frames=45, temporal_spec=(8, 1, 1), free_vram_bytes=5 * 1024**3
    )
    assert c_6g_8 == 33 and c_6g_8 <= 39

    # 2D period (1, 1, 1) never chunks
    w_2d, _, _, _ = enh._plan_temporal_chunks(80, chunk_frames=65, overlap_frames=9, temporal_spec=(1, 1, 1))
    assert w_2d == [(0, 80, 0)]


# ── S02 + M-S1 (Rev 1.2): Four Pillars, Security Guards, Callbacks & Mutations ─


def _paint_synthetic_person(
    img_hwc: np.ndarray,
    x0: int,
    y0: int,
    size: int,
    *,
    hair_rgb: tuple[float, float, float],
    face_rgb: tuple[float, float, float],
    collar_rgb: tuple[float, float, float],
    crisp: bool = True,
) -> None:
    """Paint a deterministic portrait crop layout (hair / textured face / collar) onto ``img_hwc``."""
    h, w = img_hwc.shape[0], img_hwc.shape[1]
    y_end = min(h, y0 + size)
    x_end = min(w, x0 + size)
    if y_end <= y0 or x_end <= x0:
        return
    patch = np.empty((y_end - y0, x_end - x0, 3), dtype=np.float32)
    ph, pw = patch.shape[0], patch.shape[1]
    hair_end = max(1, int(round(0.32 * ph)))
    face_end = max(hair_end + 1, int(round(0.74 * ph)))
    patch[:hair_end, :] = hair_rgb
    patch[hair_end:face_end, :] = face_rgb
    patch[face_end:, :] = collar_rgb
    if crisp and (face_end - hair_end) >= 8 and pw >= 8:
        yy, xx = np.meshgrid(
            np.arange(face_end - hair_end, dtype=np.float32),
            np.arange(pw, dtype=np.float32),
            indexing="ij",
        )
        tex = 0.22 * np.sin(2.0 * math.pi * xx / 4.0) * np.sin(2.0 * math.pi * yy / 4.0)
        patch[hair_end:face_end, :] = np.clip(patch[hair_end:face_end, :] + tex[..., None], 0.0, 1.0)
    img_hwc[y0:y_end, x0:x_end] = patch


def test_sdk_four_pillars_callback_security_and_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enh.clear_detector_cache()
    lib57 = _MockEnhanceLib()

    # ── Arm 1: Pillar (a) Shot-Cut Detection, Flash Guard, shot_cut_detect=False, Mixed v2 & 5-Pt Gate ─
    frames_3shot = np.empty((36, 128, 128, 3), dtype=np.float32)
    frames_3shot[0:12] = (0.85, 0.55, 0.20)  # Shot 0: warm outdoor
    frames_3shot[12:24] = (0.18, 0.42, 0.22)  # Shot 1: wide grey-green (Y ~ 0.325)
    frames_3shot[24:36] = (0.15, 0.35, 0.85)  # Shot 2: equal-luminance cool indoor (Y ~ 0.347)
    assert enh._detect_shot_cuts(frames_3shot) == [(0, 12), (12, 24), (24, 36)]

    # Smooth continuous pan -> single shot
    pan_frames = np.linspace(0.2, 0.5, 30, dtype=np.float32)[:, None, None, None] * np.ones((1, 64, 64, 3), dtype=np.float32)
    assert enh._detect_shot_cuts(pan_frames) == [(0, 30)]

    # 2-frame bright flash at frames 14..15 inside continuous shot -> NO false cut
    flash_frames = np.full((30, 64, 64, 3), 0.30, dtype=np.float32)
    flash_frames[..., 0] = 0.25
    flash_frames[..., 2] = 0.45
    flash_frames[14:16] = 1.0
    assert enh._detect_shot_cuts(flash_frames) == [(0, 30)]
    assert enh._detect_shot_cuts(flash_frames[:1]) == [(0, 1)]
    assert enh._detect_shot_cuts(flash_frames[:8]) == [(0, 8)]

    # Per-shot planning via detect_face_tracks: Shot 0 (2 large faces), Shot 1 (0 faces), Shot 2 (2 small far faces)
    scrfd_path = tmp_path / "2.5g_bnkps.onnx"
    scrfd_path.write_bytes(b"mock-scrfd-v2")

    def _mock_3shot_run(_path: str, feed: dict[str, Any]) -> list[np.ndarray]:
        inp = next(iter(feed.values()))  # [1, 3, 64, 64], SCRFD normalized (px*255 - 127.5)/128
        rgb_mean = (inp[0].mean(axis=(1, 2)) * 128.0 + 127.5) / 255.0
        sc8 = np.zeros((128, 1), dtype=np.float32)
        bb8 = np.zeros((128, 4), dtype=np.float32)
        kp8 = np.zeros((128, 10), dtype=np.float32)
        if rgb_mean[0] > 0.6:
            # Shot 0: two large close-up faces
            for gx in (2, 6):
                idx = (4 * 8 + gx) * 2
                sc8[idx, 0] = 0.95
                bb8[idx] = [1.8, 1.8, 1.8, 1.8]
                kp8[idx] = [-0.5, -0.4, 0.5, -0.4, 0.0, 0.0, -0.4, 0.4, 0.4, 0.4]
        elif rgb_mean[2] > 0.6:
            # Shot 2: two smaller far faces
            for gx in (2, 6):
                idx = (4 * 8 + gx) * 2
                sc8[idx, 0] = 0.90
                bb8[idx] = [0.9, 0.9, 0.9, 0.9]
                kp8[idx] = [-0.4, -0.3, 0.4, -0.3, 0.0, 0.0, -0.3, 0.3, 0.3, 0.3]
        # Shot 1 (green): zero faces
        return [
            sc8,
            np.zeros((32, 1), dtype=np.float32),
            np.zeros((8, 1), dtype=np.float32),
            bb8,
            np.zeros((32, 4), dtype=np.float32),
            np.zeros((8, 4), dtype=np.float32),
            kp8,
            np.zeros((32, 10), dtype=np.float32),
            np.zeros((8, 10), dtype=np.float32),
        ]

    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_mock_3shot_run, input_hw=(64, 64)))
    bundle_3shot_v2 = enh.detect_face_tracks(
        frames_3shot,
        enh.FaceDetectConfig(detector=scrfd_path, max_faces=2, detect_stride=4, min_face_px=8, shot_cut_detect=True),
        lib=lib57,
    )
    assert bundle_3shot_v2.schema_version == 2
    assert len(bundle_3shot_v2.segments) == 3
    assert [s.num_tracks for s in bundle_3shot_v2.segments] == [2, 0, 2]
    assert lib57.plan_calls[-1]["options"]["smooth_roll_window"] == 9
    assert lib57.plan_calls[-1]["options"]["max_roll_deg"] == pytest.approx(35.0)

    # shot_cut_detect=False forces v1 single-shot (0 regressions & proves hard-cut isolation value)
    bundle_3shot_off = enh.detect_face_tracks(
        frames_3shot,
        enh.FaceDetectConfig(detector=scrfd_path, max_faces=2, detect_stride=4, min_face_px=8, shot_cut_detect=False),
        lib=lib57,
    )
    assert bundle_3shot_off.schema_version == 1
    assert bundle_3shot_off.shot_segments == ((0, 36),)

    # 5-point keypoint geometry gate: valid kept; 5 malformed cases stripped while preserving bbox
    good_kpts = (32.0, 36.0, 68.0, 36.0, 50.0, 52.0, 38.0, 68.0, 62.0, 68.0)
    assert enh._sanitize_five_point_kpts(20.0, 20.0, 80.0, 80.0, good_kpts) == good_kpts
    bad_kpts_cases = [
        (5.0, 36.0, 68.0, 36.0, 50.0, 52.0, 38.0, 68.0, 62.0, 68.0),  # le_x outside [-0.15, +1.15] (x0-0.15*60=11)
        (68.0, 36.0, 32.0, 36.0, 50.0, 52.0, 38.0, 68.0, 62.0, 68.0),  # swapped eyes (re_x <= le_x)
        (48.0, 36.0, 51.0, 36.0, 50.0, 52.0, 38.0, 68.0, 62.0, 68.0),  # eye distance 3 < max(6, 0.18*60)
        (32.0, 56.0, 68.0, 56.0, 50.0, 40.0, 38.0, 68.0, 62.0, 68.0),  # nose above eyes
        (32.0, 36.0, 68.0, 36.0, 50.0, 66.0, 38.0, 58.0, 62.0, 58.0),  # mouth above nose
    ]
    for bad_k in bad_kpts_cases:
        assert enh._sanitize_five_point_kpts(20.0, 20.0, 80.0, 80.0, bad_k) is None
        dets_chk = enh._finalize_decoded_detections(
            np.array([[20.0, 20.0, 80.0, 80.0]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            np.array([bad_k], dtype=np.float32),
            confidence=0.35,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            src_w=128,
            src_h=128,
            frame_index=0,
        )
        assert len(dets_chk) == 1 and dets_chk[0].kpts is None

    # Isolated >18 deg single-frame roll spike stripped; smooth roll tilt preserved
    def _det_with_roll(fidx: int, roll_deg: float) -> enh.RegionDetection:
        rad = math.radians(roll_deg)
        dx, dy = 18.0 * math.cos(rad), 18.0 * math.sin(rad)
        return enh.RegionDetection(
            x0=20.0,
            y0=20.0,
            x1=80.0,
            y1=80.0,
            confidence=0.95,
            frame_index=fidx,
            kpts=(50.0 - dx, 40.0 - dy, 50.0 + dx, 40.0 + dy, 50.0, 54.0, 40.0, 68.0, 60.0, 68.0),
        )

    spiked = [_det_with_roll(f, deg) for f, deg in ((0, 0.0), (4, 0.0), (8, 32.0), (12, 0.0), (16, 0.0))]
    cleaned = enh._filter_roll_spikes_per_shot(spiked)
    assert [d.kpts is not None for d in cleaned] == [True, True, False, True, True]
    smooth_tilt = [_det_with_roll(f, deg) for f, deg in ((0, 0.0), (4, 12.0), (8, 24.0), (12, 36.0))]
    assert all(d.kpts is not None for d in enh._filter_roll_spikes_per_shot(smooth_tilt))

    # ── Arm 2: Pillar (b) Adaptive Denoise Ramp, 85%-Crisp/15%-Blurry max(alpha), de_shine Decouple ─
    crisp_frames = np.full((4, 768, 768, 3), 0.35, dtype=np.float32)
    for fi in range(4):
        _paint_synthetic_person(
            crisp_frames[fi], 200, 200, 320, hair_rgb=(0.1, 0.1, 0.1), face_rgb=(0.6, 0.5, 0.45), collar_rgb=(0.2, 0.3, 0.7), crisp=True
        )
    crisp_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=4,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=np.tile(np.array([[[200.0, 200.0, 320.0, 320.0]]], dtype=np.float32), (1, 4, 1)),
        region_rects_norm=np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 4, 1)),
        frame_weights=np.ones((1, 4), dtype=np.float32),
        roll_angles=None,
        track_areas=(240.0 * 240.0,),
    )
    sample_log_b: list[float] = []
    spy_be_b = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: (sample_log_b.append(denoise) or np.clip(lat + 0.25, 0.0, 1.0)),
        decode_crops=lambda lat: lat,
    )
    # Crisp 240px close-up + de_shine=0 -> 0 diffusion & 0 stitch calls, bit-for-bit identical!
    stitch_before = len(lib57.stitch_calls)
    out_crisp_skip = enh.refine_regions(
        crisp_frames, crisp_track, backend=spy_be_b, config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30, de_shine=0.0), lib=lib57
    )
    assert sample_log_b == []
    assert len(lib57.stitch_calls) == stitch_before
    assert np.array_equal(out_crisp_skip, crisp_frames)

    # Crisp 240px close-up + de_shine=0.4 -> 0 diffusion calls, C++ de_shine stitch DOES run!
    out_crisp_deshine = enh.refine_regions(
        crisp_frames, crisp_track, backend=spy_be_b, config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30, de_shine=0.4), lib=lib57
    )
    assert sample_log_b == []
    assert len(lib57.stitch_calls) == stitch_before + 1
    assert bool(lib57.stitch_calls[-1]["flags"] & enh.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE)
    assert not np.array_equal(out_crisp_deshine, crisp_frames)

    # adaptive_denoise=False forces full diffusion at exact base denoise=0.30
    enh.refine_regions(
        crisp_frames,
        crisp_track,
        backend=spy_be_b,
        config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30, adaptive_denoise=False),
        lib=lib57,
    )
    assert sample_log_b == [pytest.approx(0.30)]

    # 240px blurry face (flat ROI S=0 < 0.025) triggers blur_rescue -> diffusion runs!
    blurry_240 = np.full((4, 768, 768, 3), 0.50, dtype=np.float32)
    sample_log_b.clear()
    enh.refine_regions(
        blurry_240, crisp_track, backend=spy_be_b, config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30), lib=lib57
    )
    assert len(sample_log_b) == 1 and 0.04 <= sample_log_b[0] < 0.30

    # 56-frame chunk with first 85% (48f) crisp 240px + last 15% (8f) blurry 56px: max(alpha) MUST trigger refinement!
    mix_56 = np.full((56, 768, 768, 3), 0.35, dtype=np.float32)
    mix_boxes = np.zeros((1, 56, 4), dtype=np.float32)
    mix_rects = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 56, 1))
    for fi in range(48):
        _paint_synthetic_person(
            mix_56[fi], 200, 200, 320, hair_rgb=(0.1, 0.1, 0.1), face_rgb=(0.6, 0.5, 0.45), collar_rgb=(0.2, 0.3, 0.7), crisp=True
        )
        mix_boxes[0, fi] = [200.0, 200.0, 320.0, 320.0]
    for fi in range(48, 56):
        mix_boxes[0, fi] = [320.0, 320.0, 74.0, 74.0]  # face_px ~ 55.5, flat S=0 -> alpha=1.0
    mix_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=56,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=mix_boxes,
        region_rects_norm=mix_rects,
        frame_weights=np.ones((1, 56), dtype=np.float32),
        roll_angles=None,
        track_areas=(50000.0,),
    )
    mix_calls: list[float] = []
    mix_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 5 if n <= 5 else 5 + ((n - 5 + 16) // 17) * 17),
        temporal_chunk_spec=(17, 5, 5),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: (mix_calls.append(denoise) or np.clip(lat + 0.3, 0.0, 1.0)),
        decode_crops=lambda lat, n_f: lat[:n_f],
    )
    out_mix = enh.refine_regions(
        mix_56, mix_track, backend=mix_be, config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30), lib=lib57
    )
    assert len(mix_calls) == 1 and mix_calls[0] == pytest.approx(0.30, abs=1e-3)
    # Trailing blurry frame 55 genuinely refined while early crisp frame 0 is bit-for-bit preserved (active-span skipped frames 0..41!)
    assert float(np.mean(out_mix[55, 320:394, 320:394])) > float(np.mean(mix_56[55, 320:394, 320:394])) + 0.1
    stitched_weights = lib57.stitch_calls[-1]["frame_weights"]
    assert len(stitched_weights) < 56
    assert stitched_weights[0] == 0.0
    assert stitched_weights[-1] == pytest.approx(1.0)
    assert np.array_equal(out_mix[0], mix_56[0])
    stitched_means = lib57.stitch_calls[-1]["refined_frame_means"]
    assert stitched_means[-1] > float(np.mean(mix_56[55, 320:394, 320:394])) + 0.15

    # Smooth 60px -> 240px zoom across 75 frames on (17, 5, 5): C1 monotonic alpha (step diff < 0.08) + run+skip chunks!
    zoom_75 = np.full((75, 768, 768, 3), 0.50, dtype=np.float32)
    zoom_boxes = np.zeros((1, 75, 4), dtype=np.float32)
    zoom_rects = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 75, 1))
    yy_z, xx_z = np.meshgrid(np.arange(320, dtype=np.float32), np.arange(320, dtype=np.float32), indexing="ij")
    unit_tex = (np.sin(0.5 * math.pi * xx_z) * np.sin(0.5 * math.pi * yy_z))[..., None].astype(np.float32)
    for fi in range(75):
        frac = min(1.0, fi / 48.0)
        crop_sz = int(round(80.0 + frac * (320.0 - 80.0)))  # face_px: 60 -> 240 (reaches 240 by f=48)
        amp = 0.006 * frac  # S ramps smoothly from 0.0 -> 0.364 (past 0.16)
        zoom_75[fi, 200 : 200 + crop_sz, 200 : 200 + crop_sz] = 0.50 + amp * unit_tex[:crop_sz, :crop_sz]
        zoom_boxes[0, fi] = [200.0, 200.0, float(crop_sz), float(crop_sz)]
    z_alpha, _, _ = enh._compute_adaptive_alpha(zoom_75, zoom_boxes[0], zoom_rects[0])
    assert float(z_alpha[0]) > 0.8 and float(z_alpha[-1]) < 0.01
    # Ramp spans [96px, 148px] (52px); at 3.75px/frame rapid zoom C1 cubic slope peaks ~0.124 (< 0.15, no jump)
    assert float(np.max(np.abs(np.diff(z_alpha)))) < 0.15
    # Tiny 28px far-shot face with high discrete pixel-grid Laplacian MUST keep alpha >= 0.99 (never crushed to 0.30)
    tiny_vid = np.full((6, 768, 1344, 3), 0.50, dtype=np.float32)
    yy_t, xx_t = np.meshgrid(np.arange(28, dtype=np.float32), np.arange(28, dtype=np.float32), indexing="ij")
    tiny_tex = ((((yy_t // 2 + xx_t // 2) % 2) - 0.5) * 0.4)[..., None].astype(np.float32)
    tiny_vid[:, 100:128, 200:228] = 0.50 + tiny_tex
    tiny_boxes = np.tile(np.array([[200.0, 100.0, 28.0, 28.0]], dtype=np.float32), (6, 1))
    tiny_rects = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (6, 1))
    t_alpha, t_px, t_sharp = enh._compute_adaptive_alpha(tiny_vid, tiny_boxes, tiny_rects)
    assert float(t_px[0]) < 40.0 and float(t_sharp[0]) > enh.ADAPTIVE_SHARP_CRISP
    assert float(np.min(t_alpha)) >= 0.99
    zoom_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=75,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=zoom_boxes,
        region_rects_norm=zoom_rects,
        frame_weights=np.ones((1, 75), dtype=np.float32),
        roll_angles=None,
        track_areas=(20000.0,),
    )
    zoom_offsets_seen: list[int] = []
    zoom_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 5 if n <= 5 else 5 + ((n - 5 + 16) // 17) * 17),
        temporal_chunk_spec=(17, 5, 5),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg, latent_frame_offset=0: (
            zoom_offsets_seen.append(latent_frame_offset) or np.clip(lat + 0.2, 0.0, 1.0)
        ),
        decode_crops=lambda lat, n_f: lat[:n_f],
    )
    out_zoom = enh.refine_regions(
        zoom_75, zoom_track, backend=zoom_be, config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30), lib=lib57
    )
    assert out_zoom.shape == (75, 768, 768, 3)
    # Chunk 0 [0,56) runs (offset=0); Chunk 1 [51,75) is 100% crisp 240px -> skipped (run + skip seamless blend!)
    assert zoom_offsets_seen == [0]

    # ── Arm 3: Pillar (c) ref_images Pre-Copy OOM/Type Guards, RGBA Alpha Mask, Cache & Anti-Swap ─
    with monkeypatch.context() as mp:
        def _forbid_cpu(self: Any, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("MUST NOT call .cpu() before metadata/channel/pixel validation!")

        mp.setattr(torch.Tensor, "cpu", _forbid_cpu)
        bad_refs: list[tuple[Any, str]] = [
            (torch.zeros((1, 32, 32, 3), dtype=torch.bool), "floating-point"),
            (torch.zeros((1, 32, 32, 3), dtype=torch.uint8), "floating-point"),
            (torch.zeros((32, 32, 3), dtype=torch.float32), "4D"),
            (torch.zeros((1, 32, 32, 1), dtype=torch.float32), "channels"),
            (torch.empty((1, 1, 1, 1), dtype=torch.float32).expand(1, 32, 32, 10_000_000), "channels"),
            (torch.empty((1, 1, 1, 3), dtype=torch.float32).expand(9, 32, 32, 3), "count"),
            (torch.empty((1, 1, 1, 3), dtype=torch.float32).expand(1, 20000, 32, 3), "spatial"),
            (torch.empty((1, 1, 1, 3), dtype=torch.float32).expand(8, 4096, 4096, 3), "total pixel"),
        ]
        for bad_ref, pat in bad_refs:
            with pytest.raises(ValueError, match=pat):
                enh._validate_and_normalize_ref_images(bad_ref)
    # Stride-0 NumPy 40 GiB DoS view also rejected before copy + NaN rejected
    huge_np = np.broadcast_to(np.zeros((1, 1, 1, 1), dtype=np.float32), (1, 32, 32, 10_000_000))
    with pytest.raises(ValueError, match="channels"):
        enh._validate_and_normalize_ref_images(huge_np)
    nan_ref = np.zeros((1, 32, 32, 3), dtype=np.float32)
    nan_ref[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        enh._validate_and_normalize_ref_images(nan_ref)

    # RGBA alpha > 0.1 masking: transparent black/white/green produces identical 256-D OKLab torso signature!
    fg = np.zeros((64, 64, 3), dtype=np.float32)
    _paint_synthetic_person(fg, 8, 4, 48, hair_rgb=(0.08, 0.08, 0.10), face_rgb=(0.78, 0.64, 0.56), collar_rgb=(0.10, 0.25, 0.85))
    alpha_fg = np.zeros((64, 64), dtype=np.float32)
    alpha_fg[4:52, 8:56] = 1.0
    bg_black = np.where(alpha_fg[..., None] > 0.1, fg, 0.0).astype(np.float32)
    bg_white = np.where(alpha_fg[..., None] > 0.1, fg, 1.0).astype(np.float32)
    bg_green = np.where(
        alpha_fg[..., None] > 0.1,
        fg,
        np.array([0.0, 1.0, 0.0], dtype=np.float32).reshape(1, 1, 3),
    ).astype(np.float32)
    sig_black = enh.compute_torso_oklab_256(bg_black, alpha_mask=alpha_fg)
    sig_white = enh.compute_torso_oklab_256(bg_white, alpha_mask=alpha_fg)
    sig_green = enh.compute_torso_oklab_256(bg_green, alpha_mask=alpha_fg)
    assert sig_black is not None and sig_white is not None and sig_green is not None
    assert sig_black.shape == (256,)
    assert np.allclose(sig_black, sig_white, atol=1e-6)
    assert np.allclose(sig_black, sig_green, atol=1e-6)
    # Fully transparent image safely degrades to None torso signature and [] in try_detect_all_face_crops
    transparent_rgba = np.concatenate([bg_white, np.full((64, 64, 1), 0.05, dtype=np.float32)], axis=-1)
    assert enh.compute_torso_oklab_256(bg_white, alpha_mask=np.full((64, 64), 0.05, dtype=np.float32)) is None
    assert enh.try_detect_all_face_crops(transparent_rgba[None]) == []

    # try_detect_single_face_crops & try_detect_all_face_crops use ONLY in-memory cache (0 disk access)
    ref_sample = np.full((1, 64, 64, 4), 0.5, dtype=np.float32)
    ref_sample[..., 3] = 1.0
    with monkeypatch.context() as mp:
        mp.setattr(os, "stat", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not touch disk!")))
        cached_crops = enh.try_detect_single_face_crops(ref_sample, detector_name="2.5g_bnkps.onnx")
        assert cached_crops is not None and len(cached_crops) == 1 and cached_crops[0].shape[-1] == 4
        all_entries = enh.try_detect_all_face_crops(ref_sample, detector_name="2.5g_bnkps.onnx")
        assert all_entries is not None and len(all_entries) >= 1 and all_entries[0].crop.shape[-1] == 4
    enh.clear_detector_cache()
    assert enh.try_detect_single_face_crops(ref_sample) is None
    assert enh.try_detect_all_face_crops(ref_sample) is None

    # Dual-person cross-shot self-anchoring & anti-swap (Shot 0 crisp close-ups A & B -> Shot 1 blurry far A & B)
    dual_vid = np.full((12, 384, 512, 3), 0.40, dtype=np.float32)
    pa_kw = {"hair_rgb": (0.08, 0.08, 0.10), "face_rgb": (0.78, 0.64, 0.56), "collar_rgb": (0.10, 0.25, 0.85)}
    pb_kw = {"hair_rgb": (0.90, 0.78, 0.25), "face_rgb": (0.76, 0.62, 0.55), "collar_rgb": (0.85, 0.12, 0.12)}
    for fi in range(6):
        _paint_synthetic_person(dual_vid[fi], 20, 40, 160, crisp=True, **pa_kw)
        _paint_synthetic_person(dual_vid[fi], 260, 40, 160, crisp=True, **pb_kw)
    for fi in range(6, 12):
        _paint_synthetic_person(dual_vid[fi], 40, 120, 72, crisp=False, **pa_kw)
        _paint_synthetic_person(dual_vid[fi], 300, 120, 72, crisp=False, **pb_kw)
    seg_close = enh.ShotSegment(
        frame_start=0,
        frame_end=6,
        num_tracks=2,
        crop_boxes=np.tile(np.array([[[20.0, 40.0, 160.0, 160.0]], [[260.0, 40.0, 160.0, 160.0]]], dtype=np.float32), (1, 6, 1)),
        region_rects_norm=np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (2, 6, 1)),
        frame_weights=np.ones((2, 6), dtype=np.float32),
        roll_angles=None,
        track_areas=(14400.0, 14400.0),
    )
    seg_far = enh.ShotSegment(
        frame_start=6,
        frame_end=12,
        num_tracks=2,
        crop_boxes=np.tile(np.array([[[40.0, 120.0, 72.0, 72.0]], [[300.0, 120.0, 72.0, 72.0]]], dtype=np.float32), (1, 6, 1)),
        region_rects_norm=np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (2, 6, 1)),
        frame_weights=np.ones((2, 6), dtype=np.float32),
        roll_angles=None,
        track_areas=(2916.0, 2916.0),
    )
    dual_v2 = enh.RegionTrackBundle(
        schema_version=2, kind="face", num_frames=12, src_size=(512, 384), num_tracks=4, segments=(seg_close, seg_far)
    )
    recorded_anchors: list[tuple[int, np.ndarray | None]] = []

    def _anchor_spy_sample(
        lat: np.ndarray,
        *,
        steps: int,
        denoise: float,
        seed: int,
        cfg: float,
        anchor_crop: np.ndarray | None = None,
        latent_frame_offset: int = 0,
    ) -> np.ndarray:
        _ = steps, denoise, cfg, latent_frame_offset
        recorded_anchors.append((seed, None if anchor_crop is None else anchor_crop.copy()))
        return lat

    anchor_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=_anchor_spy_sample,
        decode_crops=lambda lat: lat,
    )
    enh.refine_regions(
        dual_vid, dual_v2, backend=anchor_be, config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30), lib=lib57
    )
    # Far A (seed=2) gets blue-collar Close A; Far B (seed=3) gets red-collar Close B (0 face-swap!)
    by_seed = dict(recorded_anchors)
    assert by_seed[2] is not None and by_seed[3] is not None
    assert float(by_seed[2][0, 52:60, :, 2].mean()) > float(by_seed[2][0, 52:60, :, 0].mean()) + 0.4
    assert float(by_seed[3][0, 52:60, :, 0].mean()) > float(by_seed[3][0, 52:60, :, 2].mean()) + 0.4

    # Single external ref_images=[Person A] on far-only shot: A binds ref A, B MUST NOT bind ref A!
    ref_a_img = np.zeros((1, 160, 160, 3), dtype=np.float32)
    _paint_synthetic_person(ref_a_img[0], 20, 6, 120, crisp=True, **pa_kw)
    far_only_v1 = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=6,
        src_size=(512, 384),
        num_tracks=2,
        crop_boxes=seg_far.crop_boxes,
        region_rects_norm=seg_far.region_rects_norm,
        frame_weights=seg_far.frame_weights,
        roll_angles=None,
        track_areas=seg_far.track_areas,
    )
    recorded_anchors.clear()
    enh.refine_regions(
        dual_vid[6:12],
        far_only_v1,
        backend=anchor_be,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30),
        ref_images=ref_a_img,
        lib=lib57,
    )
    by_seed_ext = dict(recorded_anchors)
    assert by_seed_ext[0] is not None
    assert by_seed_ext[1] is None

    # Ambiguity margin < 0.06 returns empty match (M5 guard); relaxing to 0.0 mistakenly binds
    q_arc = np.zeros((512,), dtype=np.float32)
    q_arc[0] = 1.0
    c1_arc = np.zeros((512,), dtype=np.float32)
    c1_arc[0], c1_arc[1] = 0.80, 0.60
    c2_arc = np.zeros((512,), dtype=np.float32)
    c2_arc[0], c2_arc[2] = 0.77, math.sqrt(1.0 - 0.77 * 0.77)  # distinct (dot=0.616 < 0.85), margin 0.03 < 0.06
    dummy_ent = enh.RefFaceEntry(
        ref_index=0, bbox=(0.0, 0.0, 16.0, 16.0), crop=np.zeros((16, 16, 3), dtype=np.float32), kpts=None, confidence=1.0, torso_oklab=None
    )
    banks_amb = [
        enh.PrototypeBank(0, (0,), dummy_ent, c1_arc, None, np.zeros((1, 16, 16, 3), dtype=np.float32), 10.0),
        enh.PrototypeBank(1, (1,), dummy_ent, c2_arc, None, np.ones((1, 16, 16, 3), dtype=np.float32), 50.0),
    ]
    assert enh._match_track_group_against_banks([(0, 0)], {(0, 0): q_arc}, {(0, 0): None}, {(0, 0): 48.0}, banks_amb, thresh=0.28) == {}
    assert len(enh._match_track_group_against_banks([(0, 0)], {(0, 0): q_arc}, {(0, 0): None}, {(0, 0): 48.0}, banks_amb, thresh=0.28, ambiguity_margin=0.0)) == 1

    # ── Arm 4: Pillar (d) CallbackRefineBackend, Legacy 4-Arg, Chunking/Tail-Pad, 6GB, Light Lock, N=1 Seam ─
    assert anchor_be.temporal_chunk_spec() == (1, 1, 1)
    assert enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c,
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: lat,
        decode_crops=lambda lat: lat,
        temporal_chunk_spec=lambda: (8, 1, 1),
    ).temporal_chunk_spec() == (8, 1, 1)

    # Legacy 4-method custom backend class (no temporal_chunk_spec, no anchor_crop/latent_frame_offset kwargs)
    class _Legacy4MethodBackend:
        def align_canvas(self, sz: int, _n: int) -> tuple[int, int, int]:
            return (sz, sz, 0)

        def encode_crops(self, crops: np.ndarray) -> np.ndarray:
            return crops.copy()

        def sample_crops(self, lat: np.ndarray, *, steps: int, denoise: float, seed: int, cfg: float) -> np.ndarray:
            _ = steps, denoise, seed, cfg
            return np.clip(lat + 0.15, 0.0, 1.0)

        def decode_crops(self, lat: np.ndarray) -> np.ndarray:
            return lat

    single_img = np.full((1, 64, 64, 3), 0.30, dtype=np.float32)
    single_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=1,
        src_size=(64, 64),
        num_tracks=1,
        crop_boxes=np.array([[[8.0, 8.0, 32.0, 32.0]]], dtype=np.float32),
        region_rects_norm=np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32),
        frame_weights=np.ones((1, 1), dtype=np.float32),
        roll_angles=None,
        track_areas=(256.0,),
    )
    out_single = enh.refine_regions(
        single_img, single_track, backend=_Legacy4MethodBackend(), config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30), lib=lib57
    )
    assert lib57.stitch_calls[-1]["options"]["seam_fade_head"] == 0
    assert lib57.stitch_calls[-1]["options"]["seam_fade_tail"] == 0
    # Single-frame image genuinely refined (not muted to 0)
    assert float(out_single[0, 24, 24, 0]) > 0.40

    # Multi-chunk (17, 5, 5) on L=75: 2 chunks, offsets=[0, 15], tail chunk 24f replicate-padded to 39f & sliced back!
    frames_75 = np.full((75, 128, 128, 3), 0.25, dtype=np.float32)
    track_75 = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=75,
        src_size=(128, 128),
        num_tracks=1,
        crop_boxes=np.tile(np.array([[[24.0, 24.0, 64.0, 64.0]]], dtype=np.float32), (1, 75, 1)),
        region_rects_norm=np.tile(np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32), (1, 75, 1)),
        frame_weights=np.ones((1, 75), dtype=np.float32),
        roll_angles=None,
        track_areas=(1024.0,),
    )
    chunk_log_17: list[tuple[int, int]] = []
    be_17 = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 5 if n <= 5 else 5 + ((n - 5 + 16) // 17) * 17),
        temporal_chunk_spec=(17, 5, 5),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg, latent_frame_offset=0: (
            chunk_log_17.append((lat.shape[0], latent_frame_offset)) or np.clip(lat + 0.1, 0.0, 1.0)
        ),
        decode_crops=lambda lat: lat,  # Intentionally returns full 39 padded frames to prove [:24] slice!
    )
    out_75 = enh.refine_regions(
        frames_75,
        track_75,
        backend=be_17,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30, chunk_frames=65),
        lib=lib57,
    )
    assert out_75.shape == (75, 128, 128, 3)
    assert chunk_log_17 == [(56, 0), (39, 15)]

    # Multi-chunk (8, 1, 1) on L=70: 2 chunks, offsets=[0, 7], tail chunk 14f replicate-padded to 17f & sliced back!
    frames_70 = frames_75[:70]
    track_70 = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=70,
        src_size=(128, 128),
        num_tracks=1,
        crop_boxes=track_75.crop_boxes[:, :70],
        region_rects_norm=track_75.region_rects_norm[:, :70],
        frame_weights=track_75.frame_weights[:, :70],
        roll_angles=None,
        track_areas=track_75.track_areas,
    )
    chunk_log_8: list[tuple[int, int]] = []
    be_8 = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, ((n - 1 + 7) // 8) * 8 + 1),
        temporal_chunk_spec=(8, 1, 1),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg, latent_frame_offset=0: (
            chunk_log_8.append((lat.shape[0], latent_frame_offset)) or np.clip(lat + 0.1, 0.0, 1.0)
        ),
        decode_crops=lambda lat: lat,  # Returns all 17 padded frames to prove [:14] slice!
    )
    out_70 = enh.refine_regions(
        frames_70,
        track_70,
        backend=be_8,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30, chunk_frames=65),
        lib=lib57,
    )
    assert out_70.shape == (70, 128, 128, 3)
    assert chunk_log_8 == [(65, 0), (17, 7)]

    # 6 GB low-VRAM clamp end-to-end with high overlap=45: every encoded chunk strictly <= 39 frames!
    chunk_log_17.clear()
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_get_free_vram_bytes", lambda: 5 * 1024**3)
        out_75_6g = enh.refine_regions(
            frames_75,
            track_75,
            backend=be_17,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30, chunk_frames=65, overlap_frames=45),
            lib=lib57,
        )
    assert out_75_6g.shape == (75, 128, 128, 3)
    assert len(chunk_log_17) >= 2 and all(n_in <= 39 for n_in, _off in chunk_log_17)

    # 5-frame low-frequency lighting lock suppresses +0.08 single-frame pulse by >= 60%
    src_ll = np.full((20, 32, 32, 3), 0.40, dtype=np.float32)
    ref_ll = np.full((20, 32, 32, 3), 0.42, dtype=np.float32)
    ref_ll[10] = 0.50  # +0.08 impulse over 0.42 baseline
    rects_ll = np.tile(np.array([[0.25, 0.25, 0.5, 0.5]], dtype=np.float32), (20, 1))
    locked_ll = enh._apply_lighting_lock_5frame(src_ll, ref_ll, rects_ll)
    residual_pulse = float(np.mean(locked_ll[10]) - 0.42)
    suppression = 1.0 - residual_pulse / 0.08
    assert suppression >= 0.60, f"Expected >= 60% pulse suppression, got {suppression:.3f}"

    # ── Arm 5 (M-S1 Mutation): Immutable rgb crop source prevents neighbor-track pollution ─
    overlap_frames = np.full((2, 128, 128, 3), 0.20, dtype=np.float32)
    overlap_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=2,
        src_size=(128, 128),
        num_tracks=2,
        crop_boxes=np.array(
            [
                [[10.0, 10.0, 60.0, 60.0], [10.0, 10.0, 60.0, 60.0]],
                [[30.0, 10.0, 60.0, 60.0], [30.0, 10.0, 60.0, 60.0]],
            ],
            dtype=np.float32,
        ),
        region_rects_norm=np.tile(np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32), (2, 2, 1)),
        frame_weights=np.ones((2, 2), dtype=np.float32),
        roll_angles=None,
        track_areas=(900.0, 900.0),
    )
    seen_track_crops: list[np.ndarray] = []

    def _pollute_encode(crops: np.ndarray) -> np.ndarray:
        seen_track_crops.append(crops.copy())
        return crops

    pollute_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=_pollute_encode,
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: np.full_like(lat, 0.95),
        decode_crops=lambda lat: lat,
    )
    enh.refine_regions(
        overlap_frames,
        overlap_track,
        backend=pollute_be,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30, identity_anchor=False),
        lib=lib57,
    )
    assert len(seen_track_crops) == 2
    # Track 1 MUST still see immutable 0.20 source pixels, NEVER Track 0's stitched 0.95!
    assert np.allclose(seen_track_crops[1], 0.20, atol=1e-5)

    enh.clear_detector_cache()


def test_e2e_quality_parity_stitch_weight_gate_same_track_anchor_and_blended_cuts() -> None:
    """Parity regression for 3 E2E quality fixes: crisp stitch-weight gate, same-track zoom anchor, 2x2+lag2 cuts."""
    lib57 = _MockEnhanceLib()

    # ── Arm 1: Crisp Close-Up Double-Bilinear Blur Fix (weight-gating vs de_shine crop-blend) ──
    vid_mix = np.full((20, 768, 768, 3), 0.35, dtype=np.float32)
    boxes_mix = np.zeros((1, 20, 4), dtype=np.float32)
    rects_mix = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 20, 1))
    for fi in range(10):
        _paint_synthetic_person(
            vid_mix[fi],
            200,
            200,
            320,
            hair_rgb=(0.10, 0.10, 0.12),
            face_rgb=(0.62, 0.50, 0.44),
            collar_rgb=(0.12, 0.28, 0.85),
            crisp=True,
        )
        boxes_mix[0, fi] = [200.0, 200.0, 320.0, 320.0]
    for fi in range(10, 20):
        boxes_mix[0, fi] = [320.0, 320.0, 74.0, 74.0]  # face_px ~ 55.5, flat S=0 -> alpha=1.0
    mix_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=20,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=boxes_mix,
        region_rects_norm=rects_mix,
        frame_weights=np.ones((1, 20), dtype=np.float32),
        roll_angles=None,
        track_areas=(20000.0,),
    )
    be_shift = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: np.clip(lat + 0.30, 0.0, 1.0),
        decode_crops=lambda lat: lat,
    )

    # Positive (de_shine=0.0): crisp frames get stitch weight == 0.0 -> bit-for-bit original pixels (zero double-bilinear blur!)
    out_zero_deshine = enh.refine_regions(
        vid_mix,
        mix_bundle,
        backend=be_shift,
        config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30, de_shine=0.0),
        lib=lib57,
    )
    w_zero = lib57.stitch_calls[-1]["frame_weights"]
    assert len(w_zero) < 20
    assert w_zero[0] == 0.0 and w_zero[1] == 0.0
    assert w_zero[-1] == pytest.approx(1.0)
    assert np.array_equal(out_zero_deshine[0], vid_mix[0])
    assert float(np.mean(out_zero_deshine[19, 320:394, 320:394])) > float(np.mean(vid_mix[19, 320:394, 320:394])) + 0.15

    # Parity negative (de_shine > 0.0): preserves weights=1.0 & (1-m)*src + m*refined so close-up de_shine still runs
    out_with_deshine = enh.refine_regions(
        vid_mix,
        mix_bundle,
        backend=be_shift,
        config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30, de_shine=0.4),
        lib=lib57,
    )
    w_deshine = lib57.stitch_calls[-1]["frame_weights"]
    assert w_deshine[0] == pytest.approx(1.0)
    assert abs(lib57.stitch_calls[-1]["refined_frame_means"][0] - float(np.mean(vid_mix[0, 200:520, 200:520]))) < 0.03
    assert not np.array_equal(out_with_deshine[0], vid_mix[0])

    # ── Arm 2: Single-Shot "Far-to-Close" Same-Track Self-Anchoring (Positive + 3 Negatives) ──
    pa_kw = {"hair_rgb": (0.08, 0.08, 0.10), "face_rgb": (0.78, 0.64, 0.56), "collar_rgb": (0.10, 0.25, 0.85)}
    zoom_1shot = np.full((16, 512, 512, 3), 0.40, dtype=np.float32)
    z_boxes = np.zeros((1, 16, 4), dtype=np.float32)
    z_rects = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 16, 1))
    for fi in range(10):
        _paint_synthetic_person(zoom_1shot[fi], 200, 180, 80, crisp=False, **pa_kw)  # face_px=60
        z_boxes[0, fi] = [200.0, 180.0, 80.0, 80.0]
    for fi in range(10, 16):
        _paint_synthetic_person(zoom_1shot[fi], 120, 100, 240, crisp=True, **pa_kw)  # face_px=180 >= 1.3*60
        z_boxes[0, fi] = [120.0, 100.0, 240.0, 240.0]
    zoom_1shot_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=16,
        src_size=(512, 512),
        num_tracks=1,
        crop_boxes=z_boxes,
        region_rects_norm=z_rects,
        frame_weights=np.ones((1, 16), dtype=np.float32),
        roll_angles=None,
        track_areas=(12000.0,),
    )
    seen_anchors: list[np.ndarray | None] = []

    def _spy_anchor_sample(
        lat: np.ndarray,
        *,
        steps: int,
        denoise: float,
        seed: int,
        cfg: float,
        anchor_crop: np.ndarray | None = None,
        latent_frame_offset: int = 0,
    ) -> np.ndarray:
        _ = steps, denoise, seed, cfg, latent_frame_offset
        seen_anchors.append(None if anchor_crop is None else anchor_crop.copy())
        return lat

    spy_anchor_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=_spy_anchor_sample,
        decode_crops=lambda lat: lat,
    )
    # Positive: single-shot far->close binds its own crisp t_star frame (blue collar B - R > 0.4)
    enh.refine_regions(
        zoom_1shot,
        zoom_1shot_bundle,
        backend=spy_anchor_be,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30),
        lib=lib57,
    )
    assert len(seen_anchors) == 1 and seen_anchors[0] is not None
    assert float(seen_anchors[0][0, 52:60, :, 2].mean()) > float(seen_anchors[0][0, 52:60, :, 0].mean()) + 0.4

    # Negative 2a: constant-scale crisp close-up (no 1.3x gain over p25) -> NO self-anchor
    const_close = np.tile(zoom_1shot[10:11], (8, 1, 1, 1))
    const_close_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=8,
        src_size=(512, 512),
        num_tracks=1,
        crop_boxes=np.tile(z_boxes[:, 10:11], (1, 8, 1)),
        region_rects_norm=z_rects[:, :8],
        frame_weights=np.ones((1, 8), dtype=np.float32),
        roll_angles=None,
        track_areas=(32400.0,),
    )
    seen_anchors.clear()
    enh.refine_regions(
        const_close,
        const_close_bundle,
        backend=spy_anchor_be,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30, adaptive_denoise=False),
        lib=lib57,
    )
    assert seen_anchors == [None]

    # Negative 2b: blurry-only zoom (sharp[t_star] < ANCHOR_MIN_SHARP) -> NO self-anchor
    blurry_zoom = np.full((16, 512, 512, 3), 0.40, dtype=np.float32)
    seen_anchors.clear()
    enh.refine_regions(
        blurry_zoom,
        zoom_1shot_bundle,
        backend=spy_anchor_be,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30),
        lib=lib57,
    )
    assert seen_anchors == [None]

    # ── Arm 3: 48fps 1-Frame Blended Transition + Same-Scene Focal-Length Cut + Flash/Ramp Guards ──
    # Positive 3a: 1-frame 50/50 blended cut + identical global color palette (quadrant swap!) -> lag-2 + 2x2 detects at t=13!
    swap_blend = np.empty((26, 64, 64, 3), dtype=np.float32)
    shot_a = np.empty((64, 64, 3), dtype=np.float32)
    shot_a[:, :32] = (0.15, 0.20, 0.75)
    shot_a[:, 32:] = (0.80, 0.75, 0.25)
    shot_b = np.empty((64, 64, 3), dtype=np.float32)
    shot_b[:, :32] = (0.80, 0.75, 0.25)
    shot_b[:, 32:] = (0.15, 0.20, 0.75)
    swap_blend[0:12] = shot_a
    swap_blend[12] = 0.5 * shot_a + 0.5 * shot_b  # 1-frame 50/50 blended transition frame
    swap_blend[13:26] = shot_b
    assert enh._detect_shot_cuts(swap_blend) == [(0, 13), (13, 26)]

    # Positive 3b: same-scene focal-length cut (wide shot -> close-up in same room)
    focal_cut = np.full((24, 64, 64, 3), 0.45, dtype=np.float32)
    for fi in range(12):
        _paint_synthetic_person(focal_cut[fi], 24, 24, 16, crisp=False, **pa_kw)
    for fi in range(12, 24):
        _paint_synthetic_person(focal_cut[fi], 4, 4, 56, crisp=True, **pa_kw)
    assert enh._detect_shot_cuts(focal_cut) == [(0, 12), (12, 24)]

    # Negative 3c: 1-frame & 2-frame flashes and smooth exposure ramp remain single-shot
    flash_1f = np.full((30, 64, 64, 3), 0.30, dtype=np.float32)
    flash_1f[14] = 1.0
    assert enh._detect_shot_cuts(flash_1f) == [(0, 30)]
    flash_2f = flash_1f.copy()
    flash_2f[15] = 1.0
    assert enh._detect_shot_cuts(flash_2f) == [(0, 30)]
    ramp_30 = np.linspace(0.2, 0.5, 30, dtype=np.float32)[:, None, None, None] * np.ones((1, 64, 64, 3), dtype=np.float32)
    assert enh._detect_shot_cuts(ramp_30) == [(0, 30)]


def test_fast_face_detect_multibatch_gpu_and_refine_speed_unsharp_sigma(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive/negative regressions for GPU+multi-batch ORT, ::2 shot-cut, SCRFD anatomy filter, active-span, 2-tier VRAM, adaptive canvas, 3x3 unsharp & high-shift sigma."""
    import torch

    from quantfunc.pipelines import _common

    enh.clear_detector_cache()
    lib57 = _MockEnhanceLib()

    # ── 1. ONNX GPU Provider Priority + Graceful CPU Fallback & Dynamic Multi-Batch vs Static B=1 ──
    scrfd_dyn = tmp_path / "2.5g_bnkps.onnx"
    scrfd_dyn.write_bytes(b"mock-scrfd-dyn")

    def _make_batched_scrfd_ort(
        *,
        batch_dim: Any,
        avail_providers: list[str],
        fail_cuda_init: bool = False,
        fail_tuple_opts: bool = False,
        fail_multi_batch: bool = False,
        enable_iobinding: bool = False,
        fail_iobinding: bool = False,
        batch_log: list[int],
        provider_log: list[list[Any]],
        iobinding_log: list[dict[str, Any]] | None = None,
    ) -> types.ModuleType:
        mod = types.ModuleType("onnxruntime")
        mod.get_available_providers = lambda: list(avail_providers)  # type: ignore[attr-defined]

        def _make_outputs(b: int) -> list[np.ndarray]:
            sc8 = np.zeros((b, 128, 1), dtype=np.float32)
            bb8 = np.zeros((b, 128, 4), dtype=np.float32)
            kp8 = np.zeros((b, 128, 10), dtype=np.float32)
            idx = (4 * 8 + 4) * 2
            sc8[:, idx, 0] = 0.92
            bb8[:, idx] = [1.8, 1.8, 1.8, 1.8]
            kp8[:, idx] = [-0.5, -0.4, 0.5, -0.4, 0.0, 0.0, -0.4, 0.4, 0.4, 0.4]
            return [
                sc8,
                np.zeros((b, 32, 1), dtype=np.float32),
                np.zeros((b, 8, 1), dtype=np.float32),
                bb8,
                np.zeros((b, 32, 4), dtype=np.float32),
                np.zeros((b, 8, 4), dtype=np.float32),
                kp8,
                np.zeros((b, 32, 10), dtype=np.float32),
                np.zeros((b, 8, 10), dtype=np.float32),
            ]

        class _FakeIOBinding:
            def __init__(self) -> None:
                self.bound_input: dict[str, Any] = {}
                self.bound_outputs: list[str] = []
                self._outputs: list[np.ndarray] = []

            def bind_input(
                self,
                *,
                name: str,
                device_type: str,
                device_id: int,
                element_type: Any,
                shape: tuple[int, ...],
                buffer_ptr: int,
            ) -> None:
                self.bound_input = {
                    "name": name,
                    "device_type": device_type,
                    "device_id": device_id,
                    "element_type": element_type,
                    "shape": shape,
                    "buffer_ptr": buffer_ptr,
                }

            def bind_output(self, name: str) -> None:
                self.bound_outputs.append(name)

            def copy_outputs_to_cpu(self) -> list[np.ndarray]:
                return list(self._outputs)

        class _Sess:
            def __init__(self, _path: str, providers: list[Any] | None = None) -> None:
                provs = list(providers or ["CPUExecutionProvider"])
                provider_log.append(provs)
                has_tuple_opt = any(isinstance(p, tuple) for p in provs)
                has_cuda_ep = any((p[0] if isinstance(p, tuple) else p) == "CUDAExecutionProvider" for p in provs)
                if fail_tuple_opts and has_tuple_opt:
                    raise TypeError("legacy ORT rejects provider tuple options")
                if fail_cuda_init and has_cuda_ep:
                    raise RuntimeError("mock CUDA EP init failure")
                self._providers = [p[0] if isinstance(p, tuple) else p for p in provs]

            def get_providers(self) -> list[str]:
                return list(self._providers)

            def get_inputs(self) -> list[Any]:
                return [SimpleNamespace(name="input", shape=[batch_dim, 3, 64, 64])]

            def get_outputs(self) -> list[Any]:
                return [SimpleNamespace(name=f"out_{i}") for i in range(9)]

            def run(self, _out_names: Any, feed: dict[str, Any]) -> list[np.ndarray]:
                inp = next(iter(feed.values()))
                b = int(inp.shape[0])
                batch_log.append(b)
                if fail_multi_batch and b > 1:
                    raise RuntimeError("mock graph rejects B>1")
                return _make_outputs(b)

        if enable_iobinding:
            def _io_binding(self: Any) -> _FakeIOBinding:
                _ = self
                return _FakeIOBinding()

            def _run_with_iobinding(self: Any, iob: _FakeIOBinding) -> None:
                _ = self
                if fail_iobinding:
                    raise RuntimeError("mock IOBinding failure")
                b = int(iob.bound_input["shape"][0])
                if iobinding_log is not None:
                    iobinding_log.append(dict(iob.bound_input))
                if fail_multi_batch and b > 1:
                    raise RuntimeError("mock graph rejects B>1")
                iob._outputs = _make_outputs(b)

            _Sess.io_binding = _io_binding  # type: ignore[attr-defined]
            _Sess.run_with_iobinding = _run_with_iobinding  # type: ignore[attr-defined]

        mod.InferenceSession = _Sess  # type: ignore[attr-defined]
        return mod

    # 1a. CUDA available + dynamic batch (None) -> HEURISTIC CUDA EP options selected, B=32 batches (36 frames => [32, 4])
    expected_cuda_opt = (
        "CUDAExecutionProvider",
        {"cudnn_conv_algo_search": "HEURISTIC", "do_copy_in_default_stream": "1"},
    )
    frames_36 = np.full((36, 128, 128, 3), 0.5, dtype=np.float32)
    b_log_cuda: list[int] = []
    p_log_cuda: list[list[Any]] = []
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        _make_batched_scrfd_ort(
            batch_dim=None,
            avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            batch_log=b_log_cuda,
            provider_log=p_log_cuda,
        ),
    )
    bundle_cuda = enh.detect_face_tracks(
        frames_36,
        enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
        lib=lib57,
    )
    assert p_log_cuda == [[expected_cuda_opt, "CPUExecutionProvider"]]
    assert b_log_cuda == [32, 4]
    assert bundle_cuda.num_tracks == 1

    # 1a2. Legacy ORT rejects provider tuple options -> falls back to plain string CUDA EP cleanly!
    enh.clear_detector_cache()
    b_log_legacy_opt: list[int] = []
    p_log_legacy_opt: list[list[Any]] = []
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        _make_batched_scrfd_ort(
            batch_dim=None,
            avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            fail_tuple_opts=True,
            batch_log=b_log_legacy_opt,
            provider_log=p_log_legacy_opt,
        ),
    )
    bundle_legacy_opt = enh.detect_face_tracks(
        frames_36,
        enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
        lib=lib57,
    )
    assert p_log_legacy_opt == [
        [expected_cuda_opt, "CPUExecutionProvider"],
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    ]
    assert b_log_legacy_opt == [32, 4]
    assert bundle_legacy_opt.num_tracks == 1

    # 1b. CUDA init fails -> falls back to CPUExecutionProvider + dynamic str dim runs CPU B=16 (20 frames => [16, 4])
    enh.clear_detector_cache()
    b_log_fb: list[int] = []
    p_log_fb: list[list[Any]] = []
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        _make_batched_scrfd_ort(
            batch_dim="batch",
            avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            fail_cuda_init=True,
            batch_log=b_log_fb,
            provider_log=p_log_fb,
        ),
    )
    bundle_fb = enh.detect_face_tracks(
        frames_36[:20],
        enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
        lib=lib57,
    )
    assert p_log_fb == [
        [expected_cuda_opt, "CPUExecutionProvider"],
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert b_log_fb == [16, 4]
    assert bundle_fb.num_tracks == 1

    # 1c. Static batch=1 OR runtime B>1 rejection seamlessly falls back to single-frame without crashing
    enh.clear_detector_cache()
    b_log_st: list[int] = []
    p_log_st: list[list[str]] = []
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        _make_batched_scrfd_ort(
            batch_dim=1,
            avail_providers=["CPUExecutionProvider"],
            batch_log=b_log_st,
            provider_log=p_log_st,
        ),
    )
    enh.detect_face_tracks(
        frames_36[:5],
        enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
        lib=lib57,
    )
    assert b_log_st == [1, 1, 1, 1, 1]

    enh.clear_detector_cache()
    b_log_rej: list[int] = []
    p_log_rej: list[list[str]] = []
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        _make_batched_scrfd_ort(
            batch_dim=-1,
            avail_providers=["CPUExecutionProvider"],
            fail_multi_batch=True,
            batch_log=b_log_rej,
            provider_log=p_log_rej,
        ),
    )
    bundle_rej = enh.detect_face_tracks(
        frames_36[:4],
        enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
        lib=lib57,
    )
    assert b_log_rej == [4, 1, 1, 1, 1]
    assert bundle_rej.num_tracks == 1
    enh.clear_detector_cache()

    # ── 2. _detect_shot_cuts >=256x256 ::2 Pre-Subsampling Keeps 48fps lag=2 Cut & Ramp Guard ──
    hi_blend = np.empty((26, 260, 260, 3), dtype=np.float32)
    hi_a = np.empty((260, 260, 3), dtype=np.float32)
    hi_a[:, :130] = (0.15, 0.20, 0.75)
    hi_a[:, 130:] = (0.80, 0.75, 0.25)
    hi_b = np.empty((260, 260, 3), dtype=np.float32)
    hi_b[:, :130] = (0.80, 0.75, 0.25)
    hi_b[:, 130:] = (0.15, 0.20, 0.75)
    hi_blend[0:12] = hi_a
    hi_blend[12] = 0.5 * hi_a + 0.5 * hi_b
    hi_blend[13:26] = hi_b
    assert enh._detect_shot_cuts(hi_blend) == [(0, 13), (13, 26)]
    hi_ramp = np.linspace(0.2, 0.5, 26, dtype=np.float32)[:, None, None, None] * np.ones((1, 260, 260, 3), dtype=np.float32)
    assert enh._detect_shot_cuts(hi_ramp) == [(0, 26)]

    # ── 3. SCRFD 5-Point Anatomy Filter (_is_plausible_face_kpts): Keeps 20-35px Far Faces, Rejects Back-of-Head ──
    # Positive: 20px far-shot 3/4 profile face (d_eye=3.2px < 6px old floor, yet >= 0.12*20=2.4px -> KEPT!)
    far_20_kpts = (106.0, 108.0, 109.2, 108.2, 108.0, 112.0, 106.5, 116.5, 109.5, 116.5)
    assert enh._is_plausible_face_kpts(100.0, 100.0, 120.0, 122.0, far_20_kpts) is True
    # Positive: 32px normal far-shot face
    far_32_kpts = (108.0, 110.0, 124.0, 110.0, 116.0, 118.0, 110.0, 125.0, 122.0, 125.0)
    assert enh._is_plausible_face_kpts(100.0, 100.0, 132.0, 132.0, far_32_kpts) is True
    # Negatives: back-of-head swapped eyes, upside-down mouth above eyes, collapsed blob, OOB hallucination
    assert enh._is_plausible_face_kpts(100.0, 100.0, 132.0, 132.0, (124.0, 110.0, 108.0, 110.0, 116.0, 118.0, 110.0, 125.0, 122.0, 125.0)) is False
    assert enh._is_plausible_face_kpts(100.0, 100.0, 132.0, 132.0, (108.0, 125.0, 124.0, 125.0, 116.0, 118.0, 110.0, 110.0, 122.0, 110.0)) is False
    assert enh._is_plausible_face_kpts(100.0, 100.0, 132.0, 132.0, (115.0, 116.0, 116.5, 116.0, 116.0, 116.2, 115.0, 116.5, 116.5, 116.5)) is False
    assert enh._is_plausible_face_kpts(100.0, 100.0, 132.0, 132.0, (80.0, 110.0, 124.0, 110.0, 116.0, 118.0, 110.0, 125.0, 122.0, 125.0)) is False

    # End-to-end decode_scrfd_outputs: 1 valid 24px face + 1 back-of-head false positive -> ONLY valid face survives!
    sc8_f = np.zeros((128, 1), dtype=np.float32)
    bb8_f = np.zeros((128, 4), dtype=np.float32)
    kp8_f = np.zeros((128, 10), dtype=np.float32)
    i_ok = (2 * 8 + 2) * 2
    sc8_f[i_ok, 0] = 0.90
    bb8_f[i_ok] = [1.5, 1.5, 1.5, 1.5]  # 24px face
    kp8_f[i_ok] = [-0.4, -0.3, 0.4, -0.3, 0.0, 0.0, -0.3, 0.4, 0.3, 0.4]
    i_bad = (6 * 8 + 6) * 2
    sc8_f[i_bad, 0] = 0.95
    bb8_f[i_bad] = [1.5, 1.5, 1.5, 1.5]
    kp8_f[i_bad] = [0.4, 0.4, -0.4, 0.4, 0.0, 0.0, -0.3, -0.3, 0.3, -0.3]  # inverted back-of-head
    scrfd_filtered = enh.decode_scrfd_outputs(
        [
            sc8_f,
            np.zeros((32, 1), dtype=np.float32),
            np.zeros((8, 1), dtype=np.float32),
            bb8_f,
            np.zeros((32, 4), dtype=np.float32),
            np.zeros((8, 4), dtype=np.float32),
            kp8_f,
            np.zeros((32, 10), dtype=np.float32),
            np.zeros((8, 10), dtype=np.float32),
        ],
        input_hw=(64, 64),
        confidence=0.35,
        scale=1.0,
        pad_x=0.0,
        pad_y=0.0,
        src_w=64,
        src_h=64,
        frame_index=0,
    )
    assert len(scrfd_filtered) == 1 and scrfd_filtered[0].x0 < 20.0

    # ── 4. Adaptive Constants + 4-Tier VRAM Chunking (365 / 260 / <=129 / <=65 / <=39) ──
    assert enh.ADAPTIVE_SHARP_FACE_PX == pytest.approx(148.0)
    assert enh.ADAPTIVE_MIN_EFF_SHARP_PX == pytest.approx(128.0)
    assert enh.ADAPTIVE_SKIP_ALPHA == pytest.approx(0.08)
    assert enh.DEFAULT_CHUNK_FRAMES == 260
    assert enh.MAX_CHUNK_FRAMES == 365
    # Tier 4 (>= 22 GiB or None): full chunk_frames up to 365 (default 260 -> single chunk on 250f!)
    w_t4_def, c_t4_def, _, _ = enh._plan_temporal_chunks(
        250, chunk_frames=260, overlap_frames=9, temporal_spec=(17, 5, 5), free_vram_bytes=22 * 1024**3
    )
    assert w_t4_def == [(0, 250, 0)] and c_t4_def == 260
    w_t4_max, c_t4_max, _, _ = enh._plan_temporal_chunks(
        350, chunk_frames=365, overlap_frames=9, temporal_spec=(17, 5, 5), free_vram_bytes=None
    )
    assert w_t4_max == [(0, 350, 0)] and c_t4_max == 362
    # Tier 3 ([16, 22) GiB): clamped <= 129 (17k+5 -> 124)
    w_t3, c_t3, _, _ = enh._plan_temporal_chunks(
        250, chunk_frames=260, overlap_frames=9, temporal_spec=(17, 5, 5), free_vram_bytes=16 * 1024**3
    )
    assert c_t3 == 124 and c_t3 <= 129 and len(w_t3) >= 2
    _, c_t3_edge, _, _ = enh._plan_temporal_chunks(
        250, chunk_frames=260, overlap_frames=9, temporal_spec=(4, 1, 1), free_vram_bytes=21 * 1024**3
    )
    assert c_t3_edge == 129
    # Tier 2 ([7, 16) GiB): clamped <= 65 (17k+5 -> 56; 4k+1 -> 65)
    _, c_t2_17, _, _ = enh._plan_temporal_chunks(
        250, chunk_frames=260, overlap_frames=9, temporal_spec=(17, 5, 5), free_vram_bytes=12 * 1024**3
    )
    assert c_t2_17 == 56 and c_t2_17 <= 65
    _, c_t2_edge, _, _ = enh._plan_temporal_chunks(
        250, chunk_frames=260, overlap_frames=9, temporal_spec=(4, 1, 1), free_vram_bytes=7 * 1024**3
    )
    assert c_t2_edge == 65
    # Tier 1 (< 7 GiB): 6 GB zero-regression clamp <= 39 even with chunk_frames=260 and overlap_frames=45!
    _, c_t1_17, o_t1_17, s_t1_17 = enh._plan_temporal_chunks(
        250, chunk_frames=260, overlap_frames=45, temporal_spec=(17, 5, 5), free_vram_bytes=5 * 1024**3
    )
    assert c_t1_17 == 39 and c_t1_17 <= 39 and o_t1_17 == 22 and s_t1_17 == 17

    # ── 5. Active-Span Cropping (Merge-Before-Pad + Ghost Stop), VAE-Aware Canvas Floor & Milder 3x3 Unsharp (0.15) ──
    a_gap_merge = np.zeros((40,), dtype=np.float32)
    a_gap_merge[0:6] = 1.0
    a_gap_merge[22:32] = 1.0  # raw gap = 22 - 6 = 16 <= 16 => merges BEFORE padding -> padded [0, 36)!
    assert enh._extract_active_spans(a_gap_merge) == [(0, 36)]
    a_gap_17 = np.zeros((40,), dtype=np.float32)
    a_gap_17[0:6] = 1.0
    a_gap_17[23:32] = 1.0  # raw gap = 23 - 6 = 17 > 16 => MUST NOT merge -> padded [0, 10) and [19, 36)!
    assert enh._extract_active_spans(a_gap_17) == [(0, 10), (19, 36)]
    a_gap_split = np.zeros((70,), dtype=np.float32)
    a_gap_split[0:6] = 1.0
    a_gap_split[56:64] = 1.0  # raw gap = 50 > 16 => 2 separate spans!
    assert enh._extract_active_spans(a_gap_split) == [(0, 10), (52, 68)]
    # Visible-weight padding guard: 39 visible frames + 161 ghost frames MUST NOT pad into ghost frames!
    a_39_ghost = np.ones((200,), dtype=np.float32)
    w_39_ghost = np.zeros((200,), dtype=np.float32)
    w_39_ghost[:39] = 1.0
    assert enh._extract_active_spans(a_39_ghost, frame_weights=w_39_ghost) == [(0, 39)]
    # Ghost-gap merge guard: 10-frame invisible ghost gap (<= 16) between visible active runs MUST NOT merge!
    a_30_ghost_gap = np.ones((30,), dtype=np.float32)
    w_30_ghost_gap = np.ones((30,), dtype=np.float32)
    w_30_ghost_gap[10:20] = 0.0
    assert enh._extract_active_spans(a_30_ghost_gap, frame_weights=w_30_ghost_gap) == [(0, 10), (20, 30)]

    # r_s <= 8 keeps 320 floor; r_s >= 16 enforces 384 floor (never drops to 320)
    assert enh._resolve_span_canvas_size(512, 50.0, adaptive_denoise=True, spatial_compression=8) == 320
    assert enh._resolve_span_canvas_size(512, 50.0, adaptive_denoise=True, spatial_compression=16) == 384
    assert enh._resolve_span_canvas_size(512, 50.0, adaptive_denoise=True, spatial_compression=32) == 384
    assert enh._resolve_span_canvas_size(512, 100.0, adaptive_denoise=True, spatial_compression=8) == 384
    assert enh._resolve_span_canvas_size(512, 100.0, adaptive_denoise=True, spatial_compression=16) == 384
    assert enh._resolve_span_canvas_size(512, 140.0, adaptive_denoise=True, spatial_compression=16) == 512
    assert enh._resolve_span_canvas_size(256, 50.0, adaptive_denoise=True, spatial_compression=8) == 256
    assert enh._resolve_span_canvas_size(352, 50.0, adaptive_denoise=True, spatial_compression=16) == 352
    assert enh._resolve_span_canvas_size(512, 50.0, adaptive_denoise=False, spatial_compression=16) == 512
    for bad_sc in (0, -8, 65, True):
        with pytest.raises(ValueError, match="spatial_compression"):
            enh.CallbackRefineBackend(
                align_canvas=lambda sz, n: (sz, sz, 0),
                encode_crops=lambda c: c,
                sample_crops=lambda lat, **_kw: lat,
                decode_crops=lambda lat: lat,
                spatial_compression=bad_sc,  # type: ignore[arg-type]
            )

    # Unsharp 3x3: flat crop bit-for-bit unchanged; impulse edge boosted by default strength=0.15
    assert enh.SMALL_FACE_UNSHARP_STRENGTH == pytest.approx(0.15)
    flat_c = np.full((2, 16, 16, 3), 0.5, dtype=np.float32)
    assert np.array_equal(enh._apply_unsharp_3x3(flat_c), flat_c)
    edge_c = np.full((1, 16, 16, 3), 0.4, dtype=np.float32)
    edge_c[0, 8, 8, :] = 0.8
    sharp_default = enh._apply_unsharp_3x3(edge_c)
    # 3x3 Gaussian blur at (8,8): 0.25*0.8 + 0.75*0.4 = 0.5 -> 0.8 + 0.15*(0.8 - 0.5) = 0.845
    assert float(sharp_default[0, 8, 8, 0]) == pytest.approx(0.845, abs=1e-5)
    sharp_c = enh._apply_unsharp_3x3(edge_c, strength=0.25)
    assert float(sharp_c[0, 8, 8, 0]) == pytest.approx(0.875, abs=1e-5)

    # End-to-end active-span + adaptive canvas (512 -> 320 for 56px far face) + middle crisp skip
    span_vid = np.full((70, 768, 768, 3), 0.35, dtype=np.float32)
    span_boxes = np.zeros((1, 70, 4), dtype=np.float32)
    span_rects = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 70, 1))
    for fi in range(70):
        if fi < 6 or fi >= 64:
            span_boxes[0, fi] = [320.0, 320.0, 74.0, 74.0]  # 55.5px far blurry -> active, canvas=320
        else:
            _paint_synthetic_person(
                span_vid[fi], 200, 200, 320, hair_rgb=(0.1, 0.1, 0.1), face_rgb=(0.6, 0.5, 0.45), collar_rgb=(0.2, 0.3, 0.7), crisp=True
            )
            span_boxes[0, fi] = [200.0, 200.0, 320.0, 320.0]
    span_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=70,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=span_boxes,
        region_rects_norm=span_rects,
        frame_weights=np.ones((1, 70), dtype=np.float32),
        roll_angles=None,
        track_areas=(12000.0,),
    )
    seen_canvases: list[tuple[int, int]] = []

    def _spy_align(sz: int, n_f: int) -> tuple[int, int, int]:
        seen_canvases.append((sz, n_f))
        return (sz, sz, 0)

    span_be = enh.CallbackRefineBackend(
        align_canvas=_spy_align,
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: np.clip(lat + 0.20, 0.0, 1.0),
        decode_crops=lambda lat: lat,
    )
    out_span = enh.refine_regions(
        span_vid,
        span_bundle,
        backend=span_be,
        config=enh.RegionRefineConfig(canvas_size=512, steps=1, denoise=0.30, de_shine=0.0, identity_anchor=False),
        lib=lib57,
    )
    # Two separated spans (skipping crisp middle completely), bit-for-bit untouched crisp middle frame 35!
    assert len(seen_canvases) == 2
    assert all(nf < 20 for _sz, nf in seen_canvases)
    assert np.array_equal(out_span[35], span_vid[35])

    # End-to-end adaptive canvas (512 -> 320 for 55.5px far face, 512 -> 384 for 100px mid face) + far 3x3 unsharp!
    seen_canvases.clear()
    far_10 = np.full((10, 768, 768, 3), 0.35, dtype=np.float32)
    far_10_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=10,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=np.tile(np.array([[[320.0, 320.0, 74.0, 74.0]]], dtype=np.float32), (1, 10, 1)),
        region_rects_norm=np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 10, 1)),
        frame_weights=np.ones((1, 10), dtype=np.float32),
        roll_angles=None,
        track_areas=(3080.0,),
    )
    enh.refine_regions(
        far_10,
        far_10_bundle,
        backend=span_be,
        config=enh.RegionRefineConfig(canvas_size=512, steps=1, denoise=0.35, de_shine=0.0, identity_anchor=False),
        lib=lib57,
    )
    assert seen_canvases == [(320, 10)]

    # End-to-end r_s=16 backend enforces 384 floor on the exact same 55.5px far face (never drops to 320!)
    seen_canvases.clear()
    span_be_r16 = enh.CallbackRefineBackend(
        align_canvas=_spy_align,
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: np.clip(lat + 0.20, 0.0, 1.0),
        decode_crops=lambda lat: lat,
        spatial_compression=16,
    )
    enh.refine_regions(
        far_10,
        far_10_bundle,
        backend=span_be_r16,
        config=enh.RegionRefineConfig(canvas_size=512, steps=1, denoise=0.35, de_shine=0.0, identity_anchor=False),
        lib=lib57,
    )
    assert seen_canvases == [(384, 10)]

    seen_canvases.clear()
    mid_10_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=10,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=np.tile(np.array([[[280.0, 280.0, 134.0, 134.0]]], dtype=np.float32), (1, 10, 1)),  # face_px ~ 100.5
        region_rects_norm=np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 10, 1)),
        frame_weights=np.ones((1, 10), dtype=np.float32),
        roll_angles=None,
        track_areas=(10100.0,),
    )
    enh.refine_regions(
        far_10,
        mid_10_bundle,
        backend=span_be,
        config=enh.RegionRefineConfig(canvas_size=512, steps=1, denoise=0.35, de_shine=0.0, identity_anchor=False),
        lib=lib57,
    )
    assert seen_canvases == [(384, 10)]

    # ── 6. V4 Safe Low-Denoise Flow Sigma Mapping (s_eff = min(shift, 3.0), sigma_0 <= 0.60) & Dense int8 Attention ──
    sig_log: list[list[float]] = []

    def _spy_vel(
        x_cur: torch.Tensor,
        _sigma: float,
        _step_i: int,
        _total_s: int,
        *,
        sample_sigmas: Any,
    ) -> torch.Tensor:
        sig_log.append([float(v) for v in sample_sigmas])
        return torch.zeros_like(x_cur)

    # Default denoise=0.35, steps=2, shift=12.0 -> s_eff=3.0, raw=1.05/1.70 -> capped [0.60, 0.288, 0.0]
    assert _common._build_low_denoise_sigmas(2, 0.35, shift=12.0) == pytest.approx([0.60, 0.288, 0.0])
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 24, 5, 2, 2), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=2,
        denoise=0.35,
        seed=0,
        shift=12.0,
    )
    assert sig_log[0] == pytest.approx([0.60, 0.288, 0.0])

    # shift=12.0, denoise=0.30, steps=2 -> s_eff=3.0, sigma_0=0.90/1.60=0.5625, [0.5625, 0.27, 0.0]
    sig_log.clear()
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 24, 5, 2, 2), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=2,
        denoise=0.30,
        seed=0,
        shift=12.0,
    )
    s0_h3 = (3.0 * 0.30) / (1.0 + 2.0 * 0.30)
    assert sig_log[0] == pytest.approx([s0_h3, s0_h3 * 0.48, 0.0])

    # Clamped sigma_0 <= 0.60 when denoise=0.70 on shift=12.0
    sig_log.clear()
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 24, 5, 2, 2), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=2,
        denoise=0.70,
        seed=0,
        shift=12.0,
    )
    assert sig_log[0] == pytest.approx([0.60, 0.288, 0.0])

    # steps=4 on shift=3.0 -> s_eff=3.0, sigma_0=0.9/1.6=0.5625, power-1.25 decay
    sig_log.clear()
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 16, 4, 4), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=4,
        denoise=0.30,
        seed=0,
        shift=3.0,
    )
    s0_z = (3.0 * 0.30) / (1.0 + 2.0 * 0.30)
    assert sig_log[0] == pytest.approx([s0_z * (((4 - i) / 4.0) ** 1.25) for i in range(4)] + [0.0])

    # Low shift=1.0 stays linear [0.30, 0.15, 0.0]
    sig_log.clear()
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 16, 4, 4), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=2,
        denoise=0.30,
        seed=0,
        shift=1.0,
    )
    assert sig_log[0] == pytest.approx([0.30, 0.15, 0.0])

    # Temporary dense transformer context forces exact "int8" attention and restores even on exception
    class _AttnSpyXfm:
        _is_quantfunc_transformer = True

        def __init__(self, initial: str) -> None:
            self.attention_backend: str = initial
            self.calls: list[str] = []

        def set_attention_backend(self, backend: str) -> None:
            self.calls.append(backend)
            self.attention_backend = backend

    spy_auto = _AttnSpyXfm("auto")
    spy_i4 = _AttnSpyXfm("i4xi8")
    spy_int8 = _AttnSpyXfm("int8")
    spy_fp16 = _AttnSpyXfm("fp16")
    spy_bf16 = _AttnSpyXfm("bf16")
    spy_fp32 = _AttnSpyXfm("fp32")
    with _common.temporary_dense_transformers(spy_auto, spy_i4, spy_int8, spy_fp16, spy_bf16, spy_fp32):
        assert spy_auto.attention_backend == "int8"
        assert spy_i4.attention_backend == "int8"
        assert spy_int8.attention_backend == "int8"
        # Exact floating-point attention MUST NEVER be downgraded to int8!
        assert spy_fp16.attention_backend == "fp16"
        assert spy_bf16.attention_backend == "bf16"
        assert spy_fp32.attention_backend == "fp32"
    assert spy_auto.attention_backend == "auto" and spy_auto.calls == ["int8", "auto"]
    assert spy_i4.attention_backend == "i4xi8" and spy_i4.calls == ["int8", "i4xi8"]
    assert spy_int8.attention_backend == "int8" and spy_int8.calls == []
    assert spy_fp16.attention_backend == "fp16" and spy_fp16.calls == []
    assert spy_bf16.attention_backend == "bf16" and spy_bf16.calls == []
    assert spy_fp32.attention_backend == "fp32" and spy_fp32.calls == []
    with pytest.raises(RuntimeError, match="abort"):
        with _common.temporary_dense_transformers(spy_i4):
            assert spy_i4.attention_backend == "int8"
            raise RuntimeError("abort")
    assert spy_i4.attention_backend == "i4xi8"

    # Mid-entry setter failure rolls back ALL earlier mutated dials in finally!
    class _MidFailDialXfm:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.sol_config: Any = {"enabled": True}
            self.step_cache: float = 0.12
            self.block_cache: float = 0.08
            self.quality_enhance: bool = True
            self.refs_speedup: bool = True
            self.attention_backend: str = "i4xi8"

        def set_attention_backend(self, _backend: str) -> None:
            raise RuntimeError("mid-entry setter failure")

    mid_fail = _MidFailDialXfm()
    with pytest.raises(RuntimeError, match="mid-entry setter failure"):
        with _common.temporary_dense_transformers(mid_fail):
            pass
    assert mid_fail.sol_config == {"enabled": True}
    assert mid_fail.step_cache == pytest.approx(0.12)
    assert mid_fail.block_cache == pytest.approx(0.08)
    assert mid_fail.quality_enhance is True
    assert mid_fail.refs_speedup is True
    assert mid_fail.attention_backend == "i4xi8"

    # ── 7. P0 Ghost-Frame Regression (frame_weights == 0.0 + residual 27px box MUST skip DiT!) ──
    ghost_sample_calls: list[int] = []
    ghost_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 5 if n <= 5 else 5 + ((n - 5 + 16) // 17) * 17),
        temporal_chunk_spec=(17, 5, 5),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: (
            ghost_sample_calls.append(int(lat.shape[0])) or np.clip(lat + 0.25, 0.0, 1.0)
        ),
        decode_crops=lambda lat, n_f: lat[:n_f],
    )

    # 7a. All-ghost 200-frame track (weights == 0.0, residual 27px small box where raw alpha == 1.0) -> 0 DiT calls!
    ghost_200 = np.full((200, 256, 256, 3), 0.35, dtype=np.float32)
    ghost_boxes_27 = np.tile(np.array([[[64.0, 64.0, 36.0, 36.0]]], dtype=np.float32), (1, 200, 1))  # face_px = 27
    ghost_rects = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 200, 1))
    all_ghost_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=200,
        src_size=(256, 256),
        num_tracks=1,
        crop_boxes=ghost_boxes_27,
        region_rects_norm=ghost_rects,
        frame_weights=np.zeros((1, 200), dtype=np.float32),
        roll_angles=None,
        track_areas=(729.0,),
    )
    stitch_before_ghost = len(lib57.stitch_calls)
    out_all_ghost = enh.refine_regions(
        ghost_200,
        all_ghost_track,
        backend=ghost_be,
        config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30, chunk_frames=65),
        lib=lib57,
    )
    assert ghost_sample_calls == []
    assert len(lib57.stitch_calls) == stitch_before_ghost
    assert np.array_equal(out_all_ghost, ghost_200)

    # 7b. Subject visible crisp close-up on frames 0..29 (w=1.0), off-screen ghost on frames 30..199 (w=0.0, 27px box) -> 0 DiT calls!
    crisp_then_ghost = np.full((200, 768, 768, 3), 0.35, dtype=np.float32)
    ctg_boxes = np.tile(np.array([[[64.0, 64.0, 36.0, 36.0]]], dtype=np.float32), (1, 200, 1))
    ctg_weights = np.zeros((1, 200), dtype=np.float32)
    for fi in range(30):
        _paint_synthetic_person(
            crisp_then_ghost[fi], 200, 200, 320, hair_rgb=(0.1, 0.1, 0.1), face_rgb=(0.6, 0.5, 0.45), collar_rgb=(0.2, 0.3, 0.7), crisp=True
        )
        ctg_boxes[0, fi] = [200.0, 200.0, 320.0, 320.0]
        ctg_weights[0, fi] = 1.0
    ctg_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=200,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=ctg_boxes,
        region_rects_norm=ghost_rects,
        frame_weights=ctg_weights,
        roll_angles=None,
        track_areas=(57600.0,),
    )
    out_ctg = enh.refine_regions(
        crisp_then_ghost,
        ctg_track,
        backend=ghost_be,
        config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30, chunk_frames=65),
        lib=lib57,
    )
    assert ghost_sample_calls == []
    assert np.array_equal(out_ctg, crisp_then_ghost)

    # 7c. Blurry far visible on frames 0..19 (w=1.0) + 180 ghost frames (w=0.0, 27px box) -> 1 short span (NOT 4 chunks!)
    far_then_ghost_w = np.zeros((1, 200), dtype=np.float32)
    far_then_ghost_w[0, :20] = 1.0
    ftg_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=200,
        src_size=(256, 256),
        num_tracks=1,
        crop_boxes=ghost_boxes_27,
        region_rects_norm=ghost_rects,
        frame_weights=far_then_ghost_w,
        roll_angles=None,
        track_areas=(729.0,),
    )
    out_ftg = enh.refine_regions(
        ghost_200,
        ftg_track,
        backend=ghost_be,
        config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.30, chunk_frames=65, identity_anchor=False),
        lib=lib57,
    )
    # Active span stops strictly at ghost frame 20 -> [0, 20) aligned to 22 frames (1 single chunk!)
    assert ghost_sample_calls == [22]
    assert float(np.mean(out_ftg[0, 64:100, 64:100])) > 0.50
    assert np.array_equal(out_ftg[100], ghost_200[100])

    # 7d. 39 visible frames + 161 ghost tail under 6 GB VRAM tier -> exact [(0, 39)] = 1 chunk (NEVER split into 2!)
    ghost_sample_calls.clear()
    vis39_w = np.zeros((1, 200), dtype=np.float32)
    vis39_w[0, :39] = 1.0
    vis39_track = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=200,
        src_size=(256, 256),
        num_tracks=1,
        crop_boxes=ghost_boxes_27,
        region_rects_norm=ghost_rects,
        frame_weights=vis39_w,
        roll_angles=None,
        track_areas=(729.0,),
    )
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_get_free_vram_bytes", lambda: 5 * 1024**3)
        enh.refine_regions(
            ghost_200,
            vis39_track,
            backend=ghost_be,
            config=enh.RegionRefineConfig(canvas_size=64, steps=2, denoise=0.35, chunk_frames=260, identity_anchor=False),
            lib=lib57,
        )
    assert ghost_sample_calls == [39]

    # 7e. Diffusion-only _apply_unsharp_3x3 when de_shine > 0: skipped diffusion frames MUST NOT trigger unsharp!
    unsharp_frame_counts: list[int] = []
    orig_unsharp = enh._apply_unsharp_3x3

    def _spy_unsharp(crops_nhwc_f32: np.ndarray, *, strength: float = enh.SMALL_FACE_UNSHARP_STRENGTH) -> np.ndarray:
        unsharp_frame_counts.append(int(crops_nhwc_f32.shape[0]))
        return orig_unsharp(crops_nhwc_f32, strength=strength)

    deshine_vid = np.full((75, 768, 768, 3), 0.35, dtype=np.float32)
    ds_boxes = np.zeros((1, 75, 4), dtype=np.float32)
    ds_rects = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 75, 1))
    ds_weights = np.ones((1, 75), dtype=np.float32)
    for fi in range(75):
        if fi < 41:
            ds_boxes[0, fi] = [320.0, 320.0, 74.0, 74.0]  # 55.5px blurry far -> active (< 80px)
        elif fi < 45:
            ds_boxes[0, fi] = [320.0, 320.0, 74.0, 74.0]
            ds_weights[0, fi] = 0.0  # 4-frame invisible gap isolates 7-tap smoother cleanly
        else:
            _paint_synthetic_person(
                deshine_vid[fi], 200, 200, 320, hair_rgb=(0.1, 0.1, 0.1), face_rgb=(0.6, 0.5, 0.45), collar_rgb=(0.2, 0.3, 0.7), crisp=True
            )
            ds_boxes[0, fi] = [200.0, 200.0, 320.0, 320.0]  # 240px crisp -> Chunk 1 [51, 75) skips diffusion!
    ds_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=75,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=ds_boxes,
        region_rects_norm=ds_rects,
        frame_weights=ds_weights,
        roll_angles=None,
        track_areas=(15000.0,),
    )
    ds_chunks_ran: list[int] = []
    ds_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 5 if n <= 5 else 5 + ((n - 5 + 16) // 17) * 17),
        temporal_chunk_spec=(17, 5, 5),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: (
            ds_chunks_ran.append(int(lat.shape[0])) or np.clip(lat + 0.10, 0.0, 1.0)
        ),
        decode_crops=lambda lat, n_f: lat[:n_f],
    )
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_apply_unsharp_3x3", _spy_unsharp)
        enh.refine_regions(
            deshine_vid,
            ds_bundle,
            backend=ds_be,
            config=enh.RegionRefineConfig(
                canvas_size=64, steps=1, denoise=0.35, de_shine=0.4, chunk_frames=65, identity_anchor=False
            ),
            lib=lib57,
        )
    # Chunk 0 [0, 56) ran diffusion; Chunk 1 [51, 75) skipped -> ONLY the 56 diffused frames received unsharp (NOT 75)!
    assert ds_chunks_ran == [56]
    assert unsharp_frame_counts == [56]

    # ── 8. P0 detect_face_tracks Zero Full-Tensor DtoH Copy on torch.Tensor Input ──
    enh.clear_detector_cache()
    torch_vid = torch.full((24, 320, 320, 3), 0.20, dtype=torch.float32)
    torch_vid[:12, ..., 0] = 0.85
    torch_vid[12:, ..., 2] = 0.85
    full_numel = int(torch_vid.numel())
    cpu_transfer_numels: list[int] = []
    b_log_torch: list[int] = []
    p_log_torch: list[list[str]] = []
    orig_cpu = torch.Tensor.cpu

    def _spy_cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        cpu_transfer_numels.append(int(self.numel()))
        return orig_cpu(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setitem(
            sys.modules,
            "onnxruntime",
            _make_batched_scrfd_ort(
                batch_dim=None,
                avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                batch_log=b_log_torch,
                provider_log=p_log_torch,
            ),
        )
        mp.setattr(torch.Tensor, "cpu", _spy_cpu)
        bundle_torch = enh.detect_face_tracks(
            torch_vid,
            enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=4, shot_cut_detect=True),
            lib=lib57,
        )
    assert bundle_torch.schema_version == 2
    assert len(bundle_torch.segments) == 2
    assert b_log_torch == [8]  # All 8 strided frames batched in 1 on-device F.interpolate -> ORT call!
    assert cpu_transfer_numels and max(cpu_transfer_numels) < full_numel // 10
    enh.clear_detector_cache()

    # ── 9. Zero-Accuracy-Loss <500ms FaceDetect Optimizations ────────────────
    # 9a. Vectorized CPU & torch scatter_add_ quadrant soft 16-bin histograms match naive loop (max_abs < 1e-6)
    def _ref_quad_soft_hist_loop(thumb: np.ndarray) -> np.ndarray:
        n_f, th_r, tw_r, _ = thumb.shape
        pos_r = thumb * 15.0
        lo_r = np.minimum(np.floor(pos_r).astype(np.int32), 14)
        hi_r = lo_r + 1
        w_hi_r = pos_r - lo_r.astype(np.float32)
        w_lo_r = 1.0 - w_hi_r
        if th_r >= 2 and tw_r >= 2:
            mh_r, mw_r = th_r // 2, tw_r // 2
            q_sl = (
                (slice(0, mh_r), slice(0, mw_r)),
                (slice(0, mh_r), slice(mw_r, tw_r)),
                (slice(mh_r, th_r), slice(0, mw_r)),
                (slice(mh_r, th_r), slice(mw_r, tw_r)),
            )
        else:
            q_sl = ((slice(0, th_r), slice(0, tw_r)),)
        out_r = np.empty((n_f, len(q_sl), 3, 16), dtype=np.float32)
        for qi, (ys, xs) in enumerate(q_sl):
            ql, qh = lo_r[:, ys, xs, :], hi_r[:, ys, xs, :]
            qwl, qwh = w_lo_r[:, ys, xs, :], w_hi_r[:, ys, xs, :]
            inv_p = 1.0 / float(max(ql.shape[1] * ql.shape[2], 1))
            for ch in range(3):
                lc, hc = ql[..., ch].reshape(n_f, -1), qh[..., ch].reshape(n_f, -1)
                wlc, whc = qwl[..., ch].reshape(n_f, -1), qwh[..., ch].reshape(n_f, -1)
                for ti in range(n_f):
                    out_r[ti, qi, ch] = (
                        np.bincount(lc[ti], weights=wlc[ti], minlength=16)
                        + np.bincount(hc[ti], weights=whc[ti], minlength=16)
                    ) * inv_p
        return out_r

    rng_h = np.random.default_rng(777)
    for shape_h in ((12, 64, 64, 3), (9, 33, 47, 3), (5, 1, 1, 3)):
        th_arr = rng_h.random(shape_h, dtype=np.float32)
        ref_h = _ref_quad_soft_hist_loop(th_arr)
        vec_cpu_h = enh._compute_quad_soft_histograms_cpu(th_arr)
        vec_torch_h = enh._compute_quad_soft_histograms_torch(torch.from_numpy(th_arr))
        assert vec_cpu_h.shape == ref_h.shape and vec_torch_h.shape == ref_h.shape
        assert float(np.max(np.abs(vec_cpu_h - ref_h))) < 1e-6
        assert float(np.max(np.abs(vec_torch_h - ref_h))) < 1e-6

    # 9b. Anchor grid cache reuse + read-only guard + empty-frame early exit (SCRFD & YuNet)
    acx1, acy1 = enh._get_anchor_grid(640, 640, 8, 2)
    acx2, acy2 = enh._get_anchor_grid(640, 640, 8, 2)
    assert acx1 is acx2 and acy1 is acy2
    assert acx1.shape == (80 * 80 * 2,) and acy1.shape == (80 * 80 * 2,)
    with pytest.raises(ValueError, match="read-only"):
        acx1[0] = 999.0

    with monkeypatch.context() as mp:
        def _forbid_finalize(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Empty frame MUST early-exit before _finalize_decoded_detections!")

        mp.setattr(enh, "_finalize_decoded_detections", _forbid_finalize)
        assert (
            enh.decode_scrfd_outputs(
                [
                    np.full((128, 1), 0.10, dtype=np.float32),
                    np.full((32, 1), 0.05, dtype=np.float32),
                    np.full((8, 1), 0.01, dtype=np.float32),
                    np.zeros((128, 4), dtype=np.float32),
                    np.zeros((32, 4), dtype=np.float32),
                    np.zeros((8, 4), dtype=np.float32),
                    np.zeros((128, 10), dtype=np.float32),
                    np.zeros((32, 10), dtype=np.float32),
                    np.zeros((8, 10), dtype=np.float32),
                ],
                input_hw=(64, 64),
                confidence=0.35,
                scale=1.0,
                pad_x=0.0,
                pad_y=0.0,
                src_w=64,
                src_h=64,
                frame_index=0,
            )
            == []
        )
        assert (
            enh.decode_yunet_outputs(
                [
                    np.full((64, 1), 0.1, dtype=np.float32),
                    np.full((16, 1), 0.1, dtype=np.float32),
                    np.full((4, 1), 0.1, dtype=np.float32),
                    np.full((64, 1), 0.1, dtype=np.float32),
                    np.full((16, 1), 0.1, dtype=np.float32),
                    np.full((4, 1), 0.1, dtype=np.float32),
                    np.zeros((64, 4), dtype=np.float32),
                    np.zeros((16, 4), dtype=np.float32),
                    np.zeros((4, 4), dtype=np.float32),
                    np.zeros((64, 10), dtype=np.float32),
                    np.zeros((16, 10), dtype=np.float32),
                    np.zeros((4, 10), dtype=np.float32),
                ],
                input_hw=(64, 64),
                confidence=0.35,
                scale=1.0,
                pad_x=0.0,
                pad_y=0.0,
                src_w=64,
                src_h=64,
                frame_index=0,
            )
            == []
        )

    # 9c. GPU batch preprocess exact pad_fill + VRAM >= 512 MiB guard + zero-copy IOBinding (dynamic & static B=1!)
    rect_frames = np.full((2, 60, 120, 3), 0.5, dtype=np.float32)  # 64x64 letterbox -> new_h=32, new_w=64, bottom pad 32..64
    blob_scrfd, sc_rect, _, _ = enh._preprocess_onnx_batch_tensor(
        rect_frames, [0, 1], in_h=64, in_w=64, real_path=str(scrfd_dyn)
    )
    assert blob_scrfd.shape == (2, 3, 64, 64) and blob_scrfd.is_contiguous() and sc_rect == pytest.approx(64.0 / 120.0)
    assert float(blob_scrfd[0, 0, 50, 10]) == pytest.approx(-127.5 / 128.0, abs=1e-5)  # exact SCRFD zero-canvas pad_fill!
    assert float(blob_scrfd[0, 0, 10, 10]) == pytest.approx((0.5 * 255.0 - 127.5) / 128.0, abs=1e-5)

    # Free VRAM < 512 MiB guard disables GPU batch preprocess cleanly
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 256 * 1024 * 1024)
        assert enh._resolve_gpu_detect_config(using_cuda=True) == (False, 0, 1, None)
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 1024 * 1024 * 1024)
        en_mid, dev_mid, ch_mid, tdev_mid = enh._resolve_gpu_detect_config(using_cuda=True)
        assert (en_mid, dev_mid, ch_mid, str(tdev_mid)) == (True, 0, 16, "cuda:0")
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 4 * 1024**3)
        en_hi, dev_hi, ch_hi, tdev_hi = enh._resolve_gpu_detect_config(using_cuda=True)
        assert (en_hi, dev_hi, ch_hi, str(tdev_hi)) == (True, 0, 32, "cuda:0")

    # End-to-end zero-copy IOBinding: Dynamic batch (36 frames => [32, 4] IOBinding, 0 session.run calls!)
    enh.clear_detector_cache()
    iob_dyn_log: list[dict[str, Any]] = []
    run_dyn_log: list[int] = []
    p_iob_dyn: list[list[Any]] = []
    with monkeypatch.context() as mp:
        mp.setitem(
            sys.modules,
            "onnxruntime",
            _make_batched_scrfd_ort(
                batch_dim=None,
                avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                enable_iobinding=True,
                batch_log=run_dyn_log,
                provider_log=p_iob_dyn,
                iobinding_log=iob_dyn_log,
            ),
        )
        mp.setattr(enh, "_resolve_gpu_detect_config", lambda **_kw: (True, 0, 32, torch.device("cpu")))
        bundle_iob_dyn = enh.detect_face_tracks(
            frames_36,
            enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
            lib=lib57,
        )
    assert bundle_iob_dyn.num_tracks == 1
    assert run_dyn_log == []  # 100% zero-copy IOBinding, zero session.run fallback!
    assert [e["shape"] for e in iob_dyn_log] == [(32, 3, 64, 64), (4, 3, 64, 64)]
    assert all(e["buffer_ptr"] > 0 and e["element_type"] is np.float32 for e in iob_dyn_log)

    # End-to-end zero-copy IOBinding: Static B=1 (36 frames => batch preprocess [32, 4], 36 per-slice zero-copy bind_input!)
    enh.clear_detector_cache()
    iob_st_log: list[dict[str, Any]] = []
    run_st_log: list[int] = []
    p_iob_st: list[list[Any]] = []
    preprocess_batch_sizes: list[int] = []
    orig_preproc = enh._preprocess_onnx_batch_tensor

    def _spy_preproc(*args: Any, **kwargs: Any) -> Any:
        preprocess_batch_sizes.append(len(args[1]))
        return orig_preproc(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setitem(
            sys.modules,
            "onnxruntime",
            _make_batched_scrfd_ort(
                batch_dim=1,
                avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                enable_iobinding=True,
                batch_log=run_st_log,
                provider_log=p_iob_st,
                iobinding_log=iob_st_log,
            ),
        )
        mp.setattr(enh, "_resolve_gpu_detect_config", lambda **_kw: (True, 0, 32, torch.device("cpu")))
        mp.setattr(enh, "_preprocess_onnx_batch_tensor", _spy_preproc)
        bundle_iob_st = enh.detect_face_tracks(
            frames_36,
            enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
            lib=lib57,
        )
    assert bundle_iob_st.num_tracks == 1
    assert preprocess_batch_sizes == [32, 4]  # Batched preprocessing even for static B=1!
    assert run_st_log == []
    assert len(iob_st_log) == 36 and all(e["shape"] == (1, 3, 64, 64) for e in iob_st_log)
    # Contiguous per-slice buffer_ptr offsets inside the 32-frame chunk (exact 3*64*64*4 bytes apart!)
    slice_bytes = 3 * 64 * 64 * 4
    assert all(
        iob_st_log[i + 1]["buffer_ptr"] - iob_st_log[i]["buffer_ptr"] == slice_bytes for i in range(31)
    )

    # IOBinding failure transparently falls back to session.run without losing detections
    enh.clear_detector_cache()
    run_iob_fb: list[int] = []
    p_iob_fb: list[list[Any]] = []
    with monkeypatch.context() as mp:
        mp.setitem(
            sys.modules,
            "onnxruntime",
            _make_batched_scrfd_ort(
                batch_dim=None,
                avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                enable_iobinding=True,
                fail_iobinding=True,
                batch_log=run_iob_fb,
                provider_log=p_iob_fb,
            ),
        )
        mp.setattr(enh, "_resolve_gpu_detect_config", lambda **_kw: (True, 0, 32, torch.device("cpu")))
        bundle_iob_fb = enh.detect_face_tracks(
            frames_36[:10],
            enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
            lib=lib57,
        )
    assert bundle_iob_fb.num_tracks == 1 and run_iob_fb == [10]
    enh.clear_detector_cache()

    # 9e. <= 96 MiB micro-batch upload in _preprocess_onnx_batch_tensor (exact parity + 4K sub_b == 1 bound)
    assert enh._GPU_DETECT_UPLOAD_BUDGET_BYTES == 96 * 1024 * 1024
    mb_frames = rng_h.random((8, 32, 32, 3), dtype=np.float32)
    mb_frames_ro = mb_frames.copy()
    mb_frames_ro.setflags(write=False)
    frame_bytes_32 = 32 * 32 * 3 * 4
    interp_bs: list[int] = []
    orig_interp = torch.nn.functional.interpolate

    def _spy_interp(inp: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        interp_bs.append(int(inp.shape[0]))
        return orig_interp(inp, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(torch.nn.functional, "interpolate", _spy_interp)
        blob_micro, sc_m, px_m, py_m = enh._preprocess_onnx_batch_tensor(
            mb_frames_ro,
            list(range(8)),
            in_h=64,
            in_w=64,
            real_path=str(scrfd_dyn),
            target_device=torch.device("cpu"),
            upload_budget_bytes=frame_bytes_32 * 2,
        )
    assert interp_bs == [2, 2, 2, 2]
    blob_full, sc_f, px_f, py_f = enh._preprocess_onnx_batch_tensor(
        mb_frames,
        list(range(8)),
        in_h=64,
        in_w=64,
        real_path=str(scrfd_dyn),
        target_device=torch.device("cpu"),
        upload_budget_bytes=enh._GPU_DETECT_UPLOAD_BUDGET_BYTES,
    )
    assert (sc_m, px_m, py_m) == (sc_f, px_f, py_f)
    assert float((blob_micro - blob_full).abs().max().item()) < 1e-6
    # 4K RGB FP32 frame (~94.9 MiB) under 96 MiB upload budget forces sub_b == 1 (1 frame at a time!)
    assert max(1, enh._GPU_DETECT_UPLOAD_BUDGET_BYTES // (2160 * 3840 * 3 * 4)) == 1

    # 9f. GPU preprocess OOM transparently falls back to CPU (dynamic & static B=1 torch input); ValueError fail-closed!
    oom_cache_clears: list[int] = []
    oom_cpu_runs: list[int] = []
    oom_p_log: list[list[Any]] = []

    def _boom_oom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("CUDA out of memory")

    with monkeypatch.context() as mp:
        mp.setitem(
            sys.modules,
            "onnxruntime",
            _make_batched_scrfd_ort(
                batch_dim=None,
                avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                enable_iobinding=True,
                batch_log=oom_cpu_runs,
                provider_log=oom_p_log,
            ),
        )
        mp.setattr(enh, "_resolve_gpu_detect_config", lambda **_kw: (True, 0, 32, torch.device("cpu")))
        mp.setattr(enh, "_soft_empty_cuda_cache", lambda: oom_cache_clears.append(1))
        mp.setattr(enh, "_preprocess_onnx_batch_tensor", _boom_oom)
        bundle_oom_dyn = enh.detect_face_tracks(
            frames_36[:8],
            enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
            lib=lib57,
        )
    assert bundle_oom_dyn.num_tracks == 1
    assert len(oom_cache_clears) == 1
    assert oom_cpu_runs == [8]
    enh.clear_detector_cache()

    oom_cache_clears.clear()
    oom_static_runs: list[int] = []
    oom_st_p_log: list[list[Any]] = []
    with monkeypatch.context() as mp:
        mp.setitem(
            sys.modules,
            "onnxruntime",
            _make_batched_scrfd_ort(
                batch_dim=1,
                avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                enable_iobinding=True,
                batch_log=oom_static_runs,
                provider_log=oom_st_p_log,
            ),
        )
        mp.setattr(enh, "_resolve_gpu_detect_config", lambda **_kw: (True, 0, 32, torch.device("cpu")))
        mp.setattr(enh, "_soft_empty_cuda_cache", lambda: oom_cache_clears.append(1))
        mp.setattr(enh, "_preprocess_onnx_batch_tensor", _boom_oom)
        bundle_oom_st = enh.detect_face_tracks(
            torch.from_numpy(frames_36[:4].copy()),
            enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
            lib=lib57,
        )
    assert bundle_oom_st.num_tracks == 1
    assert len(oom_cache_clears) == 1
    assert oom_static_runs == [1, 1, 1, 1]
    enh.clear_detector_cache()

    # Negative: ValueError (NaN/Inf) inside GPU preprocess MUST NOT be swallowed!
    nan_runs: list[int] = []
    nan_p_log: list[list[Any]] = []

    def _boom_nan(*_a: Any, **_kw: Any) -> Any:
        raise ValueError("frames contains NaN or Inf values")

    with monkeypatch.context() as mp:
        mp.setitem(
            sys.modules,
            "onnxruntime",
            _make_batched_scrfd_ort(
                batch_dim=None,
                avail_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                enable_iobinding=True,
                batch_log=nan_runs,
                provider_log=nan_p_log,
            ),
        )
        mp.setattr(enh, "_resolve_gpu_detect_config", lambda **_kw: (True, 0, 32, torch.device("cpu")))
        mp.setattr(enh, "_preprocess_onnx_batch_tensor", _boom_nan)
        with pytest.raises(ValueError, match="NaN or Inf"):
            enh.detect_face_tracks(
                frames_36[:4],
                enh.FaceDetectConfig(detector=scrfd_dyn, detect_stride=1, shot_cut_detect=False),
                lib=lib57,
            )
    assert nan_runs == []
    enh.clear_detector_cache()

    # ── 10. Group-A Zero-Accuracy-Loss Refine Speedups (ComfyUI Parity) ──────
    # 10a. High-VRAM (>= 22 GiB) fragment span merge + max_gap=48 / ghost / low-VRAM guards + untouched crisp middle pixels
    assert enh.HIGH_VRAM_SPAN_MERGE_MAX_GAP == 48
    w_all_vis = np.ones((100,), dtype=np.float32)
    assert enh._merge_high_vram_spans(
        [(0, 10), (52, 70)],
        frame_weights=w_all_vis,
        chunk_frames=260,
        overlap_frames=9,
        temporal_spec=(17, 5, 5),
        free_vram_bytes=24 * 1024**3,
    ) == [(0, 70)]
    # Exact max_gap=48 boundary: gap == 48 merges; gap == 49 and gap == 60 MUST NOT blindly merge long crisp gaps!
    assert enh._merge_high_vram_spans(
        [(0, 10), (58, 70)],
        frame_weights=w_all_vis,
        chunk_frames=260,
        overlap_frames=9,
        temporal_spec=(17, 5, 5),
        free_vram_bytes=24 * 1024**3,
    ) == [(0, 70)]
    assert enh._merge_high_vram_spans(
        [(0, 10), (59, 70)],
        frame_weights=w_all_vis,
        chunk_frames=260,
        overlap_frames=9,
        temporal_spec=(17, 5, 5),
        free_vram_bytes=24 * 1024**3,
    ) == [(0, 10), (59, 70)]
    assert enh._merge_high_vram_spans(
        [(0, 10), (70, 90)],
        frame_weights=w_all_vis,
        chunk_frames=260,
        overlap_frames=9,
        temporal_spec=(17, 5, 5),
        free_vram_bytes=24 * 1024**3,
    ) == [(0, 10), (70, 90)]
    # Negative: ghost frame in gap (w[35] == 0) MUST NOT merge!
    w_ghost_mid = np.ones((70,), dtype=np.float32)
    w_ghost_mid[35] = 0.0
    assert enh._merge_high_vram_spans(
        [(0, 10), (52, 70)],
        frame_weights=w_ghost_mid,
        chunk_frames=260,
        overlap_frames=9,
        temporal_spec=(17, 5, 5),
        free_vram_bytes=24 * 1024**3,
    ) == [(0, 10), (52, 70)]
    # Negative: low VRAM (5 GiB, 6 GB tier), mid VRAM (18 GiB < 22 GiB), small chunk_frames (< 129), or 2D (p==1) MUST NOT merge!
    for low_vram, cf_arg, spec_arg in (
        (5 * 1024**3, 260, (17, 5, 5)),
        (18 * 1024**3, 260, (17, 5, 5)),
        (24 * 1024**3, 65, (17, 5, 5)),
        (24 * 1024**3, 260, (1, 1, 1)),
    ):
        assert enh._merge_high_vram_spans(
            [(0, 10), (52, 70)],
            frame_weights=w_all_vis,
            chunk_frames=cf_arg,
            overlap_frames=9,
            temporal_spec=spec_arg,
            free_vram_bytes=low_vram,
        ) == [(0, 10), (52, 70)]

    # End-to-end refine_regions: video backend merges 2 visible spans under 24 GiB into 1 chunk (crisp frame 35 untouched!)
    merge_calls: list[int] = []
    merge_vid_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 5 if n <= 5 else 5 + ((n - 5 + 16) // 17) * 17),
        temporal_chunk_spec=(17, 5, 5),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, seed, cfg: (
            merge_calls.append(int(lat.shape[0])) or np.clip(lat + 0.20, 0.0, 1.0)
        ),
        decode_crops=lambda lat, n_f: lat[:n_f],
    )
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 24 * 1024**3)
        out_merged = enh.refine_regions(
            span_vid,
            span_bundle,
            backend=merge_vid_be,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.35, de_shine=0.0, chunk_frames=260, identity_anchor=False),
            lib=lib57,
        )
    assert len(merge_calls) == 1  # 2 fragmented spans merged into 1 single video chunk!
    assert np.array_equal(out_merged[35], span_vid[35])  # Crisp middle frame stitch_weights==0 -> bit-for-bit untouched!

    # Same video with a ghost frame at frame 35 -> stays 2 separate chunks even on 24 GiB!
    merge_calls.clear()
    span_ghost_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=70,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=span_boxes,
        region_rects_norm=span_rects,
        frame_weights=w_ghost_mid[None, :],
        roll_angles=None,
        track_areas=(12000.0,),
    )
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 24 * 1024**3)
        enh.refine_regions(
            span_vid,
            span_ghost_bundle,
            backend=merge_vid_be,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.35, de_shine=0.0, chunk_frames=260, identity_anchor=False),
            lib=lib57,
        )
    assert len(merge_calls) == 2

    # Same video on 6 GB card (5 GiB free) -> stays 2 separate chunks (zero 6 GB regression!)
    merge_calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 5 * 1024**3)
        enh.refine_regions(
            span_vid,
            span_bundle,
            backend=merge_vid_be,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.35, de_shine=0.0, chunk_frames=260, identity_anchor=False),
            lib=lib57,
        )
    assert len(merge_calls) == 2

    # Long crisp gap (> 48 frames) MUST NOT merge even on 24 GiB (avoids wasting DiT compute on long crisp stretches!)
    long_gap_vid = np.full((100, 768, 768, 3), 0.35, dtype=np.float32)
    long_gap_boxes = np.zeros((1, 100, 4), dtype=np.float32)
    long_gap_rects = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 100, 1))
    for fi in range(100):
        if fi < 6 or fi >= 94:
            long_gap_boxes[0, fi] = [320.0, 320.0, 74.0, 74.0]
        else:
            _paint_synthetic_person(
                long_gap_vid[fi], 200, 200, 320, hair_rgb=(0.1, 0.1, 0.1), face_rgb=(0.6, 0.5, 0.45), collar_rgb=(0.2, 0.3, 0.7), crisp=True
            )
            long_gap_boxes[0, fi] = [200.0, 200.0, 320.0, 320.0]
    long_gap_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=100,
        src_size=(768, 768),
        num_tracks=1,
        crop_boxes=long_gap_boxes,
        region_rects_norm=long_gap_rects,
        frame_weights=np.ones((1, 100), dtype=np.float32),
        roll_angles=None,
        track_areas=(12000.0,),
    )
    merge_calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 24 * 1024**3)
        enh.refine_regions(
            long_gap_vid,
            long_gap_bundle,
            backend=merge_vid_be,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.35, de_shine=0.0, chunk_frames=260, identity_anchor=False),
            lib=lib57,
        )
    assert len(merge_calls) == 2

    # 10b. Cross-span anchor_crop object identity reuse (1 anchor encode across 2 spans) + finally release!
    ref_portrait_1 = np.full((1, 256, 256, 3), 0.35, dtype=np.float32)
    _paint_synthetic_person(
        ref_portrait_1[0], 32, 10, 192, hair_rgb=(0.1, 0.1, 0.1), face_rgb=(0.6, 0.5, 0.45), collar_rgb=(0.2, 0.3, 0.7), crisp=True
    )
    seen_anchor_objs: list[Any] = []
    be_anchor_cache: dict[int, str] = {}
    anchor_encodes: list[int] = []
    clear_events: list[str] = []

    def _anchor_reuse_sample(
        lat: np.ndarray, *, steps: int, denoise: float, seed: int, cfg: float, anchor_crop: np.ndarray | None = None
    ) -> np.ndarray:
        _ = steps, denoise, seed, cfg
        seen_anchor_objs.append(anchor_crop)
        if anchor_crop is not None:
            k = id(anchor_crop)
            if k not in be_anchor_cache:
                anchor_encodes.append(k)
                be_anchor_cache[k] = "encoded_latent"
        return np.clip(lat + 0.15, 0.0, 1.0)

    def _on_clear_anchor() -> None:
        clear_events.append(f"cleared:{len(be_anchor_cache)}")
        be_anchor_cache.clear()

    reuse_2d_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=_anchor_reuse_sample,
        decode_crops=lambda lat: lat,
        clear_anchor_cache=_on_clear_anchor,
    )
    enh.refine_regions(
        span_vid,
        span_bundle,
        backend=reuse_2d_be,
        config=enh.RegionRefineConfig(canvas_size=512, steps=1, denoise=0.35, de_shine=0.0, identity_anchor=True),
        ref_images=ref_portrait_1,
        lib=lib57,
    )
    assert len(seen_anchor_objs) == 2
    assert seen_anchor_objs[0] is not None and seen_anchor_objs[0] is seen_anchor_objs[1]
    assert not seen_anchor_objs[0].flags.writeable
    assert len(anchor_encodes) == 1  # Encoded ONLY ONCE across both spans!
    assert clear_events == ["cleared:1"] and be_anchor_cache == {}  # Released in finally!

    # Verify finally also releases anchor cache when sampling raises mid-way
    clear_events.clear()
    be_anchor_cache[123] = "stale"
    boom_be = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sample boom")),
        decode_crops=lambda lat: lat,
        clear_anchor_cache=_on_clear_anchor,
    )
    with pytest.raises(RuntimeError, match="sample boom"):
        enh.refine_regions(
            span_vid,
            span_bundle,
            backend=boom_be,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.35, identity_anchor=False),
            lib=lib57,
        )
    assert clear_events == ["cleared:1"] and be_anchor_cache == {}

    # 10c. High-VRAM skips per-track empty_cache (1 call at end) vs <16 GiB per-track cleanup (2 calls for 2 tracks)
    two_trk_vid = np.full((6, 256, 256, 3), 0.35, dtype=np.float32)
    two_trk_boxes = np.zeros((2, 6, 4), dtype=np.float32)
    two_trk_boxes[0, :] = [20.0, 20.0, 48.0, 48.0]
    two_trk_boxes[1, :] = [140.0, 140.0, 48.0, 48.0]
    two_trk_rects = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (2, 6, 1))
    two_trk_bundle = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=6,
        src_size=(256, 256),
        num_tracks=2,
        crop_boxes=two_trk_boxes,
        region_rects_norm=two_trk_rects,
        frame_weights=np.ones((2, 6), dtype=np.float32),
        roll_angles=None,
        track_areas=(1296.0, 1296.0),
    )
    empty_cache_calls: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_soft_empty_cuda_cache", lambda: empty_cache_calls.append(1))
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 12 * 1024**3)
        enh.refine_regions(
            two_trk_vid,
            two_trk_bundle,
            backend=reuse_2d_be,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.35, identity_anchor=False),
            lib=lib57,
        )
        assert len(empty_cache_calls) == 2  # < 16 GiB -> 1 cleanup per diffused track!

        empty_cache_calls.clear()
        mp.setattr(enh, "_get_free_vram_bytes", lambda _idx=None: 24 * 1024**3)
        enh.refine_regions(
            two_trk_vid,
            two_trk_bundle,
            backend=reuse_2d_be,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.35, identity_anchor=False),
            lib=lib57,
        )
        assert len(empty_cache_calls) == 1  # >= 16 GiB -> skip per-track stalls, single cleanup at end!

    # 10d. Read-only anchor_crop/crops emit ZERO PyTorch "not writable" UserWarning in 2D & video refine backends
    from quantfunc.pipelines.minimax_h3 import build_minimax_h3_refine_backend

    ro_crops_2d = np.full((1, 32, 32, 3), 0.4, dtype=np.float32)
    ro_crops_2d.setflags(write=False)
    ro_anchor_2d = np.full((1, 32, 32, 3), 0.6, dtype=np.float32)
    ro_anchor_2d.setflags(write=False)
    be_2d_ro = _common.make_2d_serial_refine_backend(
        spatial_multiple=16,
        encode_frame=lambda x: x.clone(),
        predict_velocity=lambda x_cur, _orig, _sig, _i, _t, _cfg, anchor_latent=None: torch.zeros_like(x_cur)
        if anchor_latent is not None
        else torch.zeros_like(x_cur),
        decode_frame=lambda z: z.clamp(0.0, 1.0),
    )

    class _RoStubH3VAE:
        pixel_norm_type = "neg1_1"

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :1, :, :4, :4].clone()

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return z.expand(z.shape[0], 3, z.shape[2], 32, 32).clone()

    class _RoStubH3Xfm:
        dtype = torch.float32
        config = SimpleNamespace(audio_in_channels=0)

        def __call__(self, x: torch.Tensor, **_kw: Any) -> torch.Tensor:
            return torch.zeros_like(x)

    be_h3_ro = build_minimax_h3_refine_backend(
        SimpleNamespace(vae=_RoStubH3VAE(), transformer=_RoStubH3Xfm()),
        _skip_prompt_encode=True,
    )
    ro_crops_5d = np.full((5, 32, 32, 3), 0.4, dtype=np.float32)
    ro_crops_5d.setflags(write=False)
    with warnings.catch_warnings(record=True) as caught_ro_warns:
        warnings.simplefilter("always", UserWarning)
        lat_2d_ro = be_2d_ro.encode_crops(ro_crops_2d)
        be_2d_ro.sample_crops(lat_2d_ro, steps=1, denoise=0.3, seed=7, cfg=1.0, anchor_crop=ro_anchor_2d)
        lat_h3_ro = be_h3_ro.encode_crops(ro_crops_5d)
        be_h3_ro.sample_crops(lat_h3_ro, steps=1, denoise=0.3, seed=7, cfg=1.0, anchor_crop=ro_anchor_2d)
    writable_warns = [str(w.message) for w in caught_ro_warns if "not writable" in str(w.message).lower()]
    assert writable_warns == []


# ── V2 Enhancements: SAHI, 5-Layer FaceID, Zoom Alpha, Flow Lock & Multi-GPU ─


class _MockV2EnhanceLib(_MockEnhanceLib):
    """Strict 0.0.28 mock native library exposing qf_version, v2 plan/crop/stitch flags & #83 flow lock."""

    def __init__(self) -> None:
        super().__init__()
        self.flow_lock_calls: list[dict[str, Any]] = []
        self.stream_events: list[tuple[str, int]] = []
        self.device_arch_codes: dict[int, int] = {}
        self.auth_configs: list[dict[str, Any]] = []
        self.tile_plan_calls: list[dict[str, Any]] = []
        self.fail_multigpu_auth: bool = False

    def qf_version(self) -> bytes:
        return b"0.0.28"

    def qf_auth_configure(self, cfg_ptr: Any) -> int:
        cfg = _deref(cfg_ptr)
        if int(cfg.struct_size) != ctypes.sizeof(capi.QFAuthConfig):
            self._last_error = b"qf_auth_configure: struct_size mismatch"
            return QF_ERR_INVALID_ARG
        self.auth_configs.append(
            {
                "server_url": cfg.server_url.decode("utf-8") if cfg.server_url else "",
                "api_key": cfg.api_key.decode("utf-8") if cfg.api_key else "",
                "cache_dir": cfg.cache_dir.decode("utf-8") if cfg.cache_dir else "",
                "device_id": int(cfg.device_id),
            }
        )
        return QF_OK

    def qf_default_upscale_tile_plan_params(self) -> capi.QFUpscaleTilePlanParams:
        return capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(capi.QFUpscaleTilePlanParams))

    def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
        p = _deref(p_ptr)
        if int(p.struct_size) != ctypes.sizeof(capi.QFUpscaleTilePlanParams):
            self._last_error = b"qf_upscale_plan_tiles: struct_size mismatch"
            return QF_ERR_INVALID_ARG
        self.tile_plan_calls.append(
            {
                "world_size": int(p.world_size),
                "flags": int(p.flags),
                "rank": int(p.rank),
            }
        )
        if self.fail_multigpu_auth and int(p.world_size) > 1:
            self._last_error = (
                b"[QF_GUIDANCE:SUBSCRIPTION_REQUIRED] Multi-GPU requires an active plan. "
                b"(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
            )
            return capi.QF_ERR_AUTH
        if p.out_num_tiles:
            p.out_num_tiles[0] = 1
        if p.out_eff_tile_h:
            p.out_eff_tile_h[0] = int(p.target_full_height or p.full_height or 64)
        if p.out_eff_tile_w:
            p.out_eff_tile_w[0] = int(p.target_full_width or p.full_width or 64)
        return QF_OK

    def qf_device_query_caps(self, device_id: int, caps_ptr: Any) -> int:
        c = _deref(caps_ptr)
        c.device_id = int(device_id)
        c.arch_code = int(self.device_arch_codes.get(int(device_id), 89))
        return QF_OK

    def qf_cuda_stream_sync(self, device_id: int) -> None:
        self.stream_events.append(("sync", int(device_id)))

    def qf_enhance_crop_regions(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        rc = super().qf_enhance_crop_regions(params_ptr)
        if rc == QF_OK and self.crop_calls:
            self.crop_calls[-1]["flags"] = int(p.flags)
        return rc

    def qf_enhance_stitch_regions(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        known = enh.QF_ENHANCE_STITCH_FLAGS_V2_KNOWN_MASK
        if int(p.flags) & ~known:
            self._last_error = b"unknown stitch flag"
            return QF_ERR_INVALID_ARG
        mask_bits = int(p.flags) & (
            enh.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
            | enh.QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK
            | enh.QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK
        )
        if mask_bits.bit_count() > 1:
            self._last_error = b"ENH_ST_MASK_CONFLICT"
            return QF_ERR_INVALID_ARG
        return super().qf_enhance_stitch_regions(params_ptr)

    def qf_enhance_flow_lock(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        if int(p.struct_size) != ctypes.sizeof(p) or int(p.dtype) != QF_DTYPE_FP32:
            self._last_error = b"invalid flow lock struct"
            return QF_ERR_INVALID_ARG
        nf = int(p.num_frames)
        h = int(p.height)
        w = int(p.width)
        src = _f32_view(p.src_crops, (nf, h, w, 3))
        ref = _f32_view(p.refined_crops, (nf, h, w, 3))
        out = _f32_view(p.out_crops, (nf, h, w, 3))
        out[:] = np.clip(0.85 * ref + 0.15 * src, 0.0, 1.0)
        self.flow_lock_calls.append(
            {
                "num_frames": nf,
                "hw": (h, w),
                "flags": int(p.flags),
                "device_id": int(p.device_id),
                "blend_strength": float(p.blend_strength),
            }
        )
        return QF_OK


class _StrictV027EnhanceLib(_MockEnhanceLib):
    """Strict 57-symbol 0.0.27 engine failing on ANY v0.0.28 flag or JSON extension."""

    _qf_engine_version = (0, 0, 27)

    def qf_enhance_plan_regions(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        if int(p.flags) & ~enh.QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL:
            self._last_error = b"unknown v2 plan flag on 0.0.27"
            return QF_ERR_INVALID_ARG
        if p.options_json:
            opts = json.loads(p.options_json.decode("utf-8"))
            unknown = set(opts.keys()) - {"smooth_roll_window", "max_roll_deg"}
            if unknown:
                self._last_error = f"unknown plan options: {sorted(unknown)}".encode()
                return QF_ERR_INVALID_ARG
        return super().qf_enhance_plan_regions(params_ptr)

    def qf_enhance_crop_regions(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        if int(p.flags) != 0:
            self._last_error = b"unknown crop flag on 0.0.27"
            return QF_ERR_INVALID_ARG
        return super().qf_enhance_crop_regions(params_ptr)

    def qf_enhance_stitch_regions(self, params_ptr: Any) -> int:
        p = _deref(params_ptr)
        if int(p.flags) & ~0x07:
            self._last_error = b"unknown v2 stitch flag on 0.0.27"
            return QF_ERR_INVALID_ARG
        if p.options_json:
            opts = json.loads(p.options_json.decode("utf-8"))
            for bad_k in ("core_protect_ratio", "kpts_norm", "kpts_q15"):
                if bad_k in opts:
                    self._last_error = f"unknown stitch option: {bad_k}".encode()
                    return QF_ERR_INVALID_ARG
        return super().qf_enhance_stitch_regions(params_ptr)


def test_enhance_sdk_v2_configs_and_constants() -> None:
    det_def = enh.FaceDetectConfig()
    assert det_def.min_face_px == 24
    assert det_def.small_face_mode == "auto"
    assert det_def.min_track_frames == 2
    assert det_def.single_frame_conf_floor == pytest.approx(0.75)
    assert det_def.parallel_devices is None

    ref_def = enh.RegionRefineConfig()
    assert ref_def.mask_mode == "face_ellipse"
    assert enh.VALID_MASK_MODES == ("face_ellipse", "face_rect", "full_crop", "anatomical_5pt")
    assert ref_def.refine_mode == "auto"
    assert ref_def.flow_lock == "auto"
    assert ref_def.face_id_model == "auto"
    assert ref_def.ref_vlm_encode == "auto"
    assert ref_def.ref_match_mode == "auto"
    assert ref_def.parallel_config is None
    assert ref_def.temporal_period_tuple is None

    pc_duck = SimpleNamespace(devices=(0, 1), strategy="auto")
    det_custom = enh.FaceDetectConfig(
        min_face_px=12, small_face_mode="always", min_track_frames=3, single_frame_conf_floor=0.65, parallel_devices=[0, 1]
    )
    assert det_custom.parallel_devices == (0, 1)
    ref_custom = enh.RegionRefineConfig(
        mask_mode="anatomical_5pt",
        refine_mode="redraw",
        flow_lock="host",
        face_id_model="off",
        ref_vlm_encode="always",
        ref_match_mode="left_to_right",
        parallel_config=pc_duck,
        temporal_period_tuple=(17, 5, 5),
    )
    combo = enh.FaceRefineConfig.from_configs(det_custom, ref_custom)
    assert combo.to_detect_config() == det_custom
    assert combo.to_refine_config() == ref_custom

    for bad_kw in (
        {"small_face_mode": "invalid"},
        {"min_track_frames": 0},
        {"single_frame_conf_floor": 1.2},
        {"parallel_devices": ()},
        {"parallel_devices": [0, 0]},
        {"parallel_devices": [True]},
    ):
        with pytest.raises(ValueError):
            enh.FaceDetectConfig(**bad_kw)  # type: ignore[arg-type]

    for bad_ref_kw in (
        {"refine_mode": "fast"},
        {"flow_lock": "gpu_only"},
        {"face_id_model": ""},
        {"ref_vlm_encode": "never"},
        {"ref_match_mode": "random"},
        {"parallel_config": "bad"},
        {"temporal_period_tuple": (0, 1, 1)},
    ):
        with pytest.raises(ValueError):
            enh.RegionRefineConfig(**bad_ref_kw)  # type: ignore[arg-type]


def test_enhance_sdk_v2_sahi_small_face_and_roll_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enh.clear_detector_cache()
    lib28 = _MockV2EnhanceLib()

    # U18 + M4: 18x18 small face with eye_dist=3.6px retains 5pt kpts, confidence fallback >= 0.42, & roll == 0.0
    small_kpts = (11.2, 16.0, 14.8, 16.0, 13.0, 19.0, 11.5, 22.0, 14.5, 22.0)  # tilted/horizontal within 18x18
    assert enh._sanitize_five_point_kpts(10.0, 10.0, 28.0, 28.0, small_kpts) == small_kpts
    tilted_small_kpts = (11.2, 15.0, 14.8, 17.0, 13.0, 19.0, 11.5, 22.0, 14.5, 22.0)  # eye_dist=4.12 < 6.0
    assert enh._sanitize_five_point_kpts(10.0, 10.0, 28.0, 28.0, tilted_small_kpts) is not None
    # Mutation M4: restoring old KPTS_MIN_EYE_PX = 6.0 MUST drop the 18px kpts!
    with monkeypatch.context() as mp:
        mp.setattr(enh, "KPTS_MIN_EYE_PX", 6.0)
        assert enh._sanitize_five_point_kpts(10.0, 10.0, 28.0, 28.0, tilted_small_kpts) is None

    # No-kpts <40x40 small face box preserves confidence >= SMALL_FACE_FALLBACK_CONF_FLOOR (0.42)
    dets_nokp = enh._finalize_decoded_detections(
        np.array([[20.0, 20.0, 40.0, 40.0]], dtype=np.float32),
        np.array([0.36], dtype=np.float32),
        None,
        confidence=0.35,
        scale=1.0,
        pad_x=0.0,
        pad_y=0.0,
        src_w=128,
        src_h=128,
        frame_index=0,
    )
    assert len(dets_nokp) == 1 and dets_nokp[0].confidence == pytest.approx(0.42)

    # Small face eye_dist < 6.0 zeroes roll_angles while keeping 48x48 roll & generating crop kpts_norm
    bundle_roll = enh.plan_region_tracks_by_shots(
        [
            enh.RegionDetection(10.0, 10.0, 28.0, 28.0, 0.90, 0, tilted_small_kpts),
            enh.RegionDetection(
                60.0, 10.0, 108.0, 58.0, 0.95, 0, (70.0, 22.0, 96.0, 32.0, 84.0, 36.0, 74.0, 46.0, 94.0, 48.0)
            ),
        ],
        num_frames=1,
        src_size=(256, 256),
        shot_segments=[(0, 1)],
        config=enh.FaceDetectConfig(min_face_px=12, align_face=True),
        lib=lib28,
    )
    assert bundle_roll.roll_angles is not None
    assert float(bundle_roll.roll_angles[0, 0]) != 0.0  # 48x48 track 0 keeps roll!
    assert float(bundle_roll.roll_angles[1, 0]) == 0.0  # 18x18 track 1 zeroes roll!
    assert "shot_track_kpts_norm" in bundle_roll.meta

    # U20(a) Close-up zero-regression: 1280x720 with >=48px primary face + 18px bystander -> SAHI skipped (0 extra calls)
    scrfd_path = tmp_path / "2.5g_bnkps.onnx"
    scrfd_path.write_bytes(b"mock-scrfd-sahi")
    infer_shapes: list[tuple[int, ...]] = []

    def _mock_close_up_run(_path: str, feed: dict[str, Any]) -> list[np.ndarray]:
        inp = next(iter(feed.values()))
        infer_shapes.append(tuple(inp.shape))
        # Input letterbox 640x640 for 1280x720 -> scale = 0.5
        sc8 = np.zeros((1, 1), dtype=np.float32)
        bb8 = np.zeros((1, 4), dtype=np.float32)
        kp8 = np.zeros((1, 10), dtype=np.float32)
        if len(infer_shapes) <= 2:
            # 1 primary face >=48px (96px src -> 48px at 0.5) via single YOLO [1, 20, 2] head
            pass
        yolo = np.zeros((1, 20, 2), dtype=np.float32)
        # Primary 96x96 at (300, 300) src -> (150, 150, 48, 48) in 640 letterbox
        yolo[0, :, 0] = [150.0, 150.0, 48.0, 48.0, 0.92, 138.0, 142.0, 0.99, 162.0, 142.0, 0.99, 150.0, 150.0, 0.99, 142.0, 160.0, 0.99, 158.0, 160.0, 0.99]
        # Bystander 18x18 at (800, 100) src -> (400, 50, 9, 9) in 640 letterbox
        yolo[0, :, 1] = [400.0, 50.0, 9.0, 9.0, 0.90, 398.0, 48.0, 0.99, 402.0, 48.0, 0.99, 400.0, 50.0, 0.99, 398.0, 52.0, 0.99, 402.0, 52.0, 0.99]
        _ = sc8, bb8, kp8
        return [yolo]

    yolo_det = tmp_path / "yolov11n-face-5kp.onnx"
    yolo_det.write_bytes(b"mock-yolo-sahi")
    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_mock_close_up_run, input_hw=(640, 640)))
    hd_4f = np.full((4, 720, 1280, 3), 0.4, dtype=np.float32)
    b_close = enh.detect_face_tracks(
        hd_4f, enh.FaceDetectConfig(detector=yolo_det, min_face_px=24, detect_stride=2), lib=lib28
    )
    assert b_close.meta["sahi_triggered"] is False
    assert b_close.num_tracks == 1  # Bystander 18px < 24 NOT pulled in!

    # U20(b) Pure distant shot (no >=48px face) triggers streaming SAHI + recalls 16px + seam suppression
    enh.clear_detector_cache()
    infer_shapes.clear()

    def _mock_distant_run(_path: str, feed: dict[str, Any]) -> list[np.ndarray]:
        inp = next(iter(feed.values()))
        b_cnt = int(inp.shape[0])
        infer_shapes.append(tuple(inp.shape))
        out = np.zeros((b_cnt, 20, 1), dtype=np.float32)
        # Pass 1 evaluates 3 sampled frames [0, 2, 3] individually; call 4+ is strictly SAHI Pass 2 tiles!
        if len(infer_shapes) > 3:
            for bi in range(b_cnt):
                out[bi, :, 0] = [160.0, 160.0, 18.0, 18.0, 0.88, 155.0, 157.0, 0.99, 165.0, 157.0, 0.99, 160.0, 160.0, 0.99, 156.0, 164.0, 0.99, 164.0, 164.0, 0.99]
        return [out]

    yolo_dist_det = tmp_path / "yolov11n-dist-5kp.onnx"
    yolo_dist_det.write_bytes(b"mock-yolo-dist-sahi")
    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_mock_distant_run, input_hw=(640, 640)))
    b_dist = enh.detect_face_tracks(
        hd_4f, enh.FaceDetectConfig(detector=yolo_dist_det, min_face_px=24, detect_stride=2), lib=lib28
    )
    assert b_dist.meta["sahi_triggered"] is True
    assert b_dist.meta["effective_min_face_px"] == pytest.approx(12.0)
    assert b_dist.num_tracks >= 1

    # Inner-seam suppression (<4px seam margin + IoS >= 0.55) prevents high-score fragment beating complete box
    t0 = (0, 0, 700, 600, (True, True, False, False))
    t1 = (550, 0, 1280, 600, (False, True, True, False))
    frag = enh.RegionDetection(682.0, 100.0, 699.0, 118.0, 0.95, 0)  # x1=699 (<4px from tx1=700!)
    full = enh.RegionDetection(682.0, 100.0, 702.0, 118.0, 0.82, 0)  # complete box inside t1 (682-550=132 >= 4)
    kept_seam = enh._suppress_inner_seam_fragments([(frag, t0), (full, t1)], ())
    assert len(kept_seam) == 1 and kept_seam[0].x1 == pytest.approx(702.0)

    # U20(c) + M13: SAHI grid shapes & <= 96 MiB streaming batch limits
    assert len(enh._compute_sahi_tile_grid(1280, 720)) == 4  # 2x2
    assert len(enh._compute_sahi_tile_grid(1920, 1080)) == 6  # 3x2
    assert len(enh._compute_sahi_tile_grid(3840, 2160)) == 8  # 4x2
    assert len(enh._compute_sahi_tile_grid(1080, 1920)) == 6  # portrait 2x3
    assert enh._compute_sahi_tile_grid(640, 640) == []
    tb_hi, micro_hi = enh._compute_sahi_batch_limits(
        tile_in_bytes=640 * 640 * 3 * 4,
        tile_src_bytes=1130 * 1200 * 3 * 4,
        free_vram_bytes=24 * 1024**3,
    )
    assert 4 <= tb_hi <= 20 and tb_hi * 640 * 640 * 3 * 4 <= 96 * 1024 * 1024
    assert micro_hi * 1130 * 1200 * 3 * 4 <= 96 * 1024 * 1024
    tb_lo, _ = enh._compute_sahi_batch_limits(
        tile_in_bytes=640 * 640 * 3 * 4,
        tile_src_bytes=1130 * 1200 * 3 * 4,
        free_vram_bytes=5 * 1024**3,
    )
    assert tb_lo <= 8  # < 7 GiB VRAM hard cap


def test_enhance_sdk_v2_face_id_5layer_security_and_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weakref

    enh.clear_detector_cache()
    lib28 = _MockV2EnhanceLib()
    safe_dir = tmp_path / "models"
    safe_dir.mkdir()
    outside = tmp_path / "secret.onnx"
    outside.write_bytes(b"outside")

    # U21 Security gates: traversal .., UNC, symlink escape, >128 MiB sparse file, protobuf external_data, bad ext
    for bad in (
        "../secret.onnx",
        "..\\secret.onnx",
        "\\\\10.0.0.1\\share\\w600k_mbf.onnx",
        str(tmp_path / "bad.pt"),
    ):
        with pytest.raises(ValueError):
            enh.validate_face_id_model_path(bad, allowed_roots=[safe_dir])

    sym_escape = safe_dir / "escape.onnx"
    sym_escape.symlink_to(outside)
    with pytest.raises(ValueError, match="outside allowed roots"):
        enh.validate_face_id_model_path(sym_escape, allowed_roots=[safe_dir])

    oversize = safe_dir / "huge.onnx"
    with open(oversize, "wb") as fh:
        fh.truncate(enh.MAX_FACE_ID_ONNX_BYTES + 1)
    with pytest.raises(ValueError, match="outside allowed range"):
        enh.validate_face_id_model_path(oversize, allowed_roots=[safe_dir])

    # Minimal protobuf ModelProto -> GraphProto -> TensorProto with data_location = 1 (EXTERNAL)
    ext_pb = safe_dir / "ext_pb.onnx"
    tensor_bytes = bytes([0x70, 0x01])  # field 14 varint 1
    graph_bytes = bytes([0x2A, len(tensor_bytes)]) + tensor_bytes  # field 5 length-delimited
    model_bytes = bytes([0x3A, len(graph_bytes)]) + graph_bytes  # field 7 length-delimited
    ext_pb.write_bytes(model_bytes)
    with pytest.raises(ValueError, match="external_data"):
        enh.validate_face_id_model_path(ext_pb, allowed_roots=[safe_dir])

    # CR #7: Fail-closed on truncated/malformed protobuf (data_location=1 + truncated field, ZERO 'external_data' literal),
    # plus sparse_initializer (field 15) and subgraph AttributeProto.g (field 8)!
    trunc_pb = safe_dir / "trunc_pb.onnx"
    trunc_pb.write_bytes(b"\x08\x01\x0a\x7f")
    assert enh._onnx_has_external_data(trunc_pb) is True
    with pytest.raises(ValueError, match="external_data"):
        enh.validate_face_id_model_path(trunc_pb, allowed_roots=[safe_dir])

    # sparse_initializer: TensorProto in SparseTensorProto (field 1 values / 2 indices) inside GraphProto field 15
    sparse_tp = bytes([0x70, 0x01])  # data_location=1
    sparse_msg = bytes([0x0A, len(sparse_tp)]) + sparse_tp
    graph_sp = bytes([0x7A, len(sparse_msg)]) + sparse_msg  # field 15 (15<<3 | 2 = 0x7a)
    model_sp = bytes([0x3A, len(graph_sp)]) + graph_sp
    sp_pb = safe_dir / "sparse_ext.onnx"
    sp_pb.write_bytes(model_sp)
    assert enh._onnx_has_external_data(sp_pb) is True
    with pytest.raises(ValueError, match="external_data"):
        enh.validate_face_id_model_path(sp_pb, allowed_roots=[safe_dir])

    # Subgraph AttributeProto.g (field 6 = 0x32) and AttributeProto.graphs (field 11 = 0x5a) inside NodeProto.attribute (field 5 = 0x2a)
    sub_g = bytes([0x2A, len(tensor_bytes)]) + tensor_bytes
    for attr_tag in (0x32, 0x5A):
        attr_g = bytes([attr_tag, len(sub_g)]) + sub_g
        node_g = bytes([0x2A, len(attr_g)]) + attr_g
        root_g = bytes([0x0A, len(node_g)]) + node_g
        sub_pb = safe_dir / f"subgraph_ext_{attr_tag:02x}.onnx"
        sub_pb.write_bytes(bytes([0x3A, len(root_g)]) + root_g)
        assert enh._onnx_has_external_data(sub_pb) is True
        with pytest.raises(ValueError, match="external_data"):
            enh.validate_face_id_model_path(sub_pb, allowed_roots=[safe_dir])

    # Valid minimal ONNX protobuf inside safe_dir + try...finally session cleanup on both success & NaN/exception
    valid_id = safe_dir / "w600k_mbf.onnx"
    valid_id.write_bytes(bytes([0x08, 0x09, 0x3A, 0x02, 0x12, 0x00]))
    assert enh.validate_face_id_model_path(valid_id, allowed_roots=[safe_dir]) == str(valid_id.resolve())

    live_sess_refs: list[weakref.ref[Any]] = []
    fake_mode = {"nan": False, "raise": False}

    class _FakeArcSession:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            live_sess_refs.append(weakref.ref(self))

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="input.1", shape=["N", 3, 112, 112])]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[np.ndarray]:
            if fake_mode["raise"]:
                raise RuntimeError("injected ORT failure")
            blob = next(iter(feed.values()))
            n = int(blob.shape[0])
            embs = np.zeros((n, 512), dtype=np.float32)
            # Encode deterministic orthogonal vector driven by crop mean color (red vs blue dominance)
            for i in range(n):
                r_mean = float(blob[i, 0].mean())
                b_mean = float(blob[i, 2].mean())
                embs[i, 0] = 1.0 if r_mean >= b_mean else 0.0
                embs[i, 1] = 1.0 if b_mean > r_mean else 0.0
            if fake_mode["nan"]:
                embs[0, 0] = float("nan")
            return [embs]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = _FakeArcSession  # type: ignore[attr-defined]
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # Normal run cleans up ORT session immediately in finally (0 live refcount!)
    crops_112 = np.zeros((2, 112, 112, 3), dtype=np.float32)
    crops_112[0, :, :, 0] = 1.0
    crops_112[1, :, :, 2] = 1.0
    out_embs = enh._extract_arcface_embeddings_oneshot(str(valid_id), crops_112)
    assert out_embs.shape == (2, 512) and live_sess_refs[-1]() is None

    # Exception & NaN BOTH still run finally cleanup & fail closed!
    fake_mode["nan"] = True
    with pytest.raises(ValueError, match="NaN"):
        enh._extract_arcface_embeddings_oneshot(str(valid_id), crops_112)
    assert live_sess_refs[-1]() is None
    fake_mode["nan"] = False
    fake_mode["raise"] = True
    with pytest.raises(RuntimeError, match="injected ORT failure"):
        enh._extract_arcface_embeddings_oneshot(str(valid_id), crops_112)
    assert live_sess_refs[-1]() is None
    fake_mode["raise"] = False

    # Missing w600k_mbf.onnx cleanly degrades to 256-D Torso + Hungarian without crashing!
    with monkeypatch.context() as mp:
        mp.setenv("QF_FACE_ID_MODELS_DIR", str(tmp_path / "empty_dir"))
        (tmp_path / "empty_dir").mkdir()
        assert enh._resolve_face_id_model_path("auto", warn_missing=False) is None

    # CR #9: Cross-drive os.path.commonpath ValueError in _resolve_face_id_model_path skips disparate drive cleanly
    other_drive = tmp_path / "other_drive"
    other_drive.mkdir()
    orig_commonpath = enh.os.path.commonpath
    with monkeypatch.context() as mp:
        mp.setenv("QF_FACE_ID_MODELS_DIR", str(safe_dir))

        def _cross_drive_commonpath(paths: Any) -> str:
            if any("other_drive" in str(p) for p in paths):
                raise ValueError("Paths don't have the same drive")
            return orig_commonpath(paths)

        mp.setattr(enh.os.path, "commonpath", _cross_drive_commonpath)
        assert enh._resolve_face_id_model_path(
            "auto",
            allowed_roots=[other_drive, safe_dir],
            warn_missing=False,
        ) == str(valid_id.resolve())
        with pytest.raises(ValueError, match="outside allowed roots"):
            enh._resolve_face_id_model_path("auto", allowed_roots=[other_drive], warn_missing=False)

    # U22 + M5: Prototype Bank clustering merges different ref_index >= 0.55, NEVER merges same-ref_index group photo!
    e_vec = np.zeros((512,), dtype=np.float32)
    e_vec[0] = 1.0
    gp0 = enh.RefFaceEntry(0, (10.0, 10.0, 60.0, 60.0), np.zeros((32, 32, 3), dtype=np.float32), None, 0.9, None, e_vec)
    gp1 = enh.RefFaceEntry(0, (100.0, 10.0, 150.0, 60.0), np.zeros((32, 32, 3), dtype=np.float32), None, 0.9, None, e_vec)
    other_view = enh.RefFaceEntry(1, (10.0, 10.0, 60.0, 60.0), np.zeros((32, 32, 3), dtype=np.float32), None, 0.9, None, e_vec)
    assert len(enh._build_prototype_banks([gp0, gp1])) == 2  # same ref_index MUST NOT merge!
    assert len(enh._build_prototype_banks([gp0, other_view])) == 1  # multi-angle sheet merges!

    # Layer 3 Single-Ref Single-Track 0ms Fast Path NEVER instantiates FakeArcSession
    before_cnt = len(live_sess_refs)
    vid_1t = np.full((3, 128, 128, 3), 0.4, dtype=np.float32)
    ref_1 = np.full((1, 64, 64, 3), 0.7, dtype=np.float32)
    trk_1 = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=3,
        src_size=(128, 128),
        num_tracks=1,
        crop_boxes=np.tile(np.array([[[20.0, 20.0, 64.0, 64.0]]], dtype=np.float32), (1, 3, 1)),
        region_rects_norm=np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (1, 3, 1)),
        frame_weights=np.ones((1, 3), dtype=np.float32),
        roll_angles=None,
        track_areas=(2304.0,),
    )
    bound_fast: list[bool] = []
    be_fast = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c,
        sample_crops=lambda lat, *, anchor_crop=None, **_kw: (bound_fast.append(anchor_crop is not None) or lat),
        decode_crops=lambda lat: lat,
    )
    with monkeypatch.context() as mp:
        mp.setenv("QF_FACE_ID_MODELS_DIR", str(safe_dir))
        enh.refine_regions(vid_1t, trk_1, backend=be_fast, config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.3), ref_images=ref_1, lib=lib28)
    assert bound_fast == [True] and len(live_sess_refs) == before_cnt  # 0 ms fast path!

    # Layer 4 left_to_right deterministic fallback with identical uniforms & 0 ArcFace calls
    refs_2 = np.zeros((2, 64, 64, 3), dtype=np.float32)
    refs_2[0, ..., 0] = 0.9  # ref 0 distinct marker (red)
    refs_2[1, ..., 2] = 0.9  # ref 1 distinct marker (blue)
    trk_2 = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=3,
        src_size=(256, 128),
        num_tracks=2,
        # Intentionally put Track 0 on RIGHT (x=150) and Track 1 on LEFT (x=20)
        crop_boxes=np.tile(np.array([[[150.0, 20.0, 64.0, 64.0]], [[20.0, 20.0, 64.0, 64.0]]], dtype=np.float32), (1, 3, 1)),
        region_rects_norm=np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (2, 3, 1)),
        frame_weights=np.ones((2, 3), dtype=np.float32),
        roll_angles=None,
        track_areas=(2304.0, 2304.0),
    )
    ltr_seen: dict[int, float] = {}
    be_ltr = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c,
        sample_crops=lambda lat, *, seed, anchor_crop=None, **_kw: (ltr_seen.update({seed: float(anchor_crop[..., 0].mean()) if anchor_crop is not None else -1.0}) or lat),
        decode_crops=lambda lat: lat,
    )
    enh.refine_regions(
        np.full((3, 128, 256, 3), 0.5, dtype=np.float32),
        trk_2,
        backend=be_ltr,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.3, ref_match_mode="left_to_right"),
        ref_images=refs_2,
        lib=lib28,
    )
    assert len(live_sess_refs) == before_cnt  # 0 FaceID calls in left_to_right!
    assert ltr_seen[1] > 0.8 and ltr_seen[0] < 0.2  # Leftmost Track 1 gets Ref 0 (red); Right Track 0 gets Ref 1 (blue)!


def test_enhance_sdk_v2_redraw_sigma_zoom_alpha_pre_span_out() -> None:
    lib28 = _MockV2EnhanceLib()

    # U27 + M7: Linear refine sigmas vs redraw 0.58; 48-79px preserves 384/320; <48px redraw lifts >= 512
    assert enh.build_refine_sigmas(2, 0.30, mode="refine") == pytest.approx([0.30, 0.15, 0.0])
    assert enh.build_refine_sigmas(4, 0.35, mode="redraw") == pytest.approx([0.58, 0.435, 0.29, 0.145, 0.0])
    assert enh._resolve_span_canvas_size(512, 55.0, adaptive_denoise=True, spatial_compression=16, refine_mode="auto") == 384
    assert enh._resolve_span_canvas_size(512, 55.0, adaptive_denoise=True, spatial_compression=8, refine_mode="auto") == 320
    assert enh._resolve_span_canvas_size(384, 32.0, adaptive_denoise=True, spatial_compression=16, refine_mode="auto") == 512
    assert enh._resolve_span_canvas_size(256, 90.0, adaptive_denoise=True, spatial_compression=16, refine_mode="redraw") == 512

    # Generic zero-weight RePaint mask & step blend
    m_lat = enh.build_latent_repaint_mask(np.array([0.25, 0.25, 0.50, 0.50], dtype=np.float32), (32, 32))
    assert float(m_lat[16, 16]) >= 0.99 and float(m_lat[0, 0]) == 0.0
    x_next = np.ones((1, 4, 32, 32), dtype=np.float32)
    x0_lat = np.zeros((1, 4, 32, 32), dtype=np.float32)
    noise_lat = np.full((1, 4, 32, 32), 2.0, dtype=np.float32)
    rep = enh.apply_latent_repaint_step(x_next, x0_lat, noise_lat, 0.25, m_lat)
    assert float(rep[0, 0, 16, 16]) == pytest.approx(1.0)
    assert float(rep[0, 0, 0, 0]) == pytest.approx(0.5)  # 0.25 * 2.0 + 0.75 * 0.0

    # End-to-end <48px distant face on canvas_size=512 automatically routes to redraw (steps>=4, denoise>=0.58, repaint_mask)
    redraw_spy: list[dict[str, Any]] = []
    be_redraw = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, *, steps, denoise, refine_mode="refine", sample_sigmas=None, repaint_mask=None, **_kw: (
            redraw_spy.append({"steps": steps, "denoise": denoise, "mode": refine_mode, "has_repaint": repaint_mask is not None, "s0": float(sample_sigmas[0]) if sample_sigmas is not None else -1.0, "hw": lat.shape[1:3]})
            or lat
        ),
        decode_crops=lambda lat: lat,
        spatial_compression=16,
    )
    far_32_vid = np.full((4, 256, 256, 3), 0.4, dtype=np.float32)
    far_32_trk = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=4,
        src_size=(256, 256),
        num_tracks=1,
        crop_boxes=np.tile(np.array([[[100.0, 100.0, 48.0, 48.0]]], dtype=np.float32), (1, 4, 1)),
        region_rects_norm=np.tile(np.array([[[0.166, 0.166, 0.667, 0.667]]], dtype=np.float32), (1, 4, 1)),  # ~32px face
        frame_weights=np.ones((1, 4), dtype=np.float32),
        roll_angles=None,
        track_areas=(1024.0,),
    )
    enh.refine_regions(
        far_32_vid, far_32_trk, backend=be_redraw, config=enh.RegionRefineConfig(canvas_size=384, steps=2, denoise=0.35, flow_lock="off", identity_anchor=False), lib=lib28
    )
    assert len(redraw_spy) == 1
    assert redraw_spy[0]["mode"] == "redraw" and redraw_spy[0]["steps"] == 4
    assert redraw_spy[0]["s0"] == pytest.approx(0.58)
    assert redraw_spy[0]["has_repaint"] is True and redraw_spy[0]["hw"] == (512, 512)

    # U29 + M11: H3 (17, 5, 5) 56-frame dual-person zoom: Track 0 refined left face MUST survive Track 1 cosine cross-blend!
    n_z = 56
    z2_vid = np.full((n_z, 512, 512, 3), 0.30, dtype=np.float32)
    boxes_2 = np.zeros((2, n_z, 4), dtype=np.float32)
    rects_2 = np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (2, n_z, 1))
    yy_s, xx_s = np.meshgrid(np.arange(200, dtype=np.float32), np.arange(200, dtype=np.float32), indexing="ij")
    sharp_tex = (0.015 * np.sin(0.7 * math.pi * xx_s) * np.sin(0.7 * math.pi * yy_s))[..., None].astype(np.float32)
    for fi in range(n_z):
        # Track 0 stays static on left [20..100] blurry 60px -> refined to bright value ~0.80
        boxes_2[0, fi] = [20.0, 20.0, 80.0, 80.0]
        # Track 1 zooms 57px blurry -> 132px crisp on right [280..456] (alpha ~1.0 -> ~0.22, all 56f active!)
        frac = float(fi) / float(n_z - 1)
        sz1 = int(round(76.0 + frac * 100.0))
        z2_vid[fi, 260 : 260 + sz1, 280 : 280 + sz1] = 0.35 + (frac**1.2) * sharp_tex[:sz1, :sz1]
        boxes_2[1, fi] = [280.0, 260.0, float(sz1), float(sz1)]

    zoom_dual_trk = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=n_z,
        src_size=(512, 512),
        num_tracks=2,
        crop_boxes=boxes_2,
        region_rects_norm=rects_2,
        frame_weights=np.ones((2, n_z), dtype=np.float32),
        roll_angles=None,
        track_areas=(15000.0, 3600.0),
    )
    lat_offsets_seen: list[tuple[int, int, int]] = []

    def _zoom_sample(lat: np.ndarray, *, seed: int, denoise: float, latent_frame_offset: int = 0, **_kw: Any) -> np.ndarray:
        lat_offsets_seen.append((seed, int(lat.shape[0]), int(latent_frame_offset)))
        if seed == 0:
            return np.full_like(lat, 0.80)  # Track 0 refined signature brightness
        # Track 1 outputs distinct smooth intensity depending on chunk offset
        val = 0.55 if latent_frame_offset == 0 else 0.70
        return np.full_like(lat, val)

    be_zoom = enh.CallbackRefineBackend(
        align_canvas=lambda sz, n: (sz, sz, 5 if n <= 5 else 5 + ((n - 5 + 16) // 17) * 17),
        temporal_chunk_spec=(17, 5, 5),
        encode_crops=lambda c: c.copy(),
        sample_crops=_zoom_sample,
        decode_crops=lambda lat, n_f: lat[:n_f],
    )
    out_z2 = enh.refine_regions(
        z2_vid,
        zoom_dual_trk,
        backend=be_zoom,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.40, de_shine=0.0, flow_lock="off", identity_anchor=False),
        lib=lib28,
    )
    # Track 1 (seed=1) split into 2 period-aligned chunks [0, cut+5) and [cut, 56) with exact nonzero p_lat offset!
    t1_calls = [c for c in lat_offsets_seen if c[0] == 1]
    assert len(t1_calls) == 2 and t1_calls[0][2] == 0 and t1_calls[1][2] > 0 and t1_calls[1][2] % 5 == 0
    cut_f = (t1_calls[1][2] // 5) * 17
    assert (t1_calls[0][1] - 5) % 17 == 0
    # Track 0's left face inside overlap [cut_f, cut_f + 5) MUST remain 0.80 (pre_span_out protected; M11!)
    assert float(np.min(out_z2[cut_f : cut_f + 5, 40:80, 40:80])) > 0.78
    # Track 1's overlap transitions monotonically via cosine weights (0.55 -> 0.70, weighted avg strictly in-between)
    ov_vals = [float(out_z2[fi, 290, 310, 0]) for fi in range(cut_f, cut_f + 5)]
    assert ov_vals[0] < ov_vals[-1]

    # Short zoom N=22 < 2*17+5 MUST stay 1 single block (no forced cut)
    assert len(enh._plan_zoom_alpha_split(0, 22, np.linspace(0.95, 0.2, 22, dtype=np.float32), np.ones(22, dtype=np.float32), (17, 5, 5))) == 1
    # LTX (8, 1, 1) & Wan (4, 1, 1) yield exact 1-frame overlap [cut, cut+1)
    ltx_sp = enh._plan_zoom_alpha_split(0, 24, np.linspace(0.95, 0.2, 24, dtype=np.float32), np.ones(24, dtype=np.float32), (8, 1, 1))
    wan_sp = enh._plan_zoom_alpha_split(0, 16, np.linspace(0.95, 0.2, 16, dtype=np.float32), np.ones(16, dtype=np.float32), (4, 1, 1))
    assert len(ltx_sp) == 2 and (ltx_sp[0].ov_e - ltx_sp[0].ov_s) == 1
    assert len(wan_sp) == 2 and (wan_sp[0].ov_e - wan_sp[0].ov_s) == 1


def test_enhance_sdk_v2_flow_lock_and_version_gating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib027 = _StrictV027EnhanceLib()
    lib028 = _MockV2EnhanceLib()

    # U30: Old 57-sym 0.0.27 strict engine rejects ANY v2 flags/JSON -> version gate MUST degrade gracefully!
    kpts_32 = (30.0, 32.0, 50.0, 32.0, 40.0, 42.0, 33.0, 50.0, 47.0, 50.0)
    b027 = enh.plan_region_tracks_by_shots(
        [enh.RegionDetection(20.0, 20.0, 60.0, 60.0, 0.95, 0, kpts_32)],
        num_frames=5,
        src_size=(256, 256),
        shot_segments=[(0, 5)],
        config=enh.FaceDetectConfig(min_face_px=24),
        lib=lib027,
    )
    assert lib027.plan_calls[-1]["flags"] == enh.QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL
    assert set(lib027.plan_calls[-1]["options"].keys()) == {"smooth_roll_window", "max_roll_deg"}
    be_id = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c,
        sample_crops=lambda lat, **_kw: lat,
        decode_crops=lambda lat: lat,
    )
    enh.refine_regions(
        np.full((5, 256, 256, 3), 0.5, dtype=np.float32),
        b027,
        backend=be_id,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30, mask_mode="anatomical_5pt", flow_lock="on", identity_anchor=False),
        lib=lib027,
    )
    assert lib027.stitch_calls[-1]["flags"] & ~0x07 == 0

    # v0.0.28 sends v2 tracker flags/options, HQ crop/stitch flags, anatomical_5pt + kpts_norm, and smart Flow Lock
    b028 = enh.plan_region_tracks_by_shots(
        [enh.RegionDetection(20.0, 20.0, 80.0, 80.0, 0.95, f, (32.0, 36.0, 68.0, 36.0, 50.0, 52.0, 38.0, 68.0, 62.0, 68.0)) for f in range(5)],
        num_frames=5,
        src_size=(256, 256),
        shot_segments=[(0, 5)],
        config=enh.FaceDetectConfig(min_face_px=24),
        lib=lib028,
    )
    assert bool(lib028.plan_calls[-1]["flags"] & enh.QF_ENHANCE_PLAN_FLAG_V2_TRACKER)
    assert len(lib028.plan_calls[-1]["options"]) == 10  # 2 legacy + 8 v2 keys

    # flow_lock="auto" skips >=48px refine on CPU (0 overhead), flow_lock="host" executes #83 FORCE_HOST
    vid5 = np.full((5, 256, 256, 3), 0.5, dtype=np.float32)
    enh.refine_regions(
        vid5,
        b028,
        backend=be_id,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30, mask_mode="anatomical_5pt", flow_lock="auto", identity_anchor=False),
        lib=lib028,
    )
    assert lib028.flow_lock_calls == []
    assert bool(lib028.crop_calls[-1]["flags"] & enh.QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE)
    st_flags = lib028.stitch_calls[-1]["flags"]
    assert bool(st_flags & enh.QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK)
    assert not bool(st_flags & enh.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK)
    assert "kpts_norm" in lib028.stitch_calls[-1]["options"] and len(lib028.stitch_calls[-1]["options"]["kpts_norm"]) == 5

    enh.refine_regions(
        vid5,
        b028,
        backend=be_id,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.30, flow_lock="host", identity_anchor=False),
        lib=lib028,
    )
    assert len(lib028.flow_lock_calls) == 1
    assert bool(lib028.flow_lock_calls[0]["flags"] & enh.QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST)

    # flow_lock_regions bounds checks & unsupported fallback
    c4 = np.zeros((4, 32, 32, 3), dtype=np.float32)
    with pytest.raises(UnsupportedError):
        enh.flow_lock_regions(c4, c4, lib=lib027)
    with pytest.raises(ValueError, match="blend_strength"):
        enh.flow_lock_regions(c4, c4, blend_strength=0.99, lib=lib028)
    with pytest.raises(ValueError, match="shot_cut_frames"):
        enh.flow_lock_regions(c4, c4, shot_cut_frames=[4], lib=lib028)


def test_enhance_sdk_v2_multigpu_layer_abc_lpt_parity_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    lib28 = _MockV2EnhanceLib()

    # M9: deterministic seed must depend only on (base_seed, track_idx)
    assert enh.derive_refine_seed(42, 3) == enh.derive_refine_seed(42, 3) == 45

    # 3-track LPT load balance + 1-GPU vs 2-GPU bit-for-bit parity (max_abs_diff == 0.0)
    vid_3t = np.full((4, 256, 384, 3), 0.35, dtype=np.float32)
    # Make Track 0 larger area/canvas or different active frame counts so work differs cleanly (LPT!)
    boxes_3 = np.tile(
        np.array(
            [
                [[10.0, 20.0, 96.0, 96.0]],
                [[130.0, 20.0, 64.0, 64.0]],
                [[240.0, 20.0, 64.0, 64.0]],
            ],
            dtype=np.float32,
        ),
        (1, 4, 1),
    )
    weights_3 = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],  # 4 active frames
            [1.0, 1.0, 0.0, 0.0],  # 2 active frames
            [1.0, 1.0, 0.0, 0.0],  # 2 active frames
        ],
        dtype=np.float32,
    )
    trk_3 = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=4,
        src_size=(384, 256),
        num_tracks=3,
        crop_boxes=boxes_3,
        region_rects_norm=np.tile(np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32), (3, 4, 1)),
        frame_weights=weights_3,
        roll_angles=None,
        track_areas=(5184.0, 2304.0, 2304.0),
    )

    rank_log: list[tuple[int, int, int]] = []
    injected_oom = {"rank1_oom": False, "fatal": False}
    rank_started: list[tuple[int, int, int]] = []

    def _make_rank_backend(rank: int = 0) -> enh.CallbackRefineBackend:
        def _align(sz: int, nf: int) -> tuple[int, int, int]:
            rank_started.append((rank, -1, int(nf)))
            return (sz, sz, 0)

        def _sample(lat: np.ndarray, *, seed: int, steps: int, **_kw: Any) -> np.ndarray:
            import time

            if injected_oom["rank1_oom"] and rank == 1:
                raise RuntimeError("CUDA out of memory")
            if injected_oom["fatal"]:
                raise RuntimeError("injected worker error")
            time.sleep(0.03 if seed == 0 else 0.005)
            rank_log.append((rank, seed, int(lat.shape[0])))
            return np.clip(lat + 0.1 + 0.05 * seed, 0.0, 1.0)

        return enh.CallbackRefineBackend(
            align_canvas=_align,
            encode_crops=lambda c: c.copy(),
            sample_crops=_sample,
            decode_crops=lambda lat: lat,
            parallel_devices=(0, 1),
            parallel_strategy="ulysses_sp",
            with_rank_pin=_make_rank_backend,
        )

    be_mgpu = _make_rank_backend(0)
    cfg_2gpu = enh.RegionRefineConfig(
        canvas_size=64,
        steps=2,
        denoise=0.35,
        flow_lock="off",
        identity_anchor=False,
        parallel_config=SimpleNamespace(devices=(0, 1), strategy="ulysses_sp"),
    )
    with monkeypatch.context() as mp:
        mp.setenv("QF_ENHANCE_DISABLE_MULTIGPU", "1")
        out_1gpu = enh.refine_regions(vid_3t, trk_3, backend=be_mgpu, config=cfg_2gpu, lib=lib28)
    assert all(r == 0 for r, _s, _nf in rank_log)
    assert len(lib28.tile_plan_calls) == 0

    rank_log.clear()
    rank_started.clear()
    out_2gpu = enh.refine_regions(vid_3t, trk_3, backend=be_mgpu, config=cfg_2gpu, lib=lib28)
    assert np.array_equal(out_1gpu, out_2gpu)  # Bit-for-bit 1-GPU == 2-GPU deterministic equivalence!
    assert {s for _r, s, _nf in rank_log} == {0, 1, 2}
    # Highest-cost Track 0 (4 frames) balanced against Track 1+2 (2+2=4 frames) across both ranks!
    per_rank_frames = [sum(nf for r, _s, nf in rank_log if r == rk) for rk in (0, 1)]
    assert sorted(per_rank_frames) == [4, 4] and rank_started[0][2] == 4
    assert len(lib28.auth_configs) == 1
    assert len(lib28.tile_plan_calls) == 1
    assert lib28.tile_plan_calls[-1]["world_size"] == 2
    assert (lib28.tile_plan_calls[-1]["flags"] & capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD) != 0

    # Layer B: stage_split bypasses with_rank_pin; single-track small S<4096 short-circuits Rank 0
    rank_pin_called: list[int] = []
    be_spy_b = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, **_kw: lat,
        decode_crops=lambda lat: lat,
        parallel_devices=(0, 1),
        parallel_strategy="stage_split",
        with_rank_pin=lambda r: (rank_pin_called.append(r) or be_id_b),
    )
    be_id_b = be_spy_b
    trk_1f = enh.RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=1,
        src_size=(256, 256),
        num_tracks=1,
        crop_boxes=np.array([[[20.0, 20.0, 80.0, 80.0]]], dtype=np.float32),
        region_rects_norm=np.array([[[0.125, 0.125, 0.75, 0.75]]], dtype=np.float32),
        frame_weights=np.ones((1, 1), dtype=np.float32),
        roll_angles=None,
        track_areas=(3600.0,),
    )
    enh.refine_regions(
        np.full((1, 256, 256, 3), 0.4, dtype=np.float32),
        trk_1f,
        backend=be_spy_b,
        config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.3, flow_lock="off", identity_anchor=False, parallel_config=SimpleNamespace(devices=(0, 1), strategy="stage_split")),
        lib=lib28,
    )
    assert rank_pin_called == []
    assert len(lib28.tile_plan_calls) == 2

    # Layer B Rank-0 short-circuit when M==1, strategy!="stage_split", S < 4096 (0 multi-GPU probes!)
    be_spy_short = enh.CallbackRefineBackend(
        align_canvas=lambda sz, _n: (sz, sz, 0),
        encode_crops=lambda c: c.copy(),
        sample_crops=lambda lat, **_kw: lat,
        decode_crops=lambda lat: lat,
        parallel_devices=(0, 1),
        parallel_strategy="ulysses_sp",
        with_rank_pin=lambda r: (rank_pin_called.append(r) or be_spy_b),
    )
    before_short = (len(lib28.auth_configs), len(lib28.tile_plan_calls))
    lib28.fail_multigpu_auth = True
    try:
        enh.refine_regions(
            np.full((1, 256, 256, 3), 0.4, dtype=np.float32),
            trk_1f,
            backend=be_spy_short,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.3, flow_lock="off", identity_anchor=False, parallel_config=SimpleNamespace(devices=(0, 1), strategy="ulysses_sp")),
            lib=lib28,
        )
    finally:
        lib28.fail_multigpu_auth = False
    assert rank_pin_called == [0]
    assert (len(lib28.auth_configs), len(lib28.tile_plan_calls)) == before_short

    # U36: Pool mismatch & Heterogeneous SM fail-closed RuntimeError
    with pytest.raises(RuntimeError, match="mismatch"):
        enh.refine_regions(
            vid_3t,
            trk_3,
            backend=be_mgpu,
            config=enh.RegionRefineConfig(canvas_size=64, steps=1, denoise=0.3, flow_lock="off", identity_anchor=False, parallel_config=SimpleNamespace(devices=(0, 2), strategy="auto")),
            lib=lib28,
        )
    lib28.device_arch_codes = {0: 89, 1: 86}
    with pytest.raises(RuntimeError, match="Heterogeneous"):
        enh.refine_regions(vid_3t, trk_3, backend=be_mgpu, config=cfg_2gpu, lib=lib28)
    lib28.device_arch_codes = {0: 89, 1: 89}

    # U36(c) + M10: Secondary Rank OOM drains stream_sync BEFORE empty_cache and completes via Rank 0 fallback!
    events: list[str] = []
    lib28.qf_cuda_stream_sync = lambda dev: events.append(f"sync:{dev}")  # type: ignore[method-assign]
    injected_oom["rank1_oom"] = True
    with monkeypatch.context() as mp:
        mp.setattr(enh, "_soft_empty_cuda_cache", lambda: events.append("empty_cache"))
        out_oom_fb = enh.refine_regions(vid_3t, trk_3, backend=be_mgpu, config=cfg_2gpu, lib=lib28)
    assert np.array_equal(out_oom_fb, out_1gpu)
    assert "empty_cache" in events and any(e.startswith("sync:") for e in events)
    assert events.index("sync:0") < events.index("empty_cache")
    injected_oom["rank1_oom"] = False

    # Worker fatal error triggers stream drain < 500 ms before propagation
    events.clear()
    injected_oom["fatal"] = True
    t0_drain = os.times().elapsed
    with pytest.raises(RuntimeError, match="injected worker error"):
        enh.refine_regions(vid_3t, trk_3, backend=be_mgpu, config=cfg_2gpu, lib=lib28)
    assert (os.times().elapsed - t0_drain) < 0.5
    assert any(e.startswith("sync:") for e in events)
    injected_oom["fatal"] = False

    # Real multi-GPU rejects unentitled runtime with structured AuthError before worker spawn
    lib28.fail_multigpu_auth = True
    try:
        with pytest.raises(AuthError) as auth_exc:
            enh.refine_regions(vid_3t, trk_3, backend=be_mgpu, config=cfg_2gpu, lib=lib28)
        assert auth_exc.value.error_code == "SUBSCRIPTION_REQUIRED"
    finally:
        lib28.fail_multigpu_auth = False


# ── Layer-3 Agnostic Contract Check on quantfunc/enhance.py ──────────────────


def test_enhance_module_layer3_model_agnostic_contract() -> None:
    try:
        from tests.test_layering_and_hygiene import _MODEL_NAME_PATTERN, _resolve_import_target
    except ImportError:
        from test_layering_and_hygiene import _MODEL_NAME_PATTERN, _resolve_import_target

    from tests._source_map import read_logical_source, resolve_logical_paths

    repo_root = Path(__file__).resolve().parent.parent
    src = read_logical_source(repo_root, "quantfunc/enhance.py")
    for member_path in resolve_logical_paths(repo_root, "quantfunc/enhance.py"):
        member_src = member_path.read_text(encoding="utf-8")
        rel_mod = ".".join(member_path.relative_to(repo_root).with_suffix("").parts)
        tree = ast.parse(member_src, filename=str(member_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                for target in _resolve_import_target(node, rel_mod):
                    assert not target.startswith("quantfunc.pipelines"), f"Upward import L3->L4: {target}"
                    assert not target.startswith("quantfunc.cli"), f"Upward import L3->L4: {target}"
                    assert not target.startswith("quantfunc.models"), f"Upward import L3->models: {target}"
            if isinstance(node, ast.Name):
                assert not _MODEL_NAME_PATTERN.search(node.id), f"Model-name leak in identifier: {node.id!r}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not _MODEL_NAME_PATTERN.search(node.value), f"Model-name leak in literal: {node.value!r}"
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                assert not _MODEL_NAME_PATTERN.search(node.name), f"Model-name leak in def: {node.name!r}"

    # Strict comment & hygiene audit (0 model names anywhere in comments/strings, old 64-D deleted)
    for line_no, line in enumerate(src.splitlines(), start=1):
        assert not _MODEL_NAME_PATTERN.search(line), f"Model-name token leaked in enhance.py:{line_no}: {line!r}"
    for legacy_64d in ("_compute_appearance_signature", "_hist_1d_masked", "_l2_scale", "_match_anchor_from_pool"):
        assert not hasattr(enh, legacy_64d), f"Legacy 64-D symbol {legacy_64d!r} must stay deleted"
    for banned in ("w4a4", "sm100", "b200"):
        assert banned not in src.lower(), f"Forbidden hygiene token {banned!r} found in enhance.py"


def test_phase2_common_repaint_mask_refine_mode_and_h3_rank_pin() -> None:
    """Verify _common RePaint blending, linear refine sigmas, FL2VA guard vs Ref2VA safe dir, and H3 with_rank_pin."""
    from types import SimpleNamespace

    import torch

    from quantfunc.core.config import ParallelConfig
    from quantfunc.native.errors import UnsupportedError
    from quantfunc.pipelines import _common, minimax_h3

    # 1. _common.run_dense_euler_crop_loop honors repaint_mask (0-mask preserves noisy exterior exact trajectory)
    z0 = torch.full((1, 4, 4, 4), 2.0, dtype=torch.float32)
    mask = torch.zeros((4, 4), dtype=torch.float32)
    mask[1:3, 1:3] = 1.0  # interior refined, border kept on exact orig+noise known trajectory
    seen_sigmas: list[float] = []

    def _vel_const(x: torch.Tensor, sigma: float, _i: int, _n: int) -> torch.Tensor:
        seen_sigmas.append(float(sigma))
        return torch.ones_like(x) * 3.0

    out_paint = _common.run_dense_euler_crop_loop(
        z0,
        predict_velocity=_vel_const,
        steps=2,
        denoise=0.4,
        seed=123,
        refine_mode="refine",
        repaint_mask=mask,
    )
    assert seen_sigmas == pytest.approx([0.4, 0.2])
    # Border region (mask=0) arrives at sigma_next=0 -> exact orig z0=2.0
    assert torch.allclose(out_paint[:, :, 0, 0], torch.full((1, 4), 2.0), atol=1e-5)
    # Interior (mask=1) receives constant velocity offset (differs from 2.0)
    assert not torch.allclose(out_paint[:, :, 1, 1], torch.full((1, 4), 2.0))

    # 2. MiniMax-H3 refine backend FL2VA guard (blocks refs) vs Ref2VA under minimax-h3-fl2va/ directory (allowed)
    class _MiniXfm:
        def __init__(self, weights_path: str, strategy: str = "ulysses_sp") -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.weights_path = weights_path
            self.parallel_config = ParallelConfig(devices=(0, 1), strategy=strategy)
            self._device_id = 0
            self.pinned_ranks: list[int] = []
            self.seen_av: list[Any] = []

        def create_rank_pinned_view(self, rank: int) -> _MiniXfm:
            self.pinned_ranks.append(rank)
            return self

        def forward(self, x: torch.Tensor, *, av_conditions: Any = None, **_kw: Any) -> SimpleNamespace:
            self.seen_av.append(av_conditions)
            return SimpleNamespace(sample=torch.zeros_like(x))

        __call__ = forward

    class _MiniVae:
        dtype = torch.float32
        device = torch.device("cpu")

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            z = torch.zeros((int(x.shape[0]), 24, 1, 2, 2))
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda _z=z: _z))

        def decode(self, z: torch.Tensor, **_kw: Any) -> SimpleNamespace:
            return SimpleNamespace(sample=torch.zeros((1, 3, int(z.shape[2]), 32, 32)))

    # (a) Ref2VA checkpoint stored inside directory named minimax-h3-fl2va/ MUST NOT trigger false-positive FL2VA guard!
    xfm_ref = _MiniXfm("/models/configs/minimax-h3-fl2va/minimax_h3_ref2v_4step.safetensors")
    be_ref = minimax_h3.build_minimax_h3_refine_backend(
        SimpleNamespace(transformer=xfm_ref, vae=_MiniVae()),
        prompt_embeds=torch.ones(1, 4, 8),
        negative_prompt_embeds=torch.zeros(1, 4, 8),
    )
    be_ref.sample_crops(torch.zeros(1, 24, 5, 2, 2), steps=1, denoise=0.4, seed=1, cfg=2.0, anchor_crop=np.zeros((1, 32, 32, 3), dtype=np.float32))
    assert xfm_ref.seen_av[0] is not None and len(xfm_ref.seen_av[0]["refs"]) == 1

    # (b) True FL2VA checkpoint strips/blocks refs fail-closed!
    xfm_fl = _MiniXfm("/models/minimax_h3_fl2v_4step.safetensors", strategy="stage_split")
    be_fl = minimax_h3.build_minimax_h3_refine_backend(
        SimpleNamespace(transformer=xfm_fl, vae=_MiniVae()),
        prompt_embeds=torch.ones(1, 4, 8),
    )
    be_fl.sample_crops(torch.zeros(1, 24, 5, 2, 2), steps=1, denoise=0.4, seed=1, cfg=1.0, anchor_crop=np.zeros((1, 32, 32, 3), dtype=np.float32))
    assert xfm_fl.seen_av == [None]

    # (c) with_rank_pin works on ulysses_sp and fails closed on stage_split
    be_ref.with_rank_pin(1)
    assert xfm_ref.pinned_ranks == [1]
    with pytest.raises(UnsupportedError, match="does not support rank pinning"):
        be_fl.with_rank_pin(1)
