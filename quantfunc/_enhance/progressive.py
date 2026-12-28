"""L3 enhance progressive AV sigma solver and handoff."""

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
    np = _abi._require_numpy()
    steps = _abi._validate_int_range(num_steps, "num_steps", 1, _abi._MAX_PROGRESSIVE_STEPS)
    sv = _abi._validate_float_range(shift_video, "shift_video", 0.0, 1e6, strict_lo=True)
    sa = _abi._validate_float_range(shift_audio, "shift_audio", 0.0, 1e6, strict_lo=True)

    if isinstance(curve_preset, str):
        key = curve_preset.strip().lower()
        if key not in _abi.PROGRESSIVE_CURVE_PRESETS:
            raise ValueError(
                f"Unknown curve_preset {curve_preset!r}; expected one of {tuple(_abi.PROGRESSIVE_CURVE_PRESETS)}"
            )
        preset_code = _abi.PROGRESSIVE_CURVE_PRESETS[key]
    elif not isinstance(curve_preset, bool) and isinstance(curve_preset, int) and 0 <= curve_preset <= 3:
        preset_code = int(curve_preset)
    else:
        raise ValueError(f"curve_preset must be a preset name or int in 0..3, got {curve_preset!r}")

    opts_bytes: bytes | None = None
    if custom_anchors is not None:
        if isinstance(custom_anchors, str | bytes) or not isinstance(custom_anchors, Sequence):
            raise ValueError("custom_anchors must be a sequence of strictly decreasing floats in [0.0, 1.0]")
        anchors = [_abi._validate_float_range(v, "custom_anchors", 0.0, 1.0) for v in custom_anchors]
        if len(anchors) < 2 or any(a <= b for a, b in zip(anchors, anchors[1:], strict=False)):
            raise ValueError("custom_anchors must have >= 2 strictly decreasing values in [0.0, 1.0]")
        opts_bytes = _abi._encode_options_json({"custom_anchors": anchors})

    native_lib = _abi._require_enhance_lib(lib)
    prog_cls = capi.QFEnhanceProgressiveStepParams

    out_v = np.empty((steps + 1,), dtype=np.float32)
    out_a = np.empty((steps + 1,), dtype=np.float32)

    params = prog_cls()
    params.struct_size = ctypes.sizeof(params)
    params.mode = _abi.QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS
    params.curve_preset = preset_code
    params.num_steps = steps
    params.shift_video = sv
    params.shift_audio = sa
    params.out_video_sigmas = _abi._field_ptr(prog_cls, "out_video_sigmas", out_v)
    params.out_audio_sigmas = _abi._field_ptr(prog_cls, "out_audio_sigmas", out_a)
    params.sigmas_capacity = int(steps + 1)
    params.flags = 0
    params.options_json = opts_bytes

    st = native_lib.qf_enhance_progressive_step(ctypes.byref(params))
    raise_for_status(st, context="qf_enhance_progressive_step", detail=_abi._safe_last_err(native_lib))
    return ([float(x) for x in out_v], [float(x) for x in out_a])

def _as_contiguous_f32_array(tensor_or_array: Any, name: str, max_numel: int) -> np.ndarray:
    np = _abi._require_numpy()
    if type(tensor_or_array).__module__.startswith("torch") and hasattr(tensor_or_array, "detach"):
        if hasattr(tensor_or_array, "is_floating_point") and not tensor_or_array.is_floating_point():
            raise ValueError(f"{name} must be floating-point, got dtype {tensor_or_array.dtype}")
        arr = tensor_or_array.detach().float().cpu().numpy()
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
    np = _abi._require_numpy()
    sk = _abi._validate_float_range(sigma_k, "sigma_k", 0.0, 1.0 - 1e-5, strict_lo=True)
    skm1 = _abi._validate_float_range(sigma_km1, "sigma_km1", sk, 1.0 + 1e-5, strict_lo=True)
    ns = _abi._validate_float_range(noise_scale, "noise_scale", 0.0, 1e6, strict_lo=True)
    asc = _abi._validate_float_range(audio_scale, "audio_scale", 0.0, 1e6, strict_lo=True)

    v_x0 = _as_contiguous_f32_array(video_x0_high, "video_x0_high", _abi._MAX_VIDEO_NUMEL)
    v_noise = _as_contiguous_f32_array(video_noise_high, "video_noise_high", _abi._MAX_VIDEO_NUMEL)
    if v_x0.shape != v_noise.shape:
        raise ValueError(f"video_x0_high shape {v_x0.shape} != video_noise_high shape {v_noise.shape}")

    if (audio_x_km1 is None) != (audio_x0_km1 is None):
        raise ValueError("audio_x_km1 and audio_x0_km1 must either both be provided or both be None")

    a_x: np.ndarray | None = None
    a_x0: np.ndarray | None = None
    out_audio: np.ndarray | None = None
    if audio_x_km1 is not None and audio_x0_km1 is not None:
        a_x = _as_contiguous_f32_array(audio_x_km1, "audio_x_km1", _abi._MAX_AUDIO_NUMEL)
        a_x0 = _as_contiguous_f32_array(audio_x0_km1, "audio_x0_km1", _abi._MAX_AUDIO_NUMEL)
        if a_x.shape != a_x0.shape:
            raise ValueError(f"audio_x_km1 shape {a_x.shape} != audio_x0_km1 shape {a_x0.shape}")
        out_audio = np.empty_like(a_x)

    native_lib = _abi._require_enhance_lib(lib)
    prog_cls = capi.QFEnhanceProgressiveStepParams

    out_video = np.empty_like(v_x0)

    params = prog_cls()
    params.struct_size = ctypes.sizeof(params)
    params.mode = _abi.QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV
    params.sigma_km1 = skm1
    params.sigma_k = sk
    params.noise_scale = ns
    params.audio_scale = asc
    params.video_x0_high = _abi._field_ptr(prog_cls, "video_x0_high", v_x0)
    params.video_noise_high = _abi._field_ptr(prog_cls, "video_noise_high", v_noise)
    params.out_video_resume = _abi._field_ptr(prog_cls, "out_video_resume", out_video)
    params.video_numel = int(v_x0.size)
    params.audio_x_km1 = _abi._field_ptr(prog_cls, "audio_x_km1", a_x)
    params.audio_x0_km1 = _abi._field_ptr(prog_cls, "audio_x0_km1", a_x0)
    params.out_audio_resume = _abi._field_ptr(prog_cls, "out_audio_resume", out_audio)
    params.audio_numel = int(a_x.size) if a_x is not None else 0
    params.flags = 0
    params.options_json = None

    st = native_lib.qf_enhance_progressive_step(ctypes.byref(params))
    raise_for_status(st, context="qf_enhance_progressive_step", detail=_abi._safe_last_err(native_lib))
    return out_video, out_audio
