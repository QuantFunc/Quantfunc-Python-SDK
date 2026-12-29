"""L4 high-level QuantFunc Open-H3-Regenerate (2K / -IC / Native 4K) SDK Pipeline.

Implements ABI v17 bindings (#64..#73), exact HF-verified sigma schedules skipping timeSnrShift,
multi-resolution Sharp split-routing, strict ``lms_curve.bin`` binary security checks (reject_symlinks=True),
``silence_audio_124f.safetensors`` temporal framing, native 4K (3840x2160 odd H_lat=135) tiling,
and multi-GPU parallel support.
"""

from __future__ import annotations

import json
import math
import os
import stat
import struct
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import torch

from quantfunc.core.checkpoint import is_reparse_point as _is_reparse_point
from quantfunc.core.checkpoint import sniff_safetensors_header
from quantfunc.core.config import (
    AuthConfig,
    ParallelConfig,
    normalize_parallel_config,
    resolve_auth,
)
from quantfunc.core.session import StagedSchedule
from quantfunc.models import openh3_sharp as _openh3_sharp_mod
from quantfunc.models.openh3_sharp import (
    MIN_OPENH3_REGEN_ENGINE_VERSION,
    QuantFuncOpenH3SharpRuntime,
    _OpenH3NativeRuntimeCompatMixin,
    assert_openh3_regen_engine_version,
    bind_openh3_regen_capi,
    make_step_roi,
)
from quantfunc.native import capi as _capi
from quantfunc.native._facade import install_facade
from quantfunc.native.capi import (
    QF_DTYPE_BF16,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_UPSCALER_FLAG_INPUT_IS_HOST,
    QF_UPSCALER_FLAG_OUTPUT_IS_HOST,
    QFStepRoi,
)
from quantfunc.native.capi import (
    QFUpscalerCreateParams as QFUpscalerCreateParams,
)
from quantfunc.native.capi import (
    QFUpscalerRunParams as QFUpscalerRunParams,
)
from quantfunc.pipelines._common import _callable_accepts_kwarg, resolve_pipeline_execution_device
from quantfunc.pipelines._tile_blend import (
    axis_tile_intervals as _axis_tile_intervals,
)
from quantfunc.pipelines._tile_blend import (
    make_axis_blend_weights_1d as _make_axis_blend_weights_1d,
)
from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline

_CUDA_STREAM_LEGACY: int = 1

QF_ENHANCE_CURVE_OPENH3_REGEN: int = _capi.QF_ENHANCE_CURVE_OPENH3_REGEN
QF_ENHANCE_CURVE_OPENH3_REGEN_IC: int = _capi.QF_ENHANCE_CURVE_OPENH3_REGEN_IC
QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO: int = _capi.QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO

VALID_REGEN_VARIANTS: tuple[str, ...] = ("regenerate_2k", "regenerate_2k_ic")
VALID_REGEN_RESOLUTIONS: tuple[str, ...] = ("1080p", "2k", "4k", "4k_dci")
VALID_REGEN_UPSCALE_METHODS: tuple[str, ...] = ("bilinear", "bicubic", "area", "bislerp", "nearest-exact")
VALID_HYPERFLOW_ENDPOINT_MODES: tuple[str, ...] = ("auto", "on", "off")
VALID_REGEN_PARALLEL_STRATEGIES: tuple[str, ...] = ("auto", "stage_split", "ulysses_sp", "cfg_parallel", "hybrid_cfg_sp")

REGEN_RESOLUTION_MAP: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "2k": (2560, 1440),
    "4k": (3840, 2160),
    "4k_dci": (4096, 2304),
}

_SIGMAS_2K_3STEP: tuple[float, ...] = (0.909375, 6.0 / 7.0, 2.0 / 3.0, 0.0)
_SIGMAS_IC_UP3: tuple[float, ...] = (0.834942, 0.696852, 0.468753, 0.0)
_SIGMAS_IC_UP4: tuple[float, ...] = (0.923077, 0.834942, 0.696852, 0.468753, 0.0)
_SIGMAS_IC_HF8: tuple[float, ...] = (
    1.0,
    0.99391,
    0.984288,
    0.966064,
    0.923077,
    0.834942,
    0.696852,
    0.468753,
    0.0,
)

_SHARP_CURVE_MAX_BYTES: int = 4 * 1024 * 1024
_SHARP_CURVE_STRIDE_BYTES: int = 32
_MAX_SILENCE_BYTES: int = 64 * 1024 * 1024
_SPATIAL_COMPRESSION: int = 16
_PATCH_SIZE: int = 2
_DEFAULT_SILENCE_FRAMES: int = 124


# ── ABI v17 Structs (#64..#73) delegated to L2 quantfunc.models.openh3_sharp ──


# ── Domain Helpers ────────────────────────────────────────────────────────────


def build_openh3_regen_sigmas(variant: str, refine_steps: int) -> tuple[float, ...]:
    """Return exact HF-verified Open-H3-Regenerate sigmas skipping timeSnrShift."""
    if variant == "regenerate_2k":
        if isinstance(refine_steps, bool) or refine_steps not in (1, 2, 3):
            raise ValueError(f"ENH_PR_H3S: regenerate_2k requires refine_steps in (1, 2, 3), got {refine_steps!r}")
        return _SIGMAS_2K_3STEP[-(refine_steps + 1) :]
    if variant == "regenerate_2k_ic":
        ic_map = {3: _SIGMAS_IC_UP3, 4: _SIGMAS_IC_UP4, 8: _SIGMAS_IC_HF8}
        if isinstance(refine_steps, bool) or refine_steps not in ic_map:
            raise ValueError(f"ENH_PR_ICS: regenerate_2k_ic requires refine_steps in (3, 4, 8), got {refine_steps!r}")
        return ic_map[refine_steps]
    raise ValueError(f"Unsupported Open-H3-Regenerate variant {variant!r}")


def inspect_sharp_branches(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a sharpness enhancement checkpoint and classify its routing mode."""
    p = os.fspath(path)
    if not os.path.lexists(p):
        raise FileNotFoundError(f"Sharp checkpoint does not exist: {p!r}")
    real = os.path.realpath(p)
    st = os.stat(real)
    if not stat.S_ISREG(st.st_mode) or _is_reparse_point(os.lstat(real)):
        raise ValueError(f"Sharp checkpoint must resolve to a regular file: {p!r}")
    hdr = sniff_safetensors_header(real)
    if not hdr:
        raise ValueError(f"Empty safetensors header in {p!r}")
    keys = [k for k in hdr if k != "__metadata__"]
    curve_keys = [k for k in keys if ".curve_A." in k or ".curve_B." in k]
    adaln_lora = [k for k in keys if "adaln_proj.linear.lora_A" in k or "adaln_proj.linear.lora_B" in k]
    std_lora = [k for k in keys if (".lora_A." in k or ".lora_B." in k) and k not in set(adaln_lora)]
    if curve_keys and not adaln_lora and not std_lora:
        fmt = "sharp_100t"
    elif adaln_lora and std_lora:
        fmt = "lms_516t_split"
    elif adaln_lora:
        fmt = "sharp_adaln_lora"
    else:
        raise ValueError(f"Checkpoint {p!r} does not contain Sharp curve or LMS LoRA tensors")
    return {
        "format": fmt,
        "path": p,
        "sharp_keys_count": len(curve_keys) + len(adaln_lora),
        "lora_keys_count": len(std_lora),
        "split_lora_exclude_prefix": "adaln_proj.linear" if fmt == "lms_516t_split" else None,
    }


def validate_sharp_curve_bin(path: str | os.PathLike[str]) -> tuple[int, bytes]:
    """Fail-closed binary parser for ``lms_curve.bin`` (rejects symlinks/reparse points, >4MiB, non-32B, NaN/Inf)."""
    p = os.fspath(path)
    if not p or "\x00" in p:
        raise ValueError(f"SHARP_CURVE_BAD: invalid path {p!r}")
    if not os.path.lexists(p):
        raise FileNotFoundError(f"SHARP_CURVE_BAD: file does not exist: {p!r}")
    lst = os.lstat(p)
    if stat.S_ISLNK(lst.st_mode) or _is_reparse_point(lst):
        raise ValueError(f"SHARP_CURVE_BAD: symlinks/reparse points are rejected: {p!r}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"SHARP_CURVE_BAD: not a regular file: {p!r}")
    size = int(lst.st_size)
    if size <= 0 or size > _SHARP_CURVE_MAX_BYTES or (size % _SHARP_CURVE_STRIDE_BYTES) != 0:
        raise ValueError(
            f"SHARP_CURVE_BAD: invalid size {size} (must be in (0, {_SHARP_CURVE_MAX_BYTES}] and divisible by {_SHARP_CURVE_STRIDE_BYTES})"
        )
    with open(p, "rb") as fh:
        raw = fh.read(size + 1)
    if len(raw) != size:
        raise ValueError(f"SHARP_CURVE_BAD: truncated read on {p!r}")
    vals = struct.unpack(f"<{size // 4}f", raw)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"SHARP_CURVE_BAD: non-finite float values in {p!r}")
    return size // _SHARP_CURVE_STRIDE_BYTES, raw


def load_silence_audio_124f(
    path: str | os.PathLike[str] | None,
    target_frames: int = _DEFAULT_SILENCE_FRAMES,
) -> torch.Tensor:
    """Load ``silence_audio_124f.safetensors`` and crop/pad along temporal axis to ``target_frames``."""
    if path is None:
        raise FileNotFoundError(
            "Missing silence_audio_124f.safetensors: download Official assets/silence_audio_124f.safetensors "
            "or pass explicit audio_latents."
        )
    p = os.fspath(path)
    if isinstance(target_frames, bool) or not isinstance(target_frames, int) or target_frames < 1:
        raise ValueError(f"target_frames must be >= 1, got {target_frames!r}")
    if not os.path.lexists(p):
        raise FileNotFoundError(f"Silence audio file does not exist: {p!r}")
    real = os.path.realpath(p)
    st = os.stat(real)
    if not stat.S_ISREG(st.st_mode) or _is_reparse_point(os.lstat(real)):
        raise ValueError(f"Silence audio path must resolve to a regular file: {p!r}")
    if st.st_size > _MAX_SILENCE_BYTES or st.st_size < 8:
        raise ValueError(f"Invalid silence audio file size ({st.st_size} bytes): {p!r}")
    with open(real, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len <= 0 or 8 + hdr_len > st.st_size:
            raise ValueError(f"Malformed safetensors header in {p!r}")
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        entries = [(k, v) for k, v in header.items() if k != "__metadata__"]
        if not entries:
            raise ValueError(f"Silence audio file {p!r} has zero tensors")
        entry_map = dict(entries)
        _, meta = entries[0]
        for pref in ("audio_latents", "audio_latent", "silence_audio", "latents", "audio"):
            if pref in entry_map:
                meta = entry_map[pref]
                break
        dt_map = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
        dt_name = meta.get("dtype")
        shape = meta.get("shape")
        offs = meta.get("data_offsets")
        if (
            dt_name not in dt_map
            or not isinstance(shape, list)
            or len(shape) not in (2, 3, 4)
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
        ):
            raise ValueError(f"Unsupported silence audio metadata in {p!r}")
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in offs)
        ):
            raise ValueError(f"Malformed safetensors data_offsets in {p!r}")
        begin, end = offs[0], offs[1]
        payload_len = st.st_size - (8 + hdr_len)
        itemsize = 4 if dt_name == "F32" else 2
        expected_bytes = math.prod(shape) * itemsize
        if begin < 0 or end < begin or end > payload_len or (end - begin) != expected_bytes:
            raise ValueError(f"Malformed safetensors data_offsets in {p!r}")
        fh.seek(8 + hdr_len + begin)
        buf = bytearray(fh.read(end - begin))
    if len(buf) != expected_bytes:
        raise ValueError(f"Truncated silence audio payload in {p!r}")
    tensor = torch.frombuffer(buf, dtype=dt_map[dt_name]).clone().reshape(*shape)
    if not bool(torch.isfinite(tensor.float()).all()):
        raise ValueError(f"Non-finite values in silence audio {p!r}")

    def _resize_axis(t: torch.Tensor, axis: int) -> torch.Tensor:
        cur_t = int(t.shape[axis])
        if cur_t == target_frames:
            return t
        if cur_t > target_frames:
            slc = [slice(None)] * t.ndim
            slc[axis] = slice(0, target_frames)
            return t[tuple(slc)].contiguous()
        tail_slc = [slice(None)] * t.ndim
        tail_slc[axis] = slice(cur_t - 1, cur_t)
        rep = [1] * t.ndim
        rep[axis] = target_frames - cur_t
        return torch.cat([t, t[tuple(tail_slc)].repeat(*rep)], dim=axis).contiguous()

    # Preserve original rank & dtype for public silence audio assets while slicing along the true time axis.
    if tensor.ndim == 4:
        b4, c4, k4, t4 = (int(d) for d in tensor.shape)
        if not (((c4 == 32 and k4 == 2) or (c4 == 2 and k4 == 32)) and t4 > 0):
            raise ValueError(f"OPENH3_AUD_SHAPE: unsupported 4D silence audio shape {tuple(tensor.shape)}")
        return _resize_axis(tensor, 3)
    if tensor.ndim == 3:
        d0, d1, d2 = (int(d) for d in tensor.shape)
        if d0 == 2 and d1 == 32 and d2 > 0:
            return _resize_axis(tensor, 2)
        if d2 == 64 and d1 > 0:
            return _resize_axis(tensor, 1)
        if d2 == 32 and d1 > 0 and (d1 % 2) == 0:
            halves = tensor.reshape(d0, 2, d1 // 2, 32)
            resized = _resize_axis(halves, 2)
            return resized.reshape(d0, 2 * target_frames, 32).contiguous()
        if d1 == 64 and d2 > 0:
            return _resize_axis(tensor, 2)
        raise ValueError(f"OPENH3_AUD_SHAPE: unsupported 3D silence audio shape {tuple(tensor.shape)}")
    if tensor.ndim == 2:
        d0, d1 = (int(d) for d in tensor.shape)
        if d1 == 64 and d0 > 0:
            return _resize_axis(tensor, 0)
        if d0 == 64 and d1 > 0:
            return _resize_axis(tensor, 1)
        raise ValueError(f"OPENH3_AUD_SHAPE: unsupported 2D silence audio shape {tuple(tensor.shape)}")
    raise ValueError(f"OPENH3_AUD_SHAPE: unsupported silence audio rank {tensor.ndim}D")


def compute_latent_padding_4k(out_w_px: int, out_h_px: int) -> dict[str, int]:
    """Compute latent canvas and even patch-grid padding for native 4K (3840x2160 odd H_lat=135)."""
    lat_w = (out_w_px + _SPATIAL_COMPRESSION - 1) // _SPATIAL_COMPRESSION
    lat_h = (out_h_px + _SPATIAL_COMPRESSION - 1) // _SPATIAL_COMPRESSION
    pad_w = ((lat_w + _PATCH_SIZE - 1) // _PATCH_SIZE) * _PATCH_SIZE - lat_w
    pad_h = ((lat_h + _PATCH_SIZE - 1) // _PATCH_SIZE) * _PATCH_SIZE - lat_h
    return {
        "out_w_px": int(out_w_px),
        "out_h_px": int(out_h_px),
        "lat_w": int(lat_w),
        "lat_h": int(lat_h),
        "pad_w": int(pad_w),
        "pad_h": int(pad_h),
        "full_pw": int((lat_w + pad_w) // _PATCH_SIZE),
        "full_ph": int((lat_h + pad_h) // _PATCH_SIZE),
    }


def _normalize_regen_parallel_obj(
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    *,
    devices: int | Sequence[int] | str | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
) -> ParallelConfig | None:
    if parallel is None and devices is None and gpu_devices is None:
        return None
    if isinstance(parallel, Mapping) and not parallel and devices is None and gpu_devices is None:
        return None
    try:
        par = normalize_parallel_config(parallel, devices=devices, gpu_devices=gpu_devices)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    if par is None:
        return None
    if par.strategy not in VALID_REGEN_PARALLEL_STRATEGIES:
        raise ValueError(f"Unsupported parallel strategy {par.strategy!r}; expected {VALID_REGEN_PARALLEL_STRATEGIES}")
    if par.is_distributed and sm_probe is not None:
        sms = [sm_probe(d) for d in par.devices]
        valid = [s for s in sms if s is not None]
        if valid and len(set(valid)) > 1:
            raise RuntimeError(f"PAR_HETEROG_SM: heterogeneous SM architectures detected: {sms!r}")
    return par


def _normalize_regen_parallel(
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    *,
    devices: int | Sequence[int] | str | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
    role: str = "transformer",
) -> dict[str, Any] | None:
    par = _normalize_regen_parallel_obj(parallel, devices=devices, gpu_devices=gpu_devices, sm_probe=sm_probe)
    return par.to_wire_dict(role=role) if par is not None else None


def _normalize_h3_audio_latent_4d(
    audio: torch.Tensor,
    *,
    target_batch: int,
    aud_ch: int,
    stereo: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize 2D/3D/4D H3 audio latent to contiguous FP32 ``[B, C, stereo, T]``."""
    if not torch.is_tensor(audio) or not audio.is_floating_point():
        raise ValueError(f"OPENH3_AUD_SHAPE: expected floating audio latent tensor, got {type(audio).__name__}")
    packed = aud_ch * stereo
    if audio.ndim == 2:
        d0, d1 = (int(d) for d in audio.shape)
        if d1 == packed and d0 > 0:
            # Prefer [Ta, 2*C] so [64, 64] matches [1, 64, 64] identically.
            out = audio.reshape(d0, stereo, aud_ch).permute(2, 1, 0).unsqueeze(0)
        elif d0 == packed and d1 > 0:
            # Planar stereo [2*C, Ta] -> [stereo, C, Ta] -> [1, C, stereo, Ta].
            out = audio.reshape(stereo, aud_ch, d1).permute(1, 0, 2).unsqueeze(0)
        else:
            raise ValueError(
                f"OPENH3_AUD_SHAPE: 2D audio latent {tuple(audio.shape)} incompatible with "
                f"C={aud_ch}, stereo={stereo}"
            )
    elif audio.ndim == 4:
        _b_a, c_a, k_a, t_a = (int(d) for d in audio.shape)
        if c_a == aud_ch and k_a == stereo and t_a > 0:
            out = audio
        elif c_a == stereo and k_a == aud_ch and t_a > 0:
            out = audio.permute(0, 2, 1, 3)
        else:
            raise ValueError(
                f"OPENH3_AUD_SHAPE: 4D audio latent {tuple(audio.shape)} must match "
                f"[B, {aud_ch}, {stereo}, T>0] or [B, {stereo}, {aud_ch}, T>0]"
            )
    elif audio.ndim == 3:
        b_a, d1, d2 = (int(d) for d in audio.shape)
        is_batched_payload = target_batch > 1 and b_a == target_batch and d2 in (aud_ch, packed)
        if b_a == stereo and d1 == aud_ch and d2 > 0 and not is_batched_payload:
            # Canonical production disk layout: [stereo=2, C=32, Ta] -> [1, 32, 2, Ta].
            out = audio.permute(1, 0, 2).unsqueeze(0)
        elif d2 == packed and d1 > 0:
            # Stereo-block layout [B, Ta, 2*C] matching ComfyUI: [B, Ta, stereo, C] -> [B, C, stereo, Ta].
            out = audio.reshape(b_a, d1, stereo, aud_ch).permute(0, 3, 2, 1)
        elif d2 == aud_ch and d1 > 0 and (d1 % stereo) == 0:
            # Row-concatenated stereo layout [B, stereo*Ta, C] -> [B, C, stereo, Ta].
            out = audio.reshape(b_a, stereo, d1 // stereo, aud_ch).permute(0, 3, 1, 2)
        elif d1 == packed and d2 > 0:
            # Planar stereo [B, 2*C, Ta] matching ComfyUI: [B, stereo, C, Ta] -> [B, C, stereo, Ta].
            out = audio.reshape(b_a, stereo, aud_ch, d2).permute(0, 2, 1, 3)
        else:
            raise ValueError(
                f"OPENH3_AUD_SHAPE: 3D audio latent {tuple(audio.shape)} incompatible with "
                f"C={aud_ch}, stereo={stereo}"
            )
    else:
        raise ValueError(f"OPENH3_AUD_SHAPE: unsupported audio latent rank {audio.ndim}D")
    if int(out.shape[0]) == 1 and target_batch > 1:
        out = out.repeat(target_batch, 1, 1, 1)
    elif int(out.shape[0]) != target_batch:
        raise ValueError(
            f"OPENH3_AUD_SHAPE: audio batch {int(out.shape[0])} != video batch {target_batch}"
        )
    out = out.to(device=device, dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(out).all()):
        raise ValueError("OPENH3_AUD_SHAPE: audio latent contains non-finite values")
    return out


def _compute_ref_patch_rect(
    py0: int,
    py1: int,
    px0: int,
    px1: int,
    full_ph: int,
    full_pw: int,
    ref_ph: int,
    ref_pw: int,
) -> tuple[int, int, int, int]:
    """Map target patch tile ``[py0, py1) x [px0, px1)`` onto valid reference patch bounds."""
    ry0 = min(ref_ph - 1, (py0 * ref_ph) // full_ph)
    ry1 = min(ref_ph, max(ry0 + 1, (py1 * ref_ph + full_ph - 1) // full_ph))
    rx0 = min(ref_pw - 1, (px0 * ref_pw) // full_pw)
    rx1 = min(ref_pw, max(rx0 + 1, (px1 * ref_pw + full_pw - 1) // full_pw))
    return int(ry0), int(rx0), int(ry1 - ry0), int(rx1 - rx0)


def _build_openh3_tile_plans(
    full_ph: int,
    full_pw: int,
    win_ph: int,
    win_pw: int,
    ov_p: int,
    *,
    patch: int,
    ref_grid: tuple[int, int] | None = None,
    device: torch.device,
) -> list[tuple[int, int, int, int, QFStepRoi, Any]]:
    min_w = 1e-4
    y_intervals = _axis_tile_intervals(full_ph, win_ph, ov_p)
    x_intervals = _axis_tile_intervals(full_pw, win_pw, ov_p)
    plans: list[tuple[int, int, int, int, QFStepRoi, Any]] = []
    for yi, (py0, py1) in enumerate(y_intervals):
        y0, y1 = py0 * patch, py1 * patch
        ov_top = max(0, (y_intervals[yi - 1][1] - py0) * patch) if yi > 0 else 0
        ov_bot = max(0, (py1 - y_intervals[yi + 1][0]) * patch) if yi + 1 < len(y_intervals) else 0
        wy = _make_axis_blend_weights_1d(
            y1 - y0,
            ov_top,
            ov_bot,
            blend_curve="raised_cosine",
            min_weight=min_w,
            device=device,
            torch_mod=torch,
        )
        for xi, (px0, px1) in enumerate(x_intervals):
            x0, x1 = px0 * patch, px1 * patch
            ov_left = max(0, (x_intervals[xi - 1][1] - px0) * patch) if xi > 0 else 0
            ov_right = max(0, (px1 - x_intervals[xi + 1][0]) * patch) if xi + 1 < len(x_intervals) else 0
            wx = _make_axis_blend_weights_1d(
                x1 - x0,
                ov_left,
                ov_right,
                blend_curve="raised_cosine",
                min_weight=min_w,
                device=device,
                torch_mod=torch,
            )
            mask_2d = (wy.view(1, 1, 1, y1 - y0, 1) * wx.view(1, 1, 1, 1, x1 - x0)).clamp(min=min_w)
            if ref_grid is not None:
                ry0, rx0, rh, rw = _compute_ref_patch_rect(
                    py0, py1, px0, px1, full_ph, full_pw, int(ref_grid[0]), int(ref_grid[1])
                )
            else:
                ry0, rx0, rh, rw = -1, -1, 0, 0
            roi = make_step_roi(
                full_ph=full_ph,
                full_pw=full_pw,
                target_patch_y0=py0,
                target_patch_x0=px0,
                ref_patch_y0=ry0,
                ref_patch_x0=rx0,
                ref_patch_h=rh,
                ref_patch_w=rw,
            )
            plans.append((y0, y1, x0, x1, roi, mask_2d))
    return plans


_DEFAULT_LATENT_TILE_SIZE = 64
_AUTO_TILE_HIGH_VRAM_MB = 20 * 1024
_AUTO_TILE_MID_VRAM_MB = 12 * 1024


def _query_device_vram_mb(device_id: int = 0) -> float | None:
    """Best-effort total GPU VRAM query in MiB via torch.cuda.mem_get_info."""
    cuda_mod = getattr(torch, "cuda", None)
    if cuda_mod is None or not callable(getattr(cuda_mod, "is_available", None)):
        return None
    try:
        if not bool(cuda_mod.is_available()):
            return None
        mem_info_fn = getattr(cuda_mod, "mem_get_info", None)
        if not callable(mem_info_fn):
            return None
        free_b, total_b = mem_info_fn(int(device_id))
        vram_b = int(total_b) if int(total_b) > 0 else int(free_b)
        return (float(vram_b) / (1024.0 * 1024.0)) if vram_b > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _resolve_effective_latent_tile_size(
    tile_mode: str,
    latent_tile_size: int,
    *,
    device_id: int = 0,
) -> int:
    """Select VRAM-tier tile size only when tile_mode='auto' uses the default tile size."""
    if tile_mode == "auto" and int(latent_tile_size) == _DEFAULT_LATENT_TILE_SIZE:
        env_mb: float | None = None
        raw = os.environ.get("QF_VRAM_BUDGET_MB", "").strip()
        if raw:
            try:
                parsed = float(raw)
                if math.isfinite(parsed) and parsed > 0.0:
                    env_mb = parsed
            except ValueError:
                env_mb = None
        hw_mb = _query_device_vram_mb(device_id)
        if hw_mb is not None and env_mb is not None:
            budget_mb: float | None = min(hw_mb, env_mb)
        elif hw_mb is not None:
            budget_mb = hw_mb
        else:
            budget_mb = env_mb
        if budget_mb is not None:
            if budget_mb >= _AUTO_TILE_HIGH_VRAM_MB:
                return 160
            if budget_mb >= _AUTO_TILE_MID_VRAM_MB:
                return 112
    return int(latent_tile_size)


def _end_transformer_session(xfm: Any) -> tuple[bool, bool]:
    if xfm is None:
        return (False, True)
    end_if_open = getattr(xfm, "end_session_if_open", None)
    if callable(end_if_open):
        ret = end_if_open()
        return (bool(ret[0]), bool(ret[1])) if isinstance(ret, tuple) and len(ret) == 2 else (False, True)
    end_session = getattr(xfm, "end_session", None)
    if callable(end_session):
        ret = end_session()
        if ret is False:
            return (True, False)
        return (bool(ret[0]), bool(ret[1])) if isinstance(ret, tuple) and len(ret) == 2 else (False, True)
    handle = getattr(xfm, "_handle", None)
    h_end = getattr(handle, "end_session_if_open", None)
    if callable(h_end):
        ret = h_end()
        return (bool(ret[0]), bool(ret[1])) if isinstance(ret, tuple) and len(ret) == 2 else (False, True)
    return (False, True)


class QuantFuncOpenH3RegeneratePipeline(_OpenH3NativeRuntimeCompatMixin, BaseQuantFuncPipeline):
    """High-level L4 SDK pipeline for Open-H3-Regenerate-2K, -IC, and Native 4K."""

    def __init__(
        self,
        *,
        transformer: Any = None,
        vae: Any = None,
        variant: str = "regenerate_2k",
        upscale_model_path: str | None = None,
        sharp_model_path: str | None = None,
        sharp_curve_path: str | None = None,
        silence_audio_path: str | None = None,
        prompt_embeds: torch.Tensor | None = None,
        parallel: Mapping[str, Any] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        license_path: str | os.PathLike[str] | None = None,
        auth: AuthConfig | str | None = None,
        _runner: Callable[..., dict[str, Any]] | None = None,
        _lib: Any = None,
        _sm_probe: Callable[[int], int | None] | None = None,
    ) -> None:
        if variant not in VALID_REGEN_VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of {VALID_REGEN_VARIANTS}")
        self.transformer = transformer
        self.vae = vae
        self.variant = variant
        self.upscale_model_path = upscale_model_path
        self.sharp_model_path = sharp_model_path
        self.sharp_info = inspect_sharp_branches(sharp_model_path) if sharp_model_path is not None else None
        self.sharp_curve_path = sharp_curve_path
        if sharp_curve_path is not None:
            validate_sharp_curve_bin(sharp_curve_path)
        self.silence_audio_path = silence_audio_path
        self.prompt_embeds = prompt_embeds
        self._parallel_obj = _normalize_regen_parallel_obj(
            parallel, devices=devices, gpu_devices=gpu_devices, sm_probe=_sm_probe
        )
        self.parallel = self._parallel_obj.to_wire_dict(role="transformer") if self._parallel_obj is not None else None
        self.license_path = os.fspath(license_path) if license_path is not None else None
        if auth is None:
            self._auth: AuthConfig | None = getattr(transformer, "_auth", None)
        elif isinstance(auth, AuthConfig):
            self._auth = auth
        elif isinstance(auth, str):
            self._auth = resolve_auth(api_key=auth, required=False)
        else:
            raise TypeError(f"auth must be AuthConfig, str, or None, got {type(auth).__name__}")
        self._runner = _runner
        dev_id = (
            int(self._parallel_obj.primary_device)
            if self._parallel_obj is not None
            else (int(self.parallel["devices"][0]) if self.parallel else 0)
        )
        self._runtime = QuantFuncOpenH3SharpRuntime(
            transformer=transformer,
            explicit_lib=_lib,
            dev_id=dev_id,
            skip_autoload=(_runner is not None),
        )

    def _encode_video_frames(self, video_frames: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(video_frames) or video_frames.ndim not in (4, 5):
            raise ValueError(
                f"Expected 4D [T, H, W, 3] or 5D [B, 3, T, H, W] video_frames, got {getattr(video_frames, 'shape', None)}"
            )
        if self.vae is None or (
            not callable(getattr(self.vae, "encode", None))
            and not callable(getattr(self.vae, "encode_pixels_to_normalized_latents", None))
        ):
            raise RuntimeError("Open-H3-Regenerate requires a bound vae with encode() when invoked with video_frames.")
        vid = video_frames
        if vid.ndim == 4:
            if vid.shape[-1] in (3, 4):
                vid = vid[..., :3].permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            else:
                vid = vid.unsqueeze(0).contiguous()
        elif vid.shape[-1] in (3, 4) and (
            vid.shape[1] not in (3, 4) or (vid.shape[2] > 4 and vid.shape[3] > 4)
        ):
            vid = vid[..., :3].permute(0, 4, 1, 2, 3).contiguous()
        vid_01 = vid.float()
        if vid_01.numel() > 0 and (float(vid_01.min().item()) < 0.0 or float(vid_01.max().item()) > 1.0):
            vid_01 = (vid_01 * 0.5 + 0.5).clamp(0.0, 1.0)
        enc_norm_fn = getattr(self.vae, "encode_pixels_to_normalized_latents", None)
        if callable(enc_norm_fn):
            enc = enc_norm_fn(vid_01)
        else:
            from quantfunc.pipelines.minimax_h3 import _encode_h3_pixels_01_to_vae_input

            vae_in = _encode_h3_pixels_01_to_vae_input(self.vae, vid_01)
            enc = self.vae.encode(vae_in)
            if isinstance(enc, tuple):
                enc = enc[0]
            if hasattr(enc, "latent_dist"):
                dist = enc.latent_dist
                enc = dist.mode() if callable(getattr(dist, "mode", None)) else dist.sample()
            elif hasattr(enc, "sample"):
                enc = enc.sample
            norm_lat_fn = getattr(self.vae, "normalize_latents", None)
            if callable(norm_lat_fn):
                enc = norm_lat_fn(enc)
        if not torch.is_tensor(enc) or enc.ndim != 5:
            raise RuntimeError(f"Open-H3-Regenerate VAE encode() returned invalid latents: {type(enc).__name__}")
        return enc

    def __call__(
        self,
        latents: torch.Tensor | None = None,
        *,
        video_frames: torch.Tensor | None = None,
        audio_latents: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
        target_resolution: str = "2k",
        target_size: tuple[int, int] | None = None,
        refine_steps: int = 3,
        upscale_method: str = "bilinear",
        sharpness: int = 1,
        sharp_strength: float = 1.0,
        tile_mode: str = "auto",
        latent_tile_size: int = 64,
        latent_tile_overlap: int = 8,
        video_cond_noise_aug: float = 0.999,
        hyperflow_endpoint_mode: str = "auto",
        freeze_clean_audio: bool = True,
        has_keyframes: bool = False,
        seed: int = 42,
        parallel: Mapping[str, Any] | None = None,
        devices: Sequence[int] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
    ) -> SimpleNamespace:
        if latents is None:
            if video_frames is None:
                raise ValueError("Expected 5D video latents [B, C, T, H, W] or video_frames tensor")
            latents = self._encode_video_frames(video_frames)
        if not torch.is_tensor(latents) or latents.ndim != 5:
            raise ValueError(f"Expected 5D video latents [B, C, T, H, W], got {getattr(latents, 'shape', None)}")
        if not latents.is_floating_point():
            raise ValueError(f"Expected floating-point video latents, got dtype={latents.dtype}")
        if upscale_method not in VALID_REGEN_UPSCALE_METHODS:
            raise ValueError(f"Unsupported upscale_method {upscale_method!r}")
        if tile_mode not in ("auto", "tiled", "full"):
            raise ValueError(f"Unsupported tile_mode {tile_mode!r}; expected ('auto', 'tiled', 'full')")
        if (
            isinstance(latent_tile_size, bool)
            or not isinstance(latent_tile_size, int)
            or latent_tile_size < _PATCH_SIZE
        ):
            raise ValueError(
                f"latent_tile_size must be an integer >= {_PATCH_SIZE}, got {latent_tile_size!r}"
            )
        if (
            isinstance(latent_tile_overlap, bool)
            or not isinstance(latent_tile_overlap, int)
            or latent_tile_overlap < 0
        ):
            raise ValueError(
                f"latent_tile_overlap must be a non-negative integer, got {latent_tile_overlap!r}"
            )
        eff_par_obj = _normalize_regen_parallel_obj(parallel, devices=devices, sm_probe=_sm_probe) or self._parallel_obj
        eff_par = eff_par_obj.to_wire_dict(role="transformer") if eff_par_obj is not None else self.parallel
        raw_dev_for_tile = (
            int(eff_par_obj.primary_device)
            if eff_par_obj is not None
            else (
                int(eff_par["devices"][0])
                if (eff_par and eff_par.get("devices"))
                else getattr(self.transformer, "_device_id", 0)
            )
        )
        dev_id_for_tile = int(raw_dev_for_tile) if raw_dev_for_tile is not None and int(raw_dev_for_tile) >= 0 else 0
        eff_tile_size = _resolve_effective_latent_tile_size(
            tile_mode,
            int(latent_tile_size),
            device_id=dev_id_for_tile,
        )
        if tile_mode != "full" and latent_tile_overlap >= eff_tile_size:
            raise ValueError(
                f"latent_tile_overlap ({latent_tile_overlap}) must be < latent_tile_size ({eff_tile_size}) "
                f"for tile_mode={tile_mode!r}"
            )
        if hyperflow_endpoint_mode not in VALID_HYPERFLOW_ENDPOINT_MODES:
            raise ValueError(f"Unsupported hyperflow_endpoint_mode {hyperflow_endpoint_mode!r}")
        if isinstance(sharp_strength, bool) or not math.isfinite(float(sharp_strength)) or not (0.0 <= float(sharp_strength) <= 2.0):
            raise ValueError(f"sharp_strength must be finite in [0.0, 2.0], got {sharp_strength!r}")
        if isinstance(video_cond_noise_aug, bool) or not math.isfinite(float(video_cond_noise_aug)) or not (0.0 <= float(video_cond_noise_aug) <= 1.0):
            raise ValueError(f"video_cond_noise_aug must be finite in [0.0, 1.0], got {video_cond_noise_aug!r}")

        is_fl2va = (self.variant == "regenerate_2k") or bool(has_keyframes)
        if upscale_method == "nearest-exact" and is_fl2va:
            raise ValueError("FL2VA Open-H3-Regenerate strictly forbids upscale_method='nearest-exact'")

        sigmas = build_openh3_regen_sigmas(self.variant, refine_steps)
        if target_size is not None:
            out_w_px, out_h_px = int(target_size[0]), int(target_size[1])
            if out_w_px < 64 or out_h_px < 64 or out_w_px % 16 != 0 or out_h_px % 16 != 0:
                raise ValueError(f"Custom target_size {target_size!r} must be >= 64 and divisible by 16")
        else:
            if target_resolution not in VALID_REGEN_RESOLUTIONS:
                raise ValueError(f"Unsupported target_resolution {target_resolution!r}")
            out_w_px, out_h_px = REGEN_RESOLUTION_MAP[target_resolution]

        geom = compute_latent_padding_4k(out_w_px, out_h_px)
        aud = audio_latents
        if aud is None:
            t_lat_in = int(latents.shape[2])
            vid_num_frames = 5 if t_lat_in <= 2 else ((t_lat_in - 2 + 4) // 5) * 17 + 5
            target_audio_t = max(1, round((vid_num_frames / 24.0) * 40.0))
            aud = load_silence_audio_124f(self.silence_audio_path, target_frames=target_audio_t)

        roi_calls: list[Any] = []
        xfm_ptr = None
        if self.transformer is not None:
            xfm_ptr = getattr(self.transformer, "xfm", None)
            if xfm_ptr is None:
                xfm_ptr = getattr(getattr(self.transformer, "_handle", None), "xfm", None)

        def _set_roi(roi: QFStepRoi | None) -> None:
            self._runtime.set_step_roi(self.transformer, xfm_ptr, roi)
            roi_calls.append(roi)
        meta = {
            "variant": self.variant,
            "curve_id": QF_ENHANCE_CURVE_OPENH3_REGEN if self.variant == "regenerate_2k" else QF_ENHANCE_CURVE_OPENH3_REGEN_IC,
            "sigmas": sigmas,
            "target_px": (out_w_px, out_h_px),
            "geom": geom,
            "sharp_info": self.sharp_info,
            "sharp_strength": float(sharp_strength),
            "sharp_curve_path": self.sharp_curve_path,
            "upscale_model_path": self.upscale_model_path,
            "upscale_method": upscale_method,
            "sharpness": int(sharpness),
            "tile_mode": tile_mode,
            "latent_tile_size": eff_tile_size,
            "latent_tile_overlap": int(latent_tile_overlap),
            "video_cond_noise_aug": float(video_cond_noise_aug),
            "hyperflow_endpoint_mode": hyperflow_endpoint_mode,
            "freeze_clean_audio": bool(freeze_clean_audio),
            "prog_flags": QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO if freeze_clean_audio else 0,
            "seed": int(seed),
            "parallel": eff_par,
        }

        roi_reset_done = False
        bound_sharp_branches = False
        sharp_reset_done = False
        outer_err: BaseException | None = None

        def _can_clear_sharp_branches() -> bool:
            handle = getattr(self.transformer, "_handle", None) if self.transformer is not None else None
            if (
                handle is not None
                and callable(getattr(handle, "set_sharp_branches", None))
                and getattr(handle, "xfm", None) is not None
            ):
                return callable(getattr(getattr(handle, "lib", None), "qf_xfm_set_sharp_branches", None))
            return (
                xfm_ptr is not None
                and callable(getattr(self._runtime, "set_sharp_branches", None))
                and callable(
                    getattr(getattr(self._runtime, "lib", None), "qf_xfm_set_sharp_branches", None)
                )
            )

        try:
            if self._runner is not None:
                res = self._runner(
                    latents=latents,
                    audio_latents=aud,
                    meta=meta,
                    set_roi_fn=_set_roi,
                )
            else:
                dev_id_init = (
                    int(eff_par_obj.primary_device)
                    if eff_par_obj is not None
                    else (int(eff_par["devices"][0]) if eff_par else 0)
                )
                self._runtime.ensure_lib(transformer=self.transformer, dev_id=dev_id_init)
                if self.transformer is None or self.vae is None:
                    raise RuntimeError(
                        "Open-H3-Regenerate native execution requires bound transformer and vae instances."
                    )
                if self.upscale_model_path is None:
                    raise RuntimeError(
                        "Open-H3-Regenerate native execution requires upscale_model_path (.safetensors)."
                    )
                need_sharp_set = self.sharp_model_path is not None and float(sharp_strength) > 0.0
                need_sharp_clear = (not need_sharp_set) and _can_clear_sharp_branches()
                if need_sharp_set or need_sharp_clear:
                    was_open_pre, ended_pre = _end_transformer_session(self.transformer)
                    if was_open_pre and not ended_pre:
                        raise RuntimeError(
                            "Open-H3-Regenerate failed to close prior active session before updating sharp branches."
                        )
                if need_sharp_set:
                    self._runtime.set_sharp_branches(
                        self.transformer,
                        xfm_ptr,
                        sharp_model_path=self.sharp_model_path,
                        sharp_curve_path=self.sharp_curve_path,
                        sharp_strength=float(sharp_strength),
                    )
                    bound_sharp_branches = True
                elif need_sharp_clear:
                    self._runtime.set_sharp_branches(
                        self.transformer,
                        xfm_ptr,
                        sharp_model_path=None,
                        sharp_curve_path=None,
                        sharp_strength=0.0,
                    )

                b, c, t, in_h, in_w = (int(v) for v in latents.shape)
                lat_h = int(geom["lat_h"])
                lat_w = int(geom["lat_w"])
                eff_pe = prompt_embeds if prompt_embeds is not None else self.prompt_embeds
                exec_dev = resolve_pipeline_execution_device(
                    self.transformer,
                    latents=latents,
                    prompt_embeds=eff_pe,
                )
                if (
                    exec_dev.type == "cpu"
                    and torch.cuda.is_available()
                    and self._runtime.requires_device_ptrs()
                ):
                    raw_dev_id = (
                        int(eff_par["devices"][0])
                        if (eff_par and eff_par.get("devices"))
                        else getattr(self.transformer, "_device_id", None)
                    )
                    fb_id = int(raw_dev_id) if raw_dev_id is not None and int(raw_dev_id) >= 0 else 0
                    exec_dev = torch.device(f"cuda:{fb_id}")
                elif (
                    exec_dev.type == "cuda"
                    and eff_par
                    and eff_par.get("devices")
                    and latents.device.type != "cuda"
                ):
                    exec_dev = torch.device(f"cuda:{int(eff_par['devices'][0])}")

                if exec_dev.type == "cuda" and torch.cuda.is_available():
                    dev_id = int(exec_dev.index) if exec_dev.index is not None else 0
                    stage_dev = exec_dev
                else:
                    raw_id = (
                        int(eff_par["devices"][0])
                        if (eff_par and eff_par.get("devices"))
                        else getattr(self.transformer, "_device_id", 0)
                    )
                    dev_id = int(raw_id) if raw_id is not None and int(raw_id) >= 0 else 0
                    stage_dev = latents.device

                up_par = eff_par_obj.to_wire_dict(role="vae") if eff_par_obj is not None else eff_par
                up_lat = self._runtime.run_native_upscaler(
                    latents,
                    weights_path=self.upscale_model_path,
                    device_id=dev_id,
                    stage_dev=stage_dev,
                    lat_h=lat_h,
                    lat_w=lat_w,
                    sharpness=int(sharpness),
                    tile_mode=tile_mode,
                    latent_tile_size=eff_tile_size,
                    latent_tile_overlap=int(latent_tile_overlap),
                    up_par=up_par,
                    license_path=self.license_path,
                    auth=self._auth,
                    vae=self.vae,
                )

                pad_h, pad_w = int(geom["pad_h"]), int(geom["pad_w"])
                cur_lat_clean = (
                    torch.nn.functional.pad(up_lat, (0, pad_w, 0, pad_h, 0, 0), mode="replicate")
                    if (pad_h > 0 or pad_w > 0)
                    else up_lat
                ).contiguous()
                if not bool(torch.isfinite(cur_lat_clean).all()):
                    raise RuntimeError("Open-H3-Regenerate upscaled latent contains non-finite values.")
                full_ph = int(geom["full_ph"])
                full_pw = int(geom["full_pw"])
                canvas_h = full_ph * _PATCH_SIZE
                canvas_w = full_pw * _PATCH_SIZE
                use_tiled = tile_mode == "tiled" or (
                    tile_mode == "auto"
                    and (canvas_h > eff_tile_size or canvas_w > eff_tile_size)
                )
                win_ph = max(1, eff_tile_size // _PATCH_SIZE) if use_tiled else full_ph
                win_pw = max(1, eff_tile_size // _PATCH_SIZE) if use_tiled else full_pw
                ov_p = min(
                    max(0, int(latent_tile_overlap) // _PATCH_SIZE),
                    max(0, min(win_ph, win_pw) // 2),
                )

                s0 = float(sigmas[0]) if sigmas else 0.0
                if s0 > 0.0:
                    noise_gen = torch.Generator(device="cpu").manual_seed(int(seed))
                    noise = torch.randn(
                        cur_lat_clean.shape,
                        generator=noise_gen,
                        dtype=torch.float32,
                        device="cpu",
                    ).to(device=cur_lat_clean.device)
                    cur_lat = (
                        ((1.0 - s0) * cur_lat_clean.float() + s0 * noise)
                        .to(dtype=cur_lat_clean.dtype)
                        .contiguous()
                    )
                else:
                    cur_lat = cur_lat_clean

                eff_prompt = prompt_embeds if prompt_embeds is not None else self.prompt_embeds
                if eff_prompt is None:
                    txt_dim_fn = getattr(self.transformer, "_text_dim", None)
                    if callable(txt_dim_fn):
                        txt_dim = int(txt_dim_fn())
                    else:
                        cfg_obj = getattr(self.transformer, "config", None)
                        raw_dim = (
                            cfg_obj.get("text_dim")
                            if isinstance(cfg_obj, Mapping)
                            else getattr(cfg_obj, "text_dim", None)
                        )
                        txt_dim = int(raw_dim) if raw_dim else 4096
                    eff_prompt = torch.zeros((b, 1, txt_dim), dtype=cur_lat.dtype, device=cur_lat.device)
                else:
                    eff_prompt = eff_prompt.to(device=cur_lat.device, dtype=cur_lat.dtype)

                accepts_data_dir = _callable_accepts_kwarg(self.transformer, "data_direction")
                accepts_audio = _callable_accepts_kwarg(self.transformer, "audio_hidden_states")
                accepts_audio_scale = _callable_accepts_kwarg(self.transformer, "audio_scale")
                accepts_shift_v = _callable_accepts_kwarg(self.transformer, "av_sigma_shift_video")
                accepts_shift_a = _callable_accepts_kwarg(self.transformer, "av_sigma_shift_audio")

                aud_work: torch.Tensor | None = None
                if accepts_audio:
                    aud_ch_fn = getattr(self.transformer, "_audio_in_channels", None)
                    stereo_fn = getattr(self.transformer, "_audio_stereo_channels", None)
                    aud_ch = int(aud_ch_fn()) if callable(aud_ch_fn) else 32
                    stereo = int(stereo_fn()) if callable(stereo_fn) else 2
                    aud_work = _normalize_h3_audio_latent_4d(
                        aud,
                        target_batch=b,
                        aud_ch=aud_ch,
                        stereo=stereo,
                        device=cur_lat.device,
                    )

                shift_v: float | None = None
                shift_a: float | None = None
                resolve_shifts_fn = getattr(self.transformer, "_resolve_sigma_shifts", None)
                if callable(resolve_shifts_fn):
                    shift_v, shift_a = resolve_shifts_fn(None, None)

                num_steps = max(1, len(sigmas) - 1)
                regen_opts: dict[str, Any] = {
                    "sample_sigmas": [float(s) for s in sigmas],
                    "sharp_strength": float(sharp_strength),
                    "video_cond_noise_aug": float(video_cond_noise_aug),
                    "hyperflow_endpoint_mode": str(hyperflow_endpoint_mode),
                    "freeze_clean_audio": bool(freeze_clean_audio),
                    "block_cache_thresh": 0.0,
                    "step_cache_thresh": 0.0,
                    "step_cache_diff_beta": 0.0,
                }
                if num_steps <= 4:
                    regen_opts["sparse"] = {"enabled": False}

                set_sched_fn = getattr(self.transformer, "set_staged_schedule", None)
                tracker_obj = getattr(self.transformer, "_session_tracker", None)
                prev_schedule = (
                    getattr(tracker_obj, "staged_schedule", None)
                    if tracker_obj is not None
                    else getattr(self.transformer, "_staged_schedule", None)
                )
                set_regen_opts_fn = getattr(self.transformer, "_set_regen_session_options", None)
                has_regen_opts = callable(set_regen_opts_fn)
                prev_regen_opts = getattr(self.transformer, "_regen_session_options", None)
                set_tile_salt_fn = getattr(self.transformer, "_set_regen_tile_salt", None)
                has_tile_salt = callable(set_tile_salt_fn)
                prev_tile_salt = getattr(self.transformer, "_regen_tile_salt", None)

                set_av_conds_fn = getattr(self.transformer, "set_av_conditions", None)
                clear_av_conds_fn = getattr(self.transformer, "clear_av_conditions", None)
                caller_av_conds = getattr(self.transformer, "_av_conditions", None)
                caller_av_branches = getattr(self.transformer, "_av_cond_branches", None)
                has_prev_audio_aug = hasattr(self.transformer, "_audio_cond_noise_aug")
                prev_audio_aug = getattr(self.transformer, "_audio_cond_noise_aug", None)
                ic_cond_ref: torch.Tensor | None = None
                bound_ic_av_conds = False
                updated_audio = False

                loop_err: BaseException | None = None
                cleanup_err: BaseException | None = None
                try:
                    ref_grid: tuple[int, int] | None = None
                    if (
                        self.variant == "regenerate_2k_ic"
                        and callable(set_av_conds_fn)
                        and caller_av_conds is None
                        and not caller_av_branches
                    ):
                        if b != 1:
                            raise ValueError(
                                "Open-H3-Regenerate-2K-IC requires batch size 1 for video reference conditioning."
                            )
                        # Bind original LOW-RES input latents (keep odd H/W unpadded; engine pads internally).
                        ref_vid_lat = latents.to(device=cur_lat.device, dtype=cur_lat.dtype).contiguous()
                        if not bool(torch.isfinite(ref_vid_lat).all()):
                            raise ValueError(
                                "Open-H3-Regenerate-2K-IC reference latent contains non-finite values."
                            )
                        ic_cond_ref = ref_vid_lat
                        ref_grid = (
                            (int(ref_vid_lat.shape[3]) + _PATCH_SIZE - 1) // _PATCH_SIZE,
                            (int(ref_vid_lat.shape[4]) + _PATCH_SIZE - 1) // _PATCH_SIZE,
                        )
                        set_av_conds_fn(refs=[{"kind": "video", "latent": ic_cond_ref}])
                        bound_ic_av_conds = True

                    tile_plans = _build_openh3_tile_plans(
                        full_ph,
                        full_pw,
                        win_ph,
                        win_pw,
                        ov_p,
                        patch=_PATCH_SIZE,
                        ref_grid=ref_grid,
                        device=cur_lat.device,
                    )

                    if callable(set_sched_fn):
                        set_sched_fn(
                            StagedSchedule(
                                sigmas=tuple(float(s) for s in sigmas),
                                num_steps=num_steps,
                            )
                        )
                    if has_regen_opts:
                        set_regen_opts_fn(regen_opts)
                    if has_tile_salt and len(tile_plans) > 1:
                        set_tile_salt_fn(0)

                    # Pre-open single session BEFORE tile 0 set_roi so session_begin never wipes ROI.
                    begin_regen_fn = getattr(self.transformer, "_begin_regen_session", None)
                    if callable(begin_regen_fn):
                        y0_0, y1_0, x0_0, x1_0, _roi_0, _mask_0 = tile_plans[0]
                        begin_regen_fn(
                            tile_latent=cur_lat[:, :, :, y0_0:y1_0, x0_0:x1_0].contiguous(),
                            audio_latent=aud_work,
                            encoder_hidden_states=eff_prompt,
                            sigma0=float(sigmas[0]),
                            av_sigma_shift_video=shift_v,
                            av_sigma_shift_audio=shift_a,
                        )

                    min_w_eps = 1e-4

                    def _call_step(lat_in: torch.Tensor, s_cur: float) -> tuple[torch.Tensor, torch.Tensor | None]:
                        step_kw: dict[str, Any] = {
                            "encoder_hidden_states": eff_prompt,
                            "timestep": float(s_cur),
                            "return_dict": False,
                        }
                        if accepts_data_dir:
                            step_kw["data_direction"] = False
                        if accepts_audio and aud_work is not None:
                            step_kw["audio_hidden_states"] = aud_work
                        if accepts_audio_scale:
                            # SDK aud_work lives in native unscaled space (no ModelSamplingAV x4/div4).
                            step_kw["audio_scale"] = 1.0
                        if accepts_shift_v and shift_v is not None:
                            step_kw["av_sigma_shift_video"] = shift_v
                        if accepts_shift_a and shift_a is not None:
                            step_kw["av_sigma_shift_audio"] = shift_a
                        step_out = self.transformer(lat_in, **step_kw)
                        if isinstance(step_out, tuple):
                            vid_v = step_out[0]
                            aud_v = (
                                step_out[1]
                                if (len(step_out) >= 2 and torch.is_tensor(step_out[1]))
                                else None
                            )
                        else:
                            vid_v = getattr(step_out, "sample", step_out)
                            aud_v = None
                        if not bool(torch.isfinite(vid_v).all()):
                            raise RuntimeError("Open-H3-Regenerate step produced non-finite video velocity.")
                        if aud_v is not None and not bool(torch.isfinite(aud_v).all()):
                            raise RuntimeError("Open-H3-Regenerate step produced non-finite audio velocity.")
                        return vid_v, aud_v

                    for s_cur, s_next in zip(sigmas[:-1], sigmas[1:], strict=True):
                        dt_step = float(s_next) - float(s_cur)
                        if len(tile_plans) == 1:
                            _set_roi(None)
                            vid_vel, aud_vel = _call_step(cur_lat, float(s_cur))
                            cur_lat = (
                                (cur_lat.float() + dt_step * vid_vel.float())
                                .to(dtype=cur_lat.dtype)
                                .contiguous()
                            )
                            if (
                                not freeze_clean_audio
                                and aud_vel is not None
                                and aud_work is not None
                            ):
                                aud_work = (aud_work.float() + dt_step * aud_vel.float()).contiguous()
                                if not bool(torch.isfinite(aud_work).all()):
                                    raise RuntimeError(
                                        "Open-H3-Regenerate audio update produced non-finite values."
                                    )
                                updated_audio = True
                        else:
                            accum = torch.zeros(
                                cur_lat.shape,
                                dtype=torch.float32,
                                device=cur_lat.device,
                            )
                            weights = torch.zeros(
                                (1, 1, 1, canvas_h, canvas_w),
                                dtype=torch.float32,
                                device=cur_lat.device,
                            )
                            aud_vel_sum: torch.Tensor | None = None
                            aud_vel_count = 0
                            for tile_idx, (y0, y1, x0, x1, roi, mask_2d) in enumerate(tile_plans):
                                if has_tile_salt:
                                    set_tile_salt_fn(tile_idx)
                                _set_roi(roi)
                                tile_lat = cur_lat[:, :, :, y0:y1, x0:x1].contiguous()
                                vid_vel, aud_vel = _call_step(tile_lat, float(s_cur))
                                tile_next = tile_lat.float() + dt_step * vid_vel.float()
                                accum[:, :, :, y0:y1, x0:x1] += tile_next * mask_2d
                                weights[:, :, :, y0:y1, x0:x1] += mask_2d
                                if aud_vel is not None:
                                    aud_vel_sum = (
                                        aud_vel.float()
                                        if aud_vel_sum is None
                                        else (aud_vel_sum + aud_vel.float())
                                    )
                                    aud_vel_count += 1
                            cur_lat = (
                                (accum / weights.clamp(min=min_w_eps))
                                .to(dtype=cur_lat.dtype)
                                .contiguous()
                            )
                            if (
                                not freeze_clean_audio
                                and aud_vel_count > 0
                                and aud_vel_sum is not None
                                and aud_work is not None
                            ):
                                avg_aud_vel = aud_vel_sum / float(aud_vel_count)
                                aud_work = (aud_work.float() + dt_step * avg_aud_vel).contiguous()
                                if not bool(torch.isfinite(aud_work).all()):
                                    raise RuntimeError(
                                        "Open-H3-Regenerate audio update produced non-finite values."
                                    )
                                updated_audio = True
                except BaseException as exc:
                    loop_err = exc
                    raise
                finally:
                    try:
                        _set_roi(None)
                        roi_reset_done = True
                    except BaseException as exc_roi:
                        if cleanup_err is None:
                            cleanup_err = exc_roi
                    was_open_end, ended_end = True, False
                    try:
                        was_open_end, ended_end = _end_transformer_session(self.transformer)
                    except BaseException as exc_end:
                        if cleanup_err is None:
                            cleanup_err = exc_end
                    if was_open_end and not ended_end:
                        sharp_reset_done = True
                        if cleanup_err is None:
                            cleanup_err = RuntimeError(
                                "Open-H3-Regenerate failed to end active engine session; "
                                "skipped sharp_bank_ clear to avoid busy error."
                            )
                    elif bound_sharp_branches:
                        sharp_reset_done = True
                        try:
                            self._runtime.set_sharp_branches(
                                self.transformer,
                                xfm_ptr,
                                sharp_model_path=None,
                                sharp_curve_path=None,
                                sharp_strength=0.0,
                            )
                        except BaseException as exc_sharp:
                            if cleanup_err is None:
                                cleanup_err = exc_sharp
                    if has_tile_salt:
                        try:
                            set_tile_salt_fn(prev_tile_salt)
                        except BaseException as exc_salt:
                            if cleanup_err is None:
                                cleanup_err = exc_salt
                    if has_regen_opts:
                        try:
                            set_regen_opts_fn(prev_regen_opts)
                        except BaseException as exc_opts:
                            if cleanup_err is None:
                                cleanup_err = exc_opts
                    if callable(set_sched_fn):
                        try:
                            set_sched_fn(prev_schedule)
                        except BaseException as exc_sched:
                            if cleanup_err is None:
                                cleanup_err = exc_sched
                    if bound_ic_av_conds and callable(clear_av_conds_fn):
                        try:
                            clear_av_conds_fn()
                        except BaseException as exc_av:
                            if cleanup_err is None:
                                cleanup_err = exc_av
                    if bound_ic_av_conds and has_prev_audio_aug and prev_audio_aug is not None:
                        try:
                            self.transformer._audio_cond_noise_aug = prev_audio_aug
                        except BaseException as exc_aug:
                            if cleanup_err is None:
                                cleanup_err = exc_aug
                    ic_cond_ref = None
                    if loop_err is None and cleanup_err is not None:
                        raise cleanup_err
                regen_lat = cur_lat[:, :, :, :lat_h, :lat_w].contiguous()
                from quantfunc.pipelines.minimax_h3 import _decode_h3_latent_to_01

                decoded = _decode_h3_latent_to_01(self.vae, regen_lat)
                if not torch.is_tensor(decoded):
                    raise RuntimeError("Open-H3-Regenerate VAE decode failed to return frame tensor.")
                frames = decoded[:, :, :, :out_h_px, :out_w_px] if decoded.ndim == 5 else decoded
                out_aud = (
                    aud
                    if (freeze_clean_audio or not updated_audio or aud_work is None)
                    else aud_work.to(device=aud.device)
                )
                res = {"latents": regen_lat, "audio_latents": out_aud, "frames": frames}
        except BaseException as exc:
            outer_err = exc
            raise
        finally:
            if not roi_reset_done:
                try:
                    _set_roi(None)
                except BaseException:
                    if outer_err is None:
                        raise
            if bound_sharp_branches and not sharp_reset_done:
                try:
                    self._runtime.set_sharp_branches(
                        self.transformer,
                        xfm_ptr,
                        sharp_model_path=None,
                        sharp_curve_path=None,
                        sharp_strength=0.0,
                    )
                except BaseException:
                    if outer_err is None:
                        raise

        return SimpleNamespace(
            latents=res.get("latents", latents),
            audio_latents=res.get("audio_latents", aud),
            frames=res.get("frames"),
            meta=meta,
            roi_reset_verified=(len(roi_calls) > 0 and roi_calls[-1] is None),
        )


def load_openh3_regenerate_pipeline(
    *,
    transformer: Any = None,
    vae: Any = None,
    variant: str = "regenerate_2k",
    upscale_model_path: str | os.PathLike[str] | None = None,
    sharp_model_path: str | os.PathLike[str] | None = None,
    sharp_curve_path: str | os.PathLike[str] | None = None,
    silence_audio_path: str | os.PathLike[str] | None = None,
    prompt_embeds: torch.Tensor | None = None,
    parallel: Mapping[str, Any] | None = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    auth: AuthConfig | str | None = None,
    _runner: Callable[..., dict[str, Any]] | None = None,
    _lib: Any = None,
    _sm_probe: Callable[[int], int | None] | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
) -> QuantFuncOpenH3RegeneratePipeline:
    """Factory creating ``QuantFuncOpenH3RegeneratePipeline`` reusing H3 transformer/VAE."""
    return QuantFuncOpenH3RegeneratePipeline(
        transformer=transformer,
        vae=vae,
        variant=variant,
        upscale_model_path=os.fspath(upscale_model_path) if upscale_model_path is not None else None,
        sharp_model_path=os.fspath(sharp_model_path) if sharp_model_path is not None else None,
        sharp_curve_path=os.fspath(sharp_curve_path) if sharp_curve_path is not None else None,
        silence_audio_path=os.fspath(silence_audio_path) if silence_audio_path is not None else None,
        prompt_embeds=prompt_embeds,
        parallel=parallel,
        devices=devices,
        gpu_devices=gpu_devices,
        license_path=license_path,
        auth=auth,
        _runner=_runner,
        _lib=_lib,
        _sm_probe=_sm_probe,
    )


install_facade(
    __name__,
    {
        "sync_native_auth_config": _openh3_sharp_mod,
        "_handle": _openh3_sharp_mod,
        "_loader": _openh3_sharp_mod,
    },
)
