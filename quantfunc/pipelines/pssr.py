"""L4 high-level QuantFunc PSSR Video & Image Super-Resolution Pipeline.

Supports Dual-Mode PSSR inference:
  - ``fast``: Base 30L single-step inference + streaming Wan 2.1 VAE decode (forbids detail_restore > 0)
  - ``quality``: Base 30L + Draft 10L 3-step refinement + temporal affine stabilization + detail fusion
Preserves RGBA alpha channels and passes audio through losslessly with ``export_av_mp4``.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import torch

from quantfunc.core.checkpoint import sniff_safetensors_header
from quantfunc.core.config import AuthConfig, resolve_auth, sync_native_auth_config
from quantfunc.models.pssr import (
    PSSR_SPEC,
    QF_VSR_POST_FLAG_INPUT_IS_HOST,
    QF_VSR_POST_FLAG_OUTPUT_IS_HOST,
    QF_VSR_POST_OP_LANCZOS4_RESIZE,
    QF_VSR_POST_OP_STATIC_LATENT_STABILIZE,
    QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE,
    QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE,
    VALID_PSSR_COLOR_MATCH,
    VALID_PSSR_MODES,
    QuantFuncPSSRTransformer3DModel,
    assert_pssr_engine_version,
    make_pssr_chunk_ctx_key,
    normalize_pssr_parallel_payload,
)
from quantfunc.native import capi as _capi
from quantfunc.native import errors as _errors
from quantfunc.native import handle as _handle
from quantfunc.native import loader as _loader

_RGB_CHANNELS: int = 3
_RGBA_CHANNELS: int = 4
_TIMESTEP_SCALE: float = 1000.0
_FLOW_LUT_SIZE: int = 1000
_AUTO_BYTES_PER_OUT_PX: int = 64
_AFFINE_MAX_GAIN_DEV: float = 0.08
_AFFINE_MAX_BIAS_DEV: float = 0.08
_AFFINE_MIN_STD: float = 1e-4
_CUDA_STREAM_LEGACY: int = 1


def _cuda_stream_ptr(tensor: Any) -> int:
    if getattr(tensor, "is_cuda", False):
        raw = int(torch.cuda.current_stream(tensor.device).cuda_stream)
        return raw if raw != 0 else _CUDA_STREAM_LEGACY
    return 0


def _solve_temporal_color_affine(
    prev_sr: torch.Tensor,
    cur_ov: torch.Tensor,
    skip_leading: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute bounded per-channel ``(gain, bias)`` matching Engine ``clampColorAffine``."""
    overlap = int(prev_sr.shape[2])
    c_ch = int(prev_sr.shape[1])
    eff_skip = 0 if (overlap <= 1 or skip_leading <= 0) else min(int(skip_leading), overlap - 1)
    m_frames = overlap - eff_skip
    if m_frames <= 0 or prev_sr.shape[3] <= 0 or prev_sr.shape[4] <= 0:
        return (
            torch.ones((1, c_ch, 1, 1, 1), dtype=torch.float32, device=cur_ov.device),
            torch.zeros((1, c_ch, 1, 1, 1), dtype=torch.float32, device=cur_ov.device),
        )
    pa = prev_sr[0, :, eff_skip:].double().reshape(c_ch, -1)
    pb = cur_ov[0, :, eff_skip:].double().reshape(c_ch, -1)
    mean_prev = pa.mean(dim=-1)
    mean_cur = pb.mean(dim=-1)
    std_prev = ((pa * pa).mean(dim=-1) - mean_prev * mean_prev).clamp(min=0.0).sqrt()
    std_cur = ((pb * pb).mean(dim=-1) - mean_cur * mean_cur).clamp(min=0.0).sqrt()
    ones = torch.ones_like(std_cur)
    gain = torch.where(std_cur > _AFFINE_MIN_STD, std_prev / std_cur, ones).clamp(
        1.0 - _AFFINE_MAX_GAIN_DEV, 1.0 + _AFFINE_MAX_GAIN_DEV
    )
    bias = (mean_prev - gain * mean_cur).clamp(-_AFFINE_MAX_BIAS_DEV, _AFFINE_MAX_BIAS_DEV)
    finite = torch.isfinite(gain) & torch.isfinite(bias)
    gain = torch.where(finite, gain, ones).to(device=cur_ov.device, dtype=torch.float32).view(1, c_ch, 1, 1, 1)
    bias = torch.where(finite, bias, torch.zeros_like(bias)).to(device=cur_ov.device, dtype=torch.float32).view(
        1, c_ch, 1, 1, 1
    )
    return gain, bias


def plan_pssr_temporal_windows(
    total_frames: int,
    window_frames: int = 33,
    window_overlap: int = 16,
) -> list[dict[str, int]]:
    """Compute full 4k+1 PSSR temporal windows (with tail backtrack) and skip_leading=1 boundaries."""
    min_w = int(PSSR_SPEC["min_window_frames"])
    max_w = int(PSSR_SPEC["max_window_frames"])
    stride_w = int(PSSR_SPEC["window_stride"])

    if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames < 1:
        raise ValueError(f"total_frames must be a positive integer, got {total_frames!r}")
    if (
        isinstance(window_frames, bool)
        or not isinstance(window_frames, int)
        or window_frames < min_w
        or window_frames > max_w
        or (window_frames - 1) % stride_w != 0
    ):
        raise ValueError(f"window_frames must satisfy 4k+1 in [{min_w}, {max_w}], got {window_frames!r}")
    if isinstance(window_overlap, bool) or not isinstance(window_overlap, int):
        raise ValueError(f"window_overlap must be an integer, got {window_overlap!r}")
    if window_overlap < 0 or window_overlap >= window_frames:
        raise ValueError(f"window_overlap must satisfy 0 <= overlap < window_frames, got {window_overlap!r}")

    if total_frames <= window_frames:
        return [{"start": 0, "count": int(total_frames), "overlap_prev": 0, "skip_leading": 0}]

    eff_step = window_frames - window_overlap
    starts = list(range(0, total_frames - window_frames + 1, eff_step))
    tail_start = total_frames - window_frames
    if starts[-1] != tail_start:
        starts.append(tail_start)

    windows: list[dict[str, int]] = []
    for idx, pos in enumerate(starts):
        count = int(window_frames)
        overlap_prev = 0 if idx == 0 else max(0, (windows[-1]["start"] + windows[-1]["count"]) - pos)
        skip_leading = 1 if (pos > 0 and overlap_prev >= 2) else 0
        windows.append(
            {
                "start": int(pos),
                "count": count,
                "overlap_prev": int(overlap_prev),
                "skip_leading": int(skip_leading),
            }
        )
    return windows


def _pad_pssr_window_count(f_win: int, t_scale: int) -> int:
    """Return smallest ``4k+1`` frame count >= ``f_win`` (for Wan 2.1 causal 4x temporal alignment)."""
    return ((int(f_win) - 1 + (t_scale - 1)) // t_scale) * t_scale + 1


def _f32_scalar(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(value)))[0])


def _bf16_scalar(value: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def lookup_pssr_flow_sigmas(
    nominal_times: Sequence[int | float],
    flow_shift: float = float(PSSR_SPEC["flow_shift"]),
) -> list[float]:
    """Lookup sigmas from the 1000-entry FP32 FlowScheduler LUT via BF16-rounded nominal timesteps."""
    shift = _f32_scalar(float(flow_shift))
    if not math.isfinite(shift) or shift <= 0.0:
        raise ValueError(f"flow_shift must be finite > 0, got {flow_shift!r}")
    k_step = _f32_scalar(-1.0 / _TIMESTEP_SCALE)
    ts_scale = _f32_scalar(_TIMESTEP_SCALE)
    half = _FLOW_LUT_SIZE // 2
    sigmas_lut: list[float] = []
    ts_lut: list[float] = []
    for i in range(_FLOW_LUT_SIZE):
        raw = (
            _f32_scalar(1.0 + k_step * _f32_scalar(float(i)))
            if i < half
            else _f32_scalar(0.0 - k_step * _f32_scalar(float(_FLOW_LUT_SIZE - i)))
        )
        sigma = _f32_scalar(_f32_scalar(shift * raw) / _f32_scalar(1.0 + _f32_scalar(_f32_scalar(shift - 1.0) * raw)))
        sigmas_lut.append(sigma)
        ts_lut.append(_f32_scalar(sigma * ts_scale))

    out: list[float] = []
    for nom in nominal_times:
        actual = _bf16_scalar(float(nom))
        best_idx = min(range(_FLOW_LUT_SIZE), key=lambda idx: abs(ts_lut[idx] - actual))
        out.append(sigmas_lut[best_idx])
    return out


def pssr_flow_sigma(raw_t: float, flow_shift: float = 5.0) -> float:
    """Compute PSSR FlowScheduler sigma ``shift * raw / (1 + (shift - 1) * raw)``."""
    return (flow_shift * raw_t) / (1.0 + (flow_shift - 1.0) * raw_t)


def _align_up(value: int, align: int) -> int:
    return ((int(value) + align - 1) // align) * align


def _normalize_video_frames(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Normalize [F, H, W, C] or [B, F, H, W, C] frames to [F, H, W, 3] + optional alpha."""
    if not torch.is_tensor(images):
        raise ValueError("images must be a torch.Tensor")
    had_batch = False
    if images.ndim == 5:
        if int(images.shape[0]) != 1:
            raise ValueError(f"Batched PSSR input requires B=1, got shape {tuple(images.shape)}")
        had_batch = True
        t = images[0]
    elif images.ndim == 4:
        t = images
    else:
        raise ValueError(f"PSSR expects [F, H, W, C] or [1, F, H, W, C] tensor, got {tuple(images.shape)}")
    ch = int(t.shape[-1])
    if ch == _RGB_CHANNELS:
        return t, None, had_batch
    if ch == _RGBA_CHANNELS:
        return t[..., :_RGB_CHANNELS], t[..., _RGB_CHANNELS:], had_batch
    raise ValueError(f"Expected 3 (RGB) or 4 (RGBA) channels in last dim, got {ch}")


def _validate_range(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"{name} must be a finite scalar in [{lo}, {hi}], got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < lo or fval > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val!r}")
    return fval


def _load_pssr_context_tensor(path: str, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    hdr = sniff_safetensors_header(path)
    meta = hdr.get(str(PSSR_SPEC["empty_context_key"]))
    if not isinstance(meta, Mapping):
        raise ValueError(f"PSSR_NO_CTX: missing key {PSSR_SPEC['empty_context_key']!r} in {path!r}")
    shape = [int(x) for x in meta["shape"]]
    dt_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    st_dt = dt_map.get(str(meta.get("dtype", "F32")))
    if st_dt is None:
        raise ValueError(f"PSSR_NO_CTX: unsupported context dtype {meta.get('dtype')!r}")
    begin, end = (int(meta["data_offsets"][0]), int(meta["data_offsets"][1]))
    with open(path, "rb") as fh:
        hdr_len = int.from_bytes(fh.read(8), "little")
        fh.seek(8 + hdr_len + begin)
        buf = bytearray(fh.read(end - begin))
    t = torch.frombuffer(buf, dtype=st_dt).clone().reshape(*shape)
    return t.to(device=device, dtype=dtype)


class QuantFuncPSSRPipeline:
    """High-level L4 SDK pipeline for QuantFunc PSSR video and RGBA image upscaling."""

    def __init__(
        self,
        *,
        transformer: QuantFuncPSSRTransformer3DModel,
        vae_path: str | None = None,
        empty_context_path: str | None = None,
        parallel: Mapping[str, Any] | None = None,
        devices: Sequence[int] | None = None,
        auth: AuthConfig | str | None = None,
        _runner: Callable[..., torch.Tensor] | None = None,
        _lib: Any = None,
        _sm_probe: Callable[[int], int | None] | None = None,
    ) -> None:
        self.transformer = transformer
        self.vae_path = vae_path
        self.empty_context_path = empty_context_path or transformer._empty_context_path
        self.parallel = normalize_pssr_parallel_payload(parallel, devices=devices, sm_probe=_sm_probe) or transformer._parallel
        if auth is None:
            self._auth: AuthConfig | None = getattr(transformer, "_auth", None)
        elif isinstance(auth, AuthConfig):
            self._auth = auth
        elif isinstance(auth, str):
            self._auth = resolve_auth(api_key=auth, required=False)
        else:
            raise TypeError(f"auth must be AuthConfig, str, or None, got {type(auth).__name__}")
        self._sm_probe = _sm_probe
        self._runner = _runner
        eff_lib = _lib if _lib is not None else getattr(transformer, "_lib", None)
        self._lib_load_error: Exception | None = getattr(transformer, "_lib_load_error", None)
        if eff_lib is None and _runner is None:
            dev_id = int(self.parallel["devices"][0]) if self.parallel else 0
            eff_lib, self._lib_load_error = _loader.try_load_lib(device_id=dev_id)
        self._lib = eff_lib

    def __call__(
        self,
        images: torch.Tensor,
        *,
        mode: str = "fast",
        scale: float = 2.0,
        target_size: tuple[int, int] | None = None,
        tile_size: int = 1024,
        tile_overlap: int = 64,
        window_frames: int = 33,
        window_overlap: int = 16,
        color_match: str = "temporal_affine",
        detail_restore: float = 0.0,
        static_stabilize: float = 0.3,
        single_pass_decode: bool = True,
        context_embeds: torch.Tensor | None = None,
        audio: Mapping[str, Any] | None = None,
        parallel: Mapping[str, Any] | None = None,
        devices: Sequence[int] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
    ) -> SimpleNamespace:
        if mode not in VALID_PSSR_MODES:
            raise ValueError(f"Unsupported PSSR mode {mode!r}; expected one of {VALID_PSSR_MODES}")
        if color_match not in VALID_PSSR_COLOR_MATCH:
            raise ValueError(
                f"Unsupported PSSR color_match {color_match!r}; expected one of {VALID_PSSR_COLOR_MATCH}"
            )

        d_restore = _validate_range(detail_restore, "detail_restore", 0.0, 1.0)
        s_stab = _validate_range(static_stabilize, "static_stabilize", 0.0, float(PSSR_SPEC["max_static_stabilize"]))
        if mode == "fast" and d_restore > 0.0:
            raise ValueError("PSSR_FAST_NO_DETAIL: detail_restore > 0 is unsupported in fast mode")
        if mode == "quality" and not self.transformer.has_draft and self._runner is None:
            raise ValueError("PSSR_NO_DRAFT: quality mode requires a loaded Draft 10L checkpoint")
        if context_embeds is None and self.empty_context_path is None and self._runner is None:
            raise ValueError(
                f"PSSR_NO_CTX: provide context_embeds or load {PSSR_SPEC['empty_context_filename']!r}"
            )

        rgb, alpha, had_batch = _normalize_video_frames(images)
        n_frames, in_h, in_w, _ = (int(x) for x in rgb.shape)
        align = int(PSSR_SPEC["align_multiple"])
        min_dim = int(PSSR_SPEC["min_resolution"])
        max_dim = int(PSSR_SPEC["max_resolution"])

        if target_size is not None:
            out_w_req, out_h_req = int(target_size[0]), int(target_size[1])
            if out_w_req < min_dim or out_w_req > max_dim or out_h_req < min_dim or out_h_req > max_dim:
                raise ValueError(f"target_size {target_size!r} out of range [{min_dim}, {max_dim}]")
            out_w, out_h = _align_up(out_w_req, align), _align_up(out_h_req, align)
        else:
            fscale = _validate_range(scale, "scale", 1.0, 2.0)
            if not any(abs(fscale - allowed) < 1e-6 for allowed in (1.0, 1.5, 2.0)):
                raise ValueError(f"scale must be one of (1.0, 1.5, 2.0), got {scale!r}")
            out_w = max(min_dim, min(max_dim, _align_up(int(round(in_w * fscale)), align)))
            out_h = max(min_dim, min(max_dim, _align_up(int(round(in_h * fscale)), align)))

        windows = plan_pssr_temporal_windows(n_frames, window_frames, window_overlap)
        eff_par = normalize_pssr_parallel_payload(parallel, devices=devices, sm_probe=_sm_probe) or self.parallel
        total_steps = int(PSSR_SPEC["fast_total_steps"]) if mode == "fast" else int(PSSR_SPEC["quality_total_steps"])
        nominal_times = (
            [int(PSSR_SPEC["base_nominal_time"])]
            if total_steps == int(PSSR_SPEC["fast_total_steps"])
            else [int(PSSR_SPEC["base_nominal_time"])]
            + [int(nt) for nt in PSSR_SPEC["draft_nominal_times"]]
        )
        flow_sigmas = lookup_pssr_flow_sigmas(nominal_times, float(PSSR_SPEC["flow_shift"]))

        spec = {
            "mode": mode,
            "total_steps": total_steps,
            "flow_sigmas": flow_sigmas,
            "out_h": out_h,
            "out_w": out_w,
            "tile_size": int(tile_size),
            "tile_overlap": int(tile_overlap),
            "windows": windows,
            "ctx_keys": [make_pssr_chunk_ctx_key(0, wi) for wi in range(len(windows))],
            "color_match": color_match,
            "detail_restore": d_restore,
            "static_stabilize": s_stab,
            "single_pass_decode": bool(single_pass_decode),
            "parallel": eff_par,
        }

        try:
            if self._runner is not None:
                out_rgb = self._runner(rgb=rgb, spec=spec, context_embeds=context_embeds)
            else:
                dev_id = int(eff_par["devices"][0]) if eff_par else 0
                if self._lib is None:
                    self._lib, load_exc = _loader.try_load_lib(device_id=dev_id)
                    err = load_exc or self._lib_load_error
                    if self._lib is None:
                        detail = f" ({err})" if err is not None else ""
                        raise RuntimeError(
                            f"QuantFunc Engine (>= 0.0.28) native handle is required for PSSR inference{detail}"
                        ) from err
                assert_pssr_engine_version(self._lib)
                if self.transformer._handle is None or self.transformer._handle.xfm is None:
                    raise RuntimeError(
                        "QuantFunc Engine (>= 0.0.28) native transformer handle is required for PSSR inference"
                    )
                if self.vae_path is None:
                    raise RuntimeError("PSSR native execution requires vae_path (Wan 2.1 causal video VAE .safetensors)")
                if not (_loader.has_native_vae_api(self._lib) and _loader.has_native_vae_encode_api(self._lib)):
                    raise RuntimeError("Loaded QuantFunc Engine lacks qf_vae_* / qf_vae_encode* C-API symbols")

                work_rgb = rgb.contiguous()
                if work_rgb.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    work_rgb = work_rgb.float()
                requires_dev = isinstance(self._lib, ctypes.CDLL) or bool(
                    getattr(self._lib, "_qf_requires_device_ptrs", False)
                )
                if work_rgb.device.type == "cuda":
                    step_device = work_rgb.device
                elif requires_dev:
                    if not torch.cuda.is_available():
                        raise RuntimeError(
                            "QuantFunc Engine (>= 0.0.28) PSSR execution requires CUDA device pointers, "
                            "but CUDA is unavailable"
                        )
                    step_device = torch.device("cuda", dev_id)
                else:
                    step_device = work_rgb.device
                eff_dev_id = (
                    step_device.index
                    if step_device.type == "cuda" and step_device.index is not None
                    else dev_id
                )
                dt_map = {
                    torch.float32: _capi.QF_DTYPE_FP32,
                    torch.float16: _capi.QF_DTYPE_FP16,
                    torch.bfloat16: _capi.QF_DTYPE_BF16,
                }
                work_dtype = _loader.resolve_native_compute_dtype(
                    self._lib,
                    device=step_device,
                    device_id=eff_dev_id,
                    sm_probe=(_sm_probe if _sm_probe is not None else self._sm_probe),
                    torch_mod=torch,
                )
                qf_dt = dt_map[work_dtype]

                def _run_post(
                    op_mode: int,
                    src_a: torch.Tensor,
                    dst: torch.Tensor,
                    src_b: torch.Tensor | None = None,
                    opts: Mapping[str, Any] | None = None,
                ) -> None:
                    pp = _capi.QFEnhanceVsrPostprocessParams()
                    ctypes.memset(ctypes.byref(pp), 0, ctypes.sizeof(pp))
                    pp.struct_size = ctypes.sizeof(_capi.QFEnhanceVsrPostprocessParams)
                    pp.op_mode = int(op_mode)
                    fl = 0
                    if not src_a.is_cuda:
                        fl |= QF_VSR_POST_FLAG_INPUT_IS_HOST
                    if not dst.is_cuda:
                        fl |= QF_VSR_POST_FLAG_OUTPUT_IS_HOST
                    pp.flags = fl
                    pp.device_id = int(eff_dev_id)
                    pp.xfm_ctx = self.transformer._native_xfm
                    pp_stream_ptr = _cuda_stream_ptr(src_a)
                    if pp_stream_ptr and hasattr(pp, "producer_stream"):
                        pp.producer_stream = pp_stream_ptr
                    pp.src_a = int(src_a.data_ptr())
                    pp.src_a_bytes = int(src_a.numel() * src_a.element_size())
                    if src_b is not None:
                        pp.src_b = int(src_b.data_ptr())
                        pp.src_b_bytes = int(src_b.numel() * src_b.element_size())
                        pp.dims_b = (ctypes.c_int32 * 5)(*(int(d) for d in src_b.shape))
                    else:
                        pp.dims_b = (ctypes.c_int32 * 5)(*(int(d) for d in dst.shape))
                    pp.dst = int(dst.data_ptr())
                    pp.dst_capacity = int(dst.numel() * dst.element_size())
                    pp.dims_a = (ctypes.c_int32 * 5)(*(int(d) for d in src_a.shape))
                    pp.dtype = int(dt_map[src_a.dtype])
                    opts_b = json.dumps(dict(opts), sort_keys=True).encode("utf-8") if opts else None
                    pp._opts = opts_b
                    pp.options_json = opts_b
                    st_p = int(self._lib.qf_enhance_vsr_postprocess(ctypes.byref(pp)))
                    if st_p != _capi.QF_OK:
                        raise RuntimeError(
                            f"qf_enhance_vsr_postprocess (op={op_mode}) failed with status {st_p}"
                            f"{_loader.last_error_detail(self._lib)}"
                        )

                plan_p = self._lib.qf_default_upscale_tile_plan_params()
                plan_p.struct_size = ctypes.sizeof(_capi.QFUpscaleTilePlanParams)
                plan_p.full_height = int(in_h)
                plan_p.full_width = int(in_w)
                plan_p.num_frames = int(n_frames)
                plan_p.target_full_height = int(out_h)
                plan_p.target_full_width = int(out_w)
                plan_p.align_multiple = align
                plan_p.tile_h = int(tile_size)
                plan_p.tile_w = int(tile_size)
                plan_p.overlap_h = int(tile_overlap)
                plan_p.overlap_w = int(tile_overlap)
                plan_p.bytes_per_out_px = _AUTO_BYTES_PER_OUT_PX
                n_tiles_c = ctypes.c_int32(0)
                eff_th_c = ctypes.c_int32(0)
                eff_tw_c = ctypes.c_int32(0)
                plan_p.out_num_tiles = ctypes.pointer(n_tiles_c)
                plan_p.out_eff_tile_h = ctypes.pointer(eff_th_c)
                plan_p.out_eff_tile_w = ctypes.pointer(eff_tw_c)
                sync_native_auth_config(self._lib, self._auth, device_id=eff_dev_id)
                st_plan = int(self._lib.qf_upscale_plan_tiles(ctypes.byref(plan_p)))
                if st_plan != _capi.QF_OK:
                    _errors.raise_for_status(
                        st_plan,
                        context="qf_upscale_plan_tiles",
                        detail=_loader.last_err(self._lib),
                    )
                if n_tiles_c.value <= 0:
                    raise RuntimeError(
                        f"qf_upscale_plan_tiles returned invalid tile count {n_tiles_c.value}"
                    )

                ctx_t = (
                    context_embeds.to(device=step_device, dtype=work_dtype).contiguous()
                    if context_embeds is not None
                    else _load_pssr_context_tensor(
                        str(self.empty_context_path), dtype=work_dtype, device=step_device
                    )
                )
                t_scale = int(PSSR_SPEC["temporal_scale"])
                s_scale = int(PSSR_SPEC["spatial_scale"])
                need_fft = mode == "quality" and d_restore > 0.0
                stab_opts = {
                    "strength": s_stab,
                    "thresh_lo": float(PSSR_SPEC["static_thresh_lo"]),
                    "thresh_hi": float(PSSR_SPEC["static_thresh_hi"]),
                    "radius": int(PSSR_SPEC["static_radius"]),
                    "keep_first": True,
                }
                sync_native_auth_config(self._lib, self._auth, device_id=eff_dev_id)
                vae_h = _handle.NativeVaeHandle.create(
                    self._lib,
                    weights_path=self.vae_path,
                    device_id=eff_dev_id,
                    config_json={
                        "vae_arch": str(PSSR_SPEC["vae_arch"]),
                        "latents_mean": [float(v) for v in PSSR_SPEC["vae_latents_mean"]],
                        "latents_std": [float(v) for v in PSSR_SPEC["vae_latents_std"]],
                    },
                )
                try:
                    def _stabilize_latent(lat_t: torch.Tensor, ref_lq: torch.Tensor) -> torch.Tensor:
                        stab_t = torch.empty_like(lat_t)
                        _run_post(
                            QF_VSR_POST_OP_STATIC_LATENT_STABILIZE,
                            lat_t,
                            stab_t,
                            src_b=ref_lq,
                            opts=stab_opts,
                        )
                        return stab_t

                    def _decode_latent_f32(lat_t: torch.Tensor, f_keep: int, f_pad_win: int) -> torch.Tensor:
                        dp = vae_h.new_decode_params()
                        dp.latent_in = int(lat_t.data_ptr())
                        dp.dims = (ctypes.c_int32 * 5)(*(int(d) for d in lat_t.shape))
                        dp.latent_dtype = int(qf_dt)
                        dp.out_dtype = int(qf_dt)
                        dp.out_layout = _capi.QF_VAE_LAYOUT_BCTHW
                        dp.color_space = _capi.QF_VAE_COLOR_RGB_01
                        dp_flags = int(_capi.QF_VAE_FLAG_APPLY_LATENT_DENORM)
                        if not lat_t.is_cuda:
                            dp_flags |= _capi.QF_VAE_FLAG_LATENT_IS_HOST
                            dp_flags |= _capi.QF_VAE_FLAG_OUTPUT_IS_HOST
                        dp.flags = dp_flags
                        dec_stream_ptr = _cuda_stream_ptr(lat_t)
                        if dec_stream_ptr and hasattr(dp, "producer_stream"):
                            dp.producer_stream = dec_stream_ptr
                        dec_dims, _ = vae_h.query_output_shape(dp)
                        out_dec_shape = (
                            dec_dims if all(d > 0 for d in dec_dims) else (1, 3, f_pad_win, out_h, out_w)
                        )
                        dec_bcthw = torch.empty(out_dec_shape, dtype=work_dtype, device=step_device)
                        dp.pixels_out = int(dec_bcthw.data_ptr())
                        dp.pixels_out_capacity = int(dec_bcthw.numel() * dec_bcthw.element_size())
                        vae_h.decode(dp)
                        dec_f32 = dec_bcthw if dec_bcthw.dtype == torch.float32 else dec_bcthw.float()
                        return dec_f32[:, :, :f_keep].contiguous()

                    def _stitch_window_f32(
                        accum: torch.Tensor,
                        win_f32: torch.Tensor,
                        w_start: int,
                        w_overlap: int,
                        w_skip: int,
                    ) -> None:
                        w_cnt = int(win_f32.shape[2])
                        if w_overlap > 0:
                            prev_sr = accum[:, :, w_start : w_start + w_overlap].contiguous()
                            cur_ov = win_f32[:, :, :w_overlap].contiguous()
                            blended_ov = torch.empty_like(prev_sr)
                            _run_post(
                                QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE,
                                prev_sr,
                                blended_ov,
                                src_b=cur_ov,
                                opts={
                                    "skip_leading": int(w_skip),
                                    "color_match": bool(color_match == "temporal_affine"),
                                },
                            )
                            accum[:, :, w_start : w_start + w_overlap] = blended_ov
                        if w_overlap < w_cnt:
                            tail = win_f32[:, :, w_overlap:]
                            if w_overlap > 0 and color_match == "temporal_affine":
                                gain, bias = _solve_temporal_color_affine(prev_sr, cur_ov, w_skip)
                                tail = gain * tail + bias
                            accum[:, :, w_start + w_overlap : w_start + w_cnt] = tail

                    draft_out = torch.empty((1, 3, n_frames, out_h, out_w), dtype=torch.float32, device=step_device)
                    base_out = torch.empty_like(draft_out) if need_fft else None

                    for wi, win in enumerate(windows):
                        w_start = int(win["start"])
                        w_count = int(win["count"])
                        w_overlap = int(win["overlap_prev"])
                        w_skip = int(win["skip_leading"])

                        win_rgb = work_rgb[w_start : w_start + w_count]
                        f_pad = _pad_pssr_window_count(w_count, t_scale)
                        if f_pad > w_count:
                            pad_tail = win_rgb[-1:].expand(f_pad - w_count, -1, -1, -1)
                            win_rgb_pad = torch.cat([win_rgb, pad_tail], dim=0).contiguous()
                        else:
                            win_rgb_pad = win_rgb.contiguous()

                        in_bcthw_f32 = (
                            win_rgb_pad.to(device=step_device, dtype=torch.float32)
                            .permute(3, 0, 1, 2)
                            .unsqueeze(0)
                            .contiguous()
                        )
                        resized_f32 = torch.empty((1, 3, f_pad, out_h, out_w), dtype=torch.float32, device=step_device)
                        _run_post(
                            QF_VSR_POST_OP_LANCZOS4_RESIZE,
                            in_bcthw_f32,
                            resized_f32,
                            opts={"clamp_unit": True},
                        )
                        enc_bcthw = resized_f32.to(dtype=work_dtype).contiguous()

                        ep = vae_h.new_encode_params()
                        ep.pixels_in = int(enc_bcthw.data_ptr())
                        ep.dims = (ctypes.c_int32 * 5)(1, 3, f_pad, out_h, out_w)
                        ep.pixels_dtype = int(qf_dt)
                        ep.out_dtype = int(qf_dt)
                        ep.in_layout = _capi.QF_VAE_LAYOUT_BCTHW
                        ep.color_space = _capi.QF_VAE_COLOR_RGB_01
                        ep_flags = int(_capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM)
                        if not enc_bcthw.is_cuda:
                            ep_flags |= _capi.QF_VAE_ENC_FLAG_PIXELS_IS_HOST
                            ep_flags |= _capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
                        ep.flags = ep_flags
                        enc_stream_ptr = _cuda_stream_ptr(enc_bcthw)
                        if enc_stream_ptr and hasattr(ep, "producer_stream"):
                            ep.producer_stream = enc_stream_ptr
                        enc_dims, _ = vae_h.query_encode_output_shape(ep)
                        lat_shape = enc_dims if all(d > 0 for d in enc_dims) else (
                            1,
                            int(PSSR_SPEC["out_dim"]),
                            max(1, (f_pad - 1) // t_scale + 1),
                            out_h // s_scale,
                            out_w // s_scale,
                        )
                        lq_lat = torch.empty(lat_shape, dtype=work_dtype, device=step_device)
                        ep.latent_out = int(lq_lat.data_ptr())
                        ep.latent_out_capacity = int(lq_lat.numel() * lq_lat.element_size())
                        vae_h.encode(ep)

                        cur_lat = lq_lat.clone()
                        base_x0: torch.Tensor | None = None
                        ctx_key = make_pssr_chunk_ctx_key(0, wi)
                        for step_i in range(total_steps):
                            concat_in = torch.cat([cur_lat, lq_lat], dim=1).contiguous()
                            fwd_out = self.transformer(
                                concat_in,
                                step_index=step_i,
                                total_steps=total_steps,
                                timestep=nominal_times[step_i],
                                encoder_hidden_states=ctx_t,
                                cfg_context_key=ctx_key,
                                detail_restore=d_restore,
                                return_dict=False,
                            )
                            vel = fwd_out[0] if isinstance(fwd_out, tuple) else fwd_out
                            vel_typed = vel.to(device=cur_lat.device, dtype=cur_lat.dtype)
                            sigma_cur = float(flow_sigmas[step_i])
                            if step_i == 0 and need_fft:
                                base_x0 = (cur_lat - vel_typed * sigma_cur).contiguous()
                            sigma_next = float(flow_sigmas[step_i + 1]) if (step_i + 1) < len(flow_sigmas) else 0.0
                            dt = sigma_cur - sigma_next
                            cur_lat = (cur_lat - vel_typed * dt).contiguous()

                        if s_stab > 0.0:
                            cur_lat = _stabilize_latent(cur_lat, lq_lat)
                            if base_x0 is not None:
                                base_x0 = _stabilize_latent(base_x0, lq_lat)

                        draft_win_f32 = _decode_latent_f32(cur_lat, w_count, f_pad)
                        _stitch_window_f32(draft_out, draft_win_f32, w_start, w_overlap, w_skip)
                        if need_fft and base_x0 is not None and base_out is not None:
                            base_win_f32 = _decode_latent_f32(base_x0, w_count, f_pad)
                            _stitch_window_f32(base_out, base_win_f32, w_start, w_overlap, w_skip)

                    if need_fft and base_out is not None:
                        fused_out = torch.empty_like(draft_out)
                        _run_post(
                            QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE,
                            base_out,
                            fused_out,
                            src_b=draft_out,
                            opts={"alpha": 1.0},
                        )
                        final_bcthw = (
                            (draft_out * (1.0 - d_restore) + fused_out * d_restore)
                            if d_restore < 1.0
                            else fused_out
                        )
                    else:
                        final_bcthw = draft_out

                    out_rgb = (
                        final_bcthw[0, :, :n_frames]
                        .permute(1, 2, 3, 0)
                        .to(device=rgb.device, dtype=torch.float32)
                        .contiguous()
                    )
                finally:
                    vae_h.destroy()
        finally:
            self.transformer.end_session()

        if alpha is not None:
            a_nchw = alpha.permute(0, 3, 1, 2).contiguous().float()
            out_alpha = (
                torch.nn.functional.interpolate(a_nchw, size=(out_h, out_w), mode="bilinear", align_corners=False)
                .permute(0, 2, 3, 1)
                .contiguous()
                .clamp(0.0, 1.0)
                .to(dtype=out_rgb.dtype)
            )
            out_frames = torch.cat([out_rgb, out_alpha], dim=-1)
        else:
            out_frames = out_rgb

        if had_batch:
            out_frames = out_frames.unsqueeze(0)

        out_audio = dict(audio) if isinstance(audio, Mapping) else audio
        return SimpleNamespace(frames=out_frames, images=out_frames, audio=out_audio, spec=spec)

    def close(self) -> None:
        self.transformer.close()


def load_pssr_pipeline(
    base_model_path: str | os.PathLike[str],
    *,
    draft_model_path: str | os.PathLike[str] | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    empty_context_path: str | os.PathLike[str] | None = None,
    attention_backend: str = "auto",
    offload_mode: str = "auto",
    pinned_memory: bool = False,
    vram_budget_mb: int = 0,
    parallel: Mapping[str, Any] | None = None,
    devices: Sequence[int] | None = None,
    license_path: str | os.PathLike[str] | None = None,
    auth: AuthConfig | None = None,
    _runner: Callable[..., torch.Tensor] | None = None,
    _lib: Any = None,
    _sm_probe: Callable[[int], int | None] | None = None,
) -> QuantFuncPSSRPipeline:
    """Load QuantFunc PSSR Base + optional Draft pipeline."""
    transformer = QuantFuncPSSRTransformer3DModel.from_single_file(
        base_model_path,
        draft_model_path=draft_model_path,
        empty_context_path=empty_context_path,
        attention_backend=attention_backend,
        offload_mode=offload_mode,
        pinned_memory=pinned_memory,
        vram_budget_mb=vram_budget_mb,
        parallel=parallel,
        devices=devices,
        license_path=license_path,
        auth=auth,
        _lib=_lib,
        _sm_probe=_sm_probe,
        _auto_load_lib=(_lib is None and _runner is None),
    )
    vae_str = os.fspath(vae_path) if vae_path is not None else None
    return QuantFuncPSSRPipeline(
        transformer=transformer,
        vae_path=vae_str,
        empty_context_path=transformer._empty_context_path,
        parallel=transformer._parallel,
        auth=auth,
        _runner=_runner,
        _lib=_lib,
        _sm_probe=_sm_probe,
    )
