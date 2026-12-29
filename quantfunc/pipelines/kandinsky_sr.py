"""L4 high-level QuantFunc Kandinsky ImageSR 2.0 (4B / Flash 2B) and Video SR 2.0 pipelines.

Obeys strict 5-layer SDK architecture:
  - Zero top-level optional-dependency imports (``numpy``, ``PIL``, ``av``, ``safetensors``,
    ``diffusers``, ``torch`` are imported lazily only when needed).
  - Zero ``ctypes``, zero ``._lib``, and zero ``nn.Module`` subclasses (Arm L-PIPE-NO-LIB).
  - Zero hardcoded geometry integer literals in arithmetic expressions (all spatial/temporal/channel
    geometry is read from bundled presets).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from quantfunc.core.memory import validate_unload_mode
from quantfunc.models import kandinsky_sr as _mksr
from quantfunc.models import vsr as _mvsr
from quantfunc.pipelines import vsr as _pvsr

logger = logging.getLogger(__name__)

VALID_IMAGESR_COLOR_MODES: tuple[str, ...] = ("auto", "wavelet", "none", "lab", "oklab", "adain")
VALID_VSR_STITCH_MODES: tuple[str, ...] = ("pixels", "latent")
VALID_VSR_TARGET_RESOLUTIONS: tuple[str, ...] = ("none", "hd", "fullhd", "2k", "4k")
_TIMESTEP_SNAP_TOL: float = 1e-6


def _prefer_cpu_device(a: Any, b: Any) -> Any:
    """Return CPU if either tensor fell back to CPU; otherwise keep ``a.device``."""
    if getattr(a.device, "type", None) == "cpu":
        return a.device
    if getattr(b.device, "type", None) == "cpu":
        return b.device
    return a.device


def _align_to_device(t: Any, device: Any) -> Any:
    return t if t.device == device else t.to(device=device)


def _align_pair_for_cpu_fallback(a: Any, b: Any) -> tuple[Any, Any]:
    """Align a pair onto CPU when either tensor fell back from CUDA (never pushes CPU back to CUDA)."""
    if a.device == b.device:
        return a, b
    a_cpu = getattr(a.device, "type", None) == "cpu"
    b_cpu = getattr(b.device, "type", None) == "cpu"
    if a_cpu and not b_cpu:
        return a, b.to(device=a.device)
    if b_cpu and not a_cpu:
        return a.to(device=b.device), b
    return a, b


def _align_accum_for_cpu_fallback(acc: Any, wts: Any, win: Any, rhs: Any) -> tuple[Any, Any, Any, Any]:
    """Align accumulator, weight map, blend window, and tile result to CPU if any fell back."""
    target = _prefer_cpu_device(acc, rhs)
    if getattr(target, "type", None) == "cpu" and (
        acc.device != target or wts.device != target or win.device != target or rhs.device != target
    ):
        return (
            _align_to_device(acc, target),
            _align_to_device(wts, target),
            _align_to_device(win, target),
            _align_to_device(rhs, target),
        )
    return acc, wts, win, rhs


# ── Shared Pure-Math Helpers (Zero Hardcoded Geometry Literals in BinOp) ────


def resolve_imagesr_timestep(
    vcfg: Mapping[str, Any],
    upscale_factor: int,
    *,
    creativity: int | None = None,
    one_step_t: float | None = None,
) -> float:
    """Resolve and validate the calibrated ImageSR 2.0 1-step Flow timestep."""
    if isinstance(upscale_factor, bool) or not isinstance(upscale_factor, int) or upscale_factor not in (1, 2, 4):
        raise ValueError(f"upscale_factor must be one of (1, 2, 4), got {upscale_factor!r}")
    if creativity is not None and one_step_t is not None:
        raise ValueError("creativity and one_step_t are mutually exclusive; pass at most one")

    baked = tuple(float(t) for t in vcfg["baked_timesteps"])
    table = vcfg["creativity_timesteps"]

    if creativity is not None:
        if isinstance(creativity, bool) or not isinstance(creativity, int) or not (0 <= creativity <= 8):
            raise ValueError(f"creativity must be an integer in [0, 8], got {creativity!r}")
        row = table[str(upscale_factor)]
        timestep = float(row[creativity])
    elif one_step_t is not None:
        if isinstance(one_step_t, bool) or not isinstance(one_step_t, int | float):
            raise ValueError(f"one_step_t must be a finite float in (0, 1), got {one_step_t!r}")
        cand = float(one_step_t)
        if not math.isfinite(cand) or not (0.0 < cand < 1.0):
            raise ValueError(f"one_step_t must lie in (0, 1), got {one_step_t!r}")
        cand_dec = Decimal(str(cand))
        tol_dec = Decimal(str(_TIMESTEP_SNAP_TOL))
        nearest = min(baked, key=lambda v: abs(cand_dec - Decimal(str(v))))
        if abs(cand_dec - Decimal(str(nearest))) > tol_dec:
            raise ValueError(
                f"one_step_t={cand} is outside tolerance {_TIMESTEP_SNAP_TOL} of calibrated timesteps {list(baked)}"
            )
        timestep = nearest
    else:
        default_c = int(vcfg["default_creativity"])
        timestep = float(table[str(upscale_factor)][default_c])

    return timestep


def degrade_lq_latent(
    lq_latent: Any,
    noise: Any,
    *,
    noise_scale: float = 0.7,
    noise_type: str = "ddpm",
) -> Any:
    """Apply Kandinsky VSR variance-preserving DDPM (or linear) degradation to scaled LQ latents."""
    s = _mvsr.validate_finite_range(noise_scale, "noise_scale", 0.0, 1.0)
    if noise_type == "ddpm":
        return math.sqrt(max(0.0, 1.0 - s * s)) * lq_latent.float() + s * noise.float()
    if noise_type == "linear":
        return (1.0 - s) * lq_latent.float() + s * noise.float()
    raise ValueError(f"Unsupported noise_type {noise_type!r}; expected 'ddpm' or 'linear'")


def _require_positive_f32(val: float, name: str) -> float:
    f64 = float(val)
    if not math.isfinite(f64) or f64 <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {val!r}")
    try:
        f32 = struct.unpack("<f", struct.pack("<f", f64))[0]
    except OverflowError as exc:
        raise ValueError(f"{name}={val!r} overflows float32") from exc
    if not math.isfinite(f32) or f32 <= 0.0:
        raise ValueError(f"{name}={val!r} is not representable as a positive finite float32 (got {f32!r})")
    return f64


def shift_timesteps(t: Any, shift: float) -> Any:
    """Map raw flow-matching time to shifted DiT time (cancellation-free & FP32-underflow-safe)."""
    if isinstance(shift, bool) or not isinstance(shift, int | float):
        raise ValueError(f"shift must be a positive finite float, got {shift!r}")
    s = _require_positive_f32(float(shift), "shift")
    out = (s * t) / ((1.0 - t) + s * t)
    if hasattr(out, "isfinite"):
        if not bool(out.isfinite().all().item()):
            raise ValueError(f"Non-finite shifted timesteps produced for shift={s!r}")
        if hasattr(t, "isfinite"):
            if bool(((t > 0) & (out <= 0)).any().item()):
                raise ValueError(f"Positive timestep underflowed to 0 in float32 for shift={s!r}")
    elif isinstance(out, int | float):
        out_f = float(out)
        if not math.isfinite(out_f):
            raise ValueError(f"Non-finite shifted timestep produced for t={t!r}, shift={s!r}")
        if isinstance(t, int | float) and not isinstance(t, bool) and float(t) > 0.0:
            _require_positive_f32(out_f, "shifted_sigma")
    return out


class DXPolicy:
    """Network-free DX policy over one π-Flow segment (aligned with official MIT Kandinsky 6)."""

    def __init__(
        self,
        denoising_output: Any,
        x_t_src: Any,
        sigma_t_src: Any,
        segment_size: float | Any = 1.0,
        shift: float = 5.0,
        mode: str = "grid",
        eps: float = 1e-6,
    ) -> None:
        if mode not in ("grid", "polynomial"):
            raise ValueError(f"Unknown DXPolicy mode: {mode!r}")
        self.mode = mode
        if isinstance(shift, bool) or not isinstance(shift, int | float):
            raise ValueError(f"DXPolicy shift must be a positive finite float, got {shift!r}")
        if isinstance(eps, bool) or not isinstance(eps, int | float):
            raise ValueError(f"DXPolicy eps must be a positive finite float, got {eps!r}")
        self.shift = _require_positive_f32(float(shift), "DXPolicy.shift")
        self.eps = _require_positive_f32(float(eps), "DXPolicy.eps")
        self.ndim = int(x_t_src.dim())
        self.x_t_src = x_t_src

        self.sigma_t_src = sigma_t_src.reshape(
            *sigma_t_src.size(), *((self.ndim - sigma_t_src.dim()) * [1])
        )
        self.raw_t_src = self._unwarp_t(self.sigma_t_src)
        seg = segment_size
        if hasattr(seg, "dim") and seg.dim() < self.raw_t_src.dim():
            seg = seg.reshape(*seg.size(), *((self.raw_t_src.dim() - seg.dim()) * [1]))
        self.raw_t_dst = (self.raw_t_src - seg).clamp(min=0)
        self.segment_size = (self.raw_t_src - self.raw_t_dst).clamp(min=self.eps)
        self.denoising_output_x_0 = x_t_src.unsqueeze(1) - self.sigma_t_src.unsqueeze(1) * denoising_output

    def _unwarp_t(self, sigma_t: Any) -> Any:
        return sigma_t / (self.shift * (1.0 - sigma_t) + sigma_t)

    @staticmethod
    def _interpolate(x: Any, t: Any, torch_mod: Any) -> Any:
        n = int(x.size(1))
        if n < 2:
            return x.squeeze(1)
        t_scaled = t.clamp(min=0.0, max=1.0) * float(n - 1)
        t0 = t_scaled.floor().to(torch_mod.long).clamp(min=0, max=n - 2)
        t1 = t0 + 1
        idx = torch_mod.stack([t0, t1], dim=1)
        vals = torch_mod.gather(x, dim=1, index=idx.expand(-1, -1, *x.shape[2:]))
        return (t1 - t_scaled) * vals[:, 0] + (t_scaled - t0) * vals[:, 1]

    def pi(self, x_t: Any, sigma_t: Any, *, torch_mod: Any = None) -> Any:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        sig = sigma_t.reshape(*sigma_t.size(), *((self.ndim - sigma_t.dim()) * [1]))
        raw_t = self._unwarp_t(sig)
        if self.mode == "grid":
            x_0 = self._interpolate(
                self.denoising_output_x_0,
                (raw_t - self.raw_t_dst) / self.segment_size,
                torch_mod,
            )
        else:
            p_order = int(self.denoising_output_x_0.size(1))
            diff_t = self.raw_t_src - raw_t
            basis = torch_mod.stack([diff_t**i for i in range(p_order)], dim=1)
            x_0 = torch_mod.sum(basis * self.denoising_output_x_0, dim=1)
        return (x_t - x_0) / sig.clamp(min=self.eps)


def policy_rollout_fm(
    x_t_start: Any,
    sigma_t_start: Any,
    raw_t_start: Any,
    raw_t_end: Any,
    total_substeps: int,
    policy: DXPolicy,
    *,
    torch_mod: Any = None,
) -> tuple[Any, Any, int]:
    """Integrate ``policy.pi`` over one π-Flow segment, returning ``(x_end, sigma_end, n_substeps)``."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    num_batches = int(x_t_start.size(0))
    ndim = int(x_t_start.dim())
    shape = (num_batches, *((ndim - 1) * [1]))
    r_start = raw_t_start.reshape(shape)
    r_end = raw_t_end.reshape(shape)
    sigma_t = sigma_t_start.reshape(shape)

    delta_raw_t = r_start - r_end
    num_substeps = (delta_raw_t * int(total_substeps)).round().to(torch_mod.long).clamp(min=1)
    substep_size = delta_raw_t / num_substeps
    max_sub = int(num_substeps.max().item())

    raw_t = r_start
    x_t = x_t_start
    for substep_id in range(max_sub):
        vel = policy.pi(x_t, sigma_t, torch_mod=torch_mod)
        raw_t_minus = (raw_t - substep_size).clamp(min=0.0)
        sigma_t_minus = shift_timesteps(raw_t_minus, policy.shift)
        x_t_minus = x_t + vel * (sigma_t_minus - sigma_t)

        active = num_substeps > substep_id
        x_t = torch_mod.where(active, x_t_minus, x_t)
        sigma_t = torch_mod.where(active, sigma_t_minus, sigma_t)
        raw_t = torch_mod.where(active, raw_t_minus, raw_t)

    return x_t, sigma_t, max_sub


class PiflowScheduler:
    """Pure-PyTorch π-Flow scheduler matching official Kandinsky 6.0 VSR 2.0 (85 + 43 substeps)."""

    def __init__(
        self,
        *,
        shift: float = 5.0,
        n_grid: int = 10,
        eps: float = 1e-6,
        final_step_size_scale: float = 0.5,
        num_policy_substeps: int = 128,
    ) -> None:
        if isinstance(n_grid, bool) or not isinstance(n_grid, int) or n_grid < 2:
            raise ValueError(f"PiflowScheduler requires n_grid >= 2, got {n_grid!r}")
        self.shift = _require_positive_f32(
            _mvsr.validate_finite_range(shift, "shift", 0.0, 1000.0, strict_lo=True),
            "PiflowScheduler.shift",
        )
        self.n_grid = int(n_grid)
        self.eps = _require_positive_f32(
            _mvsr.validate_finite_range(eps, "eps", 0.0, 1.0, strict_lo=True),
            "PiflowScheduler.eps",
        )
        self.final_step_size_scale = _mvsr.validate_finite_range(
            final_step_size_scale, "final_step_size_scale", 0.0, 1.0, strict_lo=True
        )
        if isinstance(num_policy_substeps, bool) or not isinstance(num_policy_substeps, int) or num_policy_substeps < 1:
            raise ValueError(f"num_policy_substeps must be >= 1, got {num_policy_substeps!r}")
        self.num_policy_substeps = int(num_policy_substeps)
        self.raw_timesteps: list[float] = []
        self.segments: list[float] = []
        self.sigmas: list[float] = []
        self.last_substep_counts: list[int] = []

    def set_timesteps(self, num_inference_steps: int) -> list[float]:
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int) or num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps!r}")
        one_minus_final = 1.0 - self.final_step_size_scale
        base_seg = 1.0 / (float(num_inference_steps) - one_minus_final)
        self.segments = [base_seg] * (num_inference_steps - 1) + [base_seg * self.final_step_size_scale]
        raw_t = 1.0
        raws: list[float] = []
        for seg in self.segments:
            raws.append(raw_t)
            raw_t = max(raw_t - seg, self.eps)
        self.raw_timesteps = raws
        self.sigmas = [float(shift_timesteps(r, self.shift)) for r in raws] + [0.0]
        self.last_substep_counts = []
        return list(self.sigmas[:-1])

    def step(
        self,
        model_output_bcthw: Any,
        step_index: int,
        sample_bcthw: Any,
        *,
        torch_mod: Any = None,
    ) -> Any:
        """Advance one π-Flow step given ``[1, n_grid * C, T, H, W]`` (channel order ``grid*C+c``)."""
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        b, out_c, t_lat, h_lat, w_lat = (int(d) for d in model_output_bcthw.shape)
        c_lat = int(sample_bcthw.shape[1])
        if out_c != self.n_grid * c_lat:
            raise ValueError(
                f"Piflow model output channels mismatch: expected {self.n_grid * c_lat}, got {out_c}"
            )
        model_output_bcthw, sample_bcthw = _align_pair_for_cpu_fallback(model_output_bcthw, sample_bcthw)
        grid_out = model_output_bcthw.float().reshape(b, self.n_grid, c_lat, t_lat, h_lat, w_lat)
        raw_src = self.raw_timesteps[step_index]
        seg = self.segments[step_index]
        raw_dst = max(raw_src - seg, self.eps)
        sigma_src = _require_positive_f32(float(self.sigmas[step_index]), "PiflowScheduler.sigma_src")

        dev = sample_bcthw.device
        sigma_t = torch_mod.full((b,), sigma_src, device=dev, dtype=torch_mod.float32)
        seg_t = torch_mod.full((b,), seg, device=dev, dtype=torch_mod.float32)
        raw_src_t = torch_mod.full((b,), raw_src, device=dev, dtype=torch_mod.float32)
        raw_dst_t = torch_mod.full((b,), raw_dst, device=dev, dtype=torch_mod.float32)
        policy = DXPolicy(
            grid_out,
            sample_bcthw.float(),
            sigma_t,
            seg_t,
            shift=self.shift,
            mode="grid",
            eps=self.eps,
        )
        updated, _, n_sub = policy_rollout_fm(
            sample_bcthw.float(),
            sigma_t,
            raw_src_t,
            raw_dst_t,
            self.num_policy_substeps,
            policy,
            torch_mod=torch_mod,
        )
        self.last_substep_counts.append(n_sub)
        return updated


def parse_vsr_scale(scale: Any) -> tuple[int, Fraction, float]:
    """Parse VSR scale into ``(tiling_scale, exact_scale_fraction, pre_upscale_factor)``."""
    if isinstance(scale, bool):
        raise ValueError(f"VSR scale must be 2, 2.25, or 4 (or '2x'/'2.25x'/'4x'), got {scale!r}")
    if isinstance(scale, str):
        norm = scale.strip().lower()
        if norm == "2x":
            return 2, Fraction(2, 1), 1.0
        if norm == "2.25x":
            return 2, Fraction(9, 4), 1.125
        if norm == "4x":
            return 4, Fraction(4, 1), 1.0
        raise ValueError(f"Unsupported VSR scale {scale!r}; expected '2x', '2.25x', or '4x'")
    if isinstance(scale, int | float | Fraction):
        sf = float(scale)
        if not math.isfinite(sf):
            raise ValueError(f"VSR scale must be finite, got {scale!r}")
        if abs(sf - 2.0) < 1e-9:
            return 2, Fraction(2, 1), 1.0
        if abs(sf - 2.25) < 1e-9:
            return 2, Fraction(9, 4), 1.125
        if abs(sf - 4.0) < 1e-9:
            return 4, Fraction(4, 1), 1.0
    raise ValueError(f"Unsupported VSR scale {scale!r}; expected 2, 2.25, or 4")


def resolve_vsr_target_size(
    in_h: int,
    in_w: int,
    scale_frac: Fraction,
    target_resolution: str | None,
    vcfg: Mapping[str, Any],
) -> tuple[int, int]:
    """Compute exact even target ``(exact_h, exact_w)`` FIRST, then apply ``target_resolution`` upper cap."""
    tr = "none" if target_resolution is None else str(target_resolution).strip().lower()
    if tr not in VALID_VSR_TARGET_RESOLUTIONS:
        raise ValueError(
            f"target_resolution must be one of {VALID_VSR_TARGET_RESOLUTIONS}, got {target_resolution!r}"
        )
    exact_h = max(2, (int(math.floor(Fraction(in_h) * scale_frac)) // 2) * 2)
    exact_w = max(2, (int(math.floor(Fraction(in_w) * scale_frac)) // 2) * 2)
    if tr == "none":
        return exact_h, exact_w

    target_map = vcfg.get("target_resolutions") or {}
    candidates = target_map.get(tr)
    if not candidates:
        raise ValueError(f"Preset missing target_resolutions entry for {tr!r}")
    aspect = exact_w / float(exact_h)
    cap_h, cap_w = min(
        ((int(c[0]), int(c[1])) for c in candidates),
        key=lambda hw: abs((hw[1] / float(hw[0])) - aspect),
    )
    if exact_h <= cap_h and exact_w <= cap_w:
        return exact_h, exact_w
    ratio = min(cap_h / float(exact_h), cap_w / float(exact_w))
    final_h = min(cap_h, max(2, (int(round(exact_h * ratio)) // 2) * 2))
    final_w = min(cap_w, max(2, (int(round(exact_w * ratio)) // 2) * 2))
    return final_h, final_w


def _to_exact_fps_fraction(frame_rate: int | float | Fraction) -> Fraction:
    if isinstance(frame_rate, bool):
        raise ValueError(f"frame_rate must be a positive finite number, got {frame_rate!r}")
    if isinstance(frame_rate, Fraction):
        if frame_rate <= 0:
            raise ValueError(f"frame_rate must be > 0, got {frame_rate!r}")
        return frame_rate
    if isinstance(frame_rate, int):
        if frame_rate <= 0:
            raise ValueError(f"frame_rate must be > 0, got {frame_rate!r}")
        return Fraction(frame_rate, 1)
    if isinstance(frame_rate, float):
        if not math.isfinite(frame_rate) or frame_rate <= 0.0:
            raise ValueError(f"frame_rate must be finite > 0, got {frame_rate!r}")
        return Fraction(str(frame_rate))
    raise ValueError(f"frame_rate must be int, float, or Fraction, got {type(frame_rate).__name__}")


def compute_effective_output_fps(
    frame_rate: int | float | Fraction,
    target_fps: int | float | Fraction,
) -> Fraction:
    """Pure rational computation of effective output FPS (no shared mutable pipeline state)."""
    src_fps = _to_exact_fps_fraction(frame_rate)
    tgt_fps = _to_exact_fps_fraction(target_fps)
    return src_fps if src_fps <= tgt_fps else tgt_fps


def resample_video_frames_rational(
    frames: Any,
    frame_rate: int | float | Fraction,
    *,
    target_fps: int | float | Fraction = 24,
) -> tuple[Any, Fraction, list[int]]:
    """Resample ``frames`` (RGB or RGBA) down to ``target_fps`` using exact ``Fraction`` arithmetic."""
    src_fps = _to_exact_fps_fraction(frame_rate)
    tgt_fps = _to_exact_fps_fraction(target_fps)
    out_fps = compute_effective_output_fps(src_fps, tgt_fps)
    total = int(frames.shape[0])
    if total < 1:
        raise ValueError(f"Video frames must be non-empty, got shape {tuple(frames.shape)}")
    if src_fps <= tgt_fps:
        return frames, out_fps, list(range(total))
    out_count = max(1, int(Fraction(total) * tgt_fps / src_fps))
    indices = [min(total - 1, int(Fraction(i) * src_fps / tgt_fps)) for i in range(out_count)]
    return frames[indices].contiguous(), out_fps, indices


def _validate_audio_inputs(
    audio: Any | None,
    sample_rate: Any,
    torch_mod: Any,
    *,
    max_channels: int | None = None,
) -> int:
    """Validate audio waveform & sample_rate fail-closed BEFORE GPU video inference."""
    if audio is None:
        return 32000
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"audio sample_rate must be a positive int (not bool), got {sample_rate!r}")
    if not isinstance(audio, torch_mod.Tensor) or not audio.is_floating_point():
        raise ValueError("audio waveform must be a floating-point torch.Tensor")
    if audio.ndim not in (1, 2) or audio.numel() == 0:
        raise ValueError(f"audio waveform must be non-empty 1D [N] or 2D [C, N], got shape {tuple(audio.shape)}")
    if max_channels is not None and audio.ndim == 2:
        n_ch = int(audio.shape[0])
        if n_ch < 1 or n_ch > max_channels:
            raise ValueError(
                f"Default MP4 export supports 1..{max_channels} audio channels, got {n_ch} channels "
                f"(shape {tuple(audio.shape)})"
            )
    if not bool(torch_mod.isfinite(audio).all().item()):
        raise ValueError("audio waveform contains NaN or Inf values")
    return int(sample_rate)


def _validate_and_trim_audio_rational(
    audio: Any | None,
    sample_rate: Any,
    *,
    out_frames_count: int,
    out_fps_frac: Fraction,
    torch_mod: Any,
) -> tuple[Any | None, int]:
    """Strictly validate ``sample_rate`` & finite waveform and trim to exact rational output duration."""
    if audio is None:
        return None, 32000
    eff_sr = _validate_audio_inputs(audio, sample_rate, torch_mod)
    target_samples = max(1, int(round(Fraction(out_frames_count) * Fraction(eff_sr) / out_fps_frac)))
    cur_samples = int(audio.shape[-1])
    if cur_samples > target_samples:
        trimmed = audio[..., :target_samples].contiguous()
    else:
        trimmed = audio.contiguous()
    return trimmed, eff_sr


def _validate_images_bhwc(images: Any, torch_mod: Any, *, name: str = "images") -> tuple[Any, Any | None, bool]:
    """Validate finite non-empty ``[B, H, W, 3|4]`` (or ``[H, W, 3|4]``) BEFORE splitting RGBA alpha."""
    if not isinstance(images, torch_mod.Tensor) or not images.is_floating_point():
        raise ValueError(f"{name} must be a floating-point torch.Tensor")
    squeezed = False
    t = images
    if t.ndim == 3:
        t = t.unsqueeze(0)
        squeezed = True
    if t.ndim != 4:
        raise ValueError(f"{name} must be 3D [H, W, C] or 4D [B, H, W, C], got {tuple(images.shape)}")
    b, h, w, c = (int(d) for d in t.shape)
    if b <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"{name} must have non-empty dimensions, got {tuple(t.shape)}")
    if c not in (3, 4):
        raise ValueError(f"{name} must have 3 (RGB) or 4 (RGBA) channels, got {c}")
    if not bool(torch_mod.isfinite(t).all().item()):
        raise ValueError(f"{name} contains NaN or Inf values")
    rgb = t[..., :3].contiguous()
    alpha = t[..., 3:4].contiguous() if c == 4 else None
    return rgb, alpha, squeezed


def _boundary_aware_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    device: Any,
    torch_mod: Any,
) -> Any:
    wy = 0.5 - 0.5 * torch_mod.cos(
        2.0 * math.pi * torch_mod.arange(height, device=device, dtype=torch_mod.float32) / float(height)
    )
    wx = 0.5 - 0.5 * torch_mod.cos(
        2.0 * math.pi * torch_mod.arange(width, device=device, dtype=torch_mod.float32) / float(width)
    )
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


_FEATHER_MIN_WEIGHT: float = 1e-6


def _tile_axis_overlaps(positions: Sequence[int], tile_len: int) -> list[tuple[int, int]]:
    """Return ``(ov_start, ov_end)`` overlap widths for each tile along one axis."""
    count = len(positions)
    overlaps: list[tuple[int, int]] = []
    for i, pos in enumerate(positions):
        ov_start = 0 if i == 0 else max(0, min(tile_len, (positions[i - 1] + tile_len) - pos))
        ov_end = 0 if i == count - 1 else max(0, min(tile_len, (pos + tile_len) - positions[i + 1]))
        overlaps.append((ov_start, ov_end))
    return overlaps


def _vsr_feather_weights_1d(
    length: int,
    ov_start: int,
    ov_end: int,
    *,
    device: Any,
    torch_mod: Any,
) -> Any:
    """Narrow-band raised-cosine feather weights on one axis (strictly > 0, no in-place mul)."""
    n = int(length)
    if n <= 0:
        raise ValueError(f"feather window length must be > 0, got {length!r}")
    w_start = torch_mod.ones(n, device=device, dtype=torch_mod.float32)
    s = max(0, min(int(ov_start), n))
    if s > 0:
        t_s = (torch_mod.arange(s, device=device, dtype=torch_mod.float32) + 0.5) / float(s)
        w_start[:s] = (0.5 - 0.5 * torch_mod.cos(math.pi * t_s)).clamp(min=_FEATHER_MIN_WEIGHT)
    w_end = torch_mod.ones(n, device=device, dtype=torch_mod.float32)
    e = max(0, min(int(ov_end), n))
    if e > 0:
        t_e = (torch_mod.arange(e, device=device, dtype=torch_mod.float32) + 0.5) / float(e)
        w_end[n - e :] = (0.5 + 0.5 * torch_mod.cos(math.pi * t_e)).clamp(min=_FEATHER_MIN_WEIGHT)
    return (w_start * w_end).clamp(min=_FEATHER_MIN_WEIGHT)


def _vsr_feather_window_2d(
    height: int,
    width: int,
    *,
    ov_top: int = 0,
    ov_bottom: int = 0,
    ov_left: int = 0,
    ov_right: int = 0,
    device: Any,
    torch_mod: Any,
) -> Any:
    """2D narrow-band raised-cosine feather window for Kandinsky VSR stitching."""
    wy = _vsr_feather_weights_1d(height, ov_top, ov_bottom, device=device, torch_mod=torch_mod)
    wx = _vsr_feather_weights_1d(width, ov_left, ov_right, device=device, torch_mod=torch_mod)
    return wy[:, None] * wx[None, :]


def _imagesr_tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def _flash_vae_grid(length: int, side: int, overlap_frac: float, align: int) -> tuple[list[int], int]:
    if length <= side:
        return [0], length
    count = 1 + math.ceil((length - side) / max(1.0, side * (1.0 - overlap_frac)))
    raw_len = math.ceil((length + (count - 1) * side * overlap_frac) / count / align) * align
    tile_len = min(side, raw_len)
    positions = [round(i * (length - tile_len) / (count - 1) / align) * align for i in range(count)]
    return positions, tile_len


def _vsr_tile_positions(length: int, tile: int, min_overlap: float, snap: int) -> list[int]:
    if tile >= length:
        return [0]
    span = (length - tile) // snap
    max_stride = max(1, math.floor(tile * (1.0 - min_overlap) / snap))
    count = math.ceil(span / max_stride) + 1
    return [round(i * span / (count - 1)) * snap for i in range(count)]


def _resize_video_chunked_bhwc(
    frames_bhwc: Any,
    target_h: int,
    target_w: int,
    *,
    mode: str,
    chunk_size: int,
    torch_mod: Any,
) -> Any:
    if int(frames_bhwc.shape[1]) == target_h and int(frames_bhwc.shape[2]) == target_w:
        return frames_bhwc
    n = int(frames_bhwc.shape[0])
    parts: list[Any] = []
    for start in range(0, n, max(1, int(chunk_size))):
        chunk = frames_bhwc[start : start + chunk_size].permute(0, 3, 1, 2).float()
        resized = torch_mod.nn.functional.interpolate(
            chunk,
            size=(target_h, target_w),
            mode=mode,
            align_corners=False,
        )
        parts.append(resized.clamp(0.0, 1.0).permute(0, 2, 3, 1))
    return torch_mod.cat(parts, dim=0).contiguous()


# ── Explicit request_scope Cleanup Mixin ────────────────────────────────────


class _KandinskyRequestScopeMixin:
    """Per-instance ``request_scope`` & ``__call__`` cleanup (never affects sibling pipelines)."""

    transformer: Any
    _request_scope_depth: int

    def _should_unload_on_exit(self, unload_on_exit: bool | None) -> bool:
        if unload_on_exit is not None:
            if not isinstance(unload_on_exit, bool):
                raise ValueError(f"unload_on_exit must be bool or None, got {unload_on_exit!r}")
            return unload_on_exit
        return getattr(self.transformer, "offload_mode", "auto") == "block_offload"

    @contextlib.contextmanager
    def request_scope(
        self,
        *,
        unload_on_exit: bool | None = None,
        unload_mode: str = "offload_to_ram",
    ) -> Iterator[Any]:
        """Scoped execution context that unloads ONLY this instance on outermost exit when enabled.

        Default policy (``unload_on_exit=None``): unloads only when
        ``transformer.offload_mode == "block_offload"`` so ``resident`` instances remain cached.
        Pass ``unload_on_exit=True`` or ``False`` to override explicitly.
        """
        eff_mode = validate_unload_mode(unload_mode)
        should_unload = self._should_unload_on_exit(unload_on_exit)
        self._request_scope_depth = int(getattr(self, "_request_scope_depth", 0)) + 1
        try:
            yield self
        finally:
            self._request_scope_depth = max(0, int(getattr(self, "_request_scope_depth", 1)) - 1)
            if self._request_scope_depth == 0 and should_unload:
                self.unload_vram(mode=eff_mode)

    def resident_vram_bytes(self) -> int:
        return int(self.transformer.resident_vram_bytes())

    def close(self) -> None:
        self.transformer.close()


# ── ImageSR 2.0 Pipeline (Base 4B & Flash 2B) ───────────────────────────────


class QuantFuncKandinskyImageSRPipeline(_KandinskyRequestScopeMixin, _pvsr._BaseQuantFuncVsrPipeline):
    """High-level L4 Kandinsky ImageSR 2.0 (Base 4B & Flash 2B) pipeline."""

    arch = "kandinsky_imagesr"

    def __init__(
        self,
        transformer: _mksr.QuantFuncKandinskyImageSRTransformer,
        *,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        lib: Any = None,
        runner: Any = None,
        _auto_load_lib: bool | None = None,
    ) -> None:
        if getattr(transformer, "arch", None) != self.arch:
            raise ValueError(
                f"QuantFuncKandinskyImageSRPipeline requires a 'kandinsky_imagesr' transformer, "
                f"got arch={getattr(transformer, 'arch', None)!r}"
            )
        eff_autoload = (
            bool(getattr(transformer, "_auto_load_lib", True))
            if _auto_load_lib is None
            else bool(_auto_load_lib)
        )
        super().__init__(
            transformer,
            api_key=api_key,
            cache_dir=cache_dir,
            lib=lib,
            runner=runner,
            _auto_load_lib=eff_autoload,
        )
        self._request_scope_depth = 0

    @classmethod
    def from_pretrained(
        cls,
        dit_path: str | os.PathLike[str],
        vae_path: str | os.PathLike[str],
        *,
        variant: str = "auto",
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        auth: Any = None,
        lib: Any = None,
        runner: Any = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        _auto_load_lib: bool | None = None,
    ) -> QuantFuncKandinskyImageSRPipeline:
        eff_parallel = _pvsr._resolve_vsr_pipeline_parallel(parallel_config, devices, gpu_devices)
        eff_autoload = (lib is None and runner is None) if _auto_load_lib is None else bool(_auto_load_lib)
        model = _mksr.QuantFuncKandinskyImageSRTransformer(
            dit_path=dit_path,
            vae_path=vae_path,
            variant=variant,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=eff_parallel,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            auth=auth,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=eff_autoload,
        )
        return cls(
            model,
            api_key=api_key,
            cache_dir=cache_dir,
            lib=lib,
            runner=runner,
            _auto_load_lib=eff_autoload,
        )

    def _sync_runtime_lib_for_reload(self) -> None:
        sync_fn = getattr(self.transformer, "sync_runtime_lib", None)
        if callable(sync_fn):
            sync_fn(self._runtime)

    def _encode_one(self, pix_1hwc: Any, torch_mod: Any) -> Any:
        pix_bthwc = pix_1hwc.unsqueeze(1).contiguous()  # [1, 1, H, W, 3]
        if isinstance(self._runner, Mapping) and callable(self._runner.get("encode")):
            return self._runner["encode"](pix_bthwc)
        self._sync_runtime_lib_for_reload()
        return self.transformer.encode_image_latent(pix_bthwc, torch_mod=torch_mod)

    def _predict_one(
        self,
        z_lq: Any,
        timestep: float,
        torch_mod: Any,
        *,
        step_index: int = 0,
        total_steps: int = 1,
        reuse_session: bool = False,
    ) -> Any:
        if isinstance(self._runner, Mapping) and callable(self._runner.get("dit")):
            return self._runner["dit"](z_lq, timestep)
        self._sync_runtime_lib_for_reload()
        step_fn = getattr(self.transformer, "step_dit", None)
        if callable(step_fn):
            return step_fn(
                z_lq,
                timestep=timestep,
                step_index=step_index,
                total_steps=total_steps,
                reuse_session=reuse_session,
                torch_mod=torch_mod,
            )
        return self.transformer.predict_velocity(z_lq, timestep=timestep, torch_mod=torch_mod)

    def _decode_one(self, z_hr: Any, torch_mod: Any) -> Any:
        if isinstance(self._runner, Mapping) and callable(self._runner.get("decode")):
            out = self._runner["decode"](z_hr)
            return out[:, 0] if out.ndim == 5 else out
        self._sync_runtime_lib_for_reload()
        out = self.transformer.decode_image_latent(z_hr, torch_mod=torch_mod)
        return out[:, 0]  # [1, H, W, 3]

    def _run_4b_single(
        self,
        img_1hwc: Any,
        *,
        upscale_factor: int,
        timestep: float,
        tile_size: int,
        tile_overlap: int,
        torch_mod: Any,
    ) -> Any:
        nchw = img_1hwc.permute(0, 3, 1, 2).float()
        _, _, orig_h, orig_w = (int(d) for d in nchw.shape)
        accum_dev = nchw.device
        lq_tile = tile_size // upscale_factor
        overlap_frac = float(tile_overlap) / float(tile_size)
        stride = lq_tile if tile_overlap == 0 else max(1, int(lq_tile * (1.0 - overlap_frac)))

        pad_h = max(0, lq_tile - orig_h)
        pad_w = max(0, lq_tile - orig_w)
        padded = (
            torch_mod.nn.functional.pad(nchw, (0, pad_w, 0, pad_h), mode="replicate")
            if (pad_h > 0 or pad_w > 0)
            else nchw
        )
        p_h, p_w = int(padded.shape[2]), int(padded.shape[3])
        tops = _imagesr_tile_positions(p_h, lq_tile, stride)
        lefts = _imagesr_tile_positions(p_w, lq_tile, stride)
        tile_grid = [
            (r_idx, c_idx, top, left)
            for r_idx, top in enumerate(tops)
            for c_idx, left in enumerate(lefts)
        ]

        # Phase 1: encode all tiles before switching to DiT (avoids per-tile VAE<->DiT eviction).
        z_lqs: list[Any] = []
        for _, _, top, left in tile_grid:
            tile = padded[:, :, top : top + lq_tile, left : left + lq_tile]
            if upscale_factor != 1:
                tile = torch_mod.nn.functional.interpolate(
                    tile,
                    size=(tile_size, tile_size),
                    mode="bicubic",
                    align_corners=False,
                )
            tile_hwc = tile.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()
            del tile
            z_lqs.append(self._encode_one(tile_hwc, torch_mod))
            del tile_hwc
        del padded, nchw

        # Phase 2: predict velocity for all tiles under a single hoisted DiT session.
        z_hrs: list[Any] = []
        t_f = float(timestep)
        n_tiles = len(z_lqs)
        use_mock_dit = isinstance(self._runner, Mapping) and callable(self._runner.get("dit"))
        can_hoist = (
            not use_mock_dit
            and n_tiles > 0
            and callable(getattr(self.transformer, "begin_dit_session", None))
            and callable(getattr(self.transformer, "end_dit_session", None))
            and callable(getattr(self.transformer, "step_dit", None))
        )
        if can_hoist:
            self._sync_runtime_lib_for_reload()
            first_z = z_lqs[0]
            s_scale = int(self.vsr_config["spatial_scale"])
            self.transformer.begin_dit_session(
                width_px=int(first_z.shape[4]) * s_scale,
                height_px=int(first_z.shape[3]) * s_scale,
                num_steps=n_tiles,
                dtype=first_z.dtype,
                device=first_z.device,
                torch_mod=torch_mod,
            )
        try:
            for idx in range(n_tiles):
                z_lq = z_lqs[idx]
                z_lqs[idx] = None
                v_pred = self._predict_one(
                    z_lq,
                    timestep,
                    torch_mod,
                    step_index=idx,
                    total_steps=n_tiles,
                    reuse_session=can_hoist,
                )
                z_lq_a, v_pred_a = _align_pair_for_cpu_fallback(z_lq, v_pred)
                z_hrs.append(z_lq_a.float() - t_f * v_pred_a.float())
                del z_lq, v_pred, z_lq_a, v_pred_a
        finally:
            if can_hoist:
                self.transformer.end_dit_session()
        z_lqs.clear()

        # Phase 3: decode all tiles and blend into output accumulator.
        out_h = p_h * upscale_factor
        out_w = p_w * upscale_factor
        accum = torch_mod.zeros((1, 3, out_h, out_w), device=accum_dev, dtype=torch_mod.float32)
        weights = torch_mod.zeros((1, 1, out_h, out_w), device=accum_dev, dtype=torch_mod.float32)
        for idx, (r_idx, c_idx, top, left) in enumerate(tile_grid):
            z_hr = z_hrs[idx]
            z_hrs[idx] = None
            pred_hwc = self._decode_one(z_hr, torch_mod)
            del z_hr
            pred_nchw = pred_hwc.permute(0, 3, 1, 2).float()
            del pred_hwc

            win_dev = _prefer_cpu_device(accum, pred_nchw)
            if tile_overlap == 0:
                win = torch_mod.ones((1, 1, tile_size, tile_size), device=win_dev, dtype=torch_mod.float32)
            else:
                win = _boundary_aware_window(
                    tile_size,
                    tile_size,
                    top=(r_idx == 0),
                    bottom=(r_idx == len(tops) - 1),
                    left=(c_idx == 0),
                    right=(c_idx == len(lefts) - 1),
                    device=win_dev,
                    torch_mod=torch_mod,
                ).view(1, 1, tile_size, tile_size)
            t_hr = top * upscale_factor
            l_hr = left * upscale_factor
            accum, weights, win, pred_nchw = _align_accum_for_cpu_fallback(accum, weights, win, pred_nchw)
            accum[:, :, t_hr : t_hr + tile_size, l_hr : l_hr + tile_size] += pred_nchw * win
            weights[:, :, t_hr : t_hr + tile_size, l_hr : l_hr + tile_size] += win
        z_hrs.clear()

        weight_eps = float(self.vsr_config.get("weight_clamp_eps", 1e-20))
        merged = (accum / weights.clamp(min=weight_eps)).clamp(0.0, 1.0)
        cropped = merged[:, :, : orig_h * upscale_factor, : orig_w * upscale_factor]
        return cropped.permute(0, 2, 3, 1).contiguous()

    def _flash_vae_pass(
        self,
        fn: Callable[[Any], Any],
        tensor: Any,
        *,
        tile_size: int,
        tile_overlap: int,
        encode: bool,
        torch_mod: Any,
    ) -> Any:
        s_scale = int(self.vsr_config["spatial_scale"])
        align = int(self.vsr_config["align_multiple"])
        c_lat = int(self.vsr_config["latent_channels"])
        weight_eps = float(self.vsr_config.get("weight_clamp_eps", 1e-20))
        overlap_frac = float(tile_overlap) / float(tile_size)

        if encode:
            # tensor is [1, H, W, 3] -> returns [1, C_lat, 1, H//s, W//s]
            h_px, w_px = int(tensor.shape[1]), int(tensor.shape[2])
            ys, th = _flash_vae_grid(h_px, tile_size, overlap_frac, align)
            xs, tw = _flash_vae_grid(w_px, tile_size, overlap_frac, align)
            if len(ys) == 1 and len(xs) == 1:
                return fn(tensor)
            acc = torch_mod.zeros((1, c_lat, 1, h_px // s_scale, w_px // s_scale), device=tensor.device, dtype=torch_mod.float32)
            wts = torch_mod.zeros((1, 1, 1, h_px // s_scale, w_px // s_scale), device=tensor.device, dtype=torch_mod.float32)
            for y in ys:
                for x in xs:
                    t_out = fn(tensor[:, y : y + th, x : x + tw, :].contiguous()).float()
                    lh, lw = th // s_scale, tw // s_scale
                    win_dev = _prefer_cpu_device(acc, t_out)
                    if tile_overlap == 0:
                        win = torch_mod.ones((1, 1, 1, lh, lw), device=win_dev, dtype=torch_mod.float32)
                    else:
                        win = _boundary_aware_window(
                            lh,
                            lw,
                            top=(y == 0),
                            bottom=(y + th == h_px),
                            left=(x == 0),
                            right=(x + tw == w_px),
                            device=win_dev,
                            torch_mod=torch_mod,
                        ).view(1, 1, 1, lh, lw)
                    ly, lx = y // s_scale, x // s_scale
                    acc, wts, win, t_out = _align_accum_for_cpu_fallback(acc, wts, win, t_out)
                    acc[:, :, :, ly : ly + lh, lx : lx + lw] += t_out * win
                    wts[:, :, :, ly : ly + lh, lx : lx + lw] += win
            return acc / wts.clamp(min=weight_eps)

        # decode: tensor is [1, C_lat, 1, H_lat, W_lat] -> returns [1, H_px, W_px, 3]
        h_lat, w_lat = int(tensor.shape[3]), int(tensor.shape[4])
        h_px, w_px = h_lat * s_scale, w_lat * s_scale
        ys, th = _flash_vae_grid(h_px, tile_size, overlap_frac, align)
        xs, tw = _flash_vae_grid(w_px, tile_size, overlap_frac, align)
        if len(ys) == 1 and len(xs) == 1:
            return fn(tensor)
        acc = torch_mod.zeros((1, h_px, w_px, 3), device=tensor.device, dtype=torch_mod.float32)
        wts = torch_mod.zeros((1, h_px, w_px, 1), device=tensor.device, dtype=torch_mod.float32)
        for y in ys:
            for x in xs:
                ly0, lx0 = y // s_scale, x // s_scale
                ly1, lx1 = (y + th) // s_scale, (x + tw) // s_scale
                t_out = fn(tensor[:, :, :, ly0:ly1, lx0:lx1].contiguous()).float()
                win_dev = _prefer_cpu_device(acc, t_out)
                if tile_overlap == 0:
                    win = torch_mod.ones((1, th, tw, 1), device=win_dev, dtype=torch_mod.float32)
                else:
                    win = _boundary_aware_window(
                        th,
                        tw,
                        top=(y == 0),
                        bottom=(y + th == h_px),
                        left=(x == 0),
                        right=(x + tw == w_px),
                        device=win_dev,
                        torch_mod=torch_mod,
                    ).view(1, th, tw, 1)
                acc, wts, win, t_out = _align_accum_for_cpu_fallback(acc, wts, win, t_out)
                acc[:, y : y + th, x : x + tw, :] += t_out * win
                wts[:, y : y + th, x : x + tw, :] += win
        return (acc / wts.clamp(min=weight_eps)).clamp(0.0, 1.0)

    def _run_flash_single(
        self,
        img_1hwc: Any,
        *,
        upscale_factor: int,
        timestep: float,
        tile_size: int,
        tile_overlap: int,
        torch_mod: Any,
    ) -> Any:
        align = int(self.vsr_config["align_multiple"])
        min_side = int(self.vsr_config["flash_min_padded_side"])
        nchw = img_1hwc.permute(0, 3, 1, 2).float()
        if upscale_factor != 1:
            ref_nchw = torch_mod.nn.functional.interpolate(
                nchw,
                scale_factor=float(upscale_factor),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)
        else:
            ref_nchw = nchw.clamp(0.0, 1.0)
        hr_h, hr_w = int(ref_nchw.shape[2]), int(ref_nchw.shape[3])
        pad_w = max(min_side - hr_w, (-hr_w) % align)
        pad_h = max(min_side - hr_h, (-hr_h) % align)
        padded_nchw = (
            torch_mod.nn.functional.pad(ref_nchw, (0, pad_w, 0, pad_h), mode="replicate")
            if (pad_h > 0 or pad_w > 0)
            else ref_nchw
        )
        padded_hwc = padded_nchw.permute(0, 2, 3, 1).contiguous()
        z_lq = self._flash_vae_pass(
            lambda t: self._encode_one(t, torch_mod),
            padded_hwc,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            encode=True,
            torch_mod=torch_mod,
        )
        # Single full-image DiT forward per sample (B=1).
        v_pred = self._predict_one(z_lq, timestep, torch_mod)
        z_lq_a, v_pred_a = _align_pair_for_cpu_fallback(z_lq, v_pred)
        z_hr = z_lq_a.float() - float(timestep) * v_pred_a.float()
        decoded = self._flash_vae_pass(
            lambda t: self._decode_one(t, torch_mod),
            z_hr,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            encode=False,
            torch_mod=torch_mod,
        )
        return decoded[:, :hr_h, :hr_w, :].contiguous()

    def _apply_color_fix_with_oom_recovery(
        self,
        upscaled_rgb: Any,
        rgb: Any,
        *,
        eff_cc: str,
        out_h: int,
        out_w: int,
        torch_mod: Any,
    ) -> Any:
        sr_dev = upscaled_rgb.device
        ref_src = _align_to_device(rgb, sr_dev) if getattr(sr_dev, "type", None) == "cpu" else rgb
        cc_dev = sr_dev if getattr(sr_dev, "type", None) == "cuda" else ref_src.device
        is_cuda = getattr(cc_dev, "type", None) == "cuda"
        cpu_dev = torch_mod.device("cpu")
        lum_w = float(self.vsr_config["default_luminance_weight"])
        blend = float(self.vsr_config["default_fidelity_blend"])
        wl = int(self.vsr_config["default_wavelet_levels"])
        min_side = int(self.vsr_config.get("native_wavelet_min_side", 128))

        def _build_ref(src: Any) -> Any:
            ref_nchw = torch_mod.nn.functional.interpolate(
                src.permute(0, 3, 1, 2).float(),
                size=(out_h, out_w),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)
            return ref_nchw.permute(0, 2, 3, 1).contiguous()

        def _run_fix(sr_t: Any, ref_t: Any, *, use_native: bool = True) -> Any:
            return self._runtime.apply_color_fix(
                sr_t,
                ref_t,
                mode=eff_cc,
                luminance_weight=lum_w,
                fidelity_blend=blend,
                wavelet_levels=wl,
                strict_dilations=True,
                native_wavelet_min_side=min_side,
                use_native=use_native,
                torch_mod=torch_mod,
            ).float()

        ref_rgb: Any = None

        def _fallback_cpu() -> Any:
            sr_cpu = _align_to_device(upscaled_rgb, cpu_dev)
            ref_cpu = (
                _align_to_device(ref_rgb, cpu_dev)
                if ref_rgb is not None
                else _build_ref(_align_to_device(ref_src, cpu_dev))
            )
            return _run_fix(sr_cpu, ref_cpu, use_native=False)

        if not is_cuda:
            ref_aligned = _align_to_device(ref_src, sr_dev)
            try:
                ref_rgb = _build_ref(ref_aligned)
                return _run_fix(upscaled_rgb, ref_rgb)
            except BaseException as exc:
                if not _mksr._is_cuda_oom_error(exc, torch_mod):
                    raise
                return _fallback_cpu()

        reclaimed = False

        def _try_cuda(op: Callable[[], Any]) -> tuple[bool, Any]:
            nonlocal reclaimed
            try:
                return True, op()
            except BaseException as exc:
                if not _mksr._is_cuda_oom_error(exc, torch_mod):
                    raise
            if reclaimed:
                return False, None
            reclaimed = True
            self.transformer.reclaim_idle_cuda(device=cc_dev, torch_mod=torch_mod)
            try:
                return True, op()
            except BaseException as exc2:
                if not _mksr._is_cuda_oom_error(exc2, torch_mod):
                    raise
            return False, None

        ok, ref_rgb = _try_cuda(lambda: _build_ref(ref_src))
        if not ok:
            return _fallback_cpu()
        ok, fixed = _try_cuda(lambda: _run_fix(upscaled_rgb, ref_rgb))
        return fixed if ok else _fallback_cpu()

    def __call__(
        self,
        images: Any,
        *,
        upscale_factor: int = 4,
        creativity: int | None = None,
        one_step_t: float | None = None,
        tile_size: int = 1024,
        tile_overlap: int = 256,
        color_correction: str = "auto",
    ) -> Any:
        import torch  # noqa: PLC0415

        with self.request_scope():
            timestep = resolve_imagesr_timestep(
                self.vsr_config,
                upscale_factor,
                creativity=creativity,
                one_step_t=one_step_t,
            )
            align = int(self.vsr_config["align_multiple"])
            if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
                raise ValueError(f"tile_size must be a positive int, got {tile_size!r}")
            if tile_size % align != 0 or tile_size % upscale_factor != 0:
                raise ValueError(
                    f"tile_size={tile_size} must be divisible by {align} and upscale_factor={upscale_factor}"
                )
            if isinstance(tile_overlap, bool) or not isinstance(tile_overlap, int):
                raise ValueError(f"tile_overlap must be an int, got {tile_overlap!r}")
            if not (0 <= tile_overlap < tile_size) or tile_overlap % align != 0:
                raise ValueError(
                    f"tile_overlap must satisfy 0 <= tile_overlap < tile_size and multiple of {align}, "
                    f"got {tile_overlap!r}"
                )
            if not isinstance(color_correction, str) or color_correction.strip().lower() not in VALID_IMAGESR_COLOR_MODES:
                raise ValueError(
                    f"color_correction must be one of {VALID_IMAGESR_COLOR_MODES}, got {color_correction!r}"
                )
            cc_norm = color_correction.strip().lower()
            if cc_norm == "auto":
                eff_cc = (
                    str(self.vsr_config["default_color_mode_flash"])
                    if self.transformer.variant == "flash_2b"
                    else str(self.vsr_config["default_color_mode_4b"])
                )
            else:
                eff_cc = cc_norm

            rgb, alpha, squeezed = _validate_images_bhwc(images, torch, name="images")
            batch, in_h, in_w, _ = (int(d) for d in rgb.shape)
            out_h = in_h * upscale_factor
            out_w = in_w * upscale_factor

            per_sample: list[Any] = []
            for b_idx in range(batch):
                sample_rgb = rgb[b_idx : b_idx + 1]
                if callable(self._runner) and not isinstance(self._runner, Mapping):
                    out_one = self._runner(
                        sample_rgb,
                        upscale_factor=upscale_factor,
                        timestep=timestep,
                        tile_size=tile_size,
                        tile_overlap=tile_overlap,
                        variant=self.transformer.variant,
                    )
                elif self.transformer.variant == "flash_2b":
                    out_one = self._run_flash_single(
                        sample_rgb,
                        upscale_factor=upscale_factor,
                        timestep=timestep,
                        tile_size=tile_size,
                        tile_overlap=tile_overlap,
                        torch_mod=torch,
                    )
                else:
                    out_one = self._run_4b_single(
                        sample_rgb,
                        upscale_factor=upscale_factor,
                        timestep=timestep,
                        tile_size=tile_size,
                        tile_overlap=tile_overlap,
                        torch_mod=torch,
                    )
                per_sample.append(out_one.float())

            if any(getattr(s.device, "type", None) == "cpu" for s in per_sample):
                per_sample = [_align_to_device(s, torch.device("cpu")) for s in per_sample]
            upscaled_rgb = torch.cat(per_sample, dim=0).clamp(0.0, 1.0)
            if eff_cc != "none":
                upscaled_rgb = self._apply_color_fix_with_oom_recovery(
                    upscaled_rgb,
                    rgb,
                    eff_cc=eff_cc,
                    out_h=out_h,
                    out_w=out_w,
                    torch_mod=torch,
                )

            if alpha is not None:
                alpha_src = (
                    _align_to_device(alpha, upscaled_rgb.device)
                    if getattr(upscaled_rgb.device, "type", None) == "cpu"
                    else alpha
                )
                a_up = (
                    torch.nn.functional.interpolate(
                        alpha_src.permute(0, 3, 1, 2).float(),
                        size=(out_h, out_w),
                        mode="bicubic",
                        align_corners=False,
                    )
                    .clamp(0.0, 1.0)
                    .permute(0, 2, 3, 1)
                    .float()
                )
                upscaled_rgb, a_up = _align_pair_for_cpu_fallback(upscaled_rgb, a_up)
                result = torch.cat([upscaled_rgb, a_up], dim=-1)
            else:
                result = upscaled_rgb
            return result[0] if squeezed else result


# ── Video SR 2.0 Pipeline (Kandinsky 6.0 VSR 2.0) ───────────────────────────


class QuantFuncKandinskyVideoSRPipeline(_KandinskyRequestScopeMixin, _pvsr._BaseQuantFuncVsrPipeline):
    """High-level L4 Kandinsky 6.0 Video SR 2.0 pipeline (Distilled π-Flow & Teacher Euler)."""

    arch = "kandinsky_vsr"

    def __init__(
        self,
        transformer: _mksr.QuantFuncKandinskyVideoSRTransformer,
        *,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        lib: Any = None,
        runner: Any = None,
        _auto_load_lib: bool | None = None,
    ) -> None:
        if getattr(transformer, "arch", None) != self.arch:
            raise ValueError(
                f"QuantFuncKandinskyVideoSRPipeline requires a 'kandinsky_vsr' transformer, "
                f"got arch={getattr(transformer, 'arch', None)!r}"
            )
        eff_autoload = (
            bool(getattr(transformer, "_auto_load_lib", True))
            if _auto_load_lib is None
            else bool(_auto_load_lib)
        )
        super().__init__(
            transformer,
            api_key=api_key,
            cache_dir=cache_dir,
            lib=lib,
            runner=runner,
            _auto_load_lib=eff_autoload,
        )
        self._request_scope_depth = 0

    @classmethod
    def from_pretrained(
        cls,
        dit_path: str | os.PathLike[str],
        vae_path: str | os.PathLike[str],
        *,
        latent_upscaler_path: str | os.PathLike[str] | None = None,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        auth: Any = None,
        lib: Any = None,
        runner: Any = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        _auto_load_lib: bool | None = None,
    ) -> QuantFuncKandinskyVideoSRPipeline:
        eff_parallel = _pvsr._resolve_vsr_pipeline_parallel(parallel_config, devices, gpu_devices)
        eff_autoload = (lib is None and runner is None) if _auto_load_lib is None else bool(_auto_load_lib)
        model = _mksr.QuantFuncKandinskyVideoSRTransformer(
            dit_path=dit_path,
            vae_path=vae_path,
            latent_upscaler_path=latent_upscaler_path,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=eff_parallel,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            auth=auth,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=eff_autoload,
        )
        return cls(
            model,
            api_key=api_key,
            cache_dir=cache_dir,
            lib=lib,
            runner=runner,
            _auto_load_lib=eff_autoload,
        )

    def _sync_runtime_lib_for_reload(self) -> None:
        sync_fn = getattr(self.transformer, "sync_runtime_lib", None)
        if callable(sync_fn):
            sync_fn(self._runtime)

    def _has_lu_route(self) -> bool:
        if isinstance(self._runner, Mapping) and callable(self._runner.get("upscale_latent")):
            return True
        has_lu_fn = getattr(self.transformer, "has_latent_upscaler_route", None)
        if callable(has_lu_fn):
            return bool(has_lu_fn(self._runtime))
        return getattr(self.transformer, "_upscaler_ctx", None) is not None

    def _encode_video(self, frames_fhwc: Any, torch_mod: Any) -> Any:
        pix_bthwc = frames_fhwc.unsqueeze(0).contiguous()
        if isinstance(self._runner, Mapping) and callable(self._runner.get("encode")):
            return self._runner["encode"](pix_bthwc)
        self._sync_runtime_lib_for_reload()
        return self.transformer.encode_video_latent(pix_bthwc, torch_mod=torch_mod)

    def _decode_video(self, latent_bcthw: Any, *, out_frames: int, torch_mod: Any) -> Any:
        if isinstance(self._runner, Mapping) and callable(self._runner.get("decode")):
            out = self._runner["decode"](latent_bcthw, out_frames=out_frames)
            return out[0] if out.ndim == 5 else out
        self._sync_runtime_lib_for_reload()
        out = self.transformer.decode_video_latent(latent_bcthw, out_frames=out_frames, torch_mod=torch_mod)
        return out[0]

    def _upscale_latent(self, latent_bcthw: Any, *, scale: int, torch_mod: Any) -> Any:
        if isinstance(self._runner, Mapping) and callable(self._runner.get("upscale_latent")):
            return self._runner["upscale_latent"](latent_bcthw, scale=scale)
        self._sync_runtime_lib_for_reload()
        return self.transformer.upscale_latent(latent_bcthw, scale=scale, torch_mod=torch_mod)

    def _denoise_tile_latent(
        self,
        lq_lat_bcthw: Any,
        *,
        base_h: int,
        base_w: int,
        num_inference_steps: int,
        tile_seed: int | None = None,
        noise: Any = None,
        warned_steps: list[bool],
        torch_mod: Any,
    ) -> Any:
        vcfg = self.vsr_config
        s_cfg = self.transformer.sampling_settings
        noise_scale = float(vcfg["lq_noise_scale"])
        noise_type = str(vcfg["lq_noise_type"])

        if noise is not None:
            expected_shape = tuple(int(d) for d in lq_lat_bcthw.shape)
            actual_shape = tuple(int(d) for d in noise.shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"noise shape {actual_shape} does not match lq_lat_bcthw shape {expected_shape}"
                )
            eff_noise = noise.to(device=lq_lat_bcthw.device)
        elif tile_seed is not None:
            if isinstance(tile_seed, bool) or not isinstance(tile_seed, int):
                raise ValueError(f"tile_seed must be an int or None, got {tile_seed!r}")
            gen = torch_mod.Generator(device="cpu").manual_seed(int(tile_seed) & 0x7FFFFFFF)
            eff_noise = torch_mod.randn(
                tuple(int(d) for d in lq_lat_bcthw.shape),
                generator=gen,
                dtype=torch_mod.float32,
                device="cpu",
            ).to(device=lq_lat_bcthw.device)
        else:
            raise ValueError("Either noise or tile_seed must be provided to _denoise_tile_latent")
        x = degrade_lq_latent(lq_lat_bcthw, eff_noise, noise_scale=noise_scale, noise_type=noise_type)

        use_mock_dit = isinstance(self._runner, Mapping) and callable(self._runner.get("dit"))
        t_lat = int(x.shape[2])

        if self.transformer.n_grid > 1:
            locked_nfe = int(vcfg["piflow_nfe"])
            cfg_nfe = s_cfg.get("nfe")
            if not warned_steps[0]:
                if cfg_nfe is not None and int(cfg_nfe) != locked_nfe:
                    logger.warning(
                        "Kandinsky VSR Distilled checkpoint uses calibrated nfe=%d; ignoring companion scheduler_config nfe=%d.",
                        locked_nfe,
                        int(cfg_nfe),
                    )
                    warned_steps[0] = True
                if num_inference_steps != locked_nfe:
                    logger.warning(
                        "Kandinsky VSR Distilled checkpoint uses calibrated nfe=%d; ignoring requested steps=%d.",
                        locked_nfe,
                        num_inference_steps,
                    )
                    warned_steps[0] = True
            sched = PiflowScheduler(
                shift=float(s_cfg.get("shift", vcfg["piflow_shift"])),
                n_grid=int(self.transformer.n_grid),
                eps=float(s_cfg.get("eps", vcfg["piflow_eps"])),
                final_step_size_scale=float(
                    s_cfg.get("final_step_size_scale", vcfg["piflow_final_step_size_scale"])
                ),
                num_policy_substeps=int(
                    s_cfg.get("num_policy_substeps", vcfg["piflow_num_policy_substeps"])
                ),
            )
            sigmas = sched.set_timesteps(locked_nfe)
            if use_mock_dit:
                for step_idx, sig in enumerate(sigmas):
                    raw_out = self._runner["dit"](x, float(sig), step_idx, locked_nfe)
                    x = sched.step(raw_out, step_idx, x, torch_mod=torch_mod)
            else:
                self._sync_runtime_lib_for_reload()
                with self.transformer.dit_session(
                    width_px=base_w,
                    height_px=base_h,
                    num_steps=locked_nfe,
                    num_frames_lat=t_lat,
                    dtype=x.dtype,
                    device=x.device,
                    torch_mod=torch_mod,
                ):
                    for step_idx, sig in enumerate(sigmas):
                        raw_out = self.transformer.dit_step(
                            x,
                            sigma=float(sig),
                            step_index=step_idx,
                            total_steps=locked_nfe,
                            torch_mod=torch_mod,
                        )
                        x = sched.step(raw_out, step_idx, x, torch_mod=torch_mod)
            return x

        # Teacher multi-step FlowMatch Euler (n_grid == 1, out_channels == 64): steps - 1 NFE.
        shift = _mvsr.validate_finite_range(
            s_cfg.get("shift", vcfg["euler_shift"]), "shift", 0.0, 1000.0, strict_lo=True
        )
        ts = torch_mod.linspace(1.0, 0.0, int(num_inference_steps), dtype=torch_mod.float32)
        sigmas_t = shift_timesteps(ts, shift)
        n_euler = int(num_inference_steps) - 1
        if use_mock_dit:
            for step_idx in range(n_euler):
                sig = float(sigmas_t[step_idx].item())
                sig_next = float(sigmas_t[step_idx + 1].item())
                if not math.isfinite(sig) or not math.isfinite(sig_next):
                    raise ValueError(f"Non-finite Teacher Euler sigma schedule: ({sig!r}, {sig_next!r})")
                vel = self._runner["dit"](x, sig, step_idx, n_euler)
                x, vel = _align_pair_for_cpu_fallback(x, vel)
                x = x + (sig_next - sig) * vel.float()
        else:
            self._sync_runtime_lib_for_reload()
            with self.transformer.dit_session(
                width_px=base_w,
                height_px=base_h,
                num_steps=n_euler,
                num_frames_lat=t_lat,
                dtype=x.dtype,
                device=x.device,
                torch_mod=torch_mod,
            ):
                for step_idx in range(n_euler):
                    sig = float(sigmas_t[step_idx].item())
                    sig_next = float(sigmas_t[step_idx + 1].item())
                    if not math.isfinite(sig) or not math.isfinite(sig_next):
                        raise ValueError(f"Non-finite Teacher Euler sigma schedule: ({sig!r}, {sig_next!r})")
                    vel = self.transformer.dit_step(
                        x,
                        sigma=sig,
                        step_index=step_idx,
                        total_steps=n_euler,
                        torch_mod=torch_mod,
                    )
                    x, vel = _align_pair_for_cpu_fallback(x, vel)
                    x = x + (sig_next - sig) * vel.float()
        return x

    def _run_spatial_window(
        self,
        win_rgb_fhwc: Any,
        *,
        tiling_scale: int,
        pre_upscale: float,
        seed: int,
        num_inference_steps: int,
        overlap: float,
        stitch_mode: str,
        warned_steps: list[bool],
        torch_mod: Any,
    ) -> Any:
        vcfg = self.vsr_config
        snap = int(vcfg["spatial_scale"])
        t_scale = int(vcfg["temporal_scale"])
        c_lat = int(vcfg["latent_channels"])
        chunk_sz = int(vcfg["resize_frame_chunk"])

        # Temporal 1 + 4k padding for causal KVAE-3D.
        orig_f = int(win_rgb_fhwc.shape[0])
        if orig_f > 1 and (orig_f - 1) % t_scale != 0:
            aligned_f = ((orig_f - 1 + (t_scale - 1)) // t_scale) * t_scale + 1
            pad_tail = aligned_f - orig_f
            tail = win_rgb_fhwc[-1:].expand(pad_tail, -1, -1, -1)
            cur = torch_mod.cat([win_rgb_fhwc, tail], dim=0).contiguous()
        else:
            cur = win_rgb_fhwc
            aligned_f = orig_f

        # 2.25x bilinear pre-upscale aligned to VAE spatial stride.
        if pre_upscale != 1.0:
            src_h, src_w = int(cur.shape[1]), int(cur.shape[2])
            pre_h = max(snap, round(src_h * pre_upscale / snap) * snap)
            pre_w = max(snap, round(src_w * pre_upscale / snap) * snap)
            cur = _resize_video_chunked_bhwc(
                cur,
                pre_h,
                pre_w,
                mode="bilinear",
                chunk_size=chunk_sz,
                torch_mod=torch_mod,
            )

        cur_h, cur_w = int(cur.shape[1]), int(cur.shape[2])
        base_candidates = [(int(pair[0]), int(pair[1])) for pair in vcfg["base_resolutions"]]
        aspect = cur_w / float(cur_h)
        base_h, base_w = min(base_candidates, key=lambda hw: abs((hw[1] / float(hw[0])) - aspect))
        tile_h = base_h // tiling_scale
        tile_w = base_w // tiling_scale

        # SourcePadding: pad to >= tile_hw AND multiple of VAE spatial stride, then crop back.
        pad_h_target = ((max(cur_h, tile_h) + snap - 1) // snap) * snap
        pad_w_target = ((max(cur_w, tile_w) + snap - 1) // snap) * snap
        pad_bottom = pad_h_target - cur_h
        pad_right = pad_w_target - cur_w
        if pad_bottom > 0 or pad_right > 0:
            cur_nchw = cur.permute(0, 3, 1, 2).float()
            cur_nchw = torch_mod.nn.functional.pad(cur_nchw, (0, pad_right, 0, pad_bottom), mode="replicate")
            cur_padded = cur_nchw.permute(0, 2, 3, 1).contiguous()
        else:
            cur_padded = cur

        tops = _vsr_tile_positions(pad_h_target, tile_h, overlap, snap)
        lefts = _vsr_tile_positions(pad_w_target, tile_w, overlap, snap)
        tile_coords = [(r_idx, c_idx, top, left) for r_idx, top in enumerate(tops) for c_idx, left in enumerate(lefts)]

        use_lu = self._has_lu_route()
        lq_tiles: list[Any] = []
        if use_lu:
            full_lat = self._encode_video(cur_padded, torch_mod)
            for _r_idx, _c_idx, top, left in tile_coords:
                ly0, ly1 = top // snap, (top + tile_h) // snap
                lx0, lx1 = left // snap, (left + tile_w) // snap
                lat_tile = full_lat[:, :, :, ly0:ly1, lx0:lx1].contiguous()
                lq_tiles.append(self._upscale_latent(lat_tile, scale=tiling_scale, torch_mod=torch_mod))
        else:
            for _r_idx, _c_idx, top, left in tile_coords:
                pix_tile = cur_padded[:, top : top + tile_h, left : left + tile_w, :].contiguous()
                pix_up = _resize_video_chunked_bhwc(
                    pix_tile,
                    base_h,
                    base_w,
                    mode="bilinear",
                    chunk_size=chunk_sz,
                    torch_mod=torch_mod,
                )
                lq_tiles.append(self._encode_video(pix_up, torch_mod))

        out_pad_h = pad_h_target * tiling_scale
        out_pad_w = pad_w_target * tiling_scale
        out_lat_h = out_pad_h // snap
        out_lat_w = out_pad_w // snap
        c_lat_eff = int(lq_tiles[0].shape[1])
        t_lat_eff = int(lq_tiles[0].shape[2])
        gen = torch_mod.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
        eps_full = torch_mod.randn(
            (1, c_lat_eff, t_lat_eff, out_lat_h, out_lat_w),
            generator=gen,
            dtype=torch_mod.float32,
            device="cpu",
        )

        denoised_tiles: list[Any] = []
        for (_r_idx, _c_idx, top, left), lq_tile in zip(tile_coords, lq_tiles, strict=True):
            r0_lat = (top * tiling_scale) // snap
            c0_lat = (left * tiling_scale) // snap
            denoised_tiles.append(
                self._denoise_tile_latent(
                    lq_tile,
                    base_h=base_h,
                    base_w=base_w,
                    num_inference_steps=num_inference_steps,
                    tile_seed=None,
                    noise=eps_full[
                        :,
                        :,
                        :,
                        r0_lat : r0_lat + int(lq_tile.shape[3]),
                        c0_lat : c0_lat + int(lq_tile.shape[4]),
                    ],
                    warned_steps=warned_steps,
                    torch_mod=torch_mod,
                )
            )
        del eps_full

        dev = cur_padded.device
        weight_eps = float(vcfg.get("weight_clamp_eps", 1e-20))

        if stitch_mode == "latent":
            t_lat = int(denoised_tiles[0].shape[2])
            base_lh = base_h // snap
            base_lw = base_w // snap
            row_ovs = _tile_axis_overlaps([(t * tiling_scale) // snap for t in tops], base_lh)
            col_ovs = _tile_axis_overlaps([(lf * tiling_scale) // snap for lf in lefts], base_lw)
            acc_lat = torch_mod.zeros((1, c_lat, t_lat, out_lat_h, out_lat_w), device=dev, dtype=torch_mod.float32)
            wt_lat = torch_mod.zeros((1, 1, 1, out_lat_h, out_lat_w), device=dev, dtype=torch_mod.float32)
            for (r_idx, c_idx, top, left), d_lat in zip(tile_coords, denoised_tiles, strict=True):
                win_dev = _prefer_cpu_device(acc_lat, d_lat)
                ov_top, ov_bottom = row_ovs[r_idx]
                ov_left, ov_right = col_ovs[c_idx]
                win_lat = _vsr_feather_window_2d(
                    base_lh,
                    base_lw,
                    ov_top=ov_top,
                    ov_bottom=ov_bottom,
                    ov_left=ov_left,
                    ov_right=ov_right,
                    device=win_dev,
                    torch_mod=torch_mod,
                ).view(1, 1, 1, base_lh, base_lw)
                oy = (top * tiling_scale) // snap
                ox = (left * tiling_scale) // snap
                acc_lat, wt_lat, win_lat, d_lat = _align_accum_for_cpu_fallback(acc_lat, wt_lat, win_lat, d_lat)
                acc_lat[:, :, :, oy : oy + base_lh, ox : ox + base_lw] += d_lat.float() * win_lat
                wt_lat[:, :, :, oy : oy + base_lh, ox : ox + base_lw] += win_lat
            stitched_lat = acc_lat / wt_lat.clamp(min=weight_eps)
            stitched_pix = self._decode_video(stitched_lat, out_frames=aligned_f, torch_mod=torch_mod).float()
        else:
            row_ovs = _tile_axis_overlaps([t * tiling_scale for t in tops], base_h)
            col_ovs = _tile_axis_overlaps([lf * tiling_scale for lf in lefts], base_w)
            acc_px = torch_mod.zeros((aligned_f, out_pad_h, out_pad_w, 3), device=dev, dtype=torch_mod.float32)
            wt_px = torch_mod.zeros((1, out_pad_h, out_pad_w, 1), device=dev, dtype=torch_mod.float32)
            for (r_idx, c_idx, top, left), d_lat in zip(tile_coords, denoised_tiles, strict=True):
                dec = self._decode_video(d_lat, out_frames=aligned_f, torch_mod=torch_mod).float()
                win_dev = _prefer_cpu_device(acc_px, dec)
                ov_top, ov_bottom = row_ovs[r_idx]
                ov_left, ov_right = col_ovs[c_idx]
                win_px = _vsr_feather_window_2d(
                    base_h,
                    base_w,
                    ov_top=ov_top,
                    ov_bottom=ov_bottom,
                    ov_left=ov_left,
                    ov_right=ov_right,
                    device=win_dev,
                    torch_mod=torch_mod,
                ).view(1, base_h, base_w, 1)
                oy = top * tiling_scale
                ox = left * tiling_scale
                acc_px, wt_px, win_px, dec = _align_accum_for_cpu_fallback(acc_px, wt_px, win_px, dec)
                acc_px[:, oy : oy + base_h, ox : ox + base_w, :] += dec * win_px
                wt_px[:, oy : oy + base_h, ox : ox + base_w, :] += win_px
            stitched_pix = acc_px / wt_px.clamp(min=weight_eps)

        cropped = stitched_pix[:orig_f, : cur_h * tiling_scale, : cur_w * tiling_scale, :].clamp(0.0, 1.0)
        return cropped.contiguous()

    def __call__(
        self,
        frames: Any,
        *,
        scale: float | int | str = 2.0,
        seed: int = 42,
        num_inference_steps: int = 2,
        frame_rate: int | float | Fraction = 24.0,
        target_resolution: str | None = None,
        overlap: float = 0.2,
        window_frames: int = 121,
        window_overlap: int = 16,
        stitch_mode: str = "pixels",
    ) -> Any:
        import torch  # noqa: PLC0415

        with self.request_scope():
            tiling_scale, scale_frac, pre_upscale = parse_vsr_scale(scale)
            if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed <= 0x7FFFFFFF):
                raise ValueError(f"seed must be an int in [0, 2^31 - 1], got {seed!r}")
            if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int) or num_inference_steps < 2:
                raise ValueError(f"num_inference_steps must be an int >= 2, got {num_inference_steps!r}")
            ov = _mvsr.validate_finite_range(overlap, "overlap", 0.0, 0.9)
            if not isinstance(stitch_mode, str) or stitch_mode.strip().lower() not in VALID_VSR_STITCH_MODES:
                raise ValueError(f"stitch_mode must be one of {VALID_VSR_STITCH_MODES}, got {stitch_mode!r}")
            eff_stitch = stitch_mode.strip().lower()

            vcfg = self.vsr_config
            rgb_raw, alpha_raw, squeezed = _validate_images_bhwc(frames, torch, name="frames")
            full_in = torch.cat([rgb_raw, alpha_raw], dim=-1) if alpha_raw is not None else rgb_raw
            resampled, _out_fps_frac, _indices = resample_video_frames_rational(
                full_in,
                frame_rate,
                target_fps=int(vcfg["target_fps"]),
            )
            rgb = resampled[..., :3].contiguous()
            alpha = resampled[..., 3:4].contiguous() if alpha_raw is not None else None

            total_f, in_h, in_w, _ = (int(d) for d in rgb.shape)
            final_h, final_w = resolve_vsr_target_size(in_h, in_w, scale_frac, target_resolution, vcfg)

            max_ov_limit = min(int(vcfg["max_window_overlap"]), max(0, (int(window_frames) // 2) - 1))
            windows = _mvsr.plan_temporal_windows(
                total_f,
                window_frames,
                window_overlap,
                min_window_frames=int(vcfg["min_window_frames"]),
                max_window_frames=int(vcfg["max_window_frames"]),
                window_stride=int(vcfg["frame_align_stride"]),
                overlap_stride=int(vcfg["frame_align_stride"]),
                max_window_overlap=max_ov_limit,
            )

            warned_steps = [False]
            chunk_sz = int(vcfg["resize_frame_chunk"])

            assembled: Any | None = None
            for win in windows:
                start = win["start"]
                count = win["count"]
                ov_prev = win["overlap_prev"]
                skip = win["skip_leading"]
                win_in = rgb[start : start + count]

                if callable(self._runner) and not isinstance(self._runner, Mapping):
                    win_out = self._runner(
                        win_in,
                        scale=scale,
                        tiling_scale=tiling_scale,
                        seed=seed,
                        num_inference_steps=num_inference_steps,
                        overlap=ov,
                        stitch_mode=eff_stitch,
                        window=win,
                    ).float()
                else:
                    win_out = self._run_spatial_window(
                        win_in,
                        tiling_scale=tiling_scale,
                        pre_upscale=pre_upscale,
                        seed=seed,
                        num_inference_steps=num_inference_steps,
                        overlap=ov,
                        stitch_mode=eff_stitch,
                        warned_steps=warned_steps,
                        torch_mod=torch,
                    )

                if int(win_out.shape[1]) != final_h or int(win_out.shape[2]) != final_w:
                    win_out = _resize_video_chunked_bhwc(
                        win_out,
                        final_h,
                        final_w,
                        mode="bilinear",
                        chunk_size=chunk_sz,
                        torch_mod=torch,
                    )

                if assembled is None:
                    assembled = win_out
                else:
                    assembled, win_out = _align_pair_for_cpu_fallback(assembled, win_out)
                    eff_ov = ov_prev - skip
                    if eff_ov > 0:
                        blend_w = torch.linspace(
                            1.0 / float(eff_ov + 1),
                            float(eff_ov) / float(eff_ov + 1),
                            eff_ov,
                            device=win_out.device,
                            dtype=torch.float32,
                        ).view(eff_ov, 1, 1, 1)
                        prev_tail = assembled[-eff_ov:]
                        cur_head = win_out[skip : skip + eff_ov]
                        blended = prev_tail * (1.0 - blend_w) + cur_head * blend_w
                        assembled = torch.cat([assembled[:-eff_ov], blended, win_out[ov_prev:]], dim=0)
                    else:
                        assembled = torch.cat([assembled, win_out[ov_prev:]], dim=0)

            assert assembled is not None
            if alpha is not None:
                alpha_src = (
                    _align_to_device(alpha, assembled.device)
                    if getattr(assembled.device, "type", None) == "cpu"
                    else alpha
                )
                a_up = _resize_video_chunked_bhwc(
                    alpha_src,
                    final_h,
                    final_w,
                    mode="bicubic",
                    chunk_size=chunk_sz,
                    torch_mod=torch,
                )
                assembled, a_up = _align_pair_for_cpu_fallback(assembled, a_up)
                result = torch.cat([assembled, a_up], dim=-1)
            else:
                result = assembled
            return result[0] if squeezed else result

    def upscale_video(
        self,
        video_path: str | os.PathLike[str],
        output_path: str | os.PathLike[str] = "output.mp4",
        *,
        preserve_audio: bool = True,
        _video_reader: Callable[[str | os.PathLike[str]], tuple[Any, int | float | Fraction, Any | None, int]] | None = None,
        _video_writer: Callable[..., Path] | None = None,
        **upscale_kwargs: Any,
    ) -> Path:
        """Upscale a video file end-to-end with exact rational FPS resampling and sample-exact audio trimming."""
        import torch  # noqa: PLC0415

        if _video_reader is not None:
            frames, src_fps, audio, sr = _video_reader(video_path)
        elif preserve_audio:
            frames, src_fps, audio, sr = _pvsr._read_video_with_audio(video_path, torch)
        else:
            frames, src_fps, audio, sr = _pvsr._read_video_with_audio(
                video_path, torch, include_audio=False
            )

        eff_fps = upscale_kwargs.pop("frame_rate", src_fps)
        target_fps_val = int(self.vsr_config["target_fps"])
        src_fps_frac = _to_exact_fps_fraction(eff_fps)
        tgt_fps_frac = _to_exact_fps_fraction(target_fps_val)
        out_fps_frac = compute_effective_output_fps(src_fps_frac, tgt_fps_frac)
        if preserve_audio and audio is not None:
            _validate_audio_inputs(
                audio,
                sr,
                torch,
                max_channels=(2 if _video_writer is None else None),
            )

        in_f = (
            1
            if (isinstance(frames, torch.Tensor) and frames.ndim == 3)
            else (int(frames.shape[0]) if isinstance(frames, torch.Tensor) and frames.ndim >= 1 else 0)
        )
        expected_out_f = (
            in_f
            if (in_f <= 0 or src_fps_frac <= tgt_fps_frac)
            else max(1, int(Fraction(in_f) * tgt_fps_frac / src_fps_frac))
        )

        out_frames = self(frames, frame_rate=eff_fps, **upscale_kwargs)
        out_frames_4d = out_frames.unsqueeze(0) if out_frames.ndim == 3 else out_frames
        out_f = int(out_frames_4d.shape[0])
        if expected_out_f > 0 and out_f != expected_out_f:
            raise ValueError(
                f"Audio/video frame count mismatch after Kandinsky VSR upscale: "
                f"expected {expected_out_f}, got {out_f}"
            )

        if preserve_audio and audio is not None:
            audio_to_write, eff_sr = _validate_and_trim_audio_rational(
                audio,
                sr,
                out_frames_count=out_f,
                out_fps_frac=out_fps_frac,
                torch_mod=torch,
            )
        else:
            audio_to_write = None
            eff_sr = int(sr) if (not isinstance(sr, bool) and isinstance(sr, int) and sr > 0) else 32000

        if _video_writer is not None:
            writer = _video_writer
        else:
            from quantfunc.pipelines import media as _media  # noqa: PLC0415

            writer = _media.export_av_mp4
        return Path(
            writer(
                out_frames_4d[..., :3],
                audio=audio_to_write,
                output_path=output_path,
                fps=float(out_fps_frac),
                audio_sample_rate=eff_sr,
            )
        )


def load_kandinsky_imagesr_pipeline(
    dit_path: str | os.PathLike[str],
    vae_path: str | os.PathLike[str],
    **kwargs: Any,
) -> QuantFuncKandinskyImageSRPipeline:
    """Convenience loader for Kandinsky ImageSR 2.0 (Base 4B / Flash 2B)."""
    return QuantFuncKandinskyImageSRPipeline.from_pretrained(dit_path, vae_path, **kwargs)


def load_kandinsky_vsr_pipeline(
    dit_path: str | os.PathLike[str],
    vae_path: str | os.PathLike[str],
    **kwargs: Any,
) -> QuantFuncKandinskyVideoSRPipeline:
    """Convenience loader for Kandinsky 6.0 Video SR 2.0."""
    return QuantFuncKandinskyVideoSRPipeline.from_pretrained(dit_path, vae_path, **kwargs)


__all__ = [
    "DXPolicy",
    "PiflowScheduler",
    "QuantFuncKandinskyImageSRPipeline",
    "QuantFuncKandinskyVideoSRPipeline",
    "VALID_IMAGESR_COLOR_MODES",
    "VALID_VSR_STITCH_MODES",
    "VALID_VSR_TARGET_RESOLUTIONS",
    "compute_effective_output_fps",
    "degrade_lq_latent",
    "load_kandinsky_imagesr_pipeline",
    "load_kandinsky_vsr_pipeline",
    "parse_vsr_scale",
    "policy_rollout_fm",
    "resample_video_frames_rational",
    "resolve_imagesr_timestep",
    "resolve_vsr_target_size",
    "shift_timesteps",
]
