"""MiniMax-H3 AV pipeline loader, Flex sigmas, image encoding, and two-stage helpers."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import math
import os
import threading
import types
import weakref
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Literal

import torch

from quantfunc.core._gpu_combos import resolve_gpu_devices_spec
from quantfunc.core._pipe_hooks import detach_session_hooks
from quantfunc.core import co_residency as _co_res
from quantfunc.core.cond_select import AudioSelectConfig, ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.config import ParallelConfig
from quantfunc.core.sol import (
    SolConfig,
    resolve_continuation_first_layers_dense,
    split_stage_dense_steps,
)
from quantfunc.core.cond_select_providers import (
    resolve_audio_mask_provider,
    resolve_mask_provider,
    submit_audio_condition_masks,
    submit_condition_masks,
)
from quantfunc.core.memory import (
    _inspect_unload_sig,
    _invoke_unload_fn,
    validate_unload_bytes,
    validate_unload_mode,
)
from quantfunc.enhance import (
    CallbackRefineBackend,
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    SdkRefineBackend,
    progressive_handoff_av,
    solve_progressive_sigmas,
)
from quantfunc.models.base import _build_vlm_text_keep_plan
from quantfunc.models.minimax_h3 import (
    QuantFuncMiniMaxH3Transformer3DModel,
    _derive_text_vision_row_ranges,
)
from quantfunc.pipelines._common import (
    _callable_accepts_kwarg,
    _callable_accepts_named_kwarg,
    align_canvas_up,
    align_size,
    apply_loader_accel_options,
    apply_loader_cond_select_options,
    apply_loader_refine_options,
    resolve_pipeline_parallel_args,
    apply_optional_face_refine,
    attach_pipeline_face_refine,
    build_loader_xfm_accel_kwargs,
    close_pipeline_components,
    finalize_pipeline_load,
    import_diffusers_class,
    infer_module_device_dtype,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    run_dense_euler_crop_loop,
    validate_face_refine_args,
    validate_loader_accel_options,
    validate_loader_refine_options,
)
from quantfunc.pipelines.h3_upscaler import SHARPNESS_DEFAULT, MiniMaxH3NeuralLatentUpscaler
from quantfunc.sampling.bundle import LatentBundle
from quantfunc.sampling.postprocess import apply_image_cas, resolve_cas_strength
from quantfunc.sampling.runner import StageSpec
from quantfunc.sampling.sigmas import (
    build_linear_sigmas,
    interpolate_anchor_sigmas,
    split_sigmas,
)
from quantfunc.sampling.upscalers import (
    InterpolateLatentUpscaler,
    LatentUpscaler,
    video_only_upscaler,
)

H3_FLEX_STEP_CHOICES: tuple[int, ...] = (4, 6, 7, 8, 9, 10)
H3_FLEX_SCHEDULES: dict[str, tuple[float, ...]] = {
    "standard": (1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0),
    "two_stage_sharp": (1.0, 0.80, 0.60, 0.42, 0.15, 0.03, 0.0),
    "curved_4step": (1.0, 0.72, 0.38, 0.12, 0.0),
    "simple": (1.0, 0.0),
}
H3_DEFAULT_VIDEO_SHIFT: float = 12.0
H3_DEFAULT_AUDIO_SHIFT: float = 3.0

_DEFAULT_STALE_SPATIAL_KEYS: frozenset[str] = frozenset(
    {
        "keyframes",
        "keyframe_latents",
        "first_frame",
        "last_frame",
        "refs",
        "ref_images",
        "ref_latents",
        "ref_videos",
        "image_cond",
        "video_cond",
        "spatial_cond",
        "av_conds",
        "cond_latents",
        "before_denoise_conds",
    }
)


def build_h3_flex_sigmas(
    steps: int | str = 6,
    *,
    schedule: str = "standard",
    shift: float = 12.0,
) -> list[float]:
    """Build MiniMax-H3 Flex sigmas (4, 6–10 steps) matching ``qf_h3_flex_scheduler``.

    Accepts integer or string ``steps`` in ``{4, 6, 7, 8, 9, 10}`` and ``schedule``
    in ``("standard", "two_stage_sharp", "curved_4step", "simple")``. Returns
    ``steps + 1`` strictly decreasing float64 sigmas starting at ``1.0`` and ending
    at ``0.0``.
    """
    if isinstance(steps, bool):
        raise ValueError(f"steps must be one of {H3_FLEX_STEP_CHOICES}, got {steps!r}.")
    if isinstance(steps, str):
        raw_s = steps.strip()
        if raw_s not in {str(s) for s in H3_FLEX_STEP_CHOICES}:
            raise ValueError(f"steps must be one of {H3_FLEX_STEP_CHOICES}, got {steps!r}.")
        num_steps = int(raw_s)
    elif isinstance(steps, int):
        if steps not in H3_FLEX_STEP_CHOICES:
            raise ValueError(f"steps must be one of {H3_FLEX_STEP_CHOICES}, got {steps!r}.")
        num_steps = steps
    else:
        raise ValueError(f"steps must be one of {H3_FLEX_STEP_CHOICES}, got {steps!r}.")

    if not isinstance(schedule, str) or schedule not in H3_FLEX_SCHEDULES:
        raise ValueError(
            f"schedule must be one of {tuple(H3_FLEX_SCHEDULES)}, got {schedule!r}."
        )

    return interpolate_anchor_sigmas(num_steps, H3_FLEX_SCHEDULES[schedule], shift=shift)


def build_h3_progressive_sigmas(
    steps: int = 4,
    *,
    curve: str = "curved_4step",
    shift_video: float = H3_DEFAULT_VIDEO_SHIFT,
    shift_audio: float = H3_DEFAULT_AUDIO_SHIFT,
    lib: Any = None,
) -> tuple[Any, Any]:
    """Solve coupled MiniMax-H3 video/audio progressive sigmas via native ``qf_enhance_progressive_step``."""
    return solve_progressive_sigmas(
        num_steps=int(steps),
        curve_preset=curve,
        shift_video=float(shift_video),
        shift_audio=float(shift_audio),
        lib=lib,
    )


def handoff_h3_progressive_av(
    video_x0_high: Any,
    video_noise_high: Any,
    *,
    sigma_km1: float,
    sigma_k: float,
    noise_scale: float = 1.0,
    audio_x_km1: Any = None,
    audio_x0_km1: Any = None,
    shift_video: float = H3_DEFAULT_VIDEO_SHIFT,
    shift_audio: float = H3_DEFAULT_AUDIO_SHIFT,
    audio_scale: float | None = None,
    lib: Any = None,
) -> tuple[Any, Any | None]:
    """Perform zero-restart MiniMax-H3 AV progressive handoff with default ``audio_scale = shift_video / shift_audio``."""
    if shift_audio <= 0.0 or shift_video <= 0.0:
        raise ValueError(f"shift_video and shift_audio must be > 0, got {(shift_video, shift_audio)!r}")
    eff_audio_scale = (float(shift_video) / float(shift_audio)) if audio_scale is None else float(audio_scale)
    return progressive_handoff_av(
        video_x0_high,
        video_noise_high,
        sigma_km1=float(sigma_km1),
        sigma_k=float(sigma_k),
        noise_scale=float(noise_scale),
        audio_x_km1=audio_x_km1,
        audio_x0_km1=audio_x0_km1,
        audio_scale=eff_audio_scale,
        lib=lib,
    )


def _extract_h3_image_refs(
    minimax_refs: Sequence[Mapping[str, Any]] | None,
    av_conditions: Mapping[str, Any] | Sequence[Mapping[str, Any] | None] | None,
) -> list[dict[str, Any]]:
    raw_refs: list[Mapping[str, Any]] = []
    if minimax_refs:
        raw_refs.extend(r for r in minimax_refs if isinstance(r, Mapping))
    elif av_conditions is not None:
        if isinstance(av_conditions, Mapping):
            cond_refs = av_conditions.get("refs")
            if isinstance(cond_refs, Sequence) and not isinstance(cond_refs, str | bytes):
                raw_refs.extend(r for r in cond_refs if isinstance(r, Mapping))
        elif isinstance(av_conditions, Sequence) and not isinstance(av_conditions, str | bytes):
            for branch in av_conditions:
                if isinstance(branch, Mapping) and isinstance(branch.get("refs"), Sequence):
                    raw_refs.extend(r for r in branch["refs"] if isinstance(r, Mapping))
                    break
    return [dict(r) for r in raw_refs if str(r.get("kind", "")).lower() == "image"]


def _resolve_h3_audio_spec(xfm: Any) -> tuple[int, int]:
    """Resolve ``(audio_in_channels, stereo_channels)`` for MiniMax-H3 AV transformers."""
    aud_ch = 0
    ch_fn = getattr(xfm, "_audio_in_channels", None)
    if callable(ch_fn):
        try:
            aud_ch = int(ch_fn())
        except Exception:  # noqa: BLE001
            aud_ch = 0
    xfm_cfg = getattr(xfm, "config", None)
    if aud_ch <= 0:
        raw_ch: Any = None
        if isinstance(xfm_cfg, Mapping):
            raw_ch = xfm_cfg.get("audio_in_channels") or xfm_cfg.get("audio_latents_dim")
        elif xfm_cfg is not None:
            raw_ch = getattr(xfm_cfg, "audio_in_channels", None) or getattr(xfm_cfg, "audio_latents_dim", None)
        if raw_ch is None:
            raw_ch = getattr(xfm, "audio_in_channels", 0)
        aud_ch = int(raw_ch or 0)

    stereo = 0
    st_fn = getattr(xfm, "_audio_stereo_channels", None)
    if callable(st_fn):
        try:
            stereo = int(st_fn())
        except Exception:  # noqa: BLE001
            stereo = 0
    if stereo <= 0:
        raw_st: Any = None
        if isinstance(xfm_cfg, Mapping):
            raw_st = xfm_cfg.get("audio_channels")
        elif xfm_cfg is not None:
            raw_st = getattr(xfm_cfg, "audio_channels", None)
        if raw_st is None:
            raw_st = getattr(xfm, "audio_channels", None)
        stereo = int(raw_st) if raw_st is not None and int(raw_st) > 0 else 2
    return aud_ch, max(1, stereo)


def _encode_h3_pixels_01_to_vae_input(vae: Any, px_01: torch.Tensor) -> torch.Tensor:
    """Convert ``[0, 1]`` FP32 RGB pixels into the pixel domain expected by ``vae.encode()``."""
    if _uses_imagenet_pixel_norm(vae):
        norm_fn = getattr(vae, "normalize_pixels", None)
        if callable(norm_fn):
            return norm_fn(px_01)
        from quantfunc.models.minimax_h3_vae import IMAGENET_MEAN, IMAGENET_STD

        view = (1, 3) + (1,) * (px_01.ndim - 2)
        im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=px_01.device).view(view)
        im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=px_01.device).view(view)
        return (px_01.float() - im_mean) / im_std
    return px_01.float() * 2.0 - 1.0


def _decode_h3_latent_to_01(
    vae: Any,
    latents: torch.Tensor,
    *,
    parallel_rank_pin: int | None = None,
) -> torch.Tensor:
    """Decode normalized MiniMax-H3 latents into FP32 ``[0, 1]`` RGB pixels honoring ``pixel_norm_type``."""
    use_imagenet = _uses_imagenet_pixel_norm(vae)
    is_native_vae = getattr(vae, "_native_handle", None) is not None
    if is_native_vae:
        z = latents
    else:
        vae_dev, vae_dtype = infer_module_device_dtype(vae)
        z = latents
        if vae_dev is not None:
            z = z.to(device=vae_dev)
        if vae_dtype is not None:
            z = z.to(dtype=vae_dtype)

    with torch.no_grad():
        dn_fn = getattr(vae, "decode_normalized_latents_to_pixels", None)
        if use_imagenet and callable(dn_fn):
            if parallel_rank_pin is not None and _callable_accepts_named_kwarg(dn_fn, "parallel_rank_pin"):
                return dn_fn(z, clamp=True, parallel_rank_pin=parallel_rank_pin).detach().float()
            return dn_fn(z, clamp=True).detach().float()

        denorm_lat_fn = getattr(vae, "denormalize_latents", None)
        if callable(denorm_lat_fn):
            z = denorm_lat_fn(z)
        else:
            cfg_obj = getattr(vae, "config", None)
            mean_raw = getattr(vae, "latents_mean", None)
            if mean_raw is None and cfg_obj is not None:
                mean_raw = getattr(cfg_obj, "latents_mean", None)
            std_raw = getattr(vae, "latents_std", None)
            if std_raw is None and cfg_obj is not None:
                std_raw = getattr(cfg_obj, "latents_std", None)
            if mean_raw is not None and std_raw is not None and z.ndim in (4, 5):
                ch = int(z.shape[1])
                view = (1, ch) + (1,) * (z.ndim - 2)
                mean = _coerce_channel_stat_vector(mean_raw, ch, "latents_mean", require_positive=False).view(view).to(device=z.device, dtype=z.dtype)
                std = _coerce_channel_stat_vector(std_raw, ch, "latents_std", require_positive=True).view(view).to(device=z.device, dtype=z.dtype)
                z = z * std + mean
            else:
                sc = getattr(cfg_obj, "scaling_factor", getattr(vae, "scaling_factor", None)) if cfg_obj is not None else getattr(vae, "scaling_factor", None)
                sf = getattr(cfg_obj, "shift_factor", getattr(vae, "shift_factor", None)) if cfg_obj is not None else getattr(vae, "shift_factor", None)
                if sc is not None and float(sc) != 1.0:
                    z = z / float(sc)
                if sf is not None and float(sf) != 0.0:
                    z = z + float(sf)

        dec = vae.decode(z)
        vid = dec.sample if hasattr(dec, "sample") else (dec[0] if isinstance(dec, tuple) else dec)
        if use_imagenet:
            denorm_px_fn = getattr(vae, "denormalize_pixels", None)
            if callable(denorm_px_fn):
                return denorm_px_fn(vid.detach().float(), clamp=True)
            from quantfunc.models.minimax_h3_vae import IMAGENET_MEAN, IMAGENET_STD

            view = (1, 3) + (1,) * (vid.ndim - 2)
            im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=vid.device).view(view)
            im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=vid.device).view(view)
            return (vid.detach().float() * im_std + im_mean).clamp(0.0, 1.0)
        return (vid.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)


_PY_VAE_LOCK = threading.Lock()


def build_minimax_h3_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    minimax_refs: Sequence[Mapping[str, Any]] | None = None,
    av_conditions: Mapping[str, Any] | Sequence[Mapping[str, Any] | None] | None = None,
    shift: float = H3_DEFAULT_VIDEO_SHIFT,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a model-family ``SdkRefineBackend`` for MiniMax-H3 AV pipelines.

    - Aligns crop canvas upward to 32px and frame counts to ``17k + 5`` (temporal spec ``(17, 5, 5)``).
    - Honors ``vae.pixel_norm_type`` (ImageNet normalization vs ``[-1, 1]``).
    - Forces dense attention/cache isolation and ``data_direction=False`` during crop sampling.
    - Synthesizes a compliant ``[B, N_aud, audio_ch]`` silent placeholder audio latent and discards it after sampling.
    - Guards FL2VA backbones against Face-Ref bleed, strips orphan Picture prefixes on CFG negative branches,
      and exposes thread-local ``with_rank_pin(rank)`` views for zero-copy Layer A multi-GPU scaling.
    """
    vae = getattr(pipe, "vae", None)
    xfm = getattr(pipe, "transformer", None)
    if vae is None or xfm is None:
        raise ValueError("MiniMax-H3 refine backend requires pipe.vae and pipe.transformer.")

    image_refs = _extract_h3_image_refs(minimax_refs, av_conditions)
    explicit_av_keyframes = (
        isinstance(av_conditions, Mapping) and bool(av_conditions.get("keyframes"))
    ) or (
        isinstance(av_conditions, Sequence)
        and not isinstance(av_conditions, str | bytes)
        and any(isinstance(b, Mapping) and bool(b.get("keyframes")) for b in av_conditions)
    )
    xfm_base = os.path.basename(
        str(
            getattr(xfm, "weights_path", "")
            or getattr(xfm, "_weights_path", "")
            or getattr(xfm, "name_or_path", "")
            or ""
        )
    ).lower()
    has_ref_tok = any(tok in xfm_base for tok in ("ref2va", "ref2av", "transformer_ref", "ref2v_"))
    has_fl_tok = any(tok in xfm_base for tok in ("fl2va", "fl2av", "fl2v_"))
    has_fl2va_backbone = (
        bool(extra.get("fl2va"))
        or (str(getattr(pipe, "_qf_variant", "") or "").lower() == "fl2va")
        or (has_fl_tok and not has_ref_tok)
        or (explicit_av_keyframes and not image_refs)
    )

    eff_prompt = prompt
    raw_refine_mode = str(extra.get("refine_mode") or "").strip().lower()
    eff_vlm_mode: str | None = (
        ("refine" if raw_refine_mode in ("", "auto") else raw_refine_mode)
        if (isinstance(eff_prompt, str) and eff_prompt.strip() and not has_fl2va_backbone)
        else None
    )
    eff_ref_vlm_encode = str(extra.get("ref_vlm_encode") or "auto")
    neg_has_picture = isinstance(negative_prompt, str) and ("<Picture" in negative_prompt)

    resolved_ctx = resolve_refine_prompt_context(
        pipe,
        prompt=eff_prompt,
        negative_prompt=negative_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        do_cfg=bool(extra.get("do_cfg", False)),
        skip_encode=bool(extra.get("_skip_prompt_encode", False)),
        eff_mode=eff_vlm_mode,
        ref_vlm_encode=eff_ref_vlm_encode,
    )
    eff_prompt_embeds = resolved_ctx["prompt_embeds"]
    eff_neg_embeds = resolved_ctx["negative_prompt_embeds"]

    par_cfg = getattr(xfm, "parallel_config", None)
    par_devices = tuple(int(d) for d in par_cfg.devices) if (par_cfg is not None and par_cfg.devices) else (int(getattr(xfm, "_device_id", 0)),)
    par_strategy = str(par_cfg.strategy) if par_cfg is not None else "auto"
    can_pin_rank = callable(getattr(xfm, "create_rank_pinned_view", None)) and par_strategy != "stage_split"

    def _align_canvas(canvas_size: int, num_frames: int) -> tuple[int, int, int]:
        hw = align_canvas_up(canvas_size, 32)
        n = max(int(num_frames), 1)
        pad_n = 5 if n <= 5 else 5 + ((n - 5 + 16) // 17) * 17
        return hw, hw, pad_n

    def _make_backend_for_xfm(cur_xfm: Any, *, rank_pin: int | None) -> CallbackRefineBackend:
        is_native_vae = getattr(vae, "_native_handle", None) is not None

        def _encode_crops(crops_nhwc_f32: Any) -> torch.Tensor:
            import numpy as np  # noqa: PLC0415

            arr = np.ascontiguousarray(crops_nhwc_f32, dtype=np.float32)
            if not arr.flags.writeable:
                arr = arr.copy()
            vid_01 = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)
            vid = _encode_h3_pixels_01_to_vae_input(vae, vid_01)

            def _do_encode() -> torch.Tensor:
                vae_dev, vae_dtype = infer_module_device_dtype(vae)
                nonlocal vid
                if vae_dev is not None:
                    vid = vid.to(device=vae_dev)
                if vae_dtype is not None:
                    vid = vid.to(dtype=vae_dtype)
                with torch.no_grad():
                    enc = vae.encode(vid)
                    if hasattr(enc, "latent_dist"):
                        lat = enc.latent_dist.mode() if callable(getattr(enc.latent_dist, "mode", None)) else enc.latent_dist.sample()
                    elif hasattr(enc, "latents"):
                        lat = enc.latents
                    elif isinstance(enc, tuple):
                        lat = enc[0]
                    else:
                        lat = enc
                    norm_lat_fn = getattr(vae, "normalize_latents", None)
                    if callable(norm_lat_fn):
                        lat = norm_lat_fn(lat)
                    else:
                        cfg_obj = getattr(vae, "config", None)
                        mean_raw = getattr(vae, "latents_mean", None)
                        if mean_raw is None and cfg_obj is not None:
                            mean_raw = getattr(cfg_obj, "latents_mean", None)
                        std_raw = getattr(vae, "latents_std", None)
                        if std_raw is None and cfg_obj is not None:
                            std_raw = getattr(cfg_obj, "latents_std", None)
                        if mean_raw is not None and std_raw is not None and lat.ndim == 5:
                            ch = int(lat.shape[1])
                            mean = _coerce_channel_stat_vector(mean_raw, ch, "latents_mean", require_positive=False).view(1, ch, 1, 1, 1).to(device=lat.device, dtype=lat.dtype)
                            std = _coerce_channel_stat_vector(std_raw, ch, "latents_std", require_positive=True).view(1, ch, 1, 1, 1).to(device=lat.device, dtype=lat.dtype)
                            lat = (lat - mean) / std
                    return lat

            if rank_pin is not None and not is_native_vae:
                with _PY_VAE_LOCK:
                    return _do_encode()
            return _do_encode()

        _anchor_lat_cache: list[tuple[Any, Any, torch.Tensor]] = []

        def _sample_crops(
            latent: torch.Tensor,
            *,
            steps: int,
            denoise: float,
            seed: int,
            cfg: float,
            anchor_crop: Any = None,
            latent_frame_offset: int = 0,
            refine_mode: str = "auto",
            sample_sigmas: Sequence[float] | None = None,
            repaint_mask: Any = None,
        ) -> torch.Tensor:
            dev = resolve_pipeline_execution_device(cur_xfm, latents=latent, prompt_embeds=eff_prompt_embeds)
            act_dtype = cur_xfm.dtype if getattr(cur_xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else latent.dtype
            lat = latent.to(device=dev, dtype=act_dtype)
            pos_ctx = eff_prompt_embeds.to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
            neg_ctx = eff_neg_embeds.to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_neg_embeds) else None
            do_cfg = float(cfg) > 1.0 and neg_ctx is not None

            anchor_active = False
            if has_fl2va_backbone:
                _anchor_lat_cache.clear()
                eff_refs: list[dict[str, Any]] = []
            elif anchor_crop is not None:
                if (
                    _anchor_lat_cache
                    and _anchor_lat_cache[0][0] is anchor_crop
                    and not getattr(getattr(anchor_crop, "flags", None), "writeable", True)
                ):
                    a_lat = _anchor_lat_cache[0][2].to(device=dev, dtype=act_dtype)
                else:
                    import numpy as np  # noqa: PLC0415

                    a_arr = np.ascontiguousarray(anchor_crop, dtype=np.float32)
                    if a_arr.ndim == 3:
                        a_arr = a_arr[None, ...]
                    a_key = np.ascontiguousarray(a_arr[:1], dtype=np.float32)
                    if (
                        _anchor_lat_cache
                        and _anchor_lat_cache[0][1].shape == a_key.shape
                        and bool(np.array_equal(_anchor_lat_cache[0][1], a_key))
                    ):
                        a_lat = _anchor_lat_cache[0][2].to(device=dev, dtype=act_dtype)
                    else:
                        a_lat = _encode_crops(a_key).to(device=dev, dtype=act_dtype)
                        if a_lat.ndim == 4:
                            a_lat = a_lat.unsqueeze(2)
                        elif a_lat.ndim == 5 and int(a_lat.shape[2]) > 1:
                            a_lat = a_lat[:, :, :1]
                        _anchor_lat_cache[:] = [(anchor_crop, a_key.copy(), a_lat.detach())]
                eff_refs = [{"kind": "image", "latent": a_lat}]
                anchor_active = True
            else:
                _anchor_lat_cache.clear()
                eff_refs = list(image_refs)

            # Compliant [B, N_aud, audio_ch] silent placeholder audio latent (channel last, divisible by stereo).
            audio_ch, stereo = _resolve_h3_audio_spec(cur_xfm)
            placeholder_audio: torch.Tensor | None = None
            if audio_ch > 0:
                lat_t = int(lat.shape[2]) if lat.ndim == 5 else 1
                n_aud = max(1, lat_t) * stereo
                placeholder_audio = torch.zeros((int(lat.shape[0]), n_aud, audio_ch), device=dev, dtype=act_dtype)

            accepts_data_dir = _callable_accepts_kwarg(cur_xfm, "data_direction")
            accepts_av_cond = _callable_accepts_kwarg(cur_xfm, "av_conditions")
            accepts_legacy_refs = (not accepts_av_cond) and _callable_accepts_named_kwarg(cur_xfm, "minimax_refs")

            def _invoke(x_cur: torch.Tensor, sigma: float, ctx: torch.Tensor | None, is_neg: bool) -> torch.Tensor:
                kw: dict[str, Any] = {
                    "timestep": torch.tensor([sigma], device=dev, dtype=torch.float32),
                    "return_dict": True,
                }
                if accepts_data_dir:
                    kw["data_direction"] = False
                if ctx is not None:
                    kw["encoder_hidden_states"] = ctx
                if placeholder_audio is not None:
                    kw["audio_hidden_states"] = placeholder_audio
                send_refs = bool(eff_refs) and (
                    not is_neg
                    or (do_cfg and (not anchor_active or neg_has_picture or negative_prompt_embeds is not None))
                )
                if send_refs:
                    if accepts_av_cond:
                        kw["av_conditions"] = {"refs": eff_refs}
                    elif accepts_legacy_refs:
                        kw["minimax_refs"] = eff_refs
                try:
                    out = cur_xfm(x_cur, **kw)
                except TypeError:
                    kw.pop("av_conditions", None)
                    kw.pop("minimax_refs", None)
                    try:
                        out = cur_xfm(x_cur, **kw)
                    except TypeError:
                        kw.pop("audio_hidden_states", None)
                        kw.pop("data_direction", None)
                        out = cur_xfm(x_cur, **kw)
                if hasattr(out, "sample"):
                    return out.sample
                if isinstance(out, tuple):
                    return out[0]
                return out

            def _predict(x_cur: torch.Tensor, sigma: float, _idx: int, _total: int) -> torch.Tensor:
                if do_cfg:
                    pos_v = _invoke(x_cur, sigma, pos_ctx, False)
                    neg_v = _invoke(x_cur, sigma, neg_ctx, True)
                    return neg_v + float(cfg) * (pos_v - neg_v)
                return _invoke(x_cur, sigma, pos_ctx, False)

            saved_bound_av: tuple[Any, Any, list[bool], bool, float] | None = None
            if (
                getattr(cur_xfm, "_av_conditions", None) is not None
                and callable(getattr(cur_xfm, "clear_av_conditions", None))
            ):
                saved_bound_av = (
                    getattr(cur_xfm, "_av_conditions", None),
                    getattr(cur_xfm, "_av_cond_branches", None),
                    list(getattr(cur_xfm, "_av_branch_has_audio", ())),
                    bool(getattr(cur_xfm, "_av_seen_audio_split", False)),
                    float(getattr(cur_xfm, "_audio_cond_noise_aug", 1.0)),
                )
                cur_xfm.clear_av_conditions()

            try:
                return run_dense_euler_crop_loop(
                    lat,
                    predict_velocity=_predict,
                    steps=steps,
                    denoise=denoise,
                    seed=seed,
                    sigmas=sample_sigmas,
                    shift=shift,
                    transformers=(cur_xfm,),
                    latent_frame_offset=int(latent_frame_offset),
                    refine_mode=refine_mode,
                    repaint_mask=repaint_mask,
                )
            finally:
                if saved_bound_av is not None:
                    cur_xfm._av_conditions = saved_bound_av[0]
                    cur_xfm._av_cond_branches = saved_bound_av[1]
                    cur_xfm._av_branch_has_audio = saved_bound_av[2]
                    cur_xfm._av_seen_audio_split = saved_bound_av[3]
                    cur_xfm._audio_cond_noise_aug = saved_bound_av[4]
                    if hasattr(cur_xfm, "_av_cond_version"):
                        cur_xfm._av_cond_version += 1
                    cache = getattr(cur_xfm, "_av_cond_device_cache", None)
                    if isinstance(cache, dict):
                        cache.clear()

        def _decode_crops(refined_latent: torch.Tensor, num_frames: int) -> Any:
            import numpy as np  # noqa: PLC0415

            def _do_decode() -> Any:
                vid_01 = _decode_h3_latent_to_01(vae, refined_latent, parallel_rank_pin=rank_pin)
                if vid_01.ndim == 5:
                    vid_01 = vid_01[0].permute(1, 2, 3, 0)
                elif vid_01.ndim == 4:
                    vid_01 = vid_01.permute(0, 2, 3, 1)
                arr = np.ascontiguousarray(vid_01.cpu().numpy(), dtype=np.float32)
                return arr[: int(num_frames)]

            if rank_pin is not None and not is_native_vae:
                with _PY_VAE_LOCK:
                    return _do_decode()
            return _do_decode()

        def _with_rank_pin(target_rank: int) -> CallbackRefineBackend:
            pinned = xfm.create_rank_pinned_view(target_rank)
            return _make_backend_for_xfm(pinned, rank_pin=target_rank)

        return CallbackRefineBackend(
            align_canvas=_align_canvas,
            encode_crops=_encode_crops,
            sample_crops=_sample_crops,
            decode_crops=_decode_crops,
            temporal_chunk_spec=(17, 5, 5),
            spatial_compression=16,
            clear_anchor_cache=_anchor_lat_cache.clear,
            parallel_devices=par_devices,
            parallel_strategy=par_strategy,
            supports_rank_local=can_pin_rank,
            with_rank_pin=_with_rank_pin if can_pin_rank else None,
        )

    return _make_backend_for_xfm(xfm, rank_pin=None)


_build_refine_backend = build_minimax_h3_refine_backend


def _coerce_channel_stat_vector(
    raw: Any,
    channels: int,
    label: str,
    *,
    require_positive: bool,
) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        if raw.ndim != 1:
            raise ValueError(f"VAE {label} must be 1D, got {raw.ndim}D.")
        items = raw.detach().cpu().tolist()
    elif isinstance(raw, list | tuple):
        items = list(raw)
    else:
        raise ValueError(f"VAE {label} must be a 1D tensor or sequence, got {type(raw).__name__}.")
    if len(items) != channels:
        raise ValueError(f"VAE {label} length {len(items)} != latent channels {channels}.")
    vals: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise ValueError(f"VAE {label} contains non-numeric entry {item!r}.")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"VAE {label} contains non-finite value {item!r}.")
        if require_positive and val <= 0.0:
            raise ValueError(f"VAE {label} must be strictly positive, got {val!r}.")
        vals.append(val)
    return torch.tensor(vals, dtype=torch.float32)


def _uses_imagenet_pixel_norm(vae: Any) -> bool:
    """Return True when ``vae`` (or its ``config``) declares ``pixel_norm_type == 'imagenet'``."""
    raw = getattr(vae, "pixel_norm_type", None)
    if raw is None:
        vae_cfg = getattr(vae, "config", None)
        if vae_cfg is not None:
            raw = getattr(vae_cfg, "pixel_norm_type", None)
    return isinstance(raw, str) and raw.strip().lower() == "imagenet"


def _coerce_rgb_tensor_to_01(tensor: torch.Tensor) -> torch.Tensor:
    """Coerce a 4D/5D 3-channel RGB tensor into ``[1, 3, H, W]`` float32 pixels in ``[0, 1]``."""
    if tensor.ndim not in (4, 5):
        raise ValueError(f"MiniMax-H3 RGB tensor must be 4D or 5D, got {tensor.ndim}D.")
    if tensor.ndim == 5:
        if int(tensor.shape[2]) != 1:
            raise ValueError(
                f"MiniMax-H3 5D RGB tensor must have T=1, got shape {tuple(tensor.shape)}."
            )
        t_4d = tensor.squeeze(2)
    else:
        t_4d = tensor
    if int(t_4d.shape[0]) != 1 or int(t_4d.shape[1]) != 3:
        raise ValueError(
            f"MiniMax-H3 RGB tensor must have shape [1, 3, H, W] or [1, 3, 1, H, W], got {tuple(tensor.shape)}."
        )
    if t_4d.dtype == torch.bool:
        raise ValueError("MiniMax-H3 RGB tensor must not have bool dtype.")
    if t_4d.dtype == torch.uint8:
        return t_4d.to(dtype=torch.float32) / 255.0
    if not t_4d.is_floating_point():
        raise ValueError(f"MiniMax-H3 RGB tensor must be float or uint8, got {t_4d.dtype}.")
    px = t_4d.detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(px).all().item()):
        raise ValueError("MiniMax-H3 RGB tensor contains NaN or Inf values.")
    min_v = float(px.min().item())
    max_v = float(px.max().item())
    if min_v < -1e-4:
        return ((px + 1.0) * 0.5).clamp(0.0, 1.0)
    if max_v > 1.0 + 1e-4:
        return (px / 255.0).clamp(0.0, 1.0)
    return px.clamp(0.0, 1.0)


def encode_h3_image_latent(
    pipe_or_vae: Any,
    image: Any,
    width: int,
    height: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Encode a ``PIL.Image``, image path, or 3ch RGB tensor into a normalized MiniMax-H3 VAE latent.

    Fails closed with ``RuntimeError`` when no loaded VAE with ``encode()`` is
    available. Automatically applies ImageNet pixel normalization when the VAE
    declares ``pixel_norm_type == "imagenet"`` (e.g., ``QuantFuncMiniMaxH3VideoVAE``
    and ``AutoencoderKLMiniMaxH3``), while preserving ``[-1, 1]`` normalization for
    legacy VAE wrappers. Supports both 24-channel ``latents_mean``/``latents_std``
    and scalar ``shift_factor``/``scaling_factor`` latent normalization conventions.
    """
    for axis, val in (("width", width), ("height", height)):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{axis} must be a positive integer, got {val!r}.")

    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise RuntimeError(
            "MiniMax-H3 image latent encoding requires a loaded VAE with encode()."
        )

    use_imagenet = _uses_imagenet_pixel_norm(vae)
    if torch.is_tensor(image):
        px_01 = _coerce_rgb_tensor_to_01(image)
        if (int(px_01.shape[-2]), int(px_01.shape[-1])) != (int(height), int(width)):
            px_01 = torch.nn.functional.interpolate(
                px_01,
                size=(int(height), int(width)),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        img_5d = px_01.unsqueeze(2)
        if not use_imagenet:
            img_5d = img_5d * 2.0 - 1.0
    else:
        from quantfunc.pipelines.media import pil_to_tensor

        norm_mode = "0_1" if use_imagenet else "neg1_pos1"
        img_4d = pil_to_tensor(image, size=(width, height), dtype=torch.float32, normalize=norm_mode)
        img_5d = img_4d.unsqueeze(2)  # [1, 3, 1, H, W]

    vae_dev_attr = getattr(vae, "device", None)
    vae_is_cuda = (
        (isinstance(vae_dev_attr, torch.device) and vae_dev_attr.type == "cuda")
        or (isinstance(vae_dev_attr, str) and torch.device(vae_dev_attr).type == "cuda")
    )
    if (
        use_imagenet
        and getattr(vae, "_native_handle", None) is not None
        and vae_is_cuda
        and callable(getattr(vae, "encode_pixels_to_normalized_latents", None))
    ):
        with torch.no_grad():
            lat = vae.encode_pixels_to_normalized_latents(img_5d, sample=False)
        target_kwargs: dict[str, Any] = {}
        if device is not None:
            target_dev = torch.device(device)
            if target_dev != lat.device:
                target_kwargs["device"] = target_dev
        if dtype is not None and dtype != lat.dtype:
            target_kwargs["dtype"] = dtype
        return lat.to(**target_kwargs) if target_kwargs else lat

    if use_imagenet:
        norm_fn = getattr(vae, "normalize_pixels", None)
        if callable(norm_fn):
            img_5d = norm_fn(img_5d)
        else:
            from quantfunc.models.minimax_h3_vae import IMAGENET_MEAN, IMAGENET_STD

            im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=img_5d.device).view(1, 3, 1, 1, 1)
            im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=img_5d.device).view(1, 3, 1, 1, 1)
            img_5d = (img_5d - im_mean) / im_std

    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    enc_device = vae_dev if vae_dev is not None else (torch.device(device) if device is not None else None)
    enc_dtype = vae_dtype if vae_dtype is not None else dtype

    to_kwargs: dict[str, Any] = {}
    if enc_device is not None:
        to_kwargs["device"] = enc_device
    if enc_dtype is not None:
        to_kwargs["dtype"] = enc_dtype
    if to_kwargs:
        img_5d = img_5d.to(**to_kwargs)

    with torch.no_grad():
        encoded = vae.encode(img_5d)
        if hasattr(encoded, "latent_dist"):
            dist = encoded.latent_dist
            lat = dist.mode() if callable(getattr(dist, "mode", None)) else dist.sample()
        elif hasattr(encoded, "latents"):
            lat = encoded.latents
        elif isinstance(encoded, tuple):
            lat = encoded[0]
        else:
            lat = encoded

        if not isinstance(lat, torch.Tensor) or lat.ndim < 4:
            raise RuntimeError(
                f"VAE encode() returned invalid latent tensor: {type(lat).__name__}."
            )

        vae_cfg = getattr(vae, "config", None)
        raw_mean = getattr(vae, "latents_mean", None)
        if raw_mean is None and vae_cfg is not None:
            raw_mean = getattr(vae_cfg, "latents_mean", None)
        raw_std = getattr(vae, "latents_std", None)
        if raw_std is None and vae_cfg is not None:
            raw_std = getattr(vae_cfg, "latents_std", None)

        if raw_mean is not None or raw_std is not None:
            if raw_mean is None or raw_std is None:
                raise ValueError(
                    "VAE must provide both latents_mean and latents_std when channelwise stats are used."
                )
            ch = int(lat.shape[1])
            mean_1d = _coerce_channel_stat_vector(raw_mean, ch, "latents_mean", require_positive=False)
            std_1d = _coerce_channel_stat_vector(raw_std, ch, "latents_std", require_positive=True)
            view_shape = (1, ch) + (1,) * (lat.ndim - 2)
            mean_t = mean_1d.view(view_shape).to(device=lat.device, dtype=lat.dtype)
            std_t = std_1d.view(view_shape).to(device=lat.device, dtype=lat.dtype)
            lat = (lat - mean_t) / std_t
        else:
            shift_factor = (
                getattr(vae_cfg, "shift_factor", None) if vae_cfg is not None else None
            )
            if shift_factor is None:
                shift_factor = getattr(vae, "shift_factor", None)
            scaling_factor = (
                getattr(vae_cfg, "scaling_factor", None) if vae_cfg is not None else None
            )
            if scaling_factor is None:
                scaling_factor = getattr(vae, "scaling_factor", None)
            if shift_factor is not None:
                sf = float(shift_factor)
                if not math.isfinite(sf):
                    raise ValueError(f"VAE shift_factor must be finite, got {shift_factor!r}.")
                lat = lat - sf
            if scaling_factor is not None:
                scf = float(scaling_factor)
                if not math.isfinite(scf) or scf == 0.0:
                    raise ValueError(
                        f"VAE scaling_factor must be finite and non-zero, got {scaling_factor!r}."
                    )
                lat = lat * scf

    target_kwargs: dict[str, Any] = {}
    if device is not None:
        target_dev = torch.device(device)
        if target_dev != lat.device:
            target_kwargs["device"] = target_dev
    if dtype is not None and dtype != lat.dtype:
        target_kwargs["dtype"] = dtype
    return lat.to(**target_kwargs) if target_kwargs else lat


def encode_h3_conditions_with_select(
    pipe_or_vae: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig | None = None,
    spatial_scale: int = 16,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    temporal_grid: tuple[int, int | None] = (4, 17),
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    provider: Any | None = None,
    audio_provider: Any | None = None,
) -> tuple[list[dict[str, Any]], ConditionKeepPlan | None]:
    """Encode MiniMax-H3 visual/audio conditions while overlapping host mask calculation with VAE encode.

    When ``config`` is ``None`` or ``config.enabled`` is ``False``, encodes latents with zero
    selection overhead and returns ``(conds, None)``. When enabled, submits visual and audio mask
    jobs onto a bounded ``ThreadPoolExecutor`` before invoking ``vae.encode()`` so host mask
    computation overlaps with GPU encoding. For ``kind == 'video_audio'``, both visual and audio
    scoring jobs are submitted in parallel and backfilled onto the same ``cond_index``.
    """
    pt, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    conds_out: list[dict[str, Any]] = []
    if not items:
        return conds_out, None

    select_active = config is not None and bool(config.enabled)
    aud_cfg = (
        config.audio
        if (select_active and config is not None and isinstance(config.audio, AudioSelectConfig))
        else None
    )
    audio_select_active = bool(select_active and aud_cfg is not None and aud_cfg.enabled)

    mask_tasks: list[dict[str, Any]] = []
    task_to_cond_idx: list[int] = []
    task_to_vis_slot: list[int] = []

    audio_mask_tasks: list[dict[str, Any]] = []
    audio_task_to_cond_idx: list[int] = []
    audio_task_to_slot: list[int] = []

    def _infer_orig_grid(item: Mapping[str, Any]) -> tuple[int, int, int]:
        if "orig_grid" in item and item["orig_grid"] is not None:
            g = tuple(int(d) for d in item["orig_grid"])
            if len(g) != 3:
                raise ValueError(f"orig_grid must be (T_tok, H_tok, W_tok), got {g!r}")
            return (g[0], g[1], g[2])
        w = int(item["width"])
        h = int(item["height"])
        lat_h = h // spatial_scale
        lat_w = w // spatial_scale
        if item.get("kind") in ("video", "video_audio"):
            t_lat = int(item.get("latent_t", 1))
        else:
            t_lat = 1
        return (max(1, t_lat // pt), max(1, lat_h // ph), max(1, lat_w // pw))

    def _infer_audio_orig_frames(item: Mapping[str, Any]) -> int | None:
        for key in ("audio_orig_frames", "orig_audio_frames", "audio_latent_t"):
            val = item.get(key)
            if val is not None:
                return int(val)
        alat = item.get("audio_latent")
        if torch.is_tensor(alat) and alat.ndim == 4:
            return int(alat.shape[3])
        return None

    vis_slot_counter = 0
    audio_slot_counter = 0
    if select_active:
        assert config is not None
        for idx, item in enumerate(items):
            kind = str(item.get("kind", "image"))
            if kind != "audio":
                cur_vis_slot = vis_slot_counter
                vis_slot_counter += 1
                has_px = item.get("pixels") is not None or item.get("image") is not None
                has_mask = item.get("mask") is not None or (
                    config.provider == "custom_mask" and config.custom_masks is not None
                )
                if has_px or has_mask:
                    orig_grid = _infer_orig_grid(item)
                    is_vid = kind in ("video", "video_audio")
                    task: dict[str, Any] = {
                        "cond_index": idx,
                        "orig_grid": orig_grid,
                        "is_video": is_vid,
                    }
                    if item.get("pixels") is not None:
                        task["pixels"] = item["pixels"]
                    elif item.get("image") is not None:
                        task["pixels"] = item["image"]
                    if item.get("mask") is not None:
                        task["mask"] = item["mask"]
                    if is_vid:
                        task["temporal_grid"] = item.get("temporal_grid", temporal_grid)
                    mask_tasks.append(task)
                    task_to_cond_idx.append(idx)
                    task_to_vis_slot.append(cur_vis_slot)

            if kind in ("audio", "video_audio"):
                cur_audio_slot = audio_slot_counter
                audio_slot_counter += 1
                if audio_select_active and aud_cfg is not None:
                    wf = item.get("audio_waveform", item.get("waveform"))
                    sr = item.get("audio_sample_rate", item.get("sample_rate"))
                    aud_obj = item.get("audio")
                    if isinstance(aud_obj, Mapping):
                        if wf is None:
                            wf = aud_obj.get("waveform")
                        if sr is None:
                            sr = aud_obj.get("sample_rate")
                    aud_mask = item.get("audio_keep_mask", item.get("audio_mask"))
                    has_aud_wf = wf is not None and sr is not None
                    has_aud_mask = aud_mask is not None or (
                        config.provider == "custom_mask" and aud_cfg.custom_masks is not None
                    )
                    orig_frames = _infer_audio_orig_frames(item)
                    if orig_frames is not None and (has_aud_wf or has_aud_mask):
                        a_task: dict[str, Any] = {
                            "cond_index": idx,
                            "orig_frames": orig_frames,
                            "audio_slot": cur_audio_slot,
                        }
                        if has_aud_wf:
                            a_task["waveform"] = wf
                            a_task["sample_rate"] = sr
                        if aud_mask is not None:
                            a_task["mask"] = aud_mask
                        audio_mask_tasks.append(a_task)
                        audio_task_to_cond_idx.append(idx)
                        audio_task_to_slot.append(cur_audio_slot)

    eff_provider = (
        provider
        if provider is not None
        else (resolve_mask_provider(config) if select_active and config is not None and mask_tasks else None)
    )
    eff_audio_provider = (
        audio_provider
        if audio_provider is not None
        else (
            resolve_audio_mask_provider(config)
            if audio_select_active and config is not None and audio_mask_tasks
            else None
        )
    )
    total_tasks = len(mask_tasks) + len(audio_mask_tasks)
    workers = (
        min(total_tasks, max(1, min(4, int(config.max_workers) * (2 if (mask_tasks and audio_mask_tasks) else 1))))
        if (select_active and config is not None and total_tasks > 0)
        else 0
    )

    def _encode_all() -> list[dict[str, Any]]:
        encoded_list: list[dict[str, Any]] = []
        for item in items:
            kind = str(item.get("kind", "image"))
            rec: dict[str, Any] = {"kind": kind}
            if "frame_index" in item:
                rec["frame_index"] = int(item["frame_index"])
            if "audio_latent" in item and item["audio_latent"] is not None:
                rec["audio_latent"] = item["audio_latent"]
            elif kind in ("audio", "video_audio") and callable(item.get("audio_encode_fn")):
                rec["audio_latent"] = item["audio_encode_fn"]()
            if "latent" in item and item["latent"] is not None:
                rec["latent"] = item["latent"]
            elif kind != "audio":
                encode_fn = item.get("encode_fn")
                if callable(encode_fn):
                    rec["latent"] = encode_fn()
                else:
                    src = item.get("image", item.get("pixels"))
                    if src is None:
                        raise ValueError("Visual condition item requires 'latent', 'image', 'pixels', or 'encode_fn'")
                    rec["latent"] = encode_h3_image_latent(
                        pipe_or_vae,
                        src,
                        int(item["width"]),
                        int(item["height"]),
                        device=device,
                        dtype=dtype,
                    )
            encoded_list.append(rec)
        return encoded_list

    if not select_active or total_tasks == 0:
        return _encode_all(), None

    assert config is not None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        vis_futures = (
            submit_condition_masks(pool, mask_tasks, config=config, provider=eff_provider)
            if mask_tasks
            else []
        )
        aud_futures = (
            submit_audio_condition_masks(pool, audio_mask_tasks, config=config, provider=eff_audio_provider)
            if audio_mask_tasks
            else []
        )
        conds_out = _encode_all()
        entries = tuple(
            dataclasses.replace(f.result(), vis_slot=vslot)
            for f, vslot in zip(vis_futures, task_to_vis_slot, strict=True)
        )
        audio_entries = tuple(
            dataclasses.replace(f.result(), audio_slot=aslot)
            for f, aslot in zip(aud_futures, audio_task_to_slot, strict=True)
        )

    plan_provider = eff_provider.name if eff_provider is not None else config.provider
    plan = ConditionKeepPlan(
        provider=plan_provider,
        entries=entries,
        audio_entries=audio_entries,
        schedule=config.resolved_schedule,
    )
    for idx_pos, ent in zip(task_to_cond_idx, entries, strict=True):
        conds_out[idx_pos]["keep_mask_b64"] = ent.keep_mask_b64
    for idx_pos, aent in zip(audio_task_to_cond_idx, audio_entries, strict=True):
        conds_out[idx_pos]["audio_keep_mask_b64"] = aent.audio_keep_mask_b64
    return conds_out, plan


def build_h3_vlm_text_keep_plan(
    text_token_tags: Any,
    plan: ConditionKeepPlan | None,
    *,
    already_compacted: bool = False,
) -> dict[str, Any] | None:
    """Derive a ``text_keep_plan`` dict from ``text_token_tags`` and a ``ConditionKeepPlan``'s VLM masks."""
    if text_token_tags is None or plan is None or not plan.entries:
        return None
    vision_ranges = _derive_text_vision_row_ranges(text_token_tags)
    slot_entries = [
        (ent.vis_slot if ent.vis_slot is not None else ent.cond_index, ent)
        for ent in plan.entries
    ]
    max_slot = max(slot for slot, _ in slot_entries)
    vlm_masks: list[Sequence[bool] | None] = [None] * (max_slot + 1)
    for slot, ent in slot_entries:
        vlm_masks[slot] = ent.vlm_keep_mask if ent.vlm_keep_mask is not None else ent.keep_mask
    return _build_vlm_text_keep_plan(
        text_token_tags,
        vision_ranges,
        vlm_masks,
        already_compacted=already_compacted,
    )


def reuse_h3_stage2_conditioning(
    stage1_conditioning: Mapping[str, Any],
    *,
    drop_spatial_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Reuse Stage-1 text embeddings/tags for Stage 2 while dropping stale spatial inputs.

    Returns a new dictionary containing text-side entries (embeddings, masks,
    token tags, prompt metadata) and excluding resolution-bound spatial
    keyframes and reference tensors from Stage 1.
    """
    if not isinstance(stage1_conditioning, Mapping):
        raise TypeError(
            f"stage1_conditioning must be a Mapping, got {type(stage1_conditioning).__name__}."
        )
    drop_set = set(_DEFAULT_STALE_SPATIAL_KEYS)
    if drop_spatial_keys is not None:
        drop_set.update(drop_spatial_keys)
    return {k: v for k, v in stage1_conditioning.items() if k not in drop_set}


def _invoke_modular_stage(
    pipe: Any,
    call_kwargs: dict[str, Any],
    *,
    want_latents_only: bool,
) -> Any:
    """Invoke either a modular denoise-only interface or a standard pipeline callable."""
    if want_latents_only and callable(getattr(pipe, "run_denoise", None)):
        denoise_kwargs = {k: v for k, v in call_kwargs.items() if k != "output_type"}
        return pipe.run_denoise(**denoise_kwargs)

    if want_latents_only and hasattr(pipe, "blocks") and callable(getattr(pipe, "get_sub_pipeline", None)):
        blocks = getattr(pipe, "blocks", None)
        block_names = list(blocks.keys()) if isinstance(blocks, Mapping) else []
        denoise_blocks = [name for name in block_names if "decode" not in name.lower()]
        if denoise_blocks and len(denoise_blocks) < len(block_names):
            sub_pipe = pipe.get_sub_pipeline(denoise_blocks)
            denoise_kwargs = {k: v for k, v in call_kwargs.items() if k != "output_type"}
            return sub_pipe(**denoise_kwargs)

    return pipe(**call_kwargs)


def _is_cas_compatible_frames(frames: Any) -> bool:
    if isinstance(frames, torch.Tensor):
        if not frames.is_floating_point():
            return False
        if frames.ndim == 4:
            return (
                frames.shape[0] > 0
                and ((frames.shape[-1] == 3 and frames.shape[1] > 0 and frames.shape[2] > 0)
                     or (frames.shape[1] == 3 and frames.shape[2] > 0 and frames.shape[3] > 0))
            )
        if frames.ndim == 5:
            return (
                frames.shape[0] > 0
                and (
                    (frames.shape[-1] == 3 and frames.shape[1] > 0 and frames.shape[2] > 0 and frames.shape[3] > 0)
                    or (frames.shape[2] == 3 and frames.shape[1] > 0 and frames.shape[3] > 0 and frames.shape[4] > 0)
                    or (frames.shape[1] == 3 and frames.shape[2] > 0 and frames.shape[3] > 0 and frames.shape[4] > 0)
                )
            )
        return False
    if isinstance(frames, Sequence) and not isinstance(frames, str | bytes | bytearray):
        if len(frames) == 0:
            return False
        head = frames[0]
        if isinstance(head, Sequence) and not isinstance(head, str | bytes | bytearray):
            if len(head) == 0:
                return False
            head = head[0]
        return callable(getattr(head, "tobytes", None)) and isinstance(getattr(head, "size", None), tuple)
    return False


def _apply_h3_post_decode_cas(output: Any, *, strength: float, chunk_frames: int) -> Any:
    if isinstance(output, Mapping):
        for key in ("frames", "videos", "images"):
            if key in output and _is_cas_compatible_frames(output[key]):
                updated = dict(output)
                updated[key] = apply_image_cas(
                    output[key], strength=strength, chunk_frames=chunk_frames
                )
                return updated
        return output

    if isinstance(output, torch.Tensor) or (
        isinstance(output, Sequence) and not isinstance(output, str | bytes | bytearray)
    ):
        if _is_cas_compatible_frames(output):
            return apply_image_cas(output, strength=strength, chunk_frames=chunk_frames)
        return output

    for attr in ("frames", "videos", "images"):
        val = getattr(output, attr, None)
        if val is not None and _is_cas_compatible_frames(val):
            sharpened = apply_image_cas(val, strength=strength, chunk_frames=chunk_frames)
            try:
                setattr(output, attr, sharpened)
                return output
            except (AttributeError, TypeError):
                return SimpleNamespace(frames=sharpened, audio=getattr(output, "audio", None))
    return output


def _stage_refs_speedup_scope(
    pipe: Any,
    *,
    num_steps: int,
    is_terminal_stage: bool,
) -> contextlib.AbstractContextManager[Any]:
    xfm = getattr(pipe, "transformer", None)
    ctx_fn = getattr(xfm, "refs_speedup_stage_context", None) if xfm is not None else None
    if callable(ctx_fn):
        return ctx_fn(num_steps, is_terminal_stage=is_terminal_stage)
    return contextlib.nullcontext()


@contextlib.contextmanager
def _stage_sparse_dense_scope(
    pipe: Any,
    *,
    total_steps: int,
    split_step: int,
    is_stage2: bool,
):
    """Apply exact global dense prefix split onto transformer.sol_config and always restore."""
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 0:
        raise ValueError(f"total_steps must be a non-negative integer, got {total_steps!r}")
    if isinstance(split_step, bool) or not isinstance(split_step, int) or split_step < 0:
        raise ValueError(f"split_step must be a non-negative integer, got {split_step!r}")
    xfm = getattr(pipe, "transformer", None)
    cur_sol = getattr(xfm, "sol_config", None) if xfm is not None else None
    if cur_sol is None:
        yield
        return
    if not isinstance(cur_sol, SolConfig):
        raise ValueError(f"transformer.sol_config must be SolConfig or None, got {type(cur_sol).__name__}")
    if not cur_sol.enabled:
        yield
        return
    eff_fsd = cur_sol.first_steps_dense
    eff_fsf = cur_sol.first_steps_dense_frac
    if (
        eff_fsd is None
        and eff_fsf is None
        and cur_sol.profile in ("fast", "balanced", "quality")
    ):
        prof_defaults = SolConfig.from_profile(cur_sol.profile)
        eff_fsd = prof_defaults.first_steps_dense
        eff_fsf = prof_defaults.first_steps_dense_frac
    s1_dense, s2_dense = split_stage_dense_steps(
        first_steps_dense=eff_fsd,
        first_steps_dense_frac=eff_fsf,
        total_steps=total_steps,
        split_step=split_step,
    )
    eff_dense = s2_dense if is_stage2 else s1_dense
    eff_fld = resolve_continuation_first_layers_dense(
        cur_sol.profile,
        is_continuation=bool(is_stage2),
        eff_dense_steps=eff_dense,
        explicit_first_layers_dense=cur_sol.first_layers_dense,
    )
    xfm.sol_config = dataclasses.replace(
        cur_sol,
        first_steps_dense=eff_dense,
        first_steps_dense_frac=0.0,
        first_layers_dense=eff_fld,
    )
    try:
        yield
    finally:
        xfm.sol_config = cur_sol


def _probe_live_dit_cap_and_res_bytes(pipe: Any, *, fallback_cap: int = 0) -> tuple[int, int]:
    """Read live DiT capacity and current resident VRAM bytes from `pipe.transformer`."""
    xfm = getattr(pipe, "transformer", None)
    if xfm is None:
        return max(0, int(fallback_cap or 0)), 0
    ctx = getattr(xfm, "_handle", None) or getattr(xfm, "_xfm_ctx", None) or getattr(xfm, "_ctx", None) or xfm
    cap = 0
    for obj, attr in (
        (ctx, "capacity_bytes"),
        (ctx, "host_weight_bytes"),
        (xfm, "capacity_bytes"),
        (xfm, "host_weight_bytes"),
    ):
        raw_v = getattr(obj, attr, 0)
        if isinstance(raw_v, int) and not isinstance(raw_v, bool) and raw_v > 0:
            cap = int(raw_v)
            break
    if cap <= 0:
        cap = max(0, int(fallback_cap or 0))
    res = 0
    rfn = getattr(ctx, "resident_vram_bytes", None)
    if not callable(rfn):
        rfn = getattr(xfm, "resident_vram_bytes", None)
    if callable(rfn):
        try:
            res = max(0, int(rfn() or 0))
        except Exception:  # noqa: BLE001
            res = 0
    return cap, res


def _estimate_stage2_vram_components(
    pipe: Any,
    *,
    stage2_latent_shape: Sequence[int] | None = None,
) -> tuple[int, int, int] | None:
    """Return `(cap_bytes, weight_deficit_bytes, act_need_bytes)` or None when DiT capacity is unknown."""
    xfm = getattr(pipe, "transformer", None)
    if xfm is None:
        return None
    ctx = getattr(xfm, "_handle", None) or getattr(xfm, "_xfm_ctx", None) or getattr(xfm, "_ctx", None) or xfm
    cap, res = _probe_live_dit_cap_and_res_bytes(pipe)
    cold_ws = 0
    if cap <= 0:
        est_cold = getattr(xfm, "estimate_vram", None)
        if callable(est_cold):
            try:
                cold = est_cold()
                cold_b = (
                    cold
                    if (isinstance(cold, int) and not isinstance(cold, bool))
                    else (getattr(cold, "resident_weight_bytes", None) or getattr(cold, "bytes", None))
                )
                if isinstance(cold_b, int) and not isinstance(cold_b, bool) and cold_b > 0:
                    cap = int(cold_b)
                raw_ws = getattr(cold, "working_set_floor_bytes", None)
                if isinstance(raw_ws, int) and not isinstance(raw_ws, bool) and raw_ws > 0:
                    cold_ws = int(raw_ws)
            except Exception:  # noqa: BLE001
                pass
    if cap <= 0:
        wpath = getattr(xfm, "_weights_path", None) or getattr(ctx, "weights_path", None)
        if isinstance(wpath, str | os.PathLike) and str(wpath):
            try:
                sz = int(os.path.getsize(wpath))
                if sz > 0:
                    cap = sz
            except OSError:
                pass
    if cap <= 0:
        # Unknown DiT capacity -> return None so neural upscaler engages proportional unknown-next-stage check.
        return None
    weight_deficit = max(0, cap - res)
    act_need = cold_ws
    need_fn = getattr(ctx, "vram_need_bytes", None)
    if not callable(need_fn):
        need_fn = getattr(xfm, "vram_need_bytes", None)
    if callable(need_fn) and stage2_latent_shape is not None:
        try:
            need_val = int(need_fn(stage2_latent_shape) or 0)
            if need_val > act_need:
                act_need = need_val
        except Exception:  # noqa: BLE001
            pass
    else:
        est_fn = getattr(ctx, "estimate_vram_bytes", None)
        if callable(est_fn):
            try:
                est_val = int(est_fn() or 0)
                if est_val > act_need:
                    act_need = est_val
            except Exception:  # noqa: BLE001
                pass
    return (int(cap), int(weight_deficit), int(act_need))


def _estimate_stage2_vram_need_bytes(
    pipe: Any,
    *,
    stage2_latent_shape: Sequence[int] | None = None,
) -> int | None:
    comp = _estimate_stage2_vram_components(pipe, stage2_latent_shape=stage2_latent_shape)
    if comp is None:
        return None
    return int(comp[1] + comp[2])


def _unwrap_neural_upscaler(obj: Any) -> MiniMaxH3NeuralLatentUpscaler | None:
    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MiniMaxH3NeuralLatentUpscaler):
            return cur
        cur = getattr(cur, "_inner", None)
    return None


def _extract_stage1_latent_tensor(raw: Any) -> Any:
    if isinstance(raw, torch.Tensor):
        return raw
    if isinstance(raw, LatentBundle):
        return raw.video_or_image
    if isinstance(raw, Mapping):
        for key in ("latents", "frames", "video_or_image", "images", "videos", "sample"):
            val = raw.get(key)
            if val is not None:
                return val
    if isinstance(raw, tuple | list):
        return raw[0] if raw else None
    for attr in ("frames", "video_or_image", "latents", "images", "videos", "sample"):
        val = getattr(raw, attr, None)
        if val is not None:
            return val
    if getattr(raw, "shape", None) is not None:
        return raw
    return None


def _resolve_upscaler_preload_device(upscaler: Any, fallback_dev_id: int) -> torch.device:
    """Resolve the target device for background upscaler preloading without overwriting explicit config."""
    raw_dev = getattr(upscaler, "device", None)
    pc = getattr(upscaler, "parallel_config", None)
    pc_devs = getattr(pc, "devices", None) if pc is not None else None
    pc_primary = getattr(pc, "primary_device", None) if pc is not None else None
    has_pc = (
        isinstance(pc_devs, tuple | list)
        and len(pc_devs) > 0
        and isinstance(pc_primary, int)
        and not isinstance(pc_primary, bool)
        and pc_primary >= 0
    )
    if isinstance(raw_dev, str | torch.device):
        dev = torch.device(raw_dev)
        if dev.type == "cuda" and dev.index is None:
            return torch.device("cuda", int(pc_primary) if has_pc else int(fallback_dev_id))
        return dev
    if has_pc:
        return torch.device("cuda", int(pc_primary))
    return torch.device("cuda", int(fallback_dev_id))


def make_minimax_h3_two_stage_stages(
    *,
    variant: Literal["fl2va", "ref2va"] = "fl2va",
    width: int | None = None,
    height: int | None = None,
    resolution: str | None = None,
    aspect_ratio: str = "16:9",
    num_frames: int = 124,
    scale_by: float | None = None,
    total_steps: int = 8,
    split_step: int = 3,
    schedule: str | None = None,
    shift: float = 12.0,
    sigmas: Sequence[float] | None = None,
    stage2_quality_enhance: bool = True,
    guidance_scale: float | None = None,
    output_type: str = "pil",
    mode: str = "nearest-exact",
    canvas_multiple: int = 32,
    upscaler: Literal["interp", "neural"] | LatentUpscaler | None = None,
    upscaler_model_path: str | os.PathLike[str] | None = None,
    upscaler_sharpness: int = SHARPNESS_DEFAULT,
    cas_strength: float | None = None,
    cas_chunk_frames: int = 2,
    face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
    region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
    ref_images: Any = None,
    enhance_lib: Any = None,
    stage2_conditioning_builder: Callable[
        [Any, StageSpec, LatentBundle | None, dict[str, Any]], dict[str, Any] | None
    ]
    | None = None,
) -> list[StageSpec]:
    """Create a 2-stage MiniMax-H3 AV schedule with Flex/linear sigmas, video-only upscaling, CAS, and optional face refine."""
    _, active_refine_cfg = validate_face_refine_args(
        face_refine,
        region_track,
        output_type=output_type,
        label="make_minimax_h3_two_stage_stages",
    )
    if variant not in ("fl2va", "ref2va"):
        raise ValueError(f"variant must be 'fl2va' or 'ref2va', got {variant!r}.")

    if scale_by is None:
        eff_scale = 2.0
    else:
        if isinstance(scale_by, bool) or not isinstance(scale_by, int | float):
            raise ValueError(f"scale_by must be a positive finite float, got {scale_by!r}.")
        eff_scale = float(scale_by)
        if not math.isfinite(eff_scale) or eff_scale <= 0.0:
            raise ValueError(f"scale_by must be finite and > 0, got {scale_by!r}.")

    if (width is None) != (height is None):
        raise ValueError("width and height must both be provided or both be None.")

    if width is not None and height is not None:
        for axis, val in (("width", width), ("height", height)):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{axis} must be a positive integer, got {val!r}.")
        stage1_width, stage1_height = int(width), int(height)
        stage2_width = align_size(stage1_width * eff_scale, canvas_multiple)
        stage2_height = align_size(stage1_height * eff_scale, canvas_multiple)
    else:
        from quantfunc.pipelines.media import resolve_video_resolution

        vr = resolve_video_resolution(
            resolution or "768p",
            aspect_ratio,
            upscale_factor=eff_scale,
        )
        stage1_width, stage1_height = vr.stage1_width, vr.stage1_height
        stage2_width, stage2_height = vr.output_width, vr.output_height

    is_neural_upscaler = (
        upscaler == "neural"
        or (upscaler is None and upscaler_model_path is not None)
        or _unwrap_neural_upscaler(upscaler) is not None
    )
    cas_strength_f = resolve_cas_strength(cas_strength, neural_upscaled=is_neural_upscaler)
    if isinstance(cas_chunk_frames, bool) or not isinstance(cas_chunk_frames, int) or cas_chunk_frames < 1:
        raise ValueError(f"cas_chunk_frames must be an int >= 1, got {cas_chunk_frames!r}.")

    if sigmas is not None:
        full_sigmas = list(sigmas)
    elif schedule is None:
        if (
            isinstance(total_steps, int)
            and not isinstance(total_steps, bool)
            and total_steps in H3_FLEX_STEP_CHOICES
        ):
            full_sigmas = build_h3_flex_sigmas(total_steps, schedule="standard", shift=shift)
        else:
            full_sigmas = build_linear_sigmas(total_steps, shift=shift)
    elif schedule in H3_FLEX_SCHEDULES:
        full_sigmas = build_h3_flex_sigmas(total_steps, schedule=schedule, shift=shift)
    elif schedule == "linear":
        full_sigmas = build_linear_sigmas(total_steps, shift=shift)
    else:
        raise ValueError(
            f"Unsupported schedule {schedule!r}; expected None, 'linear', or one of {tuple(H3_FLEX_SCHEDULES)}."
        )

    stage1_sigmas, stage2_sigmas = split_sigmas(full_sigmas, split_step)
    full_steps = len(full_sigmas) - 1
    stage1_steps = len(stage1_sigmas) - 1
    stage2_steps = len(stage2_sigmas) - 1

    eff_upscaler: LatentUpscaler
    owns_upscaler = False
    if upscaler is None:
        if upscaler_model_path is not None:
            eff_upscaler = MiniMaxH3NeuralLatentUpscaler(
                model_path=upscaler_model_path,
                sharpness=upscaler_sharpness,
            )
            owns_upscaler = True
        else:
            eff_upscaler = video_only_upscaler(
                InterpolateLatentUpscaler(
                    scale_by=eff_scale,
                    mode=mode,
                    canvas_multiple=canvas_multiple,
                )
            )
    elif upscaler == "interp":
        eff_upscaler = video_only_upscaler(
            InterpolateLatentUpscaler(
                scale_by=eff_scale,
                mode=mode,
                canvas_multiple=canvas_multiple,
            )
        )
    elif upscaler == "neural":
        eff_upscaler = MiniMaxH3NeuralLatentUpscaler(
            model_path=upscaler_model_path,
            sharpness=upscaler_sharpness,
        )
        owns_upscaler = True
    elif callable(upscaler):
        eff_upscaler = video_only_upscaler(upscaler)
    else:
        raise ValueError(
            f"Unsupported upscaler {upscaler!r}; expected 'interp', 'neural', a LatentUpscaler, or None."
        )

    neural_upscaler = _unwrap_neural_upscaler(eff_upscaler)
    stage1_vram_ctx: dict[str, int | None] = {"next_stage_vram_need_bytes": None}

    if neural_upscaler is not None:
        if owns_upscaler:
            neural_upscaler._next_stage_vram_need_getter = lambda: stage1_vram_ctx.get("next_stage_vram_need_bytes")  # noqa: SLF001
        else:
            from quantfunc.pipelines.h3_upscaler import scoped_next_stage_vram_need  # noqa: PLC0415
            from quantfunc.sampling.upscalers import _VideoOnlyUpscaler  # noqa: PLC0415

            class _ScopedVideoOnlyUpscaler(_VideoOnlyUpscaler):
                """Per-pipeline _VideoOnlyUpscaler scoping stage-2 VRAM estimate without mutating shared instances."""

                def __init__(self, inner: Any, ctx: dict[str, int | None]) -> None:
                    super().__init__(inner._inner if isinstance(inner, _VideoOnlyUpscaler) else inner)
                    self._vram_ctx = ctx
                    self._next_stage_vram_need_getter = lambda: self._vram_ctx.get("next_stage_vram_need_bytes")

                def __call__(
                    self,
                    bundle: LatentBundle,
                    *,
                    target_height: int | None = None,
                    target_width: int | None = None,
                    **call_kw: Any,
                ) -> LatentBundle:
                    with scoped_next_stage_vram_need(self._vram_ctx.get("next_stage_vram_need_bytes")):
                        return super().__call__(
                            bundle,
                            target_height=target_height,
                            target_width=target_width,
                            **call_kw,
                        )

            eff_upscaler = _ScopedVideoOnlyUpscaler(eff_upscaler, stage1_vram_ctx)  # type: ignore[assignment]

    def _stage1_adapter(
        pipe: Any,
        stage: StageSpec,
        bundle: LatentBundle | None,
        call_kwargs: dict[str, Any],
    ) -> Any:
        del stage, bundle
        s2_shape_pre: tuple[int, int, int, int, int] | None = None
        eff_call_kwargs = dict(call_kwargs)
        up_preload_triggered = [False]
        s1_dev_id = 0
        up_preload_dev: torch.device | None = None
        if neural_upscaler is not None:
            s_comp = max(1, int(getattr(neural_upscaler, "spatial_compression", 16) or 16))
            xfm_obj = getattr(pipe, "transformer", None)
            xfm_cfg = getattr(xfm_obj, "config", None) if xfm_obj is not None else None
            in_ch_raw = getattr(xfm_cfg, "in_channels", None) if xfm_cfg is not None else None
            s2_c_pre = int(in_ch_raw) if (isinstance(in_ch_raw, int) and not isinstance(in_ch_raw, bool) and in_ch_raw > 0) else 24
            s2_t_pre = 1 + (max(1, int(num_frames)) - 1 + 3) // 4
            s2_shape_pre = (
                1,
                s2_c_pre,
                s2_t_pre,
                max(1, int(stage2_height) // s_comp),
                max(1, int(stage2_width) // s_comp),
            )
            s2_comp_pre = _estimate_stage2_vram_components(pipe, stage2_latent_shape=s2_shape_pre)
            pre_s2_cap = s2_comp_pre[0] if s2_comp_pre is not None else 0
            pre_s2_act_need = s2_comp_pre[2] if s2_comp_pre is not None else 0
            pre_s2_need = (int(s2_comp_pre[1] + s2_comp_pre[2]) if s2_comp_pre is not None else None)
            stage1_vram_ctx["next_stage_vram_need_bytes"] = pre_s2_need

            # Install Step-2 background upscaler preload callback using live DiT weight deficit
            # (matches host h3_upscaler single-source accounting: zero double/triple counting).
            ctx_obj = (
                getattr(xfm_obj, "_handle", None)
                or getattr(xfm_obj, "_xfm_ctx", None)
                or getattr(xfm_obj, "_ctx", None)
                or xfm_obj
            )
            raw_dev = getattr(ctx_obj, "device_id", None) if ctx_obj is not None else None
            if isinstance(raw_dev, int) and not isinstance(raw_dev, bool) and raw_dev >= 0:
                s1_dev_id = int(raw_dev)
            up_preload_dev = _resolve_upscaler_preload_device(neural_upscaler, s1_dev_id)
            s1_graph_mode = str(
                getattr(xfm_obj, "cuda_graph_mode", None)
                or getattr(ctx_obj, "cuda_graph_mode", None)
                or "auto"
            )

            start_bg_fn = getattr(neural_upscaler, "start_bg_preload", None)
            target_callable = getattr(pipe, "run_denoise", None)
            if not callable(target_callable):
                target_callable = pipe
            if callable(start_bg_fn) and _callable_accepts_kwarg(target_callable, "callback_on_step_end"):
                orig_cb = eff_call_kwargs.get("callback_on_step_end")

                def _step_cb(pipe_arg: Any, step_idx: int, timestep: Any, cb_kwargs: dict[str, Any]) -> Any:
                    if not up_preload_triggered[0] and _co_res.should_trigger_stage1_upscaler_preload(
                        step_idx=int(step_idx),
                        total_steps=int(full_steps),
                        graph_mode=s1_graph_mode,
                        dev_id=s1_dev_id,
                        torch_mod=torch,
                    ):
                        up_preload_triggered[0] = True
                        live_next_need: int | None
                        if s2_comp_pre is None:
                            live_next_need = None
                        else:
                            live_cap, live_res = _probe_live_dit_cap_and_res_bytes(
                                pipe_arg if pipe_arg is not None else pipe,
                                fallback_cap=pre_s2_cap,
                            )
                            live_dit_weight_deficit = max(0, live_cap - live_res)
                            live_next_need = int(live_dit_weight_deficit + pre_s2_act_need)
                        stage1_vram_ctx["next_stage_vram_need_bytes"] = live_next_need
                        try:
                            start_bg_fn(
                                run_dev=up_preload_dev,
                                known_active_reserve_bytes=0,
                                next_stage_vram_need_bytes=live_next_need,
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    if callable(orig_cb):
                        return orig_cb(pipe_arg, step_idx, timestep, cb_kwargs)
                    return cb_kwargs

                eff_call_kwargs["callback_on_step_end"] = _step_cb

        up_wait_dev_id = (
            int(up_preload_dev.index)
            if (up_preload_dev is not None and up_preload_dev.type == "cuda" and up_preload_dev.index is not None)
            else s1_dev_id
        )
        try:
            with (
                _stage_refs_speedup_scope(pipe, num_steps=stage1_steps, is_terminal_stage=False),
                _stage_sparse_dense_scope(pipe, total_steps=full_steps, split_step=split_step, is_stage2=False),
            ):
                raw = _invoke_modular_stage(pipe, eff_call_kwargs, want_latents_only=True)
        except BaseException:
            if up_preload_triggered[0] and (up_preload_dev is None or up_preload_dev.type == "cuda"):
                from quantfunc.models.upscalers.h3_latent_upscaler import cancel_bg_upscaler_preload  # noqa: PLC0415

                with contextlib.suppress(Exception):
                    cancel_bg_upscaler_preload(device_id=up_wait_dev_id, wait=True)
            raise
        if up_preload_triggered[0] and (up_preload_dev is None or up_preload_dev.type == "cuda"):
            from quantfunc.models.upscalers.h3_latent_upscaler import wait_bg_upscaler_preload  # noqa: PLC0415

            with contextlib.suppress(Exception):
                wait_bg_upscaler_preload(device_id=up_wait_dev_id)

        if neural_upscaler is not None:
            raw_lat = _extract_stage1_latent_tensor(raw)
            lat_shape = getattr(raw_lat, "shape", None)
            if isinstance(lat_shape, tuple | list) and len(lat_shape) == 5:
                s2_b, s2_c, s2_t = int(lat_shape[0]), int(lat_shape[1]), int(lat_shape[2])
            else:
                s2_b = 1
                s2_c = 24
                s2_t = 1 + (max(1, int(num_frames)) - 1 + 3) // 4
            s_comp = max(1, int(getattr(neural_upscaler, "spatial_compression", 16) or 16))
            s2_shape = (
                s2_b,
                s2_c,
                s2_t,
                max(1, int(stage2_height) // s_comp),
                max(1, int(stage2_width) // s_comp),
            )
            if s2_shape != s2_shape_pre:
                stage1_vram_ctx["next_stage_vram_need_bytes"] = _estimate_stage2_vram_need_bytes(
                    pipe,
                    stage2_latent_shape=s2_shape,
                )
        if isinstance(raw, Mapping) and "latents" in raw:
            return SimpleNamespace(frames=raw["latents"], audio=raw.get("audio_latents"))
        return raw

    stage2_refine_ctx: dict[str, Any] = {}

    def _stage2_adapter(
        pipe: Any,
        stage: StageSpec,
        bundle: LatentBundle | None,
        call_kwargs: dict[str, Any],
    ) -> Any:
        del stage, bundle
        stage2_refine_ctx["pipe"] = pipe
        stage2_refine_ctx["call_kwargs"] = call_kwargs
        with (
            _stage_refs_speedup_scope(pipe, num_steps=stage2_steps, is_terminal_stage=True),
            _stage_sparse_dense_scope(pipe, total_steps=full_steps, split_step=split_step, is_stage2=True),
        ):
            return _invoke_modular_stage(
                pipe,
                call_kwargs,
                want_latents_only=(output_type == "latent"),
            )

    def _default_stage2_conditioning(
        pipe: Any,
        stage: StageSpec,
        bundle: LatentBundle | None,
        call_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        with _stage_refs_speedup_scope(pipe, num_steps=stage2_steps, is_terminal_stage=True):
            updated = reuse_h3_stage2_conditioning(call_kwargs)
            if stage2_conditioning_builder is not None:
                custom = stage2_conditioning_builder(pipe, stage, bundle, updated)
                if isinstance(custom, dict):
                    return custom
            return updated

    post_decode_cb: Callable[[Any, StageSpec], Any] | None = None
    if output_type != "latent":
        def _stage2_post_decode(output: Any, stage: StageSpec) -> Any:
            del stage
            out = _apply_h3_post_decode_cas(
                output,
                strength=cas_strength_f,
                chunk_frames=cas_chunk_frames,
            )
            if active_refine_cfg is not None:
                pipe_ref = stage2_refine_ctx.get("pipe")
                kw_ref = stage2_refine_ctx.get("call_kwargs") or {}
                backend_factory = (
                    (
                        lambda: build_minimax_h3_refine_backend(
                            pipe_ref,
                            prompt=kw_ref.get("prompt"),
                            negative_prompt=kw_ref.get("negative_prompt"),
                            prompt_embeds=kw_ref.get("prompt_embeds"),
                            negative_prompt_embeds=kw_ref.get("negative_prompt_embeds"),
                            minimax_refs=kw_ref.get("minimax_refs"),
                            av_conditions=kw_ref.get("av_conditions"),
                            shift=shift,
                            do_cfg=(float(active_refine_cfg.cfg) > 1.0),
                            refine_mode=active_refine_cfg.refine_mode,
                            ref_vlm_encode=active_refine_cfg.ref_vlm_encode,
                            _skip_prompt_encode=(
                                active_refine_cfg.steps <= 0 or active_refine_cfg.denoise <= 0.0
                            ),
                        )
                    )
                    if pipe_ref is not None
                    else None
                )
                out = apply_optional_face_refine(
                    out,
                    face_refine=face_refine,
                    region_track=region_track,
                    ref_images=ref_images if ref_images is not None else kw_ref.get("ref_images"),
                    backend_factory=backend_factory,
                    lib=enhance_lib,
                    is_video=True,
                    label="MiniMaxH3TwoStage",
                )
            return out

        post_decode_cb = _stage2_post_decode

    stage1 = StageSpec(
        name="base",
        width=stage1_width,
        height=stage1_height,
        num_frames=num_frames,
        num_inference_steps=len(stage1_sigmas) - 1,
        sigmas=stage1_sigmas,
        guidance_scale=guidance_scale,
        stage_call_adapter=_stage1_adapter,
        output_type="latent",
    )
    stage2 = StageSpec(
        name="refine",
        width=stage2_width,
        height=stage2_height,
        num_frames=num_frames,
        num_inference_steps=len(stage2_sigmas) - 1,
        sigmas=stage2_sigmas,
        guidance_scale=guidance_scale,
        upscaler=eff_upscaler,
        stage_call_adapter=_stage2_adapter,
        conditioning_callback=_default_stage2_conditioning,
        transformer_overrides={"quality_enhance": True} if stage2_quality_enhance else None,
        post_decode=post_decode_cb,
        output_type=output_type,
    )
    return [stage1, stage2]


def _validate_h3_vae_args(explicit_vae: Any, vae_path: str | os.PathLike[str] | None) -> None:
    if explicit_vae is not None and vae_path is not None:
        raise ValueError(
            "Cannot pass both 'vae' and 'vae_path' to load_minimax_h3_pipeline(); "
            "provide either an instantiated VAE via 'vae' or a checkpoint path via 'vae_path'."
        )


_MANAGED_CTX_SUBCLASSES: weakref.WeakKeyDictionary[type[Any], weakref.ReferenceType[type[Any]]] = (
    weakref.WeakKeyDictionary()
)


def _coerce_h3_device_id(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _resolve_h3_text_encoder_device_id(
    *,
    device_id: Any = None,
    devices: int | Sequence[int] | str | None = None,
    parallel: Any = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    transformer: Any = None,
) -> int:
    """Resolve Fast CLIP device index: device_id > gpu_devices/devices > parallel > transformer > 0."""
    if device_id is not None:
        return _coerce_h3_device_id(device_id, "device_id")

    if gpu_devices is not None and (devices is not None or parallel is not None):
        raise ValueError("Pass at most one of 'gpu_devices' or 'devices'/'parallel', not both")

    raw_spec = gpu_devices if gpu_devices is not None else devices
    if raw_spec is not None:
        resolved = resolve_gpu_devices_spec(
            raw_spec,
            allow_fallback=False,
            validate_inventory=True,
        )
        if len(resolved) > 0:
            return int(resolved[0])

    if parallel is not None:
        if isinstance(parallel, Mapping):
            p_devs = parallel.get("devices")
            if p_devs is not None:
                resolved = resolve_gpu_devices_spec(
                    p_devs,
                    allow_fallback=False,
                    validate_inventory=True,
                )
                if len(resolved) > 0:
                    return int(resolved[0])
        else:
            p_devs = getattr(parallel, "devices", None)
            if p_devs is not None:
                resolved = resolve_gpu_devices_spec(
                    p_devs,
                    allow_fallback=False,
                    validate_inventory=True,
                )
                if len(resolved) > 0:
                    raw_primary = parallel.primary_device if hasattr(parallel, "primary_device") else resolved[0]
                    return _coerce_h3_device_id(raw_primary, "parallel.primary_device")
            elif hasattr(parallel, "primary_device"):
                raw_primary = parallel.primary_device
                if raw_primary is not None:
                    return _coerce_h3_device_id(raw_primary, "parallel.primary_device")

    if transformer is not None:
        exec_dev = resolve_pipeline_execution_device(transformer)
        if exec_dev.type == "cuda":
            return 0 if exec_dev.index is None else int(exec_dev.index)
        raw_dev_id = getattr(transformer, "_device_id", None)
        if raw_dev_id is not None and not isinstance(raw_dev_id, bool) and isinstance(raw_dev_id, int) and raw_dev_id >= 0:
            return int(raw_dev_id)

    return 0


def _validate_h3_text_encoder_args(
    explicit_text_encoder: Any,
    text_encoder_path: str | os.PathLike[str] | None,
    *,
    text_encoder_attention_backend: str = "int8",
    text_encoder_sparse_attn: str = "off",
    text_encoder_offload_mode: str = "auto",
    text_encoder_vram_budget_mb: int = 0,
    text_encoder_unload_after_encode: bool | None = None,
    text_encoder_nvfp4_exec_mode: str = "auto",
    loader_name: str = "load_minimax_h3_pipeline()",
) -> None:
    if explicit_text_encoder is not None and text_encoder_path is not None:
        raise ValueError(
            f"Cannot pass both 'text_encoder' and 'text_encoder_path' to {loader_name}; "
            "provide either an instantiated encoder via 'text_encoder' or a checkpoint path via 'text_encoder_path'."
        )
    from quantfunc.models import clip as clip_mod

    if text_encoder_path is not None:
        clip_mod._validate_weights_path(text_encoder_path)
    clip_mod._normalize_attn_backend(text_encoder_attention_backend)
    clip_mod._normalize_sparse_mode(text_encoder_sparse_attn)
    clip_mod._normalize_nvfp4_exec_mode(text_encoder_nvfp4_exec_mode)
    if not isinstance(text_encoder_offload_mode, str) or (
        text_encoder_offload_mode.strip().lower() not in clip_mod.CLIP_OFFLOAD_MODES
    ):
        raise ValueError(
            f"Unsupported text_encoder_offload_mode={text_encoder_offload_mode!r}; "
            f"expected one of {tuple(sorted(clip_mod.CLIP_OFFLOAD_MODES))}"
        )
    if isinstance(text_encoder_vram_budget_mb, bool) or not isinstance(text_encoder_vram_budget_mb, int) or (
        text_encoder_vram_budget_mb < 0
    ):
        raise ValueError(
            f"text_encoder_vram_budget_mb must be a non-negative integer, got {text_encoder_vram_budget_mb!r}"
        )
    if text_encoder_unload_after_encode is not None and not isinstance(text_encoder_unload_after_encode, bool):
        raise ValueError(
            f"text_encoder_unload_after_encode must be bool or None, got {text_encoder_unload_after_encode!r}"
        )


class _DiffusersFastClipAdapter:
    """Thin diffusers-compatible wrapper around ``FastClipEncoder``."""

    _is_quantfunc_text_encoder = True
    _accepts_host_tokens = True

    def __init__(self, encoder: Any) -> None:
        self.encoder = encoder
        self._closed = False

    @property
    def info(self) -> Any:
        return getattr(self.encoder, "info", None)

    @property
    def device_id(self) -> int | None:
        dev_id = getattr(self.encoder, "device_id", None)
        if isinstance(dev_id, int) and not isinstance(dev_id, bool) and dev_id >= 0:
            return int(dev_id)
        return None

    @property
    def is_closed(self) -> bool:
        return self._closed or bool(getattr(self.encoder, "is_closed", False))

    @property
    def config(self) -> SimpleNamespace:
        info = self.info
        return SimpleNamespace(
            hidden_size=int(getattr(info, "hidden_size", 0)) if info is not None else 0,
            num_hidden_layers=int(getattr(info, "num_layers", 0)) if info is not None else 0,
            vocab_size=int(getattr(info, "vocab_size", 0)) if info is not None else 0,
        )

    @property
    def device(self) -> torch.device:
        resolver = getattr(self.encoder, "_resolve_output_device", None)
        if callable(resolver):
            try:
                return resolver(torch)
            except (ImportError, AttributeError):
                pass
        return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        info = self.info
        if info is not None and hasattr(info, "act_dtype_id"):
            from quantfunc.models import clip as clip_mod

            return clip_mod._act_torch_dtype(torch, int(info.act_dtype_id))
        return torch.bfloat16

    def eval(self) -> _DiffusersFastClipAdapter:
        return self

    def to(self, *args: Any, **kwargs: Any) -> _DiffusersFastClipAdapter:
        del args, kwargs
        return self

    def __call__(
        self,
        input_ids: Any = None,
        attention_mask: Any = None,
        *,
        inputs_embeds: Any = None,
        position_ids: Any = None,
        visual_pos_mask: Any = None,
        deepstack_embeds: Sequence[Any] | None = None,
        tap_layers: int | str | Sequence[int] | None = None,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **_unused: Any,
    ) -> Any:
        raw_out = self.encoder.encode(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            visual_pos_mask=visual_pos_mask,
            deepstack_embeds=deepstack_embeds,
            tap_layers=tap_layers,
        )
        hidden = raw_out[0] if isinstance(raw_out, tuple) else raw_out
        if not return_dict:
            return (hidden, (hidden,)) if output_hidden_states else (hidden,)
        return SimpleNamespace(
            last_hidden_state=hidden,
            hidden_states=((hidden,) if output_hidden_states else None),
        )

    forward = __call__

    def vision_capability(self) -> dict[str, Any]:
        fn = getattr(self.encoder, "vision_capability", None)
        return fn() if callable(fn) else {}

    def encode_vision(
        self,
        *,
        vision_patches: Any,
        grid_thw: Any,
        num_deepstack: int | None = None,
        spatial_merge_size: int | None = None,
        out_fp32: bool = False,
        out_dtype: Any = None,
    ) -> tuple[Any, list[Any]]:
        return self.encoder.encode_vision(
            vision_patches=vision_patches,
            grid_thw=grid_thw,
            num_deepstack=num_deepstack,
            spatial_merge_size=spatial_merge_size,
            out_fp32=out_fp32,
            out_dtype=out_dtype,
        )

    def resident_vram_bytes(self) -> int:
        if self.is_closed:
            return 0
        fn = getattr(self.encoder, "resident_vram_bytes", None)
        if not callable(fn):
            return 0
        return max(0, int(fn() or 0))

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
    ) -> int:
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        if self.is_closed:
            return 0
        ul_fn = getattr(self.encoder, "unload_vram", None)
        if eff_mode == "release_all":
            if callable(ul_fn):
                bytes_style, accepts_mode, accepts_dev = _inspect_unload_sig(ul_fn)
                if accepts_mode:
                    freed = _invoke_unload_fn(
                        ul_fn,
                        bytes_style=bytes_style,
                        accepts_mode=True,
                        accepts_device_id=accepts_dev,
                        eff_bytes=req,
                        eff_mode="release_all",
                        device_id=None,
                    )
                    self._closed = True
                    return freed
            try:
                before = self.resident_vram_bytes()
            except Exception:  # noqa: BLE001
                before = 0
            self.close()
            return int(before)
        if not callable(ul_fn):
            return 0
        bytes_style, accepts_mode, accepts_dev = _inspect_unload_sig(ul_fn)
        return _invoke_unload_fn(
            ul_fn,
            bytes_style=bytes_style,
            accepts_mode=accepts_mode,
            accepts_device_id=accepts_dev,
            eff_bytes=req,
            eff_mode=eff_mode,
            device_id=None,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close_fn = getattr(self.encoder, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> _DiffusersFastClipAdapter:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def _extract_hf_vision_config_from_source(source: Any) -> dict[str, Any] | None:
    """Best-effort extract `vision_config.deepstack_visual_indexes` from HF config object or local dir."""
    if source is None:
        return None
    vc_attr = getattr(source, "vision_config", None)
    if vc_attr is not None:
        raw_ds = getattr(vc_attr, "deepstack_visual_indexes", None)
        if raw_ds is None and isinstance(vc_attr, Mapping):
            raw_ds = vc_attr.get("deepstack_visual_indexes")
        if isinstance(raw_ds, list | tuple):
            return {"deepstack_visual_indexes": list(raw_ds)}
    if isinstance(source, Mapping):
        vc_map = source.get("vision_config")
        if isinstance(vc_map, Mapping) and isinstance(vc_map.get("deepstack_visual_indexes"), list | tuple):
            return {"deepstack_visual_indexes": list(vc_map["deepstack_visual_indexes"])}
        if isinstance(source.get("deepstack_visual_indexes"), list | tuple):
            return {"deepstack_visual_indexes": list(source["deepstack_visual_indexes"])}
    if isinstance(source, str | os.PathLike):
        root_p = os.fspath(source)
        if isinstance(root_p, str) and os.path.isdir(root_p):
            import json as _json  # noqa: PLC0415

            for rel in ("text_encoder/config.json", "config.json"):
                cand = os.path.join(root_p, rel)
                if not os.path.isfile(cand):
                    continue
                try:
                    if os.path.getsize(cand) > (1 << 20):
                        continue
                    with open(cand, "r", encoding="utf-8") as fh:
                        obj = _json.load(fh)
                    ext = _extract_hf_vision_config_from_source(obj)
                    if ext is not None:
                        return ext
                except Exception:  # noqa: BLE001
                    continue
    return None


def _load_h3_fast_clip_adapter(
    text_encoder_path: str | os.PathLike[str],
    *,
    device_id: int = 0,
    attention_backend: str = "int8",
    sparse_attn: str = "off",
    offload_mode: str = "auto",
    vram_budget_mb: int = 0,
    unload_after_encode: bool | None = None,
    nvfp4_exec_mode: str = "auto",
    config_json: str | dict[str, Any] | None = None,
    vision_config: Mapping[str, Any] | None = None,
    hf_config_source: Any = None,
) -> _DiffusersFastClipAdapter:
    from quantfunc.models.clip import FastClipEncoder

    eff_vc = (
        dict(vision_config)
        if isinstance(vision_config, Mapping)
        else _extract_hf_vision_config_from_source(hf_config_source)
    )
    enc = FastClipEncoder(
        text_encoder_path,
        device_id=device_id,
        attention_backend=attention_backend,
        sparse_attn=sparse_attn,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
        unload_after_encode=unload_after_encode,
        nvfp4_exec_mode=nvfp4_exec_mode,
        config_json=config_json,
        vision_config=eff_vc,
        allow_minimax_vision_fallback=True,
    )
    try:
        return _DiffusersFastClipAdapter(enc)
    except BaseException:
        if callable(getattr(enc, "close", None)):
            enc.close()
        raise


def _invoke_descriptor(raw: Any, cls: type[Any], inst: Any, *args: Any) -> Any:
    if isinstance(raw, staticmethod):
        return raw.__func__(*args)
    if isinstance(raw, classmethod):
        return raw.__func__(cls, *args)
    return raw.__get__(inst, cls)(*args)


class _OwnedPipelineWrapper:
    """Transparent fallback wrapper for slot-only, immutable, or non-subclassable external pipelines."""

    def __init__(self, wrapped: Any, owned: tuple[Any, ...]) -> None:
        self._wrapped = wrapped
        self._owned_components = owned
        self._closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._wrapped(*args, **kwargs)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_err: BaseException | None = None
        for target in (self, self._wrapped):
            try:
                detach_session_hooks(target)
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        ext_close = getattr(self._wrapped, "close", None)
        if callable(ext_close):
            try:
                ext_close()
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        try:
            close_pipeline_components(*self._owned_components)
        except BaseException as exc:  # noqa: BLE001
            if first_err is None:
                first_err = exc
        if first_err is not None:
            raise first_err

    def __enter__(self) -> _OwnedPipelineWrapper:
        enter_fn = getattr(self._wrapped, "__enter__", None)
        if callable(enter_fn):
            enter_fn()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        exit_fn = getattr(self._wrapped, "__exit__", None)
        if callable(exit_fn):
            try:
                return exit_fn(exc_type, exc, tb)
            finally:
                self.close()
        self.close()
        return None


def _attach_pipeline_close_ownership(pipe: Any, owned_components: Sequence[Any]) -> Any:
    """Attach idempotent ``close()`` ownership (and chained context manager) without leaking classes or cycles."""
    owned_list: list[Any] = []
    seen: set[int] = set()
    for comp in owned_components:
        if comp is not None and id(comp) not in seen:
            seen.add(id(comp))
            owned_list.append(comp)
    owned = tuple(owned_list)

    if not owned:
        try:
            pipe._owned_components = owned
        except (AttributeError, TypeError):
            return pipe
        if not callable(getattr(pipe, "close", None)):
            try:
                pipe.close = lambda: None
            except (AttributeError, TypeError):
                pass
        return pipe

    base_cls = type(pipe)
    try:
        inst_dict = vars(pipe)
    except TypeError:
        return _OwnedPipelineWrapper(pipe, owned)

    inst_close: Any = None
    inst_close_needs_self = False
    cls_close_raw: Any = None
    if isinstance(inst_dict, Mapping) and "close" in inst_dict:
        raw_inst_close = inst_dict["close"]
        if isinstance(raw_inst_close, types.MethodType) and raw_inst_close.__self__ is pipe:
            inst_close = raw_inst_close.__func__
            inst_close_needs_self = True
        else:
            inst_close = raw_inst_close
    else:
        cls_close_raw = inspect.getattr_static(base_cls, "close", None)

    pipe_ref: weakref.ReferenceType[Any] | None = None
    if cls_close_raw is not None or inst_close_needs_self:
        try:
            pipe_ref = weakref.ref(pipe)
        except TypeError:
            return _OwnedPipelineWrapper(pipe, owned)

    has_ctx = (
        inspect.getattr_static(base_cls, "__enter__", None) is not None
        and inspect.getattr_static(base_cls, "__exit__", None) is not None
    )
    managed_ref = _MANAGED_CTX_SUBCLASSES.get(base_cls)
    managed_cls = managed_ref() if managed_ref is not None else None
    if managed_cls is None:
        try:
            if has_ctx:
                orig_exit_raw = inspect.getattr_static(base_cls, "__exit__", None)

                def _chained_exit(self: Any, exc_type: Any, exc: Any, tb: Any) -> Any:
                    if orig_exit_raw is not None:
                        try:
                            return _invoke_descriptor(orig_exit_raw, base_cls, self, exc_type, exc, tb)
                        finally:
                            self.close()
                    self.close()
                    return None

                cls_ns: dict[str, Any] = {"__exit__": _chained_exit}
            else:
                def _enter(self: Any) -> Any:
                    return self

                def _exit(self: Any, _exc_type: Any, _exc: Any, _tb: Any) -> None:
                    self.close()

                cls_ns = {"__enter__": _enter, "__exit__": _exit}

            managed_cls = type(f"_{base_cls.__name__}OwnedCtx", (base_cls,), cls_ns)
        except Exception:  # noqa: BLE001
            managed_cls = None
        if managed_cls is not None:
            try:
                _MANAGED_CTX_SUBCLASSES[base_cls] = weakref.ref(managed_cls)
            except TypeError:
                pass

    class_attached = False
    if managed_cls is not None:
        try:
            pipe.__class__ = managed_cls
            class_attached = True
        except Exception:  # noqa: BLE001
            class_attached = False

    if not class_attached:
        return _OwnedPipelineWrapper(pipe, owned)

    detach_ref = pipe_ref
    if detach_ref is None:
        try:
            detach_ref = weakref.ref(pipe)
        except TypeError:
            detach_ref = None

    state = {"closed": False}

    def _close() -> None:
        if state["closed"]:
            return
        state["closed"] = True
        first_err: BaseException | None = None
        if detach_ref is not None:
            target_for_detach = detach_ref()
            if target_for_detach is not None:
                try:
                    detach_session_hooks(target_for_detach)
                except BaseException as exc:  # noqa: BLE001
                    first_err = exc
        try:
            if inst_close is not None:
                if inst_close_needs_self:
                    target = pipe_ref() if pipe_ref is not None else None
                    if target is not None:
                        inst_close(target)
                elif callable(inst_close):
                    inst_close()
            elif cls_close_raw is not None:
                target = pipe_ref() if pipe_ref is not None else None
                if isinstance(cls_close_raw, staticmethod | classmethod) or target is not None:
                    _invoke_descriptor(cls_close_raw, base_cls, target)
        except BaseException as exc:  # noqa: BLE001
            if first_err is None:
                first_err = exc
        try:
            close_pipeline_components(*owned)
        except BaseException as exc:  # noqa: BLE001
            if first_err is None:
                first_err = exc
        if first_err is not None:
            raise first_err

    try:
        pipe._owned_components = owned
        pipe.close = _close
    except (AttributeError, TypeError):
        if class_attached:
            try:
                pipe.__class__ = base_cls
            except Exception:  # noqa: BLE001
                pass
        return _OwnedPipelineWrapper(pipe, owned)
    return pipe


_MODULAR_INIT_KWARGS: frozenset[str] = frozenset(
    {
        "trust_remote_code",
        "components_manager",
        "collection",
        "workflow",
        "cache_dir",
        "force_download",
        "proxies",
        "token",
        "local_files_only",
        "revision",
    }
)
_MODULAR_HUB_FORWARD_KWARGS: frozenset[str] = frozenset(
    {
        "trust_remote_code",
        "cache_dir",
        "force_download",
        "proxies",
        "token",
        "local_files_only",
        "revision",
    }
)
_MODULAR_SUPPLIED_COMPONENT_KEYS: frozenset[str] = frozenset(
    {
        "transformer",
        "transformer_ref",
        "vae",
        "text_encoder",
        "audio_vae",
        "tokenizer",
        "processor",
        "scheduler",
        "audio_scheduler",
    }
)


def _is_modular_pipeline_cls(cls: Any) -> bool:
    try:
        from diffusers import ModularPipeline as _ModularPipeline  # type: ignore[import-not-found]

        if isinstance(cls, type) and issubclass(cls, _ModularPipeline):
            return True
    except Exception:  # noqa: BLE001
        pass
    return callable(getattr(cls, "load_components", None)) and callable(
        getattr(cls, "update_components", None)
    )


def _cleanup_partial_modular_pipe(
    pipe: Any,
    *,
    supplied: Mapping[str, Any],
    names: Sequence[str],
) -> None:
    """Best-effort close and detach partially instantiated modular pipeline components on load failure."""
    supplied_ids = {id(v) for v in supplied.values() if v is not None}
    to_close: list[Any] = []
    to_clear: list[str] = []
    comps_dict = getattr(pipe, "components", None)
    if isinstance(comps_dict, Mapping):
        for cname, comp in comps_dict.items():
            if comp is not None and id(comp) not in supplied_ids:
                to_close.append(comp)
                to_clear.append(str(cname))
    for cname in names:
        comp = getattr(pipe, cname, None)
        if comp is not None and id(comp) not in supplied_ids:
            to_close.append(comp)
            to_clear.append(str(cname))
    if to_close:
        try:
            close_pipeline_components(*to_close)
        except Exception:  # noqa: BLE001
            pass
    for cname in dict.fromkeys(to_clear):
        try:
            setattr(pipe, cname, None)
        except Exception:  # noqa: BLE001
            pass


def _load_modular_minimax_h3_pipeline(
    cls: Any,
    model_id_or_path: str,
    *,
    transformer: Any,
    torch_dtype: torch.dtype | None,
    pipe_kwargs: Mapping[str, Any],
) -> Any:
    init_kwargs: dict[str, Any] = {
        k: pipe_kwargs[k] for k in _MODULAR_INIT_KWARGS if k in pipe_kwargs
    }
    supplied_components: dict[str, Any] = {}
    if transformer is not None:
        supplied_components["transformer"] = transformer
    for comp_key in _MODULAR_SUPPLIED_COMPONENT_KEYS:
        if comp_key != "transformer" and comp_key in pipe_kwargs and pipe_kwargs[comp_key] is not None:
            supplied_components[comp_key] = pipe_kwargs[comp_key]

    load_kwargs: dict[str, Any] = {
        k: pipe_kwargs[k] for k in _MODULAR_HUB_FORWARD_KWARGS if k in pipe_kwargs
    }
    for k, v in pipe_kwargs.items():
        if (
            k in _MODULAR_INIT_KWARGS
            or k in _MODULAR_SUPPLIED_COMPONENT_KEYS
            or k in ("torch_dtype", "device_id")
        ):
            continue
        load_kwargs[k] = v
    if "dtype" not in load_kwargs:
        eff_dtype = torch_dtype if torch_dtype is not None else pipe_kwargs.get("torch_dtype")
        if eff_dtype is not None:
            load_kwargs["dtype"] = eff_dtype

    pipe = cls.from_pretrained(model_id_or_path, **init_kwargs)

    excluded: set[str] = set(supplied_components.keys())
    if "transformer" in supplied_components and "transformer_ref" not in supplied_components:
        excluded.add("transformer_ref")
    elif "transformer_ref" in supplied_components and "transformer" not in supplied_components:
        excluded.add("transformer")

    remaining_names: list[str] = []
    specs = getattr(pipe, "_component_specs", None)
    if isinstance(specs, Mapping) and specs:
        for name, spec in specs.items():
            if name in excluded:
                continue
            if getattr(spec, "default_creation_method", "from_pretrained") != "from_pretrained":
                continue
            if hasattr(spec, "pretrained_model_name_or_path") and spec.pretrained_model_name_or_path is None:
                continue
            if getattr(pipe, name, None) is not None:
                continue
            remaining_names.append(name)
    else:
        pretrained_names = getattr(pipe, "pretrained_component_names", None)
        if pretrained_names is not None:
            for name in pretrained_names:
                if name in excluded or getattr(pipe, name, None) is not None:
                    continue
                remaining_names.append(name)

    try:
        if remaining_names:
            pipe.load_components(names=remaining_names, **load_kwargs)
            missing = [name for name in remaining_names if getattr(pipe, name, None) is None]
            if missing:
                raise RuntimeError(
                    f"MiniMaxH3ModularPipeline failed to load required component(s): {missing!r}"
                )

        if supplied_components:
            pipe.update_components(**supplied_components)
    except BaseException:
        _cleanup_partial_modular_pipe(pipe, supplied=supplied_components, names=remaining_names)
        raise
    return pipe


def load_minimax_h3_pipeline(
    model_id_or_path: str,
    *,
    transformer_path: str | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    vae_dtype: torch.dtype | str | None = None,
    vae_attention_mode: str = "auto",
    vae_sparse_attention: str | bool = "auto",
    vae_pinned_memory: bool = False,
    vae_offload_mode: str = "auto",
    vae_vram_budget_mb: int = 0,
    vae_lazy: bool = True,
    text_encoder_path: str | os.PathLike[str] | None = None,
    text_encoder_attention_backend: str = "int8",
    text_encoder_sparse_attn: str = "off",
    text_encoder_offload_mode: str = "auto",
    text_encoder_vram_budget_mb: int = 0,
    text_encoder_unload_after_encode: bool | None = None,
    text_encoder_nvfp4_exec_mode: str = "auto",
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    scheduler: str | None = "lcm",
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    parallel: Any = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    weight_bit_mode: str = "auto",
    prefix_2x: str | None = None,
    cuda_graph_mode: str | None = None,
    pipeline_cls: Any | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    step_cache: float = 0.0,
    block_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    quality_enhance: bool = False,
    **kwargs: Any,
) -> Any:
    """Load a MiniMax-H3 AV modular pipeline with a QuantFunc transformer and optional QuantFunc VAE / Fast CLIP.

    Pass ``vae_path`` to auto-detect and load a MiniMax-H3 video/image VAE
    (INT8 ConvRot or FP16/BF16 video/image VAE) via
    ``QuantFuncMiniMaxH3VideoVAE.from_pretrained()``, or pass an already
    constructed VAE via ``vae=...``. Providing both raises ``ValueError``.
    Pass ``text_encoder_path`` to load a QuantFunc Fast CLIP encoder wrapped
    for diffusers compatibility; passing both ``text_encoder`` and
    ``text_encoder_path`` raises ``ValueError``.
    """
    if not isinstance(refs_speedup, bool):
        raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_minimax_h3_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_minimax_h3_pipeline()",
    )
    _validate_h3_vae_args(kwargs.get("vae"), vae_path)
    from quantfunc.models.minimax_h3_vae import _validate_attention_and_sparse

    vae_attention_mode, vae_sparse_attention = _validate_attention_and_sparse(
        vae_attention_mode, vae_sparse_attention
    )
    _validate_h3_text_encoder_args(
        kwargs.get("text_encoder"),
        text_encoder_path,
        text_encoder_attention_backend=text_encoder_attention_backend,
        text_encoder_sparse_attn=text_encoder_sparse_attn,
        text_encoder_offload_mode=text_encoder_offload_mode,
        text_encoder_vram_budget_mb=text_encoder_vram_budget_mb,
        text_encoder_unload_after_encode=text_encoder_unload_after_encode,
        text_encoder_nvfp4_exec_mode=text_encoder_nvfp4_exec_mode,
        loader_name="load_minimax_h3_pipeline()",
    )
    if gpu_devices is not None or parallel is None or isinstance(parallel, ParallelConfig | Mapping):
        eff_parallel, eff_devices = resolve_pipeline_parallel_args(
            parallel, devices, gpu_devices, normalize_always=True
        )
    else:
        eff_parallel, eff_devices = parallel, devices
    if text_encoder_path is not None:
        _resolve_h3_text_encoder_device_id(
            device_id=kwargs.get("device_id"),
            devices=eff_devices,
            parallel=eff_parallel,
            gpu_devices=None,
            transformer=kwargs.get("transformer"),
        )

    cls = pipeline_cls or import_diffusers_class(
        "diffusers",
        "MiniMaxH3ModularPipeline",
        repo_hint="https://github.com/MiniMax-AI/MiniMax-H3",
    )

    pipe_kwargs: dict[str, Any] = dict(kwargs)
    transformer = pipe_kwargs.pop("transformer", None)

    created_text_encoder: Any = None
    created_vae: Any = None
    created_transformer: Any = None
    try:
        if vae_path is not None:
            from quantfunc.models.minimax_h3_vae import QuantFuncMiniMaxH3VideoVAE

            pipe_kwargs.pop("vae", None)
            eff_vae_dtype = vae_dtype if vae_dtype is not None else torch_dtype
            created_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                vae_path,
                torch_dtype=eff_vae_dtype,
                attention_mode=vae_attention_mode,
                sparse_attention=vae_sparse_attention,
                pinned_memory=vae_pinned_memory,
                offload_mode=vae_offload_mode,
                vram_budget_mb=vae_vram_budget_mb,
                lazy=vae_lazy,
                license_path=license_path,
                parallel=eff_parallel,
                devices=eff_devices,
                gpu_devices=None,
            )
            pipe_kwargs["vae"] = created_vae

        is_modular = _is_modular_pipeline_cls(cls)
        if transformer is None:
            if (
                is_modular
                and pipe_kwargs.get("transformer_ref") is not None
                and transformer_path is None
            ):
                apply_loader_accel_options(
                    pipe_kwargs["transformer_ref"],
                    step_cache=step_cache,
                    block_cache=block_cache,
                    sol_config=sol_config,
                    quality_enhance=quality_enhance,
                    attention_backend=attention_backend,
                    step_cache_diff_beta=step_cache_diff_beta,
                    vram_budget_mb=vram_budget_mb,
                )
                apply_loader_cond_select_options(
                    pipe_kwargs["transformer_ref"],
                    refs_speedup=refs_speedup,
                    condition_select=condition_select,
                )
                apply_loader_refine_options(
                    pipe_kwargs["transformer_ref"],
                    refine_steps=refine_steps,
                    refine_step_pct=refine_step_pct,
                    refine_step_anchor=refine_step_anchor,
                )
            else:
                xfm_accel_kwargs = build_loader_xfm_accel_kwargs(
                    vram_budget_mb=vram_budget_mb,
                    step_cache_diff_beta=step_cache_diff_beta,
                    step_cache=step_cache,
                    block_cache=block_cache,
                    sol_config=sol_config,
                    quality_enhance=quality_enhance,
                )
                transformer = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
                    transformer_path or model_id_or_path,
                    torch_dtype=torch_dtype,
                    attention_backend=attention_backend,
                    refs_speedup=refs_speedup,
                    condition_select=condition_select,
                    parallel=eff_parallel,
                    devices=eff_devices,
                    gpu_devices=None,
                    license_path=license_path,
                    refine_steps=refine_steps,
                    refine_step_pct=refine_step_pct,
                    refine_step_anchor=refine_step_anchor,
                    weight_bit_mode=weight_bit_mode,
                    prefix_2x=prefix_2x,
                    cuda_graph_mode=cuda_graph_mode,
                    **xfm_accel_kwargs,
                )
                created_transformer = transformer
        else:
            apply_loader_accel_options(
                transformer,
                step_cache=step_cache,
                block_cache=block_cache,
                sol_config=sol_config,
                quality_enhance=quality_enhance,
                attention_backend=attention_backend,
                step_cache_diff_beta=step_cache_diff_beta,
                vram_budget_mb=vram_budget_mb,
            )
            apply_loader_cond_select_options(
                transformer,
                refs_speedup=refs_speedup,
                condition_select=condition_select,
            )
            apply_loader_refine_options(
                transformer,
                refine_steps=refine_steps,
                refine_step_pct=refine_step_pct,
                refine_step_anchor=refine_step_anchor,
            )

        if text_encoder_path is not None:
            pipe_kwargs.pop("text_encoder", None)
            te_device_id = _resolve_h3_text_encoder_device_id(
                device_id=pipe_kwargs.get("device_id"),
                devices=eff_devices,
                parallel=eff_parallel,
                gpu_devices=None,
                transformer=transformer if transformer is not None else pipe_kwargs.get("transformer_ref"),
            )
            created_text_encoder = _load_h3_fast_clip_adapter(
                text_encoder_path,
                device_id=te_device_id,
                attention_backend=text_encoder_attention_backend,
                sparse_attn=text_encoder_sparse_attn,
                offload_mode=text_encoder_offload_mode,
                vram_budget_mb=text_encoder_vram_budget_mb,
                unload_after_encode=text_encoder_unload_after_encode,
                nvfp4_exec_mode=text_encoder_nvfp4_exec_mode,
                hf_config_source=model_id_or_path,
            )
            pipe_kwargs["text_encoder"] = created_text_encoder

        if is_modular:
            pipe = _load_modular_minimax_h3_pipeline(
                cls,
                model_id_or_path,
                transformer=transformer,
                torch_dtype=torch_dtype,
                pipe_kwargs=pipe_kwargs,
            )
        else:
            if torch_dtype is not None:
                pipe_kwargs["torch_dtype"] = torch_dtype
            pipe = cls.from_pretrained(model_id_or_path, transformer=transformer, **pipe_kwargs)

        eff_scheduler = scheduler
        if isinstance(eff_scheduler, str) and eff_scheduler.strip().lower() == "auto":
            src_name = os.path.basename(str(transformer_path or model_id_or_path)).lower()
            eff_scheduler = "res_multistep" if "flex" in src_name else "lcm"

        pipe = finalize_pipeline_load(
            pipe,
            attach_hooks=attach_hooks,
            offload=offload_mode,
            scheduler=eff_scheduler,
        )
        pipe = attach_pipeline_face_refine(
            pipe,
            build_minimax_h3_refine_backend,
            is_video=True,
            label="MiniMaxH3Pipeline",
        )
        return _attach_pipeline_close_ownership(
            pipe,
            (created_text_encoder, created_vae, created_transformer),
        )
    except BaseException:
        for obj in (created_text_encoder, created_vae, created_transformer):
            if obj is not None and callable(getattr(obj, "close", None)):
                try:
                    obj.close()
                except Exception:
                    pass
        raise
