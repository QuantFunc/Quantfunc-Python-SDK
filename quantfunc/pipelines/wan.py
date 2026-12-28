"""Wan 2.2 ONLY (A14B T2V/I2V dual-expert & TI2V-5B) native pipeline, VAE helpers, and loader."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import torch

from quantfunc.core.sol import SolConfig
from quantfunc.enhance import (
    CallbackRefineBackend,
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    SdkRefineBackend,
)
from quantfunc.models.wan import (
    QuantFuncWanTransformer3DModel,
    Wan22DualExpertRouter,
    validate_wan_rope_options,
)
from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline
from quantfunc.pipelines._common import (
    align_canvas_up,
    align_frame_count,
    apply_loader_accel_options,
    apply_loader_refine_options,
    resolve_pipeline_parallel_args,
    apply_optional_face_refine,
    attach_pipeline_face_refine,
    build_loader_xfm_accel_kwargs,
    finalize_pipeline_load,
    import_diffusers_class,
    infer_module_device_dtype,
    invoke_pipeline_face_refine,
    normalize_pixels_to_neg1_1,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    run_dense_euler_crop_loop,
    validate_face_refine_args,
    validate_loader_accel_options,
    validate_loader_refine_options,
)
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    bypass_explicit_sigma_shift,
)
from quantfunc.sampling.sigmas import build_linear_sigmas

WAN22_DEFAULT_SHIFT: float = 8.0
WAN22_DEFAULT_STEPS: int = 20
WAN22_DEFAULT_GUIDANCE_SCALE: float = 5.0
WAN22_A14B_DEFAULT_BOUNDARY_RATIO: float = 0.875
WAN22_DEFAULT_FPS: float = 16.0

_VALID_OUTPUT_TYPES: tuple[str, ...] = ("pt", "latent", "np")

_WAN21_LATENTS_MEAN: tuple[float, ...] = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
_WAN21_LATENTS_STD: tuple[float, ...] = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)
_WAN22_LATENTS_MEAN: tuple[float, ...] = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
_WAN22_LATENTS_STD: tuple[float, ...] = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


def build_wan22_sigmas(
    num_steps: int = WAN22_DEFAULT_STEPS,
    shift: float = WAN22_DEFAULT_SHIFT,
) -> list[float]:
    """Build shifted FlowMatch sigmas for Wan 2.2 (``num_steps + 1`` entries ending in ``0.0``)."""
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"Wan 2.2 num_steps must be a positive int, got {num_steps!r}")
    if isinstance(shift, bool) or not isinstance(shift, int | float):
        raise ValueError(f"Wan 2.2 shift must be a finite positive number, got {shift!r}")
    f_shift = float(shift)
    if not math.isfinite(f_shift) or f_shift <= 0.0:
        raise ValueError(f"Wan 2.2 shift must be finite and > 0, got {shift!r}")
    return build_linear_sigmas(num_steps, shift=f_shift)


def _resolve_wan_vae_stats(vae: Any, channels: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    cfg = getattr(vae, "config", None)
    default_mean = _WAN22_LATENTS_MEAN if channels == len(_WAN22_LATENTS_MEAN) else _WAN21_LATENTS_MEAN
    default_std = _WAN22_LATENTS_STD if channels == len(_WAN22_LATENTS_STD) else _WAN21_LATENTS_STD
    raw_mean = getattr(cfg, "latents_mean", None) if cfg is not None else None
    if raw_mean is None:
        raw_mean = getattr(vae, "latents_mean", None)
    if raw_mean is None:
        raw_mean = default_mean
    raw_std = getattr(cfg, "latents_std", None) if cfg is not None else None
    if raw_std is None:
        raw_std = getattr(vae, "latents_std", None)
    if raw_std is None:
        raw_std = default_std
    raw_scale = getattr(cfg, "scaling_factor", None) if cfg is not None else None
    scale = float(1.0 if raw_scale is None else raw_scale)
    mean = torch.as_tensor(raw_mean, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
    std = torch.as_tensor(raw_std, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
    return mean, std, scale


def encode_wan22_latent(
    pipe_or_vae: Any,
    video: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    pixel_range: str = "auto",
) -> torch.Tensor:
    """Encode a 5D video tensor [B, 3, F, H, W] into a normalized Wan 2.2 5D latent [B, C, T, h, w]."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise RuntimeError("Wan 2.2 video encoding requires a loaded VAE with encode().")
    if not torch.is_tensor(video) or video.ndim != 5:
        raise ValueError(f"Wan 2.2 video tensor must be 5D [B, 3, F, H, W], got {type(video).__name__}")
    vid = normalize_pixels_to_neg1_1(video, pixel_range=pixel_range)
    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    to_kw: dict[str, Any] = {}
    if vae_dev is not None:
        to_kw["device"] = vae_dev
    if vae_dtype is not None:
        to_kw["dtype"] = vae_dtype
    if to_kw:
        vid = vid.to(**to_kw)
    with torch.no_grad():
        enc = vae.encode(vid)
        if hasattr(enc, "latent_dist"):
            dist = enc.latent_dist
            lat = dist.mode() if callable(getattr(dist, "mode", None)) else dist.sample()
        elif hasattr(enc, "latents"):
            lat = enc.latents
        elif isinstance(enc, tuple):
            lat = enc[0]
        else:
            lat = enc
        if not torch.is_tensor(lat) or lat.ndim != 5:
            raise RuntimeError(f"Wan 2.2 VAE encode() returned invalid 5D latent: {type(lat).__name__}")
        mean, std, scale = _resolve_wan_vae_stats(vae, int(lat.shape[1]))
        mean = mean.to(device=lat.device, dtype=lat.dtype)
        std = std.to(device=lat.device, dtype=lat.dtype)
        lat = (lat - mean) * scale / std

    target_kw: dict[str, Any] = {}
    if device is not None:
        target_kw["device"] = torch.device(device)
    if dtype is not None:
        target_kw["dtype"] = dtype
    return lat.to(**target_kw) if target_kw else lat


def decode_wan22_latent(pipe_or_vae: Any, latents: torch.Tensor) -> torch.Tensor:
    """Decode a normalized Wan 2.2 5D latent [B, C, T, h, w] via VAE."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "decode", None)):
        raise RuntimeError("Wan 2.2 video decoding requires a loaded VAE with decode().")
    if not torch.is_tensor(latents) or latents.ndim != 5:
        raise ValueError(f"Wan 2.2 latents must be 5D [B, C, T, h, w], got {type(latents).__name__}")
    z = latents
    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    to_kw: dict[str, Any] = {}
    if vae_dev is not None:
        to_kw["device"] = vae_dev
    if vae_dtype is not None:
        to_kw["dtype"] = vae_dtype
    if to_kw:
        z = z.to(**to_kw)
    with torch.no_grad():
        mean, std, scale = _resolve_wan_vae_stats(vae, int(z.shape[1]))
        mean = mean.to(device=z.device, dtype=z.dtype)
        std = std.to(device=z.device, dtype=z.dtype)
        z = z * std / scale + mean
        dec = vae.decode(z)
        if hasattr(dec, "sample"):
            vid = dec.sample
        elif isinstance(dec, tuple):
            vid = dec[0]
        else:
            vid = dec
        if not torch.is_tensor(vid) or vid.ndim != 5:
            raise RuntimeError(f"Wan 2.2 VAE decode() returned invalid 5D video: {type(vid).__name__}")
        return vid


def build_wan_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    shift: float = WAN22_DEFAULT_SHIFT,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a model-family ``SdkRefineBackend`` for Wan 2.2 (A14B T2V/I2V & TI2V-5B).

    - Aligns crop canvas to spatial scale multiple (>=16px) and frame counts to ``4k + 1``.
    - Uses Wan ``latents_mean/std`` via ``encode_wan22_latent(..., pixel_range="0_1")`` / ``decode_wan22_latent``.
    - For A14B I2V 36ch (``in_channels > lat_ch``), anchors frame 0 to the encoded crop
      with neutral normalized tail latents and an explicit first-frame mask (zero mean/std drift).
    - For TI2V-5B 48ch and A14B T2V 16ch, strips ``denoise_mask`` and concat conditioning.
    - Forces dense isolation across both ``transformer`` and ``transformer_2`` and restores in ``finally``.
    """
    xfm = getattr(pipe, "transformer", None)
    xfm2 = getattr(pipe, "transformer_2", None)
    router = getattr(pipe, "expert_router", None)
    if xfm is None or getattr(pipe, "vae", None) is None:
        raise ValueError("Wan 2.2 refine backend requires pipe.transformer and pipe.vae.")

    resolved_ctx = resolve_refine_prompt_context(
        pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        do_cfg=bool(extra.get("do_cfg", False)),
        skip_encode=bool(extra.get("_skip_prompt_encode", False)),
    )
    eff_prompt_embeds = resolved_ctx["prompt_embeds"]
    eff_neg_embeds = resolved_ctx["negative_prompt_embeds"]

    def _align_canvas(canvas_size: int, num_frames: int) -> tuple[int, int, int]:
        scale_fn = getattr(xfm, "_spatial_scale", None)
        base_scale = int(scale_fn()) if callable(scale_fn) else 16
        mult = max(base_scale, 16)
        hw = align_canvas_up(canvas_size, mult)
        return hw, hw, align_frame_count(num_frames, 4)

    def _encode_crops(crops_nhwc_f32: Any) -> torch.Tensor:
        import numpy as np  # noqa: PLC0415

        arr = np.ascontiguousarray(crops_nhwc_f32, dtype=np.float32)
        vid_01 = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)
        return encode_wan22_latent(pipe, vid_01, pixel_range="0_1")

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
        _ = anchor_crop
        dev = resolve_pipeline_execution_device(xfm, latents=latent, prompt_embeds=eff_prompt_embeds)
        act_dtype = xfm.dtype if getattr(xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else latent.dtype
        lat = latent.to(device=dev, dtype=act_dtype)
        pos_ctx = eff_prompt_embeds.to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
        neg_ctx = eff_neg_embeds.to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_neg_embeds) else None
        do_cfg = float(cfg) > 1.0 and neg_ctx is not None

        lat_ch = int(lat.shape[1])
        in_ch = int(getattr(xfm, "in_channels", getattr(xfm, "_in_channels_val", lat_ch)))
        crop_concat: torch.Tensor | None = None
        if in_ch > lat_ch:
            # A14B I2V 36ch: anchor crop[:1] in normalized latent space with neutral-zero tail & mask
            extra_ch = in_ch - lat_ch
            mask_ch = extra_ch - lat_ch
            crop_cond = torch.zeros_like(lat)
            crop_cond[:, :, :1] = lat[:, :, :1]
            if mask_ch > 0:
                cond_mask = torch.zeros(
                    (int(lat.shape[0]), mask_ch, int(lat.shape[2]), int(lat.shape[3]), int(lat.shape[4])),
                    device=dev,
                    dtype=act_dtype,
                )
                cond_mask[:, :, :1] = 1.0
                crop_concat = torch.cat([cond_mask, crop_cond], dim=1)
            else:
                crop_concat = crop_cond[:, :extra_ch]

        def _predict(x_cur: torch.Tensor, sigma: float, _idx: int, _total: int) -> torch.Tensor:
            model = router.select_expert(sigma) if router is not None else xfm
            call_kw: dict[str, Any] = {
                "concat_latent_image": crop_concat,
                "frame_t_scales": None,
                "denoise_mask": None,
                "return_dict": True,
            }
            if do_cfg:
                pos_v = model(x_cur, pos_ctx, timestep=sigma, **call_kw).sample
                neg_v = model(x_cur, neg_ctx, timestep=sigma, **call_kw).sample
                return neg_v + float(cfg) * (pos_v - neg_v)
            return model(x_cur, pos_ctx, timestep=sigma, **call_kw).sample

        try:
            return run_dense_euler_crop_loop(
                lat,
                predict_velocity=_predict,
                steps=steps,
                denoise=denoise,
                seed=seed,
                sigmas=sample_sigmas,
                shift=shift,
                transformers=(xfm, xfm2),
                latent_frame_offset=int(latent_frame_offset),
                refine_mode=refine_mode,
                repaint_mask=repaint_mask,
            )
        finally:
            for m in (xfm, xfm2):
                end_fn = getattr(m, "end_session_if_open", None) if m is not None else None
                if callable(end_fn):
                    end_fn()

    def _decode_crops(refined_latent: torch.Tensor, num_frames: int) -> Any:
        import numpy as np  # noqa: PLC0415

        dec = decode_wan22_latent(pipe, refined_latent)
        vid_01 = (dec.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)[0].permute(1, 2, 3, 0)
        return np.ascontiguousarray(vid_01.cpu().numpy(), dtype=np.float32)[: int(num_frames)]

    scale_fn = getattr(xfm, "_spatial_scale", None)
    wan_spatial_compression = int(scale_fn()) if callable(scale_fn) else 8

    return CallbackRefineBackend(
        align_canvas=_align_canvas,
        encode_crops=_encode_crops,
        sample_crops=_sample_crops,
        decode_crops=_decode_crops,
        temporal_chunk_spec=(4, 1, 1),
        spatial_compression=wan_spatial_compression,
    )


_build_refine_backend = build_wan_refine_backend


class QuantFuncWanPipeline(BaseQuantFuncPipeline):
    """Native Wan 2.2 pipeline supporting single-expert TI2V-5B and A14B High/Low dual-expert routing."""

    def __init__(
        self,
        *,
        transformer: QuantFuncWanTransformer3DModel,
        transformer_2: QuantFuncWanTransformer3DModel | None = None,
        boundary_ratio: float = WAN22_A14B_DEFAULT_BOUNDARY_RATIO,
        vae: Any | None = None,
        text_encoder: Any | None = None,
        tokenizer: Any | None = None,
        scheduler: Any | None = None,
    ) -> None:
        self.transformer = transformer
        self.transformer_2 = transformer_2
        self.boundary_ratio = float(boundary_ratio)
        self.expert_router: Wan22DualExpertRouter | None = (
            Wan22DualExpertRouter(transformer, transformer_2, boundary_ratio=self.boundary_ratio)
            if transformer_2 is not None
            else None
        )
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.scheduler = (
            scheduler
            if scheduler is not None
            else FlowMatchResMultistepScheduler(
                num_train_timesteps=1000,
                shift=WAN22_DEFAULT_SHIFT,
                sampler_mode="euler",
            )
        )

    @property
    def components(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "transformer": self.transformer,
            "vae": self.vae,
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "scheduler": self.scheduler,
        }
        if self.transformer_2 is not None:
            out["transformer_2"] = self.transformer_2
        return out

    def _build_refine_backend(
        self,
        *,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        shift: float = WAN22_DEFAULT_SHIFT,
        **extra: Any,
    ) -> SdkRefineBackend:
        return build_wan_refine_backend(
            self,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            shift=shift,
            **extra,
        )

    def apply_face_refine(
        self,
        output: Any,
        *,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
        lib: Any = None,
        **backend_kwargs: Any,
    ) -> Any:
        return invoke_pipeline_face_refine(
            self,
            output,
            face_refine=face_refine,
            region_track=region_track,
            ref_images=ref_images,
            lib=lib,
            is_video=True,
            label="QuantFuncWanPipeline",
            **backend_kwargs,
        )

    def __call__(
        self,
        *,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None = None,
        concat_latent_image: torch.Tensor | None = None,
        frame_t_scales: Sequence[float] | torch.Tensor | None = None,
        denoise_mask: torch.Tensor | None = None,
        rope_options: Mapping[str, float] | None = None,
        width: int = 832,
        height: int = 480,
        num_frames: int = 81,
        num_inference_steps: int = WAN22_DEFAULT_STEPS,
        guidance_scale: float = WAN22_DEFAULT_GUIDANCE_SCALE,
        shift: float = WAN22_DEFAULT_SHIFT,
        sigmas: Sequence[float] | None = None,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        output_type: str = "latent",
        callback_on_step_end: Callable[[int, float, torch.Tensor], None] | None = None,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
    ) -> SimpleNamespace:
        if output_type not in _VALID_OUTPUT_TYPES:
            raise ValueError(f"Unsupported output_type {output_type!r}; expected one of {_VALID_OUTPUT_TYPES}")
        _, active_refine_cfg = validate_face_refine_args(
            face_refine,
            region_track,
            output_type=output_type,
            label="QuantFuncWanPipeline",
        )
        validate_wan_rope_options(rope_options)

        scale = self.transformer._spatial_scale()
        lat_h = max(1, int(height) // scale)
        lat_w = max(1, int(width) // scale)
        lat_t = (
            self.transformer._preset.latent_t_from_frames(int(num_frames))
            if self.transformer._preset is not None
            else (int(num_frames) - 1) // 4 + 1
        )
        batch = int(prompt_embeds.shape[0])
        dev = resolve_pipeline_execution_device(
            self.transformer,
            latents=latents,
            prompt_embeds=prompt_embeds,
        )
        act_dtype = (
            self.transformer.dtype
            if self.transformer.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else prompt_embeds.dtype
        )
        if torch.is_tensor(prompt_embeds):
            prompt_embeds = prompt_embeds.to(device=dev, dtype=act_dtype)
        if torch.is_tensor(negative_prompt_embeds):
            negative_prompt_embeds = negative_prompt_embeds.to(device=dev, dtype=act_dtype)
        if torch.is_tensor(concat_latent_image):
            concat_latent_image = concat_latent_image.to(device=dev, dtype=act_dtype)
        if torch.is_tensor(denoise_mask):
            denoise_mask = denoise_mask.to(device=dev, dtype=act_dtype)
        if torch.is_tensor(frame_t_scales):
            frame_t_scales = frame_t_scales.to(device=dev)

        sched_sigmas = list(sigmas) if sigmas is not None else build_wan22_sigmas(num_inference_steps, shift=shift)
        active_sigmas = sched_sigmas[:-1] if (len(sched_sigmas) >= 2 and sched_sigmas[-1] == 0.0) else sched_sigmas
        if latents is None:
            shape = (batch, self.transformer.out_channels, lat_t, lat_h, lat_w)
            latents = torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32).to(
                device=dev, dtype=torch.float32
            )
        else:
            if not torch.is_tensor(latents) or not latents.is_floating_point():
                raise ValueError(
                    f"Wan latents must be a floating-point Tensor, got "
                    f"{latents.dtype if torch.is_tensor(latents) else type(latents).__name__}"
                )
            latents = latents.to(device=dev, dtype=torch.float32)

        do_cfg = float(guidance_scale) > 1.0 and negative_prompt_embeds is not None
        if self.expert_router is not None:
            self.expert_router.reset_request_state()
        else:
            self.transformer.reset_request_state()

        with bypass_explicit_sigma_shift(self.scheduler):
            self.scheduler.set_timesteps(sigmas=active_sigmas, device=dev)

        # Pre-pack [pos, neg] CFG embeddings ONCE before the denoising loop so data_ptr() stays
        # constant across all steps (enabling Cross-KV Cache & CUDA Graph hits). Automatically falls
        # back to serial B=1x2 on tight VRAM (< 12 GB) or incompatible shapes!
        cfg_embeds: torch.Tensor | None = None
        if (
            do_cfg
            and batch == 1
            and negative_prompt_embeds is not None
            and (concat_latent_image is None or int(concat_latent_image.shape[0]) == 1)
        ):
            can_any_batch = False
            for cand in (self.transformer, self.transformer_2):
                cand_fn = getattr(cand, "can_batch_cfg_pair", None) if cand is not None else None
                if callable(cand_fn) and cand_fn(prompt_embeds, negative_prompt_embeds, device=dev):
                    can_any_batch = True
                    break
            if can_any_batch:
                neg_aligned = (
                    negative_prompt_embeds
                    if negative_prompt_embeds.device == prompt_embeds.device
                    else negative_prompt_embeds.to(device=prompt_embeds.device)
                )
                cfg_embeds = torch.cat([prompt_embeds, neg_aligned], dim=0).contiguous()

        prev_model: Any | None = None
        try:
            for step_idx, sig_val in enumerate(active_sigmas):
                model = self.expert_router.select_expert(sig_val) if self.expert_router is not None else self.transformer
                if prev_model is not None and model is not prev_model:
                    prev_model.end_session_if_open()
                prev_model = model
                call_kw: dict[str, Any] = {
                    "concat_latent_image": concat_latent_image,
                    "frame_t_scales": frame_t_scales,
                    "denoise_mask": denoise_mask,
                    "rope_options": rope_options,
                    "return_dict": True,
                }
                if do_cfg:
                    can_batch_fn = getattr(model, "can_batch_cfg_pair", None)
                    if (
                        cfg_embeds is not None
                        and callable(can_batch_fn)
                        and can_batch_fn(prompt_embeds, negative_prompt_embeds, device=dev)
                    ):
                        lat_model = latents.to(dtype=act_dtype)
                        lat_b2 = torch.cat([lat_model, lat_model], dim=0)
                        pred_both = model(lat_b2, cfg_embeds, timestep=sig_val, **call_kw).sample
                        pos, neg = pred_both.chunk(2, dim=0)
                        pred = neg + float(guidance_scale) * (pos - neg)
                    else:
                        with model.cache_context("cond"):
                            pos = model(latents, prompt_embeds, timestep=sig_val, **call_kw).sample
                        with model.cache_context("uncond"):
                            neg = model(latents, negative_prompt_embeds, timestep=sig_val, **call_kw).sample
                        pred = neg + float(guidance_scale) * (pos - neg)
                else:
                    pred = model(latents, prompt_embeds, timestep=sig_val, **call_kw).sample
                sig_next = sched_sigmas[step_idx + 1] if step_idx + 1 < len(sched_sigmas) else 0.0
                latents = latents.float() + (float(sig_next) - float(sig_val)) * pred.float()
                if self.expert_router is not None and step_idx + 1 < len(active_sigmas):
                    next_model = self.expert_router.select_expert(active_sigmas[step_idx + 1])
                    if next_model is not model:
                        model.end_session_if_open()
                if callback_on_step_end is not None:
                    callback_on_step_end(step_idx, float(sig_val), latents)
        finally:
            self.transformer.end_session_if_open()
            if self.transformer_2 is not None:
                self.transformer_2.end_session_if_open()

        if output_type == "latent":
            return SimpleNamespace(frames=latents)
        decoded = decode_wan22_latent(self, latents)
        vid_01 = (decoded.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        result = SimpleNamespace(frames=vid_01 if output_type == "pt" else vid_01.detach().cpu().numpy())
        if active_refine_cfg is not None:
            result = apply_optional_face_refine(
                result,
                face_refine=face_refine,
                region_track=region_track,
                ref_images=ref_images,
                backend_factory=lambda: self._build_refine_backend(
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    shift=shift,
                ),
                lib=getattr(self, "_enhance_lib", None),
                is_video=True,
                label="QuantFuncWanPipeline",
            )
        return result

    generate = __call__


def load_wan_pipeline(
    model_id_or_path: str,
    *,
    transformer_path: str | None = None,
    transformer_2_path: str | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    quality_enhance: bool = False,
    block_cache: float = 0.0,
    step_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    variant: str = "t2v",
    scheduler: str | None = "res_multistep",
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
    **kwargs: Any,
) -> Any:
    """Load a Wan 2.2 T2V, I2V, or TI2V-5B pipeline with QuantFunc transformer(s)."""
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_wan_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_wan_pipeline()",
    )
    if variant not in ("t2v", "i2v", "ti2v"):
        raise ValueError(f"Unsupported Wan 2.2 variant {variant!r}; expected 't2v', 'i2v', or 'ti2v'.")
    if kwargs.get("vae") is not None and vae_path is not None:
        raise ValueError("Cannot pass both 'vae' and 'vae_path' to load_wan_pipeline().")
    eff_parallel, eff_devices = resolve_pipeline_parallel_args(parallel, devices, gpu_devices)

    if pipeline_cls is not None:
        cls = pipeline_cls
    elif variant == "i2v":
        cls = import_diffusers_class(
            "diffusers",
            "WanImageToVideoPipeline",
            fallback_names=("WanPipeline",),
            repo_hint="https://github.com/Wan-Video/Wan2.2",
        )
    else:
        cls = import_diffusers_class(
            "diffusers",
            "WanPipeline",
            repo_hint="https://github.com/Wan-Video/Wan2.2",
        )

    xfm_accel_kwargs = build_loader_xfm_accel_kwargs(
        vram_budget_mb=vram_budget_mb,
        step_cache_diff_beta=step_cache_diff_beta,
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        include_defaults=True,
    )
    transformer = kwargs.pop("transformer", None)
    if transformer is None:
        transformer = QuantFuncWanTransformer3DModel.from_pretrained(
            transformer_path or model_id_or_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
            parallel=eff_parallel,
            devices=eff_devices,
            license_path=license_path,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
            weight_bit_mode=weight_bit_mode,
            prefix_2x=prefix_2x,
            cuda_graph_mode=cuda_graph_mode,
            **xfm_accel_kwargs,
        )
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
        apply_loader_refine_options(
            transformer,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )
    transformer_2 = kwargs.pop("transformer_2", None)
    if transformer_2 is None and transformer_2_path is not None:
        transformer_2 = QuantFuncWanTransformer3DModel.from_pretrained(
            transformer_2_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
            parallel=eff_parallel,
            devices=eff_devices,
            license_path=license_path,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
            weight_bit_mode=weight_bit_mode,
            prefix_2x=prefix_2x,
            cuda_graph_mode=cuda_graph_mode,
            **xfm_accel_kwargs,
        )
    elif transformer_2 is not None:
        apply_loader_accel_options(
            transformer_2,
            step_cache=step_cache,
            block_cache=block_cache,
            sol_config=sol_config,
            quality_enhance=quality_enhance,
            attention_backend=attention_backend,
            step_cache_diff_beta=step_cache_diff_beta,
            vram_budget_mb=vram_budget_mb,
        )
        apply_loader_refine_options(
            transformer_2,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )

    pipe_kwargs: dict[str, Any] = dict(kwargs)
    if vae_path is not None:
        from quantfunc.models.vae import load_vae

        pipe_kwargs["vae"] = load_vae(
            vae_path,
            torch_dtype=torch_dtype,
            parallel=eff_parallel,
            devices=eff_devices,
            license_path=license_path,
            vram_budget_mb=vram_budget_mb,
        )
    if torch_dtype is not None:
        pipe_kwargs["torch_dtype"] = torch_dtype
    if transformer_2 is not None:
        pipe_kwargs["transformer_2"] = transformer_2
    pipe = cls.from_pretrained(model_id_or_path, transformer=transformer, **pipe_kwargs)
    pipe = finalize_pipeline_load(
        pipe,
        attach_hooks=attach_hooks,
        offload=offload_mode,
        scheduler=scheduler,
    )
    return attach_pipeline_face_refine(
        pipe,
        build_wan_refine_backend,
        is_video=True,
        label="WanPipeline",
    )


__all__ = [
    "WAN22_A14B_DEFAULT_BOUNDARY_RATIO",
    "WAN22_DEFAULT_FPS",
    "WAN22_DEFAULT_GUIDANCE_SCALE",
    "WAN22_DEFAULT_SHIFT",
    "WAN22_DEFAULT_STEPS",
    "QuantFuncWanPipeline",
    "build_wan22_sigmas",
    "build_wan_refine_backend",
    "decode_wan22_latent",
    "encode_wan22_latent",
    "load_wan_pipeline",
]
