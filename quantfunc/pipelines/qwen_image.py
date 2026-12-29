"""Qwen-Image / Qwen-Image-Edit (60L) & Layered native pipeline, Wan21 16ch VAE helpers, and loader."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import torch

from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.config import ParallelConfig
from quantfunc.core.sol import SolConfig
from quantfunc.enhance import (
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    SdkRefineBackend,
)
from quantfunc.models.qwen_image import (
    QuantFuncQwenImageTransformer2DModel,
    validate_qwen_image_ref_latents_method,
)
from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline
from quantfunc.pipelines._common import (
    _callable_accepts_kwarg,
    apply_loader_accel_options,
    apply_loader_cond_select_options,
    apply_loader_refine_options,
    resolve_pipeline_parallel_args,
    apply_optional_face_refine,
    attach_diffusers_edit_ref_pixels_wrapper,
    attach_pipeline_face_refine,
    build_loader_xfm_accel_kwargs,
    finalize_pipeline_load,
    import_diffusers_class,
    infer_module_device_dtype,
    invoke_pipeline_face_refine,
    make_2d_serial_refine_backend,
    normalize_anchor_latent_4d,
    normalize_pixels_to_neg1_1,
    normalize_ref_pixels_01,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    tensor_to_pil_list,
    validate_face_refine_args,
    validate_loader_accel_options,
    validate_loader_refine_options,
)
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    bypass_explicit_sigma_shift,
)
from quantfunc.sampling.sigmas import build_linear_sigmas

# ComfyUI ModelSamplingFlux(shift=1.15) time-shift exponent mu=1.15.
QWEN_IMAGE_DEFAULT_SHIFT: float = 1.15
QWEN_IMAGE_DEFAULT_STEPS: int = 28
QWEN_IMAGE_DEFAULT_GUIDANCE_SCALE: float = 4.0

_VALID_OUTPUT_TYPES: tuple[str, ...] = ("pil", "pt", "latent", "np")

# Canonical Wan21 16-channel VAE per-channel mean/std matching ComfyUI latent_formats.Wan21.
_WAN21_LATENTS_MEAN: tuple[float, ...] = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
_WAN21_LATENTS_STD: tuple[float, ...] = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)


def build_qwen_image_sigmas(
    num_steps: int = QWEN_IMAGE_DEFAULT_STEPS,
    shift: float = QWEN_IMAGE_DEFAULT_SHIFT,
) -> list[float]:
    """Build shifted FlowMatch sigmas for Qwen-Image 60L matching ComfyUI ``ModelSamplingFlux(shift=...)``.

    Delegates to ``build_linear_sigmas(num_steps, shift=math.exp(shift))`` so
    ``sigma(t) = (exp(shift) * t) / (1 + (exp(shift) - 1) * t)`` with ``num_steps + 1``
    entries ending in ``0.0``.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"Qwen-Image num_steps must be a positive int, got {num_steps!r}")
    if isinstance(shift, bool) or not isinstance(shift, int | float):
        raise ValueError(f"Qwen-Image shift must be a finite non-negative number, got {shift!r}")
    try:
        f_shift = float(shift)
    except OverflowError as exc:
        raise ValueError(f"Qwen-Image shift out of float64 range: {shift!r}") from exc
    if not math.isfinite(f_shift) or f_shift < 0.0:
        raise ValueError(f"Qwen-Image shift must be finite and >= 0, got {shift!r}")
    try:
        eff_shift = math.exp(f_shift)
    except OverflowError as exc:
        raise ValueError(f"Qwen-Image exp(shift) overflowed for shift={shift!r}") from exc
    if not math.isfinite(eff_shift) or eff_shift <= 0.0:
        raise ValueError(f"Qwen-Image exp(shift) must be finite and > 0, got {eff_shift!r}")
    return build_linear_sigmas(num_steps, shift=eff_shift)


def _resolve_wan21_vae_stats(vae: Any) -> tuple[torch.Tensor, torch.Tensor, float]:
    cfg = getattr(vae, "config", None)
    raw_mean = getattr(cfg, "latents_mean", None) if cfg is not None else None
    if raw_mean is None:
        raw_mean = getattr(vae, "latents_mean", None)
    if raw_mean is None:
        raw_mean = _WAN21_LATENTS_MEAN
    raw_std = getattr(cfg, "latents_std", None) if cfg is not None else None
    if raw_std is None:
        raw_std = getattr(vae, "latents_std", None)
    if raw_std is None:
        raw_std = _WAN21_LATENTS_STD
    raw_scale = getattr(cfg, "scaling_factor", None) if cfg is not None else None
    scale = float(raw_scale) if raw_scale is not None else 1.0
    mean = torch.as_tensor(raw_mean, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
    std = torch.as_tensor(raw_std, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
    return mean, std, scale


def _extract_encoded_latent(encoded: Any) -> torch.Tensor:
    if hasattr(encoded, "latent_dist"):
        dist = encoded.latent_dist
        lat = dist.mode() if callable(getattr(dist, "mode", None)) else dist.sample()
    elif hasattr(encoded, "latents"):
        lat = encoded.latents
    elif isinstance(encoded, tuple):
        lat = encoded[0]
    else:
        lat = encoded
    if not torch.is_tensor(lat) or lat.ndim not in (4, 5):
        raise RuntimeError(f"Qwen-Image VAE encode() returned invalid latent: {type(lat).__name__}")
    return lat


def _extract_decoded_tensor(decoded: Any) -> torch.Tensor:
    if hasattr(decoded, "sample"):
        img = decoded.sample
    elif isinstance(decoded, tuple):
        img = decoded[0]
    else:
        img = decoded
    if not torch.is_tensor(img) or img.ndim not in (4, 5):
        raise RuntimeError(f"Qwen-Image VAE decode() returned invalid image: {type(img).__name__}")
    return img


def encode_qwen_image_latent(
    pipe_or_vae: Any,
    image: Any,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    pixel_range: str = "auto",
) -> torch.Tensor:
    """Encode an image or tensor into a Wan21-normalized 16-channel 5D [B, 16, 1, H, W] latent."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise RuntimeError("Qwen-Image image encoding requires a loaded VAE with encode().")

    if torch.is_tensor(image):
        img = image
        if img.ndim == 3:
            img = img.unsqueeze(0)
        if img.ndim == 4:
            if int(img.shape[1]) != 3 and int(img.shape[-1]) == 3:
                img = img.permute(0, 3, 1, 2).contiguous()
            img = img.unsqueeze(2)
        elif img.ndim != 5:
            raise ValueError(f"Qwen-Image image tensor must be 3D, 4D, or 5D, got {tuple(image.shape)}")
        img = normalize_pixels_to_neg1_1(img, pixel_range=pixel_range)
    else:
        from quantfunc.pipelines.media import pil_to_tensor

        img = pil_to_tensor(image, dtype=torch.float32, normalize="neg1_pos1").unsqueeze(2)

    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    to_kw: dict[str, Any] = {}
    if vae_dev is not None:
        to_kw["device"] = vae_dev
    if vae_dtype is not None:
        to_kw["dtype"] = vae_dtype
    if to_kw:
        img = img.to(**to_kw)

    with torch.no_grad():
        lat = _extract_encoded_latent(vae.encode(img))
        if lat.ndim == 4:
            lat = lat.unsqueeze(2)
        mean, std, scale = _resolve_wan21_vae_stats(vae)
        mean = mean.to(device=lat.device, dtype=lat.dtype)
        std = std.to(device=lat.device, dtype=lat.dtype)
        lat = (lat - mean) * scale / std

    target_kw: dict[str, Any] = {}
    if device is not None:
        target_kw["device"] = torch.device(device)
    if dtype is not None:
        target_kw["dtype"] = dtype
    return lat.to(**target_kw) if target_kw else lat


def decode_qwen_image_latent(pipe_or_vae: Any, latents: torch.Tensor) -> torch.Tensor:
    """Decode Wan21-normalized 16-channel 4D/5D Qwen-Image latents via VAE."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "decode", None)):
        raise RuntimeError("Qwen-Image image decoding requires a loaded VAE with decode().")

    was_4d = latents.ndim == 4
    z = latents.unsqueeze(2) if was_4d else latents
    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    to_kw: dict[str, Any] = {}
    if vae_dev is not None:
        to_kw["device"] = vae_dev
    if vae_dtype is not None:
        to_kw["dtype"] = vae_dtype
    if to_kw:
        z = z.to(**to_kw)

    with torch.no_grad():
        mean, std, scale = _resolve_wan21_vae_stats(vae)
        mean = mean.to(device=z.device, dtype=z.dtype)
        std = std.to(device=z.device, dtype=z.dtype)
        z = z * std / scale + mean
        dec = _extract_decoded_tensor(vae.decode(z))
        if was_4d and dec.ndim == 5 and int(dec.shape[2]) == 1:
            dec = dec.squeeze(2)
        return dec


class QuantFuncQwenImagePipeline(BaseQuantFuncPipeline):
    """Native Qwen-Image 60L pipeline covering T2I (2512), Edit (2509/2511), and Layered."""

    def __init__(
        self,
        *,
        transformer: QuantFuncQwenImageTransformer2DModel,
        vae: Any | None = None,
        text_encoder: Any | None = None,
        tokenizer: Any | None = None,
        scheduler: Any | None = None,
    ) -> None:
        self.transformer = transformer
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.scheduler = (
            scheduler
            if scheduler is not None
            else FlowMatchResMultistepScheduler(
                num_train_timesteps=1000,
                shift=math.exp(QWEN_IMAGE_DEFAULT_SHIFT),
                sampler_mode="euler",
            )
        )
        self._warned_missing_ref_pixels: bool = False

    @property
    def components(self) -> dict[str, Any]:
        return {
            "transformer": self.transformer,
            "vae": self.vae,
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "scheduler": self.scheduler,
        }

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncQwenImagePipeline:
        self.transformer.to(*args, **kwargs)
        for comp in (self.vae, self.text_encoder):
            if comp is not None and callable(getattr(comp, "to", None)):
                comp.to(*args, **kwargs)
        return self

    def _build_refine_backend(
        self,
        *,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        negative_attention_mask: torch.Tensor | None = None,
        additional_t_cond: int | None = None,
        shift: float = QWEN_IMAGE_DEFAULT_SHIFT,
        **extra: Any,
    ) -> SdkRefineBackend:
        return build_qwen_image_refine_backend(
            self,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            attention_mask=attention_mask,
            negative_attention_mask=negative_attention_mask,
            additional_t_cond=additional_t_cond,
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
            is_video=False,
            label="QuantFuncQwenImagePipeline",
            **backend_kwargs,
        )

    def __call__(
        self,
        *,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        negative_attention_mask: torch.Tensor | None = None,
        image: Any = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        ref_latents_method: str | None = None,
        ref_pixels: Sequence[Any] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        additional_t_cond: int | None = None,
        width: int = 1024,
        height: int = 1024,
        layers: int = 0,
        num_inference_steps: int = QWEN_IMAGE_DEFAULT_STEPS,
        guidance_scale: float = QWEN_IMAGE_DEFAULT_GUIDANCE_SCALE,
        shift: float = QWEN_IMAGE_DEFAULT_SHIFT,
        sigmas: Sequence[float] | None = None,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        output_type: str = "pil",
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
            label="QuantFuncQwenImagePipeline",
        )
        validate_qwen_image_ref_latents_method(ref_latents_method)
        if layers < 0 or isinstance(layers, bool):
            raise ValueError(f"layers must be a non-negative int, got {layers!r}")
        norm_cs_override: ConditionSelectConfig | None = None
        if condition_select is not None:
            if isinstance(condition_select, ConditionSelectConfig):
                norm_cs_override = condition_select
            elif isinstance(condition_select, Mapping):
                norm_cs_override = ConditionSelectConfig.from_dict(condition_select)
            else:
                raise TypeError(
                    "QuantFuncQwenImagePipeline condition_select must be ConditionSelectConfig, "
                    f"Mapping, or None, got {type(condition_select).__name__}"
                )

        scale = self.transformer._spatial_scale()
        lat_h = max(1, int(height) // scale)
        lat_w = max(1, int(width) // scale)
        lat_t = int(layers) + 1
        batch = int(prompt_embeds.shape[0])
        dev = resolve_pipeline_execution_device(
            self.transformer,
            latents=latents,
            prompt_embeds=prompt_embeds,
        )
        act_dtype = self.transformer.dtype if self.transformer.dtype in (torch.float16, torch.bfloat16, torch.float32) else prompt_embeds.dtype
        if torch.is_tensor(prompt_embeds):
            prompt_embeds = prompt_embeds.to(device=dev, dtype=act_dtype)
        if torch.is_tensor(negative_prompt_embeds):
            negative_prompt_embeds = negative_prompt_embeds.to(device=dev, dtype=act_dtype)
        if torch.is_tensor(attention_mask):
            attention_mask = attention_mask.to(device=dev)
        if torch.is_tensor(negative_attention_mask):
            negative_attention_mask = negative_attention_mask.to(device=dev)
        if torch.is_tensor(additional_t_cond):
            additional_t_cond = additional_t_cond.to(device=dev)

        image_list: list[Any] = []
        if image is not None:
            if (
                isinstance(image, Sequence)
                and not isinstance(image, str | bytes | bytearray)
                and not torch.is_tensor(image)
            ):
                seq_im = list(image)
                if (
                    len(seq_im) == 1
                    and isinstance(seq_im[0], Sequence)
                    and not isinstance(seq_im[0], str | bytes | bytearray)
                    and not torch.is_tensor(seq_im[0])
                ):
                    seq_im = list(seq_im[0])
                image_list = [im for im in seq_im if im is not None]
            else:
                image_list = [image]

        eff_ref_latents = ref_latents
        if eff_ref_latents is None and image_list:
            if self.vae is None or not callable(getattr(self.vae, "encode", None)):
                raise RuntimeError(
                    "QuantFuncQwenImagePipeline image encoding requires a loaded VAE with encode()."
                )
            eff_ref_latents = [
                encode_qwen_image_latent(self, im, device=dev, dtype=act_dtype)
                for im in image_list
            ]

        if torch.is_tensor(eff_ref_latents):
            eff_ref_latents = eff_ref_latents.to(device=dev, dtype=act_dtype)
        elif isinstance(eff_ref_latents, Sequence) and not isinstance(
            eff_ref_latents, str | bytes | bytearray
        ):
            eff_ref_latents = [
                r.to(device=dev, dtype=act_dtype) if torch.is_tensor(r) else r
                for r in eff_ref_latents
            ]

        if norm_cs_override is not None:
            eff_cs_cfg: ConditionSelectConfig | None = norm_cs_override
        else:
            eff_cs_fn = getattr(self.transformer, "effective_condition_select", None)
            eff_cs_cfg = eff_cs_fn() if callable(eff_cs_fn) else None

        select_auto_pixels = bool(
            eff_cs_cfg is not None
            and eff_cs_cfg.enabled
            and eff_cs_cfg.provider != "custom_mask"
        )
        eff_ref_pixels = ref_pixels
        if eff_ref_pixels is None and image_list and select_auto_pixels:
            eff_ref_pixels = [
                normalize_ref_pixels_01(im, label="QuantFuncQwenImagePipeline")
                for im in image_list
            ]

        has_any_ref_latents = torch.is_tensor(eff_ref_latents) or (
            isinstance(eff_ref_latents, Sequence)
            and not isinstance(eff_ref_latents, str | bytes | bytearray)
            and len(eff_ref_latents) > 0
        )
        has_pixel_or_mask_source = (
            eff_ref_pixels is not None
            or ref_keep_masks is not None
            or condition_keep_plan is not None
            or getattr(self.transformer, "_active_ref_pixels", None) is not None
            or getattr(self.transformer, "_active_ref_keep_masks", None) is not None
            or getattr(self.transformer, "_active_condition_keep_plan", None) is not None
        )
        if has_any_ref_latents and select_auto_pixels and not has_pixel_or_mask_source:
            if not self._warned_missing_ref_pixels:
                self._warned_missing_ref_pixels = True
                warnings.warn(
                    "QuantFuncQwenImagePipeline: refs_speedup/condition_select is enabled, "
                    "but bare ref_latents were provided without image, ref_pixels, "
                    "ref_keep_masks, or condition_keep_plan; keeping all reference tokens.",
                    UserWarning,
                    stacklevel=2,
                )

        sched_sigmas = list(sigmas) if sigmas is not None else build_qwen_image_sigmas(num_inference_steps, shift=shift)
        active_sigmas = sched_sigmas[:-1] if (len(sched_sigmas) >= 2 and sched_sigmas[-1] == 0.0) else sched_sigmas
        if latents is None:
            shape = (batch, self.transformer.latent_channels, lat_t, lat_h, lat_w)
            latents = torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32).to(
                device=dev, dtype=torch.float32
            )
        else:
            if not torch.is_tensor(latents) or not latents.is_floating_point():
                raise ValueError(
                    f"Qwen-Image latents must be a floating-point Tensor, got "
                    f"{latents.dtype if torch.is_tensor(latents) else type(latents).__name__}"
                )
            latents = latents.to(device=dev, dtype=torch.float32)

        do_cfg = float(guidance_scale) > 1.0 and negative_prompt_embeds is not None

        # Preserve caller-injected per-request ref_pixels / masks / keep_plan across reset_request_state(),
        # and run reset_request_state() BEFORE set_timesteps() so hook-staged schedules are not cleared.
        saved_ref_pixels = getattr(self.transformer, "_active_ref_pixels", None)
        saved_ref_keep_masks = getattr(self.transformer, "_active_ref_keep_masks", None)
        saved_keep_plan = getattr(self.transformer, "_active_condition_keep_plan", None)
        self.transformer.reset_request_state()
        if eff_ref_pixels is None and saved_ref_pixels is not None:
            self.transformer._active_ref_pixels = saved_ref_pixels
        if ref_keep_masks is None and saved_ref_keep_masks is not None:
            self.transformer._active_ref_keep_masks = saved_ref_keep_masks
        if condition_keep_plan is None and saved_keep_plan is not None:
            self.transformer._active_condition_keep_plan = saved_keep_plan

        with bypass_explicit_sigma_shift(self.scheduler):
            self.scheduler.set_timesteps(sigmas=active_sigmas, device=dev)

        cond_kw: dict[str, Any] = {
            "ref_latents": eff_ref_latents,
            "ref_latents_method": ref_latents_method,
            "ref_pixels": eff_ref_pixels,
            "ref_keep_masks": ref_keep_masks,
            "condition_keep_plan": condition_keep_plan,
            "condition_select": norm_cs_override,
            "additional_t_cond": additional_t_cond,
            "return_dict": True,
        }
        try:
            for step_idx, sig_val in enumerate(active_sigmas):
                if do_cfg:
                    with self.transformer.cache_context("cond"):
                        pos = self.transformer(
                            latents,
                            prompt_embeds,
                            timestep=sig_val,
                            attention_mask=attention_mask,
                            **cond_kw,
                        ).sample
                    with self.transformer.cache_context("uncond"):
                        neg = self.transformer(
                            latents,
                            negative_prompt_embeds,
                            timestep=sig_val,
                            attention_mask=negative_attention_mask,
                            **cond_kw,
                        ).sample
                    pred = neg + float(guidance_scale) * (pos - neg)
                else:
                    pred = self.transformer(
                        latents,
                        prompt_embeds,
                        timestep=sig_val,
                        attention_mask=attention_mask,
                        **cond_kw,
                    ).sample
                sig_next = sched_sigmas[step_idx + 1] if step_idx + 1 < len(sched_sigmas) else 0.0
                latents = latents.float() + (float(sig_next) - float(sig_val)) * pred.float()
                if callback_on_step_end is not None:
                    callback_on_step_end(step_idx, float(sig_val), latents)
        finally:
            self.transformer.end_session_if_open()

        if output_type == "latent":
            return SimpleNamespace(images=latents)
        decoded = decode_qwen_image_latent(self, latents)
        imgs_01 = (decoded.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        if output_type == "pt":
            output_images: Any = imgs_01
        elif output_type == "np":
            output_images = imgs_01.detach().cpu().numpy()
        else:
            output_images = tensor_to_pil_list(imgs_01)
        if active_refine_cfg is not None:
            output_images = apply_optional_face_refine(
                output_images,
                face_refine=face_refine,
                region_track=region_track,
                ref_images=ref_images,
                backend_factory=lambda: self._build_refine_backend(
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    attention_mask=attention_mask,
                    negative_attention_mask=negative_attention_mask,
                    additional_t_cond=additional_t_cond,
                    shift=shift,
                ),
                lib=getattr(self, "_enhance_lib", None),
                is_video=False,
                label="QuantFuncQwenImagePipeline",
            )
        return SimpleNamespace(images=output_images)

    generate = __call__


def build_qwen_image_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    negative_attention_mask: torch.Tensor | None = None,
    additional_t_cond: int | None = None,
    shift: float = QWEN_IMAGE_DEFAULT_SHIFT,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a strict ``B=1`` Qwen-Image ``SdkRefineBackend`` keeping ``attention_mask`` & ``additional_t_cond``."""
    xfm = getattr(pipe, "transformer", None)
    if xfm is None or getattr(pipe, "vae", None) is None:
        raise ValueError("Qwen-Image refine backend requires pipe.transformer and pipe.vae.")

    resolved_ctx = resolve_refine_prompt_context(
        pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        attention_mask=attention_mask,
        negative_attention_mask=negative_attention_mask,
        prompt_attention_mask=extra.get("prompt_attention_mask"),
        negative_prompt_attention_mask=extra.get("negative_prompt_attention_mask"),
        encoder_attention_mask=extra.get("encoder_attention_mask"),
        negative_encoder_attention_mask=extra.get("negative_encoder_attention_mask"),
        do_cfg=bool(extra.get("do_cfg", False)),
        skip_encode=bool(extra.get("_skip_prompt_encode", False)),
    )
    eff_prompt_embeds = resolved_ctx["prompt_embeds"]
    eff_neg_embeds = resolved_ctx["negative_prompt_embeds"]
    eff_pos_mask = resolved_ctx["attention_mask"]
    eff_neg_mask = resolved_ctx["negative_attention_mask"]

    scale = max(int(xfm._spatial_scale()) if callable(getattr(xfm, "_spatial_scale", None)) else 16, 16)
    dev = resolve_pipeline_execution_device(xfm, prompt_embeds=eff_prompt_embeds)
    act_dtype = xfm.dtype if getattr(xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    pos_ctx = eff_prompt_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
    neg_ctx = eff_neg_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_neg_embeds) else None
    pos_mask = eff_pos_mask[:1].to(device=dev) if torch.is_tensor(eff_pos_mask) else None
    neg_mask = eff_neg_mask[:1].to(device=dev) if torch.is_tensor(eff_neg_mask) else None
    accepts_ref_latents = _callable_accepts_kwarg(xfm, "ref_latents")

    def _encode(frame_01_bchw: torch.Tensor) -> torch.Tensor:
        return encode_qwen_image_latent(
            pipe, frame_01_bchw, device=dev, dtype=act_dtype, pixel_range="0_1"
        )

    def _predict(
        x_cur: torch.Tensor,
        _orig: torch.Tensor,
        sigma: float,
        _idx: int,
        _total: int,
        cfg: float,
        *,
        anchor_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        extra_kw: dict[str, Any] = {"return_dict": True}
        if additional_t_cond is not None:
            extra_kw["additional_t_cond"] = additional_t_cond
        if accepts_ref_latents:
            extra_kw["ref_latents"] = normalize_anchor_latent_4d(anchor_latent)
        if cfg > 1.0 and neg_ctx is not None:
            pos_v = xfm(x_cur, pos_ctx, timestep=sigma, attention_mask=pos_mask, **extra_kw).sample
            neg_v = xfm(x_cur, neg_ctx, timestep=sigma, attention_mask=neg_mask, **extra_kw).sample
            return neg_v + cfg * (pos_v - neg_v)
        return xfm(x_cur, pos_ctx, timestep=sigma, attention_mask=pos_mask, **extra_kw).sample

    def _decode(lat: torch.Tensor) -> torch.Tensor:
        return (decode_qwen_image_latent(pipe, lat).float() * 0.5 + 0.5).clamp(0.0, 1.0)

    return make_2d_serial_refine_backend(
        spatial_multiple=scale,
        encode_frame=_encode,
        predict_velocity=_predict,
        decode_frame=_decode,
        transformers=(xfm,),
        shift=math.exp(float(shift)),
    )


_build_refine_backend = build_qwen_image_refine_backend


def load_qwen_image_pipeline(
    model_id_or_path: str,
    *,
    transformer_path: str | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    quality_enhance: bool = False,
    block_cache: float = 0.0,
    step_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    variant: str = "t2i",
    scheduler: str | None = "res_multistep",
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    condition_keep_plan: ConditionKeepPlan | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    weight_bit_mode: str = "auto",
    prefix_2x: str | None = None,
    cuda_graph_mode: str | None = None,
    pipeline_cls: Any | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    **kwargs: Any,
) -> Any:
    """Load a Qwen-Image 60L T2I, Edit, or Layered pipeline with a QuantFunc transformer."""
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_qwen_image_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_qwen_image_pipeline()",
    )
    if not isinstance(refs_speedup, bool):
        raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
    if variant not in ("t2i", "edit", "layered"):
        raise ValueError(f"Unsupported Qwen-Image variant {variant!r}; expected 't2i', 'edit', or 'layered'.")
    if kwargs.get("vae") is not None and vae_path is not None:
        raise ValueError("Cannot pass both 'vae' and 'vae_path' to load_qwen_image_pipeline().")
    eff_parallel, eff_devices = resolve_pipeline_parallel_args(parallel, devices, gpu_devices)

    if pipeline_cls is not None:
        cls = pipeline_cls
    elif variant == "layered":
        cls = import_diffusers_class(
            "diffusers",
            "QwenImageLayeredPipeline",
            fallback_names=("QwenImageEditPipeline", "QwenImagePipeline"),
            repo_hint="https://github.com/QwenLM/Qwen-Image",
        )
    elif variant == "edit":
        cls = import_diffusers_class(
            "diffusers",
            "QwenImageEditPipeline",
            fallback_names=("QwenImageEditPlusPipeline", "QwenImagePipeline"),
            repo_hint="https://github.com/QwenLM/Qwen-Image",
        )
    else:
        cls = import_diffusers_class(
            "diffusers",
            "QwenImagePipeline",
            repo_hint="https://github.com/QwenLM/Qwen-Image",
        )

    transformer = kwargs.pop("transformer", None)
    if transformer is None:
        xfm_accel_kwargs = build_loader_xfm_accel_kwargs(
            vram_budget_mb=vram_budget_mb,
            step_cache_diff_beta=step_cache_diff_beta,
            step_cache=step_cache,
            block_cache=block_cache,
            sol_config=sol_config,
            quality_enhance=quality_enhance,
            include_defaults=True,
        )
        transformer = QuantFuncQwenImageTransformer2DModel.from_pretrained(
            transformer_path or model_id_or_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
            refs_speedup=refs_speedup,
            condition_select=condition_select,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
            parallel=eff_parallel,
            devices=eff_devices,
            license_path=license_path,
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
    if condition_keep_plan is not None and callable(getattr(transformer, "set_condition_keep_plan", None)):
        transformer.set_condition_keep_plan(condition_keep_plan)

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
    pipe = cls.from_pretrained(model_id_or_path, transformer=transformer, **pipe_kwargs)
    pipe = finalize_pipeline_load(
        pipe,
        attach_hooks=attach_hooks,
        offload=offload_mode,
        scheduler=scheduler,
    )
    pipe = attach_pipeline_face_refine(
        pipe,
        build_qwen_image_refine_backend,
        is_video=False,
        label="QwenImagePipeline",
    )
    if variant in ("edit", "layered"):
        pipe = attach_diffusers_edit_ref_pixels_wrapper(
            pipe,
            label="QwenImageEditPipeline",
        )
    return pipe


__all__ = [
    "QWEN_IMAGE_DEFAULT_GUIDANCE_SCALE",
    "QWEN_IMAGE_DEFAULT_SHIFT",
    "QWEN_IMAGE_DEFAULT_STEPS",
    "QuantFuncQwenImagePipeline",
    "build_qwen_image_refine_backend",
    "build_qwen_image_sigmas",
    "decode_qwen_image_latent",
    "encode_qwen_image_latent",
    "load_qwen_image_pipeline",
]
