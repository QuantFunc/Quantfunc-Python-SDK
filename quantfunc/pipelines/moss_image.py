"""MOSS-Image native pipeline, Flux2 VAE adapter, MOSS chat template, and edit formats."""

from __future__ import annotations

from quantfunc.core.tensor_bytes import tensor_cpu_bytes_view
import inspect
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.config import ParallelConfig
from quantfunc.core.session import StagedSchedule
from quantfunc.core.sol import SolConfig
from quantfunc.sampling.policy import is_stochastic_scheduler
from quantfunc.enhance import (
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    SdkRefineBackend,
)
from quantfunc.models.moss_image import (
    QuantFuncMOSSImageTransformer2DModel,
    _validate_ref_latents_method,
    _validate_rope_options,
)
from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline
from quantfunc.pipelines._common import (
    _TRANSFORMER_LOAD_KWARGS,
    _callable_accepts_kwarg,
    apply_loader_accel_options,
    apply_loader_cond_select_options,
    apply_loader_refine_options,
    build_loader_xfm_accel_kwargs,
    load_optional_vae,
    resolve_pipeline_parallel_args,
    apply_optional_face_refine,
    attach_pipeline_face_refine,
    finalize_pipeline_load,
    infer_module_device_dtype,
    invoke_pipeline_face_refine,
    make_2d_serial_refine_backend,
    normalize_anchor_latent_4d,
    normalize_pixels_to_neg1_1,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    validate_face_refine_args,
    validate_loader_accel_options,
    validate_loader_refine_options,
)
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    bypass_explicit_sigma_shift,
)
from quantfunc.sampling.sigmas import build_linear_sigmas

logger = logging.getLogger(__name__)

# Module-level MOSS-Image defaults (intentionally not promoted to quantfunc.__init__).
MOSS_IMAGE_DEFAULT_SHIFT: float = 5.0
MOSS_IMAGE_DEFAULT_STEPS: int = 20
MOSS_IMAGE_DEFAULT_GUIDANCE_SCALE: float = 3.0

MOSS_CHAT_TEMPLATE: str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"

# Edit LoRA layouts: (ref_latents_method, text_encoder_also_sees_vision_tokens)
MOSS_EDIT_FORMATS: dict[str, tuple[str, bool]] = {
    "ai-toolkit": ("index_timestep_zero_isolated", True),
    "ai-toolkit (kv_cache off)": ("index_timestep_zero", True),
    "Moss-Image-Edit": ("index_timestep_zero_text_start", False),
}

_VALID_MOSS_SCHEDULERS: tuple[str, ...] = ("res_multistep", "euler", "keep")
_VALID_OUTPUT_TYPES: tuple[str, ...] = ("pil", "pt", "latent", "np")
_FLUX2_PATCH_FACTOR: int = 2
_FLUX2_BN_DEFAULT_EPS: float = 1e-4

def build_moss_image_sigmas(
    num_steps: int = MOSS_IMAGE_DEFAULT_STEPS,
    shift: float = MOSS_IMAGE_DEFAULT_SHIFT,
) -> list[float]:
    """Build shifted FlowMatch sigmas for MOSS-Image (``num_steps + 1`` entries ending in ``0.0``)."""
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"MOSS-Image num_steps must be a positive int, got {num_steps!r}")
    if isinstance(shift, bool) or not isinstance(shift, int | float):
        raise ValueError(f"MOSS-Image shift must be a finite positive number, got {shift!r}")
    f_shift = float(shift)
    if not math.isfinite(f_shift) or f_shift <= 0.0:
        raise ValueError(f"MOSS-Image shift must be finite and > 0, got {shift!r}")
    return build_linear_sigmas(num_steps, shift=f_shift)


def resolve_moss_edit_format(edit_format: str) -> tuple[str, bool]:
    """Validate and return ``(ref_latents_method, use_vision_tokens)`` for a MOSS edit format."""
    if not isinstance(edit_format, str) or edit_format not in MOSS_EDIT_FORMATS:
        raise ValueError(
            f"Unsupported MOSS-Image edit_format {edit_format!r}; "
            f"expected one of {tuple(MOSS_EDIT_FORMATS)}"
        )
    return MOSS_EDIT_FORMATS[edit_format]


def _format_moss_prompt(prompt: str, *, vision_image_count: int = 0) -> str:
    stripped = prompt.strip()
    if stripped.startswith("<|im_start|>"):
        return stripped
    if vision_image_count > 0 and "<|image_pad|>" not in stripped:
        prefix = "".join(
            f"Picture {idx + 1}: <|vision_start|><|image_pad|><|vision_end|>"
            for idx in range(vision_image_count)
        )
        stripped = f"{prefix}{stripped}"
    return MOSS_CHAT_TEMPLATE.format(stripped)


def _patchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = (int(d) for d in latents.shape)
    if h % _FLUX2_PATCH_FACTOR != 0 or w % _FLUX2_PATCH_FACTOR != 0:
        raise ValueError(
            f"Flux2 2x2 patchify requires even spatial latent dimensions, got {(h, w)}"
        )
    x = latents.view(b, c, h // 2, 2, w // 2, 2)
    x = x.permute(0, 1, 3, 5, 2, 4)
    return x.reshape(b, c * 4, h // 2, w // 2)


def _unpatchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c4, h, w = (int(d) for d in latents.shape)
    if c4 % 4 != 0:
        raise ValueError(f"Flux2 2x2 unpatchify requires channels divisible by 4, got {c4}")
    c = c4 // 4
    x = latents.reshape(b, c, 2, 2, h, w)
    x = x.permute(0, 1, 4, 2, 5, 3)
    return x.reshape(b, c, h * 2, w * 2)


def _vae_bn_stats(vae: Any) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    bn = getattr(vae, "bn", None)
    if bn is None:
        return None
    rm = getattr(bn, "running_mean", None)
    rv = getattr(bn, "running_var", None)
    if rm is None or rv is None:
        return None
    if not torch.is_tensor(rm):
        rm = torch.as_tensor(rm, dtype=torch.float32)
    if not torch.is_tensor(rv):
        rv = torch.as_tensor(rv, dtype=torch.float32)
    cfg = getattr(vae, "config", None)
    raw_eps = getattr(cfg, "batch_norm_eps", None) if cfg is not None else None
    if raw_eps is None:
        raw_eps = getattr(bn, "eps", None)
    if raw_eps is None:
        raw_eps = getattr(vae, "bn_eps", _FLUX2_BN_DEFAULT_EPS)
    return rm, rv, float(raw_eps)


def _vae_base_latent_channels(vae: Any) -> int | None:
    cfg = getattr(vae, "config", None)
    if cfg is not None:
        ch = getattr(cfg, "latent_channels", None)
        if ch is not None and not isinstance(ch, bool):
            return int(ch)
    ch = getattr(vae, "latent_channels", None)
    if ch is not None and not isinstance(ch, bool):
        return int(ch)
    for mod in (getattr(vae, "post_quant_conv", None), getattr(getattr(vae, "decoder", None), "conv_in", None)):
        in_c = getattr(mod, "in_channels", None)
        if in_c is not None and not isinstance(in_c, bool):
            return int(in_c)
    return None


def _vae_scalar_factors(vae: Any) -> tuple[float, float]:
    cfg = getattr(vae, "config", None)
    raw_scale = getattr(cfg, "scaling_factor", None) if cfg is not None else None
    if raw_scale is None:
        raw_scale = getattr(vae, "scaling_factor", None)
    raw_shift = getattr(cfg, "shift_factor", None) if cfg is not None else None
    if raw_shift is None:
        raw_shift = getattr(vae, "shift_factor", None)
    scale = float(raw_scale) if raw_scale is not None else 1.0
    shift = float(raw_shift) if raw_shift is not None else 0.0
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError(f"MOSS-Image VAE scaling_factor must be finite and non-zero, got {raw_scale!r}")
    if not math.isfinite(shift):
        raise ValueError(f"MOSS-Image VAE shift_factor must be finite, got {raw_shift!r}")
    return scale, shift


def _extract_vae_encoded_tensor(encoded: Any) -> torch.Tensor:
    if hasattr(encoded, "latent_dist"):
        dist = encoded.latent_dist
        lat = dist.mode() if callable(getattr(dist, "mode", None)) else dist.sample()
    elif hasattr(encoded, "latents"):
        lat = encoded.latents
    elif isinstance(encoded, tuple):
        lat = encoded[0]
    else:
        lat = encoded
    if not torch.is_tensor(lat) or lat.ndim != 4:
        raise RuntimeError(f"MOSS-Image VAE encode() returned invalid 4D latent: {type(lat).__name__}")
    return lat


def _extract_vae_decoded_tensor(decoded: Any) -> torch.Tensor:
    if hasattr(decoded, "sample"):
        img = decoded.sample
    elif isinstance(decoded, tuple):
        img = decoded[0]
    else:
        img = decoded
    if not torch.is_tensor(img) or img.ndim != 4:
        raise RuntimeError(f"MOSS-Image VAE decode() returned invalid 4D image: {type(img).__name__}")
    return img


def _normalize_moss_ref_pixels_01(image: Any) -> torch.Tensor:
    """Normalize a PIL image, path, or 3D/4D RGB tensor into ``[1, 3, H, W]`` float32 in ``[0, 1]``."""
    if torch.is_tensor(image):
        was_uint8 = image.dtype == torch.uint8
        px = image.detach()
        if px.ndim == 3:
            px = px.unsqueeze(0)
        if px.ndim != 4:
            raise ValueError(f"MOSS-Image reference image tensor must be 3D or 4D, got {tuple(image.shape)}")
        if int(px.shape[1]) != 3 and int(px.shape[-1]) == 3:
            px = px.permute(0, 3, 1, 2)
        if int(px.shape[1]) != 3:
            raise ValueError(
                f"MOSS-Image reference image tensor must have 3 RGB channels, got {tuple(image.shape)}"
            )
        px = px.float()
        if was_uint8:
            px = px / 255.0
        elif px.numel() > 0:
            px_min = float(px.min().item())
            px_max = float(px.max().item())
            if px_min < 0.0:
                px = px * 0.5 + 0.5
            elif px_max > 1.0:
                px = px / 255.0
        return px.clamp(0.0, 1.0).contiguous()
    from quantfunc.pipelines.media import pil_to_tensor

    return pil_to_tensor(image, dtype=torch.float32, normalize="0_1")


def encode_moss_image_latent(
    pipe_or_vae: Any,
    image: Any,
    *,
    latent_channels: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    pixel_range: str = "auto",
) -> torch.Tensor:
    """Encode an image or tensor into a normalized 128-channel 16x MOSS-Image latent."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise RuntimeError("MOSS-Image image encoding requires a loaded VAE with encode().")

    if torch.is_tensor(image):
        img = image
        if img.ndim == 3:
            img = img.unsqueeze(0)
        if img.ndim != 4:
            raise ValueError(f"MOSS-Image reference image tensor must be 3D or 4D, got {tuple(image.shape)}")
        if int(img.shape[1]) != 3 and int(img.shape[-1]) == 3:
            img = img.permute(0, 3, 1, 2).contiguous()
        img = normalize_pixels_to_neg1_1(img, pixel_range=pixel_range)
    else:
        from quantfunc.pipelines.media import pil_to_tensor

        img = pil_to_tensor(image, dtype=torch.float32, normalize="neg1_pos1")

    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    to_kw: dict[str, Any] = {}
    if vae_dev is not None:
        to_kw["device"] = vae_dev
    if vae_dtype is not None:
        to_kw["dtype"] = vae_dtype
    if to_kw:
        img = img.to(**to_kw)

    with torch.no_grad():
        lat = _extract_vae_encoded_tensor(vae.encode(img))
        bn_stats = _vae_bn_stats(vae)
        if bn_stats is not None:
            rm, rv, eps = bn_stats
            bn_ch = int(rm.numel())
            if int(lat.shape[1]) * 4 == bn_ch:
                lat = _patchify_flux2_latents(lat)
            if int(lat.shape[1]) != bn_ch:
                raise ValueError(
                    f"Flux2 VAE bn channels ({bn_ch}) incompatible with encoded latent {tuple(lat.shape)}"
                )
            mean = rm.view(1, bn_ch, 1, 1).to(device=lat.device, dtype=lat.dtype)
            std = torch.sqrt(rv.view(1, bn_ch, 1, 1).to(device=lat.device, dtype=lat.dtype) + eps)
            lat = (lat - mean) / std
        else:
            if latent_channels is not None and int(lat.shape[1]) * 4 == int(latent_channels):
                lat = _patchify_flux2_latents(lat)
            scale, shift = _vae_scalar_factors(vae)
            lat = (lat - shift) * scale

    target_kw: dict[str, Any] = {}
    if device is not None:
        target_kw["device"] = torch.device(device)
    if dtype is not None:
        target_kw["dtype"] = dtype
    return lat.to(**target_kw) if target_kw else lat


def decode_moss_image_latent(pipe_or_vae: Any, latents: torch.Tensor) -> torch.Tensor:
    """Decode normalized 128-channel MOSS-Image latents via Flux2 ``bn`` or scalar scaling VAE."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "decode", None)):
        raise RuntimeError("MOSS-Image image decoding requires a loaded VAE with decode().")

    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    z = latents
    to_kw: dict[str, Any] = {}
    if vae_dev is not None:
        to_kw["device"] = vae_dev
    if vae_dtype is not None:
        to_kw["dtype"] = vae_dtype
    if to_kw:
        z = z.to(**to_kw)

    with torch.no_grad():
        bn_stats = _vae_bn_stats(vae)
        base_ch = _vae_base_latent_channels(vae)
        if bn_stats is not None:
            rm, rv, eps = bn_stats
            bn_ch = int(rm.numel())
            if int(z.shape[1]) != bn_ch:
                raise ValueError(
                    f"Flux2 VAE bn channels ({bn_ch}) mismatch latent shape {tuple(z.shape)}"
                )
            mean = rm.view(1, bn_ch, 1, 1).to(device=z.device, dtype=z.dtype)
            std = torch.sqrt(rv.view(1, bn_ch, 1, 1).to(device=z.device, dtype=z.dtype) + eps)
            z = z * std + mean
            if base_ch is None or base_ch * 4 == int(z.shape[1]):
                z = _unpatchify_flux2_latents(z)
        else:
            scale, shift = _vae_scalar_factors(vae)
            z = (z / scale) + shift
            if base_ch is not None and base_ch * 4 == int(z.shape[1]):
                z = _unpatchify_flux2_latents(z)

        return _extract_vae_decoded_tensor(vae.decode(z))


def _tensor_to_pil_list(images: torch.Tensor) -> list[Any]:
    from PIL import Image

    out: list[Any] = []
    cpu_imgs = images.detach().clamp(0.0, 1.0).mul(255.0).round().to(dtype=torch.uint8, device="cpu")
    for idx in range(int(cpu_imgs.shape[0])):
        hwc = cpu_imgs[idx].permute(1, 2, 0).contiguous()
        h, w, c = (int(d) for d in hwc.shape)
        if c == 1:
            hwc = hwc.expand(h, w, 3).contiguous()
        elif c != 3:
            raise ValueError(f"Expected 1 or 3 image channels for PIL output, got {c}")
        raw = tensor_cpu_bytes_view(hwc)
        out.append(Image.frombytes("RGB", (w, h), raw))
    return out


class QuantFuncMOSSImagePipeline(BaseQuantFuncPipeline):
    """Native MOSS-Image T2I & edit pipeline backed by ``QuantFuncMOSSImageTransformer2DModel``."""

    def __init__(
        self,
        *,
        transformer: QuantFuncMOSSImageTransformer2DModel,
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
                shift=MOSS_IMAGE_DEFAULT_SHIFT,
                sampler_mode="res_multistep",
            )
        )

    @property
    def components(self) -> dict[str, Any]:
        return {
            "transformer": self.transformer,
            "vae": self.vae,
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "scheduler": self.scheduler,
        }

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncMOSSImagePipeline:
        self.transformer.to(*args, **kwargs)
        for comp in (self.vae, self.text_encoder):
            if comp is not None and callable(getattr(comp, "to", None)):
                comp.to(*args, **kwargs)
        return self

    def _encode_single_prompt(
        self,
        prompt: str | Sequence[str],
        *,
        vision_images: Sequence[Any] | None = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.tokenizer is None or self.text_encoder is None:
            raise RuntimeError(
                "MOSS-Image prompt encoding requires loaded `tokenizer` and `text_encoder`, "
                "or pass precomputed `prompt_embeds` / `negative_prompt_embeds`."
            )

        texts = [prompt] if isinstance(prompt, str) else list(prompt)
        if not texts or any(not isinstance(t, str) for t in texts):
            raise ValueError(f"MOSS-Image prompt must be str or Sequence[str], got {prompt!r}")

        tok_fn = self.tokenizer
        tok_sig: inspect.Signature | None = None
        try:
            tok_sig = inspect.signature(tok_fn)
        except (TypeError, ValueError):
            tok_sig = None

        use_vision = bool(
            vision_images
            and tok_sig is not None
            and ("images" in tok_sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in tok_sig.parameters.values()))
        )
        formatted = [
            _format_moss_prompt(t, vision_image_count=(len(vision_images) if use_vision and vision_images else 0))
            for t in texts
        ]
        tok_input: str | list[str] = formatted[0] if len(formatted) == 1 else formatted
        tok_kwargs: dict[str, Any] = {}
        if tok_sig is not None:
            params = tok_sig.parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if "return_tensors" in params or has_varkw:
                tok_kwargs["return_tensors"] = "pt"
            if len(formatted) > 1 and ("padding" in params or has_varkw):
                tok_kwargs["padding"] = True
            if use_vision and vision_images:
                tok_kwargs["images"] = list(vision_images)
        else:
            tok_kwargs["return_tensors"] = "pt"

        try:
            tokens = tok_fn(tok_input, **tok_kwargs)
        except TypeError:
            tokens = tok_fn(tok_input)

        te_dev, _ = infer_module_device_dtype(self.text_encoder)
        if isinstance(tokens, Mapping):
            te_inputs = {
                k: (v.to(te_dev) if torch.is_tensor(v) and te_dev is not None else v)
                for k, v in tokens.items()
            }
        elif torch.is_tensor(tokens):
            te_inputs = {"input_ids": tokens.to(te_dev) if te_dev is not None else tokens}
        else:
            raise RuntimeError(f"Unsupported MOSS-Image tokenizer output type: {type(tokens).__name__}")

        te_target = getattr(self.text_encoder, "forward", self.text_encoder)
        try:
            te_sig = inspect.signature(te_target)
            te_params = te_sig.parameters
            te_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in te_params.values())
        except (TypeError, ValueError):
            te_params = {}
            te_has_varkw = True

        call_inputs = dict(te_inputs)
        if "output_hidden_states" in te_params or te_has_varkw:
            call_inputs["output_hidden_states"] = True

        with torch.no_grad():
            try:
                enc_out = self.text_encoder(**call_inputs)
            except TypeError:
                enc_out = self.text_encoder(**te_inputs)

        if hasattr(enc_out, "hidden_states") and enc_out.hidden_states:
            embeds = enc_out.hidden_states[-1]
        elif hasattr(enc_out, "last_hidden_state"):
            embeds = enc_out.last_hidden_state
        elif isinstance(enc_out, tuple):
            embeds = enc_out[0]
        else:
            embeds = enc_out

        if not torch.is_tensor(embeds):
            raise RuntimeError(f"MOSS-Image text_encoder returned non-tensor output: {type(embeds).__name__}")
        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(0)
        if embeds.shape[0] == 1 and isinstance(te_inputs, Mapping):
            mask = te_inputs.get("attention_mask")
            if torch.is_tensor(mask) and mask.ndim == 2:
                kept = int(mask[0].bool().sum().item())
                if 1 <= kept < int(embeds.shape[1]) and bool(mask[0, :kept].bool().all().item()):
                    embeds = embeds[:, :kept, :]
        return embeds.to(device=device, dtype=dtype)

    def _prepare_scheduler(self, sigmas: list[float], device: torch.device) -> Any:
        sched = self.scheduler
        num_steps = len(sigmas) - 1
        set_fn = getattr(sched, "set_timesteps", None)
        if not callable(set_fn):
            raise RuntimeError("MOSS-Image pipeline scheduler missing set_timesteps().")

        is_res_multistep = isinstance(sched, FlowMatchResMultistepScheduler)
        with bypass_explicit_sigma_shift(sched):
            try:
                sig = inspect.signature(set_fn)
                params = sig.parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            except (TypeError, ValueError):
                params = {}
                has_varkw = True

            kw: dict[str, Any] = {}
            if "device" in params or has_varkw:
                kw["device"] = device
            if "sigmas" in params or has_varkw:
                # Some non-QuantFunc schedulers reject trailing 0.0 unless using FlowMatchResMultistepScheduler.
                kw["sigmas"] = sigmas if is_res_multistep else sigmas[:-1]
            set_fn(num_steps, **kw)
        return sched

    def __call__(
        self,
        prompt: str | Sequence[str] | None = None,
        *,
        negative_prompt: str | Sequence[str] | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = MOSS_IMAGE_DEFAULT_STEPS,
        guidance_scale: float = MOSS_IMAGE_DEFAULT_GUIDANCE_SCALE,
        sigmas: Sequence[float] | None = None,
        shift: float = MOSS_IMAGE_DEFAULT_SHIFT,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | Sequence[torch.Generator] | None = None,
        rope_options: Mapping[str, float] | None = None,
        context_attention_bias: torch.Tensor | None = None,
        negative_context_attention_bias: torch.Tensor | None = None,
        concat_latent_image: torch.Tensor | None = None,
        control_latents: torch.Tensor | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        image: Any | None = None,
        ref_pixels: Sequence[Any] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        ref_latents_method: str | None = None,
        edit_format: str | None = None,
        output_type: str = "pil",
        return_dict: bool = True,
        callback_on_step_end: Callable[..., Any] | None = None,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
        refine_steps: int | None = None,
        refine_step_pct: float | None = None,
        refine_step_anchor: str | None = None,
    ) -> Any:
        # Eager validation before allocating or running native sessions.
        validated_call_refine = validate_loader_refine_options(
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )
        if not isinstance(output_type, str) or output_type not in _VALID_OUTPUT_TYPES:
            raise ValueError(
                f"Unsupported MOSS-Image output_type {output_type!r}; expected one of {_VALID_OUTPUT_TYPES}"
            )
        _, active_refine_cfg = validate_face_refine_args(
            face_refine,
            region_track,
            output_type=output_type,
            label="QuantFuncMOSSImagePipeline",
        )
        for dim_name, dim_val in (("width", width), ("height", height)):
            if isinstance(dim_val, bool) or not isinstance(dim_val, int) or dim_val <= 0:
                raise ValueError(f"MOSS-Image {dim_name} must be a positive int, got {dim_val!r}")
        scale = self.transformer._spatial_scale()
        if (width % scale) != 0 or (height % scale) != 0:
            raise ValueError(
                f"MOSS-Image width/height {(width, height)} must be multiples of spatial scale {scale}"
            )
        if isinstance(guidance_scale, bool) or not isinstance(guidance_scale, int | float):
            raise ValueError(f"MOSS-Image guidance_scale must be finite number, got {guidance_scale!r}")
        cfg_scale = float(guidance_scale)
        if not math.isfinite(cfg_scale) or cfg_scale < 0.0:
            raise ValueError(f"MOSS-Image guidance_scale must be finite >= 0, got {guidance_scale!r}")

        if rope_options is not None:
            _validate_rope_options(rope_options)
        if ref_latents_method is not None:
            _validate_ref_latents_method(ref_latents_method)

        fmt_vision = False
        fmt_method: str | None = None
        if edit_format is not None:
            fmt_method, fmt_vision = resolve_moss_edit_format(edit_format)
        eff_ref_method = ref_latents_method if ref_latents_method is not None else fmt_method

        if image is not None and ref_latents is not None:
            raise ValueError("Specify at most one of `image` or `ref_latents`, not both")
        if concat_latent_image is not None and control_latents is not None:
            raise ValueError("Specify at most one of `concat_latent_image` or `control_latents`, not both")

        if sigmas is not None:
            if isinstance(sigmas, str | bytes | bytearray) or not isinstance(sigmas, Sequence):
                raise ValueError(f"MOSS-Image sigmas must be a Sequence[float], got {type(sigmas).__name__}")
            eff_sigmas: list[float] = []
            for idx, item in enumerate(sigmas):
                if isinstance(item, bool) or not isinstance(item, int | float):
                    raise ValueError(f"MOSS-Image sigmas[{idx}] must be numeric, got {item!r}")
                fval = float(item)
                if not math.isfinite(fval) or fval < 0.0:
                    raise ValueError(f"MOSS-Image sigmas[{idx}] must be finite >= 0.0, got {item!r}")
                if eff_sigmas and fval > eff_sigmas[-1]:
                    raise ValueError(
                        f"MOSS-Image explicit sigmas must be monotonically non-increasing: {sigmas!r}"
                    )
                eff_sigmas.append(fval)
            if len(eff_sigmas) < 2 or eff_sigmas[-1] != 0.0 or eff_sigmas[0] <= 0.0:
                raise ValueError("MOSS-Image explicit sigmas must have >= 2 positive-start entries ending with 0.0")
        else:
            eff_sigmas = build_moss_image_sigmas(num_inference_steps, shift=shift)

        if prompt is None and prompt_embeds is None:
            raise ValueError("MOSS-Image pipeline requires `prompt` or `prompt_embeds`")

        prev_refine: tuple[int | None, float | None, str | None] | None = None
        if validated_call_refine:
            state_fn = getattr(self.transformer, "_snapshot_refine_state", None)
            if callable(state_fn):
                prev_refine = state_fn()
            else:
                snap_fn = getattr(self.transformer, "_snapshot_refine_options", None)
                if callable(snap_fn):
                    prev_pct, prev_anchor = snap_fn()
                else:
                    prev_pct = getattr(
                        self.transformer, "refine_step_pct", getattr(self.transformer, "_refine_step_pct", None)
                    )
                    prev_anchor = getattr(
                        self.transformer,
                        "refine_step_anchor",
                        getattr(self.transformer, "_refine_step_anchor", None),
                    )
                prev_steps = getattr(self.transformer, "refine_steps", getattr(self.transformer, "_refine_steps", None))
                prev_refine = (prev_steps, prev_pct, prev_anchor)
            apply_loader_refine_options(
                self.transformer,
                refine_steps=refine_steps,
                refine_step_pct=refine_step_pct,
                refine_step_anchor=refine_step_anchor,
            )

        try:
            t_dtype = getattr(self.transformer, "dtype", torch.float32)
            if not isinstance(t_dtype, torch.dtype) or not t_dtype.is_floating_point:
                t_dtype = torch.float32

            exec_dev = resolve_pipeline_execution_device(
                self.transformer,
                latents=latents,
                prompt_embeds=prompt_embeds,
            )
            exec_dtype = t_dtype

            # Normalize / encode reference images when supplied.
            image_list: list[Any] = []
            if image is not None:
                if (
                    isinstance(image, Sequence)
                    and not isinstance(image, str | bytes | bytearray)
                ):
                    image_list = list(image)
                else:
                    image_list = [image]

            if prompt_embeds is not None:
                pos_embeds = prompt_embeds.unsqueeze(0) if prompt_embeds.ndim == 2 else prompt_embeds
                pos_embeds = pos_embeds.to(device=exec_dev, dtype=exec_dtype)
            else:
                assert prompt is not None
                pos_embeds = self._encode_single_prompt(
                    prompt,
                    vision_images=(image_list if fmt_vision else None),
                    device=exec_dev,
                    dtype=exec_dtype,
                )

            batch = int(pos_embeds.shape[0])
            do_cfg = cfg_scale > 1.0
            neg_embeds: torch.Tensor | None = None
            if do_cfg:
                if negative_prompt_embeds is not None:
                    neg_embeds = (
                        negative_prompt_embeds.unsqueeze(0)
                        if negative_prompt_embeds.ndim == 2
                        else negative_prompt_embeds
                    ).to(device=exec_dev, dtype=exec_dtype)
                else:
                    neg_txt = negative_prompt if negative_prompt is not None else ""
                    neg_embeds = self._encode_single_prompt(
                        neg_txt,
                        vision_images=(image_list if fmt_vision else None),
                        device=exec_dev,
                        dtype=exec_dtype,
                    )

            lat_h = height // scale
            lat_w = width // scale
            latent_ch = self.transformer.latent_channels
            if latents is None:
                noise_shape = (batch, latent_ch, lat_h, lat_w)
                gen = generator[0] if isinstance(generator, Sequence) else generator
                gen_dev = gen.device if isinstance(gen, torch.Generator) else exec_dev
                sample_latents = torch.randn(noise_shape, generator=gen, device=gen_dev, dtype=torch.float32).to(
                    device=exec_dev, dtype=torch.float32
                )
            else:
                if not torch.is_tensor(latents) or latents.ndim != 4:
                    raise ValueError(f"MOSS-Image latents must be 4D [B, C, H, W], got {type(latents).__name__}")
                if not latents.is_floating_point():
                    raise ValueError(f"MOSS-Image latents must be floating-point, got {latents.dtype}")
                sample_latents = latents.to(device=exec_dev, dtype=torch.float32)

            eff_refs: list[torch.Tensor] | None = None
            if ref_latents is not None:
                eff_refs = [ref_latents] if torch.is_tensor(ref_latents) else list(ref_latents)
            elif image_list:
                eff_refs = [
                    encode_moss_image_latent(
                        self.vae,
                        im,
                        latent_channels=latent_ch,
                        device=exec_dev,
                        dtype=exec_dtype,
                    )
                    for im in image_list
                ]

            eff_ref_pixels: Sequence[Any] | None = ref_pixels
            if eff_ref_pixels is None and image_list:
                res_fn = getattr(self.transformer, "_resolve_effective_condition_select", None)
                eff_cs: ConditionSelectConfig | None
                if callable(res_fn):
                    eff_cs, _ = res_fn(condition_select)
                elif condition_select is not None:
                    eff_cs = (
                        ConditionSelectConfig.from_dict(condition_select)
                        if isinstance(condition_select, Mapping)
                        else condition_select
                    )
                else:
                    eff_cs_fn = getattr(self.transformer, "effective_condition_select", None)
                    eff_cs = (
                        eff_cs_fn()
                        if callable(eff_cs_fn)
                        else getattr(self.transformer, "condition_select", None)
                    )
                if eff_cs is not None and bool(eff_cs.enabled):
                    eff_ref_pixels = [_normalize_moss_ref_pixels_01(im) for im in image_list]

            cond_select_kw: dict[str, Any] = {}
            if eff_ref_pixels is not None:
                cond_select_kw["ref_pixels"] = eff_ref_pixels
            if ref_keep_masks is not None:
                cond_select_kw["ref_keep_masks"] = ref_keep_masks
            if condition_keep_plan is not None:
                cond_select_kw["condition_keep_plan"] = condition_keep_plan
            if condition_select is not None:
                cond_select_kw["condition_select"] = condition_select

            ctrl_lat = concat_latent_image if concat_latent_image is not None else control_latents
            sched = self._prepare_scheduler(eff_sigmas, exec_dev)
            timesteps = getattr(sched, "timesteps", None)
            if callable(getattr(self.transformer, "set_bound_scheduler", None)):
                self.transformer.set_bound_scheduler(sched)
            if (
                getattr(self.transformer, "_staged_schedule", None) is None
                and getattr(getattr(self.transformer, "_session_tracker", None), "explicit_session", None) is None
                and callable(getattr(self.transformer, "set_staged_schedule", None))
            ):
                is_stoch, stoch_reason = is_stochastic_scheduler(sched)
                self.transformer.set_staged_schedule(
                    StagedSchedule(
                        sigmas=tuple(eff_sigmas),
                        num_steps=len(eff_sigmas) - 1,
                        guidance_scale=cfg_scale,
                        do_cfg=do_cfg,
                        is_stochastic_sampler=is_stoch,
                        stochastic_reason=stoch_reason,
                    )
                )

            with torch.no_grad():
                for step_idx in range(len(eff_sigmas) - 1):
                    sigma_val = float(eff_sigmas[step_idx])
                    t_sched = timesteps[step_idx] if timesteps is not None else torch.tensor(
                        sigma_val, device=exec_dev, dtype=torch.float32
                    )
                    t_model = (
                        t_sched
                        if torch.is_tensor(t_sched)
                        else torch.tensor(float(t_sched), device=exec_dev, dtype=torch.float32)
                    )
                    if batch > 1 and t_model.numel() == 1:
                        t_model = t_model.reshape(1).expand(batch)

                    model_latents = sample_latents.to(dtype=exec_dtype)
                    if do_cfg and neg_embeds is not None:
                        with self.transformer.cache_context("cond"):
                            pred_cond = self.transformer(
                                model_latents,
                                encoder_hidden_states=pos_embeds,
                                timestep=t_model,
                                rope_options=rope_options,
                                context_attention_bias=context_attention_bias,
                                concat_latent_image=ctrl_lat,
                                ref_latents=eff_refs,
                                ref_latents_method=eff_ref_method,
                                return_dict=False,
                                **cond_select_kw,
                            )[0]
                        with self.transformer.cache_context("uncond"):
                            pred_uncond = self.transformer(
                                model_latents,
                                encoder_hidden_states=neg_embeds,
                                timestep=t_model,
                                rope_options=rope_options,
                                context_attention_bias=negative_context_attention_bias,
                                concat_latent_image=ctrl_lat,
                                ref_latents=eff_refs,
                                ref_latents_method=eff_ref_method,
                                return_dict=False,
                                **cond_select_kw,
                            )[0]
                        pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
                    else:
                        pred = self.transformer(
                            model_latents,
                            encoder_hidden_states=pos_embeds,
                            timestep=t_model,
                            rope_options=rope_options,
                            context_attention_bias=context_attention_bias,
                            concat_latent_image=ctrl_lat,
                            ref_latents=eff_refs,
                            ref_latents_method=eff_ref_method,
                            return_dict=False,
                            **cond_select_kw,
                        )[0]

                    sample_latents = sched.step(pred.float(), t_sched, sample_latents, return_dict=False)[0]
                    if callback_on_step_end is not None:
                        callback_on_step_end(self, step_idx, t_sched, {"latents": sample_latents})

            if output_type == "latent":
                output_images: Any = sample_latents
            else:
                decoded = decode_moss_image_latent(self.vae, sample_latents)
                if output_type == "pt":
                    output_images = (decoded * 0.5 + 0.5).clamp(0.0, 1.0)
                elif output_type == "np":
                    norm = (decoded * 0.5 + 0.5).clamp(0.0, 1.0)
                    output_images = norm.permute(0, 2, 3, 1).detach().cpu().float().numpy()
                else:
                    output_images = _tensor_to_pil_list(decoded * 0.5 + 0.5)

                if active_refine_cfg is not None:
                    output_images = apply_optional_face_refine(
                        output_images,
                        face_refine=face_refine,
                        region_track=region_track,
                        ref_images=ref_images,
                        backend_factory=lambda: self._build_refine_backend(
                            prompt_embeds=pos_embeds,
                            negative_prompt_embeds=neg_embeds,
                            context_attention_bias=context_attention_bias,
                            negative_context_attention_bias=negative_context_attention_bias,
                            shift=shift,
                        ),
                        lib=getattr(self, "_enhance_lib", None),
                        is_video=False,
                        label="QuantFuncMOSSImagePipeline",
                    )

            if return_dict:
                return SimpleNamespace(images=output_images)
            return (output_images,)
        finally:
            try:
                self.transformer.reset_request_state()
            finally:
                if prev_refine is not None:
                    set_fn = self.transformer.set_refine_options
                    if _callable_accepts_kwarg(set_fn, "refine_steps"):
                        set_fn(
                            refine_steps=prev_refine[0],
                            refine_step_pct=prev_refine[1],
                            refine_step_anchor=prev_refine[2],
                        )
                    else:
                        set_fn(
                            refine_step_pct=prev_refine[1],
                            refine_step_anchor=prev_refine[2],
                        )

    def _build_refine_backend(
        self,
        *,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        context_attention_bias: torch.Tensor | None = None,
        negative_context_attention_bias: torch.Tensor | None = None,
        shift: float = MOSS_IMAGE_DEFAULT_SHIFT,
        **extra: Any,
    ) -> SdkRefineBackend:
        return build_moss_image_refine_backend(
            self,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            context_attention_bias=context_attention_bias,
            negative_context_attention_bias=negative_context_attention_bias,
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
            label="QuantFuncMOSSImagePipeline",
            **backend_kwargs,
        )

    generate = __call__


def build_moss_image_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    context_attention_bias: torch.Tensor | None = None,
    negative_context_attention_bias: torch.Tensor | None = None,
    shift: float = MOSS_IMAGE_DEFAULT_SHIFT,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a strict ``B=1`` MOSS-Image ``SdkRefineBackend`` (injects crop ``concat_latent_image`` on edit weights)."""
    xfm = getattr(pipe, "transformer", None)
    vae = getattr(pipe, "vae", None)
    if xfm is None or vae is None:
        raise ValueError("MOSS-Image refine backend requires pipe.transformer and pipe.vae.")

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

    scale = max(int(xfm._spatial_scale()) if callable(getattr(xfm, "_spatial_scale", None)) else 16, 16)
    dev = resolve_pipeline_execution_device(xfm, prompt_embeds=eff_prompt_embeds)
    act_dtype = xfm.dtype if getattr(xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    pos_ctx = eff_prompt_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
    neg_ctx = eff_neg_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_neg_embeds) else None
    accepts_ref_latents = _callable_accepts_kwarg(xfm, "ref_latents")

    def _encode(frame_01_bchw: torch.Tensor) -> torch.Tensor:
        return encode_moss_image_latent(vae, frame_01_bchw, device=dev, dtype=act_dtype, pixel_range="0_1")

    def _predict(
        x_cur: torch.Tensor,
        orig_lat: torch.Tensor,
        sigma: float,
        _idx: int,
        _total: int,
        cfg: float,
        *,
        anchor_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_val = torch.tensor([sigma], device=dev, dtype=torch.float32)
        lat_ch = int(getattr(xfm, "latent_channels", getattr(xfm, "_latent_channels_val", int(orig_lat.shape[1]))))
        in_ch = int(getattr(xfm, "in_channels", getattr(xfm, "_in_channels_val", lat_ch)))
        crop_concat: torch.Tensor | None = None
        if in_ch > lat_ch:
            extra_ch = in_ch - lat_ch
            if int(orig_lat.shape[1]) == extra_ch:
                crop_concat = orig_lat
            elif int(orig_lat.shape[1]) > extra_ch:
                crop_concat = orig_lat[:, :extra_ch]
            else:
                reps = (extra_ch + int(orig_lat.shape[1]) - 1) // int(orig_lat.shape[1])
                crop_concat = orig_lat.repeat(1, reps, 1, 1)[:, :extra_ch]
        # Explicit ref_latents=[] when anchor_latent is None overrides xfm._active_ref_latents (prevents cross-track bleed).
        ref_kw: dict[str, Any] = (
            {"ref_latents": normalize_anchor_latent_4d(anchor_latent)} if accepts_ref_latents else {}
        )
        if cfg > 1.0 and neg_ctx is not None:
            pos_v = xfm(
                x_cur,
                encoder_hidden_states=pos_ctx,
                timestep=t_val,
                context_attention_bias=context_attention_bias,
                concat_latent_image=crop_concat,
                return_dict=False,
                **ref_kw,
            )[0]
            neg_v = xfm(
                x_cur,
                encoder_hidden_states=neg_ctx,
                timestep=t_val,
                context_attention_bias=negative_context_attention_bias,
                concat_latent_image=crop_concat,
                return_dict=False,
                **ref_kw,
            )[0]
            return neg_v + cfg * (pos_v - neg_v)
        return xfm(
            x_cur,
            encoder_hidden_states=pos_ctx,
            timestep=t_val,
            context_attention_bias=context_attention_bias,
            concat_latent_image=crop_concat,
            return_dict=False,
            **ref_kw,
        )[0]

    def _decode(lat: torch.Tensor) -> torch.Tensor:
        return (decode_moss_image_latent(vae, lat) * 0.5 + 0.5).clamp(0.0, 1.0)

    return make_2d_serial_refine_backend(
        spatial_multiple=scale,
        encode_frame=_encode,
        predict_velocity=_predict,
        decode_frame=_decode,
        transformers=(xfm,),
        shift=shift,
        spatial_compression=scale,
    )


_build_refine_backend = build_moss_image_refine_backend


def _load_optional_vae(
    vae_path: str | os.PathLike[str] | None,
    *,
    torch_dtype: torch.dtype | None,
    parallel: Any = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    vram_budget_mb: int = 0,
) -> Any | None:
    return load_optional_vae(
        vae_path,
        torch_dtype=torch_dtype,
        prefer_flux2=True,
        label="MOSS-Image VAE",
        parallel=parallel,
        devices=devices,
        license_path=license_path,
        vram_budget_mb=vram_budget_mb,
    )


def _load_optional_text_components(
    model_id_or_path: str | os.PathLike[str] | None,
    *,
    text_encoder_path: str | os.PathLike[str] | None,
    torch_dtype: torch.dtype | None,
) -> tuple[Any | None, Any | None]:
    src: Path | None = None
    if text_encoder_path is not None:
        src = Path(os.path.expanduser(os.fspath(text_encoder_path)))
        if not src.exists():
            raise FileNotFoundError(f"MOSS-Image text_encoder path does not exist: {src}")
    elif model_id_or_path is not None:
        cand = Path(os.path.expanduser(os.fspath(model_id_or_path)))
        if cand.is_dir() and (cand / "text_encoder").is_dir():
            src = cand
    if src is None:
        return None, None

    import importlib

    transformers = importlib.import_module("transformers")
    kw: dict[str, Any] = {}
    if torch_dtype is not None:
        kw["torch_dtype"] = torch_dtype
    if (src / "text_encoder").is_dir() and (src / "tokenizer").is_dir():
        te = transformers.AutoModel.from_pretrained(str(src / "text_encoder"), **kw)
        tok = transformers.AutoTokenizer.from_pretrained(str(src / "tokenizer"))
        return te, tok
    if src.is_dir():
        te = transformers.AutoModel.from_pretrained(str(src), **kw)
        tok = transformers.AutoTokenizer.from_pretrained(str(src))
        return te, tok
    return None, None


def load_moss_image_pipeline(
    model_id_or_path: str | os.PathLike[str] | None = None,
    *,
    transformer_path: str | os.PathLike[str] | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    text_encoder_path: str | os.PathLike[str] | None = None,
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    quality_enhance: bool = False,
    block_cache: float = 0.0,
    step_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    scheduler: str | None = "res_multistep",
    shift: float = MOSS_IMAGE_DEFAULT_SHIFT,
    default_ref_latents_method: str | None = None,
    default_rope_options: Mapping[str, float] | None = None,
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    transformer: QuantFuncMOSSImageTransformer2DModel | None = None,
    vae: Any | None = None,
    text_encoder: Any | None = None,
    tokenizer: Any | None = None,
    pipeline_cls: Any | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    **kwargs: Any,
) -> Any:
    """Load a MOSS-Image pipeline backed by ``QuantFuncMOSSImageTransformer2DModel``."""
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_moss_image_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_moss_image_pipeline()",
    )
    if not isinstance(refs_speedup, bool):
        raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
    eff_scheduler = "keep" if scheduler is None else scheduler
    if not isinstance(eff_scheduler, str) or eff_scheduler not in _VALID_MOSS_SCHEDULERS:
        raise ValueError(
            f"Unsupported MOSS-Image scheduler {scheduler!r}; expected one of {_VALID_MOSS_SCHEDULERS}"
        )

    eff_parallel, eff_devices = resolve_pipeline_parallel_args(parallel, devices, gpu_devices)
    xfm_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in _TRANSFORMER_LOAD_KWARGS}
    xfm_kwargs.update(
        build_loader_xfm_accel_kwargs(
            vram_budget_mb=vram_budget_mb,
            step_cache_diff_beta=step_cache_diff_beta,
            step_cache=step_cache,
            block_cache=block_cache,
            sol_config=sol_config,
            quality_enhance=quality_enhance,
            include_defaults=True,
        )
    )
    if transformer is None:
        src_path = transformer_path or model_id_or_path
        if src_path is None:
            raise ValueError("load_moss_image_pipeline requires `model_id_or_path` or `transformer_path`")
        transformer = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
            src_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
            default_ref_latents_method=default_ref_latents_method,
            default_rope_options=default_rope_options,
            refs_speedup=refs_speedup,
            condition_select=condition_select,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
            parallel=eff_parallel,
            devices=eff_devices,
            gpu_devices=None,
            license_path=license_path,
            **xfm_kwargs,
        )
    else:
        if default_ref_latents_method is not None:
            transformer.set_ref_latents_method(default_ref_latents_method, persistent=True)
        if default_rope_options is not None:
            transformer.set_rope_options(default_rope_options, persistent=True)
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

    if pipeline_cls is not None:
        if hasattr(pipeline_cls, "from_pretrained") and model_id_or_path is not None:
            pipe_kw = dict(kwargs)
            if torch_dtype is not None:
                pipe_kw["torch_dtype"] = torch_dtype
            pipe = pipeline_cls.from_pretrained(model_id_or_path, transformer=transformer, **pipe_kw)
        else:
            pipe = pipeline_cls(
                transformer=transformer,
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                **kwargs,
            )
    else:
        if vae is None:
            if vae_path is not None:
                vae = _load_optional_vae(
                    vae_path,
                    torch_dtype=torch_dtype,
                    parallel=eff_parallel,
                    devices=eff_devices,
                    license_path=license_path,
                    vram_budget_mb=vram_budget_mb,
                )
            elif model_id_or_path is not None:
                cand_vae = Path(os.path.expanduser(os.fspath(model_id_or_path))) / "vae"
                if cand_vae.is_dir():
                    vae = _load_optional_vae(
                        cand_vae,
                        torch_dtype=torch_dtype,
                        parallel=eff_parallel,
                        devices=eff_devices,
                        license_path=license_path,
                        vram_budget_mb=vram_budget_mb,
                    )
        if text_encoder is None or tokenizer is None:
            auto_te, auto_tok = _load_optional_text_components(
                model_id_or_path,
                text_encoder_path=text_encoder_path,
                torch_dtype=torch_dtype,
            )
            if text_encoder is None:
                text_encoder = auto_te
            if tokenizer is None:
                tokenizer = auto_tok
        sched_obj = FlowMatchResMultistepScheduler(
            num_train_timesteps=1000,
            shift=float(shift),
            sampler_mode=("euler" if eff_scheduler == "euler" else "res_multistep"),
        )
        pipe = QuantFuncMOSSImagePipeline(
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=sched_obj,
        )

    pipe = finalize_pipeline_load(
        pipe,
        attach_hooks=attach_hooks,
        offload=offload_mode,
        scheduler=eff_scheduler,
    )
    if pipeline_cls is not None:
        pipe = attach_pipeline_face_refine(
            pipe,
            build_moss_image_refine_backend,
            is_video=False,
            label="MOSSImagePipeline",
        )
    return pipe


__all__ = [
    "MOSS_CHAT_TEMPLATE",
    "MOSS_EDIT_FORMATS",
    "MOSS_IMAGE_DEFAULT_GUIDANCE_SCALE",
    "MOSS_IMAGE_DEFAULT_SHIFT",
    "MOSS_IMAGE_DEFAULT_STEPS",
    "QuantFuncMOSSImagePipeline",
    "build_moss_image_sigmas",
    "decode_moss_image_latent",
    "encode_moss_image_latent",
    "load_moss_image_pipeline",
    "resolve_moss_edit_format",
]
