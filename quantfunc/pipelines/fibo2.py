"""FIBO 2.0 (Dev & Edit-Turbo) native pipeline, Flux2 VAE adapter, and Qwen3-VL-4B bundle utilities."""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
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
from quantfunc.models.fibo2 import (
    QuantFuncFibo2Transformer,
    _validate_fibo2_rope_options,
)
from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline
from quantfunc.pipelines._common import (
    _TRANSFORMER_LOAD_KWARGS,
    _callable_accepts_kwarg,
    apply_loader_accel_options,
    apply_loader_cond_select_options,
    apply_loader_refine_options,
    build_loader_xfm_accel_kwargs,
    resolve_pipeline_parallel_args,
    apply_optional_face_refine,
    attach_pipeline_face_refine,
    finalize_pipeline_load,
    infer_module_device_dtype,
    invoke_pipeline_face_refine,
    load_optional_text_components,
    load_optional_vae,
    make_2d_serial_refine_backend,
    normalize_anchor_latent_4d,
    normalize_pixels_to_neg1_1,
    patchify_flux2_latents,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    tensor_to_pil_list,
    unpatchify_flux2_latents,
    vae_bn_stats,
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

# Exact ComfyUI 0.47.0 ModelSamplingFlux(shift=1.15) time-shift exponent mu=1.15.
FIBO2_DEFAULT_MU: float = 1.15
FIBO2_DEFAULT_SHIFT: float = math.exp(FIBO2_DEFAULT_MU)
# Fraction of schedule where sigma crosses 0.9 under mu=1.15: exp(1.15) / (9 + exp(1.15)).
FIBO2_TEXT_IMAGES_START: float = FIBO2_DEFAULT_SHIFT / (9.0 + FIBO2_DEFAULT_SHIFT)
FIBO2_TEXT_RENDER_SWITCH_SIGMA: float = 0.9

FIBO2_DEV_DEFAULT_STEPS: int = 50
FIBO2_DEV_DEFAULT_GUIDANCE_SCALE: float = 5.0
FIBO2_EDIT_TURBO_DEFAULT_STEPS: int = 4
FIBO2_EDIT_TURBO_DEFAULT_GUIDANCE_SCALE: float = 1.0
FIBO2_VARIANTS: tuple[str, ...] = ("dev", "edit-turbo")

# Qwen3-VL-4B 15 hidden layers packed into six 7680-dim bundles (Perceiver + 5 injection blocks).
FIBO2_BUNDLE_LAYERS: tuple[tuple[int, int, int], ...] = (
    (9, 20, 31),
    (5, 16, 27),
    (7, 18, 29),
    (9, 20, 31),
    (11, 22, 33),
    (13, 24, 35),
)
FIBO2_TAP_LAYERS: tuple[int, ...] = tuple(
    sorted({layer for bundle in FIBO2_BUNDLE_LAYERS for layer in bundle})
)
FIBO2_BUNDLE_INDEX: tuple[int, ...] = tuple(
    FIBO2_TAP_LAYERS.index(layer) for bundle in FIBO2_BUNDLE_LAYERS for layer in bundle
)

FIBO2_VISION_MARKER: str = "<|vision_start|><|image_pad|><|vision_end|>"
FIBO2_CHAT_TEMPLATE: str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
FIBO2_NULL_CAPTION: str = FIBO2_CHAT_TEMPLATE.format(
    '{"short_description":"","objects":[],"background_setting":"","lighting":{},'
    '"aesthetics":{},"photographic_characteristics":{},"style_medium":"","context":"","artistic_style":""}'
)

_SCORES_KEYS: frozenset[str] = frozenset({"aesthetic_score", "preference_score"})
_VALID_FIBO2_SCHEDULERS: tuple[str, ...] = ("res_multistep", "euler", "keep")
_VALID_OUTPUT_TYPES: tuple[str, ...] = ("pil", "pt", "latent", "np")


def build_fibo2_sigmas(
    num_steps: int = FIBO2_DEV_DEFAULT_STEPS,
    mu: float = FIBO2_DEFAULT_MU,
) -> list[float]:
    """Build FIBO 2.0 FlowMatch sigmas matching ComfyUI ``ModelSamplingFlux(shift=mu)``.

    Strictly delegates to ``build_linear_sigmas(num_steps, shift=math.exp(mu))`` so
    ``sigma(t) = (exp(mu) * t) / (1 + (exp(mu) - 1) * t)`` with ``num_steps + 1`` entries
    ending in ``0.0``.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"FIBO 2.0 num_steps must be a positive int, got {num_steps!r}")
    if isinstance(mu, bool) or not isinstance(mu, int | float):
        raise ValueError(f"FIBO 2.0 mu must be a finite number, got {mu!r}")
    f_mu = float(mu)
    if not math.isfinite(f_mu):
        raise ValueError(f"FIBO 2.0 mu must be finite, got {mu!r}")
    try:
        shift = math.exp(f_mu)
    except OverflowError as exc:
        raise ValueError(f"FIBO 2.0 exp(mu) overflowed for mu={mu!r}") from exc
    if not math.isfinite(shift) or shift <= 0.0:
        raise ValueError(f"FIBO 2.0 exp(mu) must be finite and positive, got {shift!r}")
    return build_linear_sigmas(num_steps, shift=shift)


def fibo2_trained_size(aspect_ratio: float) -> tuple[int, int]:
    """Return FIBO 2.0 trained ``(width, height)`` near 1 MP (multiples of 16) for an aspect ratio."""
    if isinstance(aspect_ratio, bool) or not isinstance(aspect_ratio, int | float):
        raise ValueError(f"aspect_ratio must be a finite positive number, got {aspect_ratio!r}")
    ar = float(aspect_ratio)
    if not math.isfinite(ar) or ar <= 0.0:
        raise ValueError(f"aspect_ratio must be finite and > 0, got {aspect_ratio!r}")
    area = 1024 * 1024
    sizes = [
        (w, h)
        for w in range(64, 2 * area // 64, 16)
        for h in range(
            max(64, 16 * math.ceil(0.9 * area / w / 16)),
            16 * math.floor(1.1 * area / w / 16) + 1,
            16,
        )
    ]
    return min(
        sizes,
        key=lambda s: (
            round(1.0 - min(s[0] / s[1] / ar, ar * s[1] / s[0]), 9),
            abs(s[0] * s[1] - area),
            -s[0],
        ),
    )


def _is_empty_caption_value(val: Any) -> bool:
    if isinstance(val, float):
        return math.isnan(val)
    return val is None or (isinstance(val, str | dict | list) and not val)


def _clean_caption_value(val: Any) -> Any:
    if isinstance(val, dict):
        cleaned = {k: _clean_caption_value(v) for k, v in val.items()}
        return {k: v for k, v in cleaned.items() if not _is_empty_caption_value(v)}
    if isinstance(val, list):
        return [v for v in (_clean_caption_value(x) for x in val) if not _is_empty_caption_value(v)]
    return val


def parse_fibo2_prompt(prompt: str) -> tuple[Any, str | None]:
    """Parse a FIBO 2.0 plain-text or structured JSON prompt into ``(caption, edit_instruction)``."""
    try:
        caption = json.loads(prompt)
    except json.JSONDecodeError:
        return prompt, None
    if not isinstance(caption, dict):
        return prompt, None
    instruction = caption.pop("edit_instruction", None)
    if "structured_caption" in caption:
        caption = caption.pop("structured_caption")
        if not isinstance(caption, dict):
            return caption or None, instruction
    keys = set(caption)
    cleaned = _clean_caption_value(
        {
            key: (
                {k: v for k, v in value.items() if k not in _SCORES_KEYS}
                if isinstance(value, dict)
                else value
            )
            for key, value in caption.items()
            if key not in _SCORES_KEYS
        }
    )
    if keys == {"short_description", "text_render"}:
        cleaned = {
            "short_description": cleaned.get("short_description") or "",
            "text_render": cleaned.get("text_render") or [],
        }
    return cleaned or None, instruction


def has_fibo2_text_render(prompt: str) -> bool:
    """Return True when a JSON FIBO 2.0 caption contains non-empty ``text_render`` entries."""
    caption, _ = parse_fibo2_prompt(prompt)
    if not isinstance(caption, dict):
        return False
    entries = caption.get("text_render")
    if not isinstance(entries, list):
        return False
    return any(isinstance(e, dict) and isinstance(e.get("text"), str) and bool(e["text"]) for e in entries)


def format_fibo2_prompt(
    prompt: str,
    *,
    num_images: int = 0,
    text_images: bool = True,
) -> str:
    """Format a FIBO 2.0 prompt (plain text or structured JSON) into chat template text."""
    if prompt.strip() == "":
        return FIBO2_NULL_CAPTION
    if prompt.strip().startswith("<|im_start|>"):
        return prompt.strip()
    caption, instruction = parse_fibo2_prompt(prompt)
    if num_images > 0 and instruction is None:
        caption, instruction = None, prompt
    if isinstance(caption, dict):
        caption = json.loads(json.dumps(caption))
        entries = [
            e
            for e in (caption.get("text_render") or [])
            if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"]
        ]
        for entry in entries:
            entry["image_tokens"] = FIBO2_VISION_MARKER if text_images else ""
    if num_images > 0:
        edit: dict[str, Any] = (
            {"image": FIBO2_VISION_MARKER}
            if num_images == 1
            else {f"image_{k}": FIBO2_VISION_MARKER for k in range(1, num_images + 1)}
        )
        if caption:
            edit["structured_caption"] = caption
        edit["edit_instruction"] = instruction
        body = json.dumps(edit, separators=(",", ":"), ensure_ascii=False)
    elif not isinstance(caption, str):
        body = json.dumps(caption or {}, separators=(",", ":"), ensure_ascii=False)
    else:
        body = caption
    return FIBO2_CHAT_TEMPLATE.format(body)


def pack_fibo2_text_bundles(
    hidden_states: Mapping[int, torch.Tensor] | Sequence[torch.Tensor],
    *,
    dtype: torch.dtype = torch.bfloat16,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pack Qwen3-VL-4B 15 tapped layers (unit RMS) into six 7680-dim bundles ``[B, S, 46080]``."""
    tapped: list[torch.Tensor] = []
    if isinstance(hidden_states, Mapping):
        for layer_idx in FIBO2_TAP_LAYERS:
            if layer_idx not in hidden_states:
                raise ValueError(f"Missing Qwen3-VL-4B tap layer {layer_idx} in hidden_states mapping")
            tapped.append(hidden_states[layer_idx])
    elif isinstance(hidden_states, Sequence):
        if len(hidden_states) == len(FIBO2_TAP_LAYERS):
            tapped = list(hidden_states)
        elif len(hidden_states) > max(FIBO2_TAP_LAYERS):
            tapped = [hidden_states[layer_idx] for layer_idx in FIBO2_TAP_LAYERS]
        else:
            raise ValueError(
                f"Expected {len(FIBO2_TAP_LAYERS)} tapped layers or >{max(FIBO2_TAP_LAYERS)} "
                f"full hidden_states, got {len(hidden_states)}"
            )
    else:
        raise ValueError(f"hidden_states must be a Mapping or Sequence, got {type(hidden_states).__name__}")

    stacked = torch.stack(tapped, dim=1)  # [B, 15, S, H]
    rms = torch.rsqrt(stacked.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = (stacked.float() * rms).to(dtype=dtype)
    bundled = normed[:, list(FIBO2_BUNDLE_INDEX)]  # [B, 18, S, H]
    return bundled.permute(0, 2, 1, 3).flatten(2).contiguous()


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
        raise ValueError(f"FIBO 2.0 VAE scaling_factor must be finite and non-zero, got {raw_scale!r}")
    if not math.isfinite(shift):
        raise ValueError(f"FIBO 2.0 VAE shift_factor must be finite, got {raw_shift!r}")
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
        raise RuntimeError(f"FIBO 2.0 VAE encode() returned invalid 4D latent: {type(lat).__name__}")
    return lat


def _extract_vae_decoded_tensor(decoded: Any) -> torch.Tensor:
    if hasattr(decoded, "sample"):
        img = decoded.sample
    elif isinstance(decoded, tuple):
        img = decoded[0]
    else:
        img = decoded
    if not torch.is_tensor(img) or img.ndim != 4:
        raise RuntimeError(f"FIBO 2.0 VAE decode() returned invalid 4D image: {type(img).__name__}")
    return img


def _normalize_ref_pixels_01(image: Any) -> torch.Tensor:
    """Normalize a PIL image, path, or 3D/4D RGB tensor into ``[1, 3, H, W]`` float32 in ``[0, 1]``."""
    if torch.is_tensor(image):
        was_uint8 = image.dtype == torch.uint8
        px = image.detach()
        if px.ndim == 3:
            px = px.unsqueeze(0)
        if px.ndim != 4:
            raise ValueError(f"FIBO 2.0 reference image tensor must be 3D or 4D, got {tuple(image.shape)}")
        if int(px.shape[1]) != 3 and int(px.shape[-1]) == 3:
            px = px.permute(0, 3, 1, 2)
        if int(px.shape[1]) != 3:
            raise ValueError(
                f"FIBO 2.0 reference image tensor must have 3 RGB channels, got {tuple(image.shape)}"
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

    return pil_to_tensor(image, dtype=torch.float32, normalize="0_1").clamp(0.0, 1.0).contiguous()


def encode_fibo2_latent(
    pipe_or_vae: Any,
    image: Any,
    *,
    latent_channels: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    pixel_range: str = "auto",
) -> torch.Tensor:
    """Encode an RGB image into normalized 128-channel Flux2 latents for FIBO 2.0."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise RuntimeError("FIBO 2.0 image encoding requires a loaded VAE with encode().")
    if torch.is_tensor(image):
        img = image
        if img.ndim == 3:
            img = img.unsqueeze(0)
        if img.ndim != 4:
            raise ValueError(f"FIBO 2.0 reference image tensor must be 3D or 4D, got {tuple(image.shape)}")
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
        bn_stats = vae_bn_stats(vae)
        if bn_stats is not None:
            rm, rv, eps = bn_stats
            bn_ch = int(rm.numel())
            if int(lat.shape[1]) * 4 == bn_ch:
                lat = patchify_flux2_latents(lat)
            if int(lat.shape[1]) != bn_ch:
                raise ValueError(
                    f"Flux2 VAE bn channels ({bn_ch}) incompatible with encoded latent {tuple(lat.shape)}"
                )
            mean = rm.view(1, bn_ch, 1, 1).to(device=lat.device, dtype=lat.dtype)
            std = torch.sqrt(rv.view(1, bn_ch, 1, 1).to(device=lat.device, dtype=lat.dtype) + eps)
            lat = (lat - mean) / std
        else:
            if latent_channels is not None and int(lat.shape[1]) * 4 == int(latent_channels):
                lat = patchify_flux2_latents(lat)
            scale, shift = _vae_scalar_factors(vae)
            lat = (lat - shift) * scale

    target_kw: dict[str, Any] = {}
    if device is not None:
        target_kw["device"] = torch.device(device)
    if dtype is not None:
        target_kw["dtype"] = dtype
    return lat.to(**target_kw) if target_kw else lat


def decode_fibo2_latent(pipe_or_vae: Any, latents: torch.Tensor) -> torch.Tensor:
    """Decode normalized 128-channel FIBO 2.0 latents via Flux2 ``bn`` or scalar scaling VAE."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "decode", None)):
        raise RuntimeError("FIBO 2.0 image decoding requires a loaded VAE with decode().")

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
        bn_stats = vae_bn_stats(vae)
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
                z = unpatchify_flux2_latents(z)
        else:
            scale, shift = _vae_scalar_factors(vae)
            z = (z / scale) + shift
            if base_ch is not None and base_ch * 4 == int(z.shape[1]):
                z = unpatchify_flux2_latents(z)

        return _extract_vae_decoded_tensor(vae.decode(z))


def _build_cfg_pair_inputs(
    pos_embeds: torch.Tensor,
    neg_embeds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack a [1, S_pos, D] + [1, S_neg, D] CFG pair for B=2 dispatch (0 GPU->CPU syncs)."""
    s_pos = int(pos_embeds.shape[1])
    s_neg = int(neg_embeds.shape[1])
    if s_pos == s_neg:
        return torch.cat([pos_embeds, neg_embeds], dim=0).contiguous(), None
    s_max = max(s_pos, s_neg)
    ctx_dim = int(pos_embeds.shape[2])
    padded = torch.zeros((2, s_max, ctx_dim), dtype=pos_embeds.dtype, device=pos_embeds.device)
    padded[0, :s_pos].copy_(pos_embeds[0])
    padded[1, :s_neg].copy_(neg_embeds[0])
    # CPU bool mask avoids GPU->CPU sync inside transformer.forward() while passing exact [s_pos, s_neg].
    mask = torch.zeros((2, s_max), dtype=torch.bool, device="cpu")
    mask[0, :s_pos] = True
    mask[1, :s_neg] = True
    return padded, mask


class QuantFuncFibo2Pipeline(BaseQuantFuncPipeline):
    """Native FIBO 2.0 (Dev 50-step & Edit-Turbo 4-step) T2I & multi-ref editing pipeline."""

    def __init__(
        self,
        *,
        transformer: QuantFuncFibo2Transformer,
        vae: Any | None = None,
        text_encoder: Any | None = None,
        tokenizer: Any | None = None,
        scheduler: Any | None = None,
        variant: str = "dev",
        mu: float = FIBO2_DEFAULT_MU,
    ) -> None:
        if variant not in FIBO2_VARIANTS:
            raise ValueError(
                f"Unsupported FIBO 2.0 variant {variant!r}; expected one of {FIBO2_VARIANTS}"
            )
        self.transformer = transformer
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.variant = variant
        self.mu = float(mu)
        self.scheduler = (
            scheduler
            if scheduler is not None
            else FlowMatchResMultistepScheduler(
                num_train_timesteps=1000,
                shift=math.exp(self.mu),
            )
        )
        self.components: dict[str, Any] = {
            "transformer": self.transformer,
            "vae": self.vae,
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "scheduler": self.scheduler,
        }

    def _prepare_scheduler(self, sigmas: list[float], device: torch.device) -> Any:
        sched = self.scheduler
        set_sigmas = getattr(sched, "set_timesteps", None)
        if callable(set_sigmas):
            sig_params = inspect.signature(set_sigmas).parameters
            if "sigmas" in sig_params:
                kw: dict[str, Any] = {"sigmas": sigmas}
                if "device" in sig_params:
                    kw["device"] = device
                with bypass_explicit_sigma_shift(sched):
                    set_sigmas(**kw)
            else:
                set_sigmas(len(sigmas) - 1, device=device)
        return sched

    def _encode_single_prompt(
        self,
        prompt: str,
        *,
        num_images: int = 0,
        text_images: bool = True,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.text_encoder is None or self.tokenizer is None:
            raise RuntimeError(
                "FIBO 2.0 prompt encoding requires `text_encoder` and `tokenizer`, "
                "or pass pre-encoded `prompt_embeds`."
            )
        formatted = format_fibo2_prompt(prompt, num_images=num_images, text_images=text_images)
        tok_out = self.tokenizer(formatted, return_tensors="pt")
        input_ids = tok_out["input_ids"]
        attn_mask = tok_out.get("attention_mask")
        te_dev, _ = infer_module_device_dtype(self.text_encoder)
        if te_dev is not None:
            input_ids = input_ids.to(te_dev)
            if attn_mask is not None:
                attn_mask = attn_mask.to(te_dev)
        with torch.no_grad():
            te_out = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
            )
        hs = getattr(te_out, "hidden_states", None)
        if hs is None and isinstance(te_out, Mapping):
            hs = te_out.get("hidden_states")
        if hs is None:
            raise RuntimeError("FIBO 2.0 text_encoder must return `hidden_states` for 15-layer bundle packing.")
        return pack_fibo2_text_bundles(hs, dtype=dtype).to(device=device, dtype=dtype)

    def __call__(
        self,
        prompt: str | None = None,
        *,
        negative_prompt: str | None = None,
        prompt_embeds: torch.Tensor | None = None,
        text_render_prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        image: Any | Sequence[Any] | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        ref_pixels: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        mu: float | None = None,
        sigmas: Sequence[float] | None = None,
        text_render_switch_sigma: float = FIBO2_TEXT_RENDER_SWITCH_SIGMA,
        rope_options: Mapping[str, float] | None = None,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | Sequence[torch.Generator] | None = None,
        output_type: str = "pil",
        return_dict: bool = True,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
    ) -> Any:
        if output_type not in _VALID_OUTPUT_TYPES:
            raise ValueError(
                f"Unsupported FIBO 2.0 output_type {output_type!r}; expected one of {_VALID_OUTPUT_TYPES}"
            )
        _, active_refine_cfg = validate_face_refine_args(
            face_refine,
            region_track,
            output_type=output_type,
            label="QuantFuncFibo2Pipeline",
        )
        is_turbo = self.variant == "edit-turbo"
        eff_steps = (
            (FIBO2_EDIT_TURBO_DEFAULT_STEPS if is_turbo else FIBO2_DEV_DEFAULT_STEPS)
            if num_inference_steps is None
            else num_inference_steps
        )
        eff_cfg = (
            (FIBO2_EDIT_TURBO_DEFAULT_GUIDANCE_SCALE if is_turbo else FIBO2_DEV_DEFAULT_GUIDANCE_SCALE)
            if guidance_scale is None
            else guidance_scale
        )
        eff_mu = self.mu if mu is None else mu

        if isinstance(eff_cfg, bool) or not isinstance(eff_cfg, int | float):
            raise ValueError(f"guidance_scale must be a finite number, got {eff_cfg!r}")
        cfg_scale = float(eff_cfg)
        if not math.isfinite(cfg_scale) or cfg_scale < 0.0:
            raise ValueError(f"guidance_scale must be finite and >= 0, got {eff_cfg!r}")

        if isinstance(text_render_switch_sigma, bool) or not isinstance(
            text_render_switch_sigma, int | float
        ) or not math.isfinite(float(text_render_switch_sigma)):
            raise ValueError(
                f"text_render_switch_sigma must be finite, got {text_render_switch_sigma!r}"
            )
        switch_sigma = float(text_render_switch_sigma)

        if rope_options is not None:
            _validate_fibo2_rope_options(rope_options)

        scale = self.transformer._spatial_scale()
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0 or width % scale != 0:
            raise ValueError(f"FIBO 2.0 width must be a positive multiple of {scale}, got {width!r}")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0 or height % scale != 0:
            raise ValueError(f"FIBO 2.0 height must be a positive multiple of {scale}, got {height!r}")

        eff_sigmas = (
            [float(s) for s in sigmas]
            if sigmas is not None
            else build_fibo2_sigmas(int(eff_steps), mu=float(eff_mu))
        )
        if len(eff_sigmas) < 2:
            raise ValueError("FIBO 2.0 sigmas must contain at least 2 entries")

        image_list: list[Any] = []
        if image is not None:
            if isinstance(image, Sequence) and not isinstance(image, str | bytes | bytearray) and not torch.is_tensor(image):
                image_list = list(image)
            else:
                image_list = [image]

        exec_dev = resolve_pipeline_execution_device(
            self.transformer, latents=latents, prompt_embeds=prompt_embeds
        )
        t_dtype = getattr(self.transformer, "dtype", torch.float32)
        if not isinstance(t_dtype, torch.dtype) or not t_dtype.is_floating_point:
            t_dtype = torch.float32
        exec_dtype = (
            prompt_embeds.dtype
            if torch.is_tensor(prompt_embeds) and prompt_embeds.is_floating_point()
            else t_dtype
        )

        self.transformer.reset_request_state()
        try:
            is_stoch, stoch_reason = is_stochastic_scheduler(self.scheduler)
            if callable(getattr(self.transformer, "set_bound_scheduler", None)):
                self.transformer.set_bound_scheduler(self.scheduler)
            self.transformer.set_staged_schedule(
                StagedSchedule(
                    sigmas=tuple(eff_sigmas),
                    num_steps=len(eff_sigmas) - 1,
                    guidance_scale=cfg_scale,
                    do_cfg=cfg_scale > 1.0,
                    is_stochastic_sampler=is_stoch,
                    stochastic_reason=stoch_reason,
                )
            )
            self.transformer.set_sol_sigmas(eff_sigmas)
            pos_embeds: torch.Tensor
            pos_text_render_embeds: torch.Tensor | None = None

            if prompt_embeds is not None:
                pos_embeds = (
                    prompt_embeds.unsqueeze(0) if prompt_embeds.ndim == 2 else prompt_embeds
                ).to(device=exec_dev, dtype=exec_dtype)
                if text_render_prompt_embeds is not None:
                    pos_text_render_embeds = (
                        text_render_prompt_embeds.unsqueeze(0)
                        if text_render_prompt_embeds.ndim == 2
                        else text_render_prompt_embeds
                    ).to(device=exec_dev, dtype=exec_dtype)
            else:
                if prompt is None:
                    raise ValueError("FIBO 2.0 pipeline requires `prompt` or `prompt_embeds`")
                if not image_list and has_fibo2_text_render(prompt):
                    pos_embeds = self._encode_single_prompt(
                        prompt,
                        num_images=0,
                        text_images=False,
                        device=exec_dev,
                        dtype=exec_dtype,
                    )
                    pos_text_render_embeds = self._encode_single_prompt(
                        prompt,
                        num_images=0,
                        text_images=True,
                        device=exec_dev,
                        dtype=exec_dtype,
                    )
                else:
                    pos_embeds = self._encode_single_prompt(
                        prompt,
                        num_images=len(image_list),
                        text_images=True,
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
                        num_images=0,
                        text_images=False,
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
                sample_latents = torch.randn(
                    noise_shape, generator=gen, device=gen_dev, dtype=torch.float32
                ).to(device=exec_dev, dtype=torch.float32)
            else:
                if not torch.is_tensor(latents) or latents.ndim != 4:
                    raise ValueError(
                        f"FIBO 2.0 latents must be 4D [B, C, H, W], got {type(latents).__name__}"
                    )
                if not latents.is_floating_point():
                    raise ValueError(f"FIBO 2.0 latents must be floating-point, got {latents.dtype}")
                sample_latents = latents.to(device=exec_dev, dtype=torch.float32)

            eff_refs: list[torch.Tensor] | None = None
            if ref_latents is not None:
                eff_refs = [ref_latents] if torch.is_tensor(ref_latents) else list(ref_latents)
            elif image_list:
                eff_refs = [
                    encode_fibo2_latent(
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
                    eff_ref_pixels = [_normalize_ref_pixels_01(im) for im in image_list]

            cond_select_kw: dict[str, Any] = {}
            if eff_ref_pixels is not None:
                cond_select_kw["ref_pixels"] = eff_ref_pixels
            if ref_keep_masks is not None:
                cond_select_kw["ref_keep_masks"] = ref_keep_masks
            if condition_keep_plan is not None:
                cond_select_kw["condition_keep_plan"] = condition_keep_plan
            if condition_select is not None:
                cond_select_kw["condition_select"] = condition_select

            sched = self._prepare_scheduler(eff_sigmas, exec_dev)
            timesteps = getattr(sched, "timesteps", None)

            # Pre-pack [pos, neg] CFG embeddings ONCE before the denoising loop (equal-length or
            # variable-length S_pos != S_neg via CPU attention mask) so data_ptr() stays constant
            # across all steps (enabling ContextCache & CUDA Graph hits). Automatically falls back
            # to serial B=1x2 on tight VRAM (< 12 GB)!
            cfg_base_embeds: torch.Tensor | None = None
            cfg_base_mask: torch.Tensor | None = None
            cfg_tr_embeds: torch.Tensor | None = None
            cfg_tr_mask: torch.Tensor | None = None
            can_batch_cfg_fn = getattr(self.transformer, "can_batch_cfg_pair", None)
            if do_cfg and neg_embeds is not None and batch == 1 and callable(can_batch_cfg_fn):
                if can_batch_cfg_fn(pos_embeds, neg_embeds, device=exec_dev):
                    cfg_base_embeds, cfg_base_mask = _build_cfg_pair_inputs(pos_embeds, neg_embeds)
                if pos_text_render_embeds is not None and can_batch_cfg_fn(
                    pos_text_render_embeds, neg_embeds, device=exec_dev
                ):
                    cfg_tr_embeds, cfg_tr_mask = _build_cfg_pair_inputs(pos_text_render_embeds, neg_embeds)

            with torch.no_grad():
                for step_idx in range(len(eff_sigmas) - 1):
                    sigma_val = float(eff_sigmas[step_idx])
                    t_sched = (
                        timesteps[step_idx]
                        if timesteps is not None
                        else torch.tensor(sigma_val, device=exec_dev, dtype=torch.float32)
                    )
                    t_model = (
                        t_sched
                        if torch.is_tensor(t_sched)
                        else torch.tensor(float(t_sched), device=exec_dev, dtype=torch.float32)
                    )
                    if batch > 1 and t_model.numel() == 1:
                        t_model = t_model.reshape(1).expand(batch)

                    # Two-stage T2I text_render switch: switch context at sigma <= 0.9.
                    use_text_render = (
                        pos_text_render_embeds is not None and sigma_val <= switch_sigma + 1e-6
                    )
                    cur_cfg_embeds = cfg_tr_embeds if use_text_render else cfg_base_embeds
                    cur_cfg_mask = cfg_tr_mask if use_text_render else cfg_base_mask

                    model_latents = sample_latents.to(dtype=exec_dtype)
                    if cur_cfg_embeds is not None:
                        lat_b2 = torch.cat([model_latents, model_latents], dim=0)
                        t_b2 = t_model.reshape(1).expand(2) if t_model.numel() == 1 else t_model
                        b2_ctx_name = "cfg_batched_tr" if use_text_render else "cfg_batched_base"
                        with self.transformer.cache_context(b2_ctx_name):
                            pred_both = self.transformer(
                                lat_b2,
                                encoder_hidden_states=cur_cfg_embeds,
                                encoder_attention_mask=cur_cfg_mask,
                                timestep=t_b2,
                                rope_options=rope_options,
                                ref_latents=eff_refs,
                                return_dict=False,
                                **cond_select_kw,
                            )[0]
                        pred_cond, pred_uncond = pred_both.chunk(2, dim=0)
                        noise_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
                    else:
                        cur_pos_embeds = pos_text_render_embeds if use_text_render else pos_embeds
                        pos_ctx_name = "cond_tr" if use_text_render else "cond"
                        if do_cfg and neg_embeds is not None:
                            with self.transformer.cache_context(pos_ctx_name):
                                pred_cond = self.transformer(
                                    model_latents,
                                    encoder_hidden_states=cur_pos_embeds,
                                    timestep=t_model,
                                    rope_options=rope_options,
                                    ref_latents=eff_refs,
                                    return_dict=False,
                                    **cond_select_kw,
                                )[0]
                            with self.transformer.cache_context("uncond"):
                                pred_uncond = self.transformer(
                                    model_latents,
                                    encoder_hidden_states=neg_embeds,
                                    timestep=t_model,
                                    rope_options=rope_options,
                                    ref_latents=eff_refs,
                                    return_dict=False,
                                    **cond_select_kw,
                                )[0]
                            noise_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
                        elif pos_text_render_embeds is not None:
                            with self.transformer.cache_context(pos_ctx_name):
                                noise_pred = self.transformer(
                                    model_latents,
                                    encoder_hidden_states=cur_pos_embeds,
                                    timestep=t_model,
                                    rope_options=rope_options,
                                    ref_latents=eff_refs,
                                    return_dict=False,
                                    **cond_select_kw,
                                )[0]
                        else:
                            noise_pred = self.transformer(
                                model_latents,
                                encoder_hidden_states=cur_pos_embeds,
                                timestep=t_model,
                                rope_options=rope_options,
                                ref_latents=eff_refs,
                                return_dict=False,
                                **cond_select_kw,
                            )[0]

                    step_fn = getattr(sched, "step", None)
                    if callable(step_fn):
                        step_out = step_fn(noise_pred.float(), t_sched, sample_latents, return_dict=False)
                        sample_latents = step_out[0] if isinstance(step_out, tuple) else step_out
                    else:
                        dt = float(eff_sigmas[step_idx + 1]) - sigma_val
                        sample_latents = sample_latents.float() + dt * noise_pred.float()

            self.transformer._end_session_if_open()

            if output_type == "latent":
                images_out: Any = sample_latents
            else:
                decoded = decode_fibo2_latent(self.vae, sample_latents)
                decoded_01 = (decoded.float() * 0.5 + 0.5).clamp(0.0, 1.0)
                if output_type == "pt":
                    images_out = decoded_01
                elif output_type == "np":
                    images_out = decoded_01.permute(0, 2, 3, 1).cpu().numpy()
                else:
                    images_out = tensor_to_pil_list(decoded_01)

                if active_refine_cfg is not None:
                    images_out = apply_optional_face_refine(
                        images_out,
                        face_refine=face_refine,
                        region_track=region_track,
                        ref_images=ref_images,
                        backend_factory=lambda: self._build_refine_backend(
                            prompt_embeds=pos_embeds,
                            negative_prompt_embeds=neg_embeds,
                        ),
                        lib=getattr(self, "_enhance_lib", None),
                        is_video=False,
                        label="QuantFuncFibo2Pipeline",
                    )

            if return_dict:
                return SimpleNamespace(images=images_out, latents=sample_latents)
            return (images_out,)
        finally:
            self.transformer._end_session_if_open()
            self.transformer.reset_request_state()

    def _build_refine_backend(
        self,
        *,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        **extra: Any,
    ) -> SdkRefineBackend:
        return build_fibo2_refine_backend(
            self,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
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
            label="QuantFuncFibo2Pipeline",
            **backend_kwargs,
        )

    generate = __call__


def build_fibo2_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a strict ``B=1`` FIBO 2.0 ``SdkRefineBackend`` using Flux2 BN+patchify/scalar VAE."""
    xfm = getattr(pipe, "transformer", None)
    vae = getattr(pipe, "vae", None)
    if xfm is None or vae is None:
        raise ValueError("FIBO 2.0 refine backend requires pipe.transformer and pipe.vae.")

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
        return encode_fibo2_latent(vae, frame_01_bchw, device=dev, dtype=act_dtype, pixel_range="0_1")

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
        t_val = torch.tensor([sigma], device=dev, dtype=torch.float32)
        # Explicit ref_latents=[] when anchor_latent is None overrides xfm._active_ref_latents (prevents cross-track bleed).
        ref_kw: dict[str, Any] = (
            {"ref_latents": normalize_anchor_latent_4d(anchor_latent)} if accepts_ref_latents else {}
        )
        if cfg > 1.0 and neg_ctx is not None:
            pos_v = xfm(x_cur, encoder_hidden_states=pos_ctx, timestep=t_val, return_dict=False, **ref_kw)[0]
            neg_v = xfm(x_cur, encoder_hidden_states=neg_ctx, timestep=t_val, return_dict=False, **ref_kw)[0]
            return neg_v + cfg * (pos_v - neg_v)
        return xfm(x_cur, encoder_hidden_states=pos_ctx, timestep=t_val, return_dict=False, **ref_kw)[0]

    def _decode(lat: torch.Tensor) -> torch.Tensor:
        return (decode_fibo2_latent(vae, lat) * 0.5 + 0.5).clamp(0.0, 1.0)

    return make_2d_serial_refine_backend(
        spatial_multiple=scale,
        encode_frame=_encode,
        predict_velocity=_predict,
        decode_frame=_decode,
        transformers=(xfm,),
        spatial_compression=scale,
    )


_build_refine_backend = build_fibo2_refine_backend


def load_fibo2_pipeline(
    model_id_or_path: str | os.PathLike[str] | None = None,
    *,
    transformer_path: str | os.PathLike[str] | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    text_encoder_path: str | os.PathLike[str] | None = None,
    variant: str = "dev",
    torch_dtype: torch.dtype | None = torch.bfloat16,
    attention_backend: str = "auto",
    quality_enhance: bool = False,
    block_cache: float = 0.0,
    step_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    scheduler: str | None = "res_multistep",
    mu: float = FIBO2_DEFAULT_MU,
    default_rope_options: Mapping[str, float] | None = None,
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    transformer: QuantFuncFibo2Transformer | None = None,
    vae: Any | None = None,
    text_encoder: Any | None = None,
    tokenizer: Any | None = None,
    pipeline_cls: Any | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    **kwargs: Any,
) -> Any:
    """Load a FIBO 2.0 (``dev`` or ``edit-turbo``) pipeline backed by ``QuantFuncFibo2Transformer``."""
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_fibo2_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_fibo2_pipeline()",
    )
    if variant not in FIBO2_VARIANTS:
        raise ValueError(
            f"Unsupported FIBO 2.0 variant {variant!r}; expected one of {FIBO2_VARIANTS}"
        )
    if not isinstance(refs_speedup, bool):
        raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
    eff_scheduler = "keep" if scheduler is None else scheduler
    if not isinstance(eff_scheduler, str) or eff_scheduler not in _VALID_FIBO2_SCHEDULERS:
        raise ValueError(
            f"Unsupported FIBO 2.0 scheduler {scheduler!r}; expected one of {_VALID_FIBO2_SCHEDULERS}"
        )
    _ = build_fibo2_sigmas(1, mu=mu)  # validate mu upfront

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
            raise ValueError("load_fibo2_pipeline requires `model_id_or_path` or `transformer_path`")
        transformer = QuantFuncFibo2Transformer.from_pretrained(
            src_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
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
                vae = load_optional_vae(
                    vae_path,
                    torch_dtype=torch_dtype,
                    prefer_flux2=True,
                    label="FIBO 2.0 VAE",
                    parallel=eff_parallel,
                    devices=eff_devices,
                    license_path=license_path,
                    vram_budget_mb=vram_budget_mb,
                )
            elif model_id_or_path is not None:
                cand_vae = Path(os.path.expanduser(os.fspath(model_id_or_path))) / "vae"
                if cand_vae.is_dir():
                    vae = load_optional_vae(
                        cand_vae,
                        torch_dtype=torch_dtype,
                        prefer_flux2=True,
                        label="FIBO 2.0 VAE",
                        parallel=eff_parallel,
                        devices=eff_devices,
                        license_path=license_path,
                        vram_budget_mb=vram_budget_mb,
                    )
        if text_encoder is None or tokenizer is None:
            auto_te, auto_tok = load_optional_text_components(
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
            shift=math.exp(float(mu)),
            sampler_mode=("euler" if eff_scheduler == "euler" else "res_multistep"),
        )
        pipe = QuantFuncFibo2Pipeline(
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=sched_obj,
            variant=variant,
            mu=float(mu),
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
            build_fibo2_refine_backend,
            is_video=False,
            label="Fibo2Pipeline",
        )
    return pipe


__all__ = [
    "FIBO2_BUNDLE_INDEX",
    "FIBO2_BUNDLE_LAYERS",
    "FIBO2_CHAT_TEMPLATE",
    "FIBO2_DEFAULT_MU",
    "FIBO2_DEFAULT_SHIFT",
    "FIBO2_DEV_DEFAULT_GUIDANCE_SCALE",
    "FIBO2_DEV_DEFAULT_STEPS",
    "FIBO2_EDIT_TURBO_DEFAULT_GUIDANCE_SCALE",
    "FIBO2_EDIT_TURBO_DEFAULT_STEPS",
    "FIBO2_NULL_CAPTION",
    "FIBO2_TAP_LAYERS",
    "FIBO2_TEXT_IMAGES_START",
    "FIBO2_TEXT_RENDER_SWITCH_SIGMA",
    "FIBO2_VARIANTS",
    "FIBO2_VISION_MARKER",
    "QuantFuncFibo2Pipeline",
    "build_fibo2_sigmas",
    "decode_fibo2_latent",
    "encode_fibo2_latent",
    "fibo2_trained_size",
    "format_fibo2_prompt",
    "has_fibo2_text_render",
    "load_fibo2_pipeline",
    "pack_fibo2_text_bundles",
    "parse_fibo2_prompt",
]
