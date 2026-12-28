"""FLUX.2 (Klein 4B/9B & Dev 32B) native pipeline, Flux2 128ch VAE adapter, and exponential-mu sigmas."""

from __future__ import annotations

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
from quantfunc.core.sol import SolConfig
from quantfunc.enhance import (
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    SdkRefineBackend,
)
from quantfunc.models.flux2 import (
    QuantFuncFlux2Transformer2DModel,
    load_flux2_preset_doc,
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

_PRESET_DOC = load_flux2_preset_doc()
_SAMPLING = _PRESET_DOC["sampling_settings"]

FLUX2_DEFAULT_MU: float = float(_SAMPLING["mu"])
FLUX2_DEFAULT_STEPS: int = int(_SAMPLING["steps"])
FLUX2_DEV_DEFAULT_STEPS: int = int(_SAMPLING["dev_steps"])
FLUX2_DEFAULT_GUIDANCE: float = float(_PRESET_DOC["default_guidance"])
FLUX2_DEFAULT_GUIDANCE_SCALE: float = 1.0
FLUX2_DEFAULT_MAX_SEQUENCE_LENGTH: int = int(_PRESET_DOC.get("target_text_len", 512))
# Authoritative hidden_states_layers from diffusers 0.37.1:
# - Flux2KleinPipeline._get_qwen3_prompt_embeds (pipeline_flux2_klein.py:215, 629)
# - Flux2Pipeline._get_mistral_3_small_prompt_embeds (pipeline_flux2.py:312, 578)
FLUX2_QWEN3_HIDDEN_LAYERS: tuple[int, ...] = (9, 18, 27)
FLUX2_MISTRAL3_HIDDEN_LAYERS: tuple[int, ...] = (10, 20, 30)
_FLUX2_MISTRAL3_SYSTEM_MESSAGE: str = (
    "You are an AI that reasons about image descriptions. You give structured responses "
    "focusing on object relationships, object\nattribution and actions without speculation."
)

_VALID_SCHEDULERS: tuple[str, ...] = ("euler", "res_multistep", "keep")
_VALID_OUTPUT_TYPES: tuple[str, ...] = ("pil", "pt", "latent", "np")

def build_flux2_sigmas(
    num_steps: int = FLUX2_DEFAULT_STEPS,
    *,
    mu: float = FLUX2_DEFAULT_MU,
) -> list[float]:
    """Build FLUX.2 time-shifted sigmas via ``build_linear_sigmas(num_steps, shift=math.exp(mu))``."""
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"FLUX.2 num_steps must be a positive int, got {num_steps!r}")
    if isinstance(mu, bool) or not isinstance(mu, int | float) or not math.isfinite(float(mu)):
        raise ValueError(f"FLUX.2 mu must be a finite number, got {mu!r}")
    return build_linear_sigmas(int(num_steps), shift=math.exp(float(mu)))


def _vae_base_latent_channels(vae: Any) -> int | None:
    cfg = getattr(vae, "config", None)
    if cfg is not None:
        ch = getattr(cfg, "latent_channels", None)
        if ch is not None and not isinstance(ch, bool):
            return int(ch)
    ch = getattr(vae, "latent_channels", None)
    if ch is not None and not isinstance(ch, bool):
        return int(ch)
    return None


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
        raise RuntimeError(f"FLUX.2 VAE encode() returned invalid 4D latent: {type(lat).__name__}")
    return lat


def _extract_vae_decoded_tensor(decoded: Any) -> torch.Tensor:
    if hasattr(decoded, "sample"):
        img = decoded.sample
    elif isinstance(decoded, tuple):
        img = decoded[0]
    else:
        img = decoded
    if not torch.is_tensor(img) or img.ndim != 4:
        raise RuntimeError(f"FLUX.2 VAE decode() returned invalid 4D image: {type(img).__name__}")
    return img


def _normalize_ref_pixels_01(image: Any) -> torch.Tensor:
    if torch.is_tensor(image):
        was_uint8 = image.dtype == torch.uint8
        px = image.detach()
        if px.ndim == 3:
            px = px.unsqueeze(0)
        if px.ndim != 4:
            raise ValueError(f"FLUX.2 reference image tensor must be 3D or 4D, got {tuple(image.shape)}")
        if int(px.shape[1]) != 3 and int(px.shape[-1]) == 3:
            px = px.permute(0, 3, 1, 2)
        if int(px.shape[1]) != 3:
            raise ValueError(f"FLUX.2 reference image tensor must have 3 RGB channels, got {tuple(image.shape)}")
        px = px.float()
        if was_uint8:
            px = px / 255.0
        elif px.numel() > 0:
            if float(px.min().item()) < 0.0:
                px = px * 0.5 + 0.5
            elif float(px.max().item()) > 1.0:
                px = px / 255.0
        return px.clamp(0.0, 1.0).contiguous()
    from quantfunc.pipelines.media import pil_to_tensor

    return pil_to_tensor(image, dtype=torch.float32, normalize="0_1")


def encode_flux2_latent(
    pipe_or_vae: Any,
    image: Any,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    pixel_range: str = "auto",
) -> torch.Tensor:
    """Encode an image into a Flux2 128-channel batch-normalized latent."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise RuntimeError("FLUX.2 image encoding requires a loaded VAE with encode().")

    if torch.is_tensor(image):
        img = image
        if img.ndim == 3:
            img = img.unsqueeze(0)
        if img.ndim != 4:
            raise ValueError(f"FLUX.2 image tensor must be 3D or 4D, got {tuple(image.shape)}")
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
            mean = rm.view(1, bn_ch, 1, 1).to(device=lat.device, dtype=lat.dtype)
            std = torch.sqrt(rv.view(1, bn_ch, 1, 1).to(device=lat.device, dtype=lat.dtype) + eps)
            lat = (lat - mean) / std
        else:
            base_ch = _vae_base_latent_channels(vae)
            if base_ch is not None and int(lat.shape[1]) == base_ch and base_ch * 4 == 128:
                lat = patchify_flux2_latents(lat)

    target_kw: dict[str, Any] = {}
    if device is not None:
        target_kw["device"] = torch.device(device)
    if dtype is not None:
        target_kw["dtype"] = dtype
    return lat.to(**target_kw) if target_kw else lat


def decode_flux2_latent(pipe_or_vae: Any, latents: torch.Tensor) -> torch.Tensor:
    """Invert Flux2 128-channel BN normalization, unpatchify 2x2, and decode via Flux2 VAE."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "decode", None)):
        raise RuntimeError("FLUX.2 image decoding requires a loaded VAE with decode().")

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
            mean = rm.view(1, bn_ch, 1, 1).to(device=z.device, dtype=z.dtype)
            std = torch.sqrt(rv.view(1, bn_ch, 1, 1).to(device=z.device, dtype=z.dtype) + eps)
            z = z * std + mean
            if base_ch is None or base_ch * 4 == int(z.shape[1]):
                z = unpatchify_flux2_latents(z)
        elif base_ch is not None and base_ch * 4 == int(z.shape[1]):
            z = unpatchify_flux2_latents(z)

        return _extract_vae_decoded_tensor(vae.decode(z))


def build_flux2_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    encoder_attention_mask: torch.Tensor | None = None,
    negative_encoder_attention_mask: torch.Tensor | None = None,
    guidance: float | None = None,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a strict ``B=1`` FLUX.2 ``SdkRefineBackend`` using Flux2 BN + 2x2 patchify VAE."""
    xfm = getattr(pipe, "transformer", None)
    vae = getattr(pipe, "vae", None)
    if xfm is None or vae is None:
        raise ValueError("FLUX.2 refine backend requires pipe.transformer and pipe.vae.")

    resolved_ctx = resolve_refine_prompt_context(
        pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        encoder_attention_mask=encoder_attention_mask,
        negative_encoder_attention_mask=negative_encoder_attention_mask,
        prompt_attention_mask=extra.get("prompt_attention_mask"),
        negative_prompt_attention_mask=extra.get("negative_prompt_attention_mask"),
        do_cfg=bool(extra.get("do_cfg", False)),
        skip_encode=bool(extra.get("_skip_prompt_encode", False)),
    )
    eff_prompt_embeds = resolved_ctx["prompt_embeds"]
    eff_neg_embeds = resolved_ctx["negative_prompt_embeds"]
    eff_pos_mask = resolved_ctx["encoder_attention_mask"]
    eff_neg_mask = resolved_ctx["negative_encoder_attention_mask"]

    scale = max(int(xfm._spatial_scale()) if callable(getattr(xfm, "_spatial_scale", None)) else 16, 16)
    dev = resolve_pipeline_execution_device(xfm, prompt_embeds=eff_prompt_embeds)
    act_dtype = xfm.dtype if getattr(xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    pos_ctx = eff_prompt_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
    neg_ctx = eff_neg_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_neg_embeds) else None
    pos_mask = eff_pos_mask[:1].to(device=dev) if torch.is_tensor(eff_pos_mask) else None
    neg_mask = eff_neg_mask[:1].to(device=dev) if torch.is_tensor(eff_neg_mask) else None
    eff_guidance = (
        float(guidance)
        if guidance is not None
        else (FLUX2_DEFAULT_GUIDANCE if getattr(xfm, "guidance_embed", False) else None)
    )
    accepts_ref_latents = _callable_accepts_kwarg(xfm, "ref_latents")

    def _encode(frame_01_bchw: torch.Tensor) -> torch.Tensor:
        return encode_flux2_latent(vae, frame_01_bchw, device=dev, dtype=act_dtype, pixel_range="0_1")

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
        g_t = torch.tensor([eff_guidance], device=dev, dtype=torch.float32) if eff_guidance is not None else None
        ref_kw: dict[str, Any] = (
            {"ref_latents": normalize_anchor_latent_4d(anchor_latent)} if accepts_ref_latents else {}
        )
        if cfg > 1.0 and neg_ctx is not None:
            pos_v = xfm(
                x_cur,
                encoder_hidden_states=pos_ctx,
                encoder_attention_mask=pos_mask,
                timestep=t_val,
                guidance=g_t,
                return_dict=False,
                **ref_kw,
            )[0]
            neg_v = xfm(
                x_cur,
                encoder_hidden_states=neg_ctx,
                encoder_attention_mask=neg_mask,
                timestep=t_val,
                guidance=g_t,
                return_dict=False,
                **ref_kw,
            )[0]
            return neg_v + cfg * (pos_v - neg_v)
        return xfm(
            x_cur,
            encoder_hidden_states=pos_ctx,
            encoder_attention_mask=pos_mask,
            timestep=t_val,
            guidance=g_t,
            return_dict=False,
            **ref_kw,
        )[0]

    def _decode(lat: torch.Tensor) -> torch.Tensor:
        return (decode_flux2_latent(vae, lat) * 0.5 + 0.5).clamp(0.0, 1.0)

    return make_2d_serial_refine_backend(
        spatial_multiple=scale,
        encode_frame=_encode,
        predict_velocity=_predict,
        decode_frame=_decode,
        transformers=(xfm,),
        spatial_compression=scale,
    )


_build_refine_backend = build_flux2_refine_backend


def _get_cfg_value(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _as_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return int(value)


def _resolve_flux2_expected_context_dim(transformer: Any) -> int | None:
    dim = _as_positive_int(getattr(transformer, "context_in_dim", None))
    if dim is not None:
        return dim
    cfg = getattr(transformer, "config", None)
    for key in ("context_in_dim", "joint_attention_dim"):
        dim = _as_positive_int(_get_cfg_value(cfg, key))
        if dim is not None:
            return dim
    return None


def _resolve_text_encoder_hidden_size(text_encoder: Any) -> int | None:
    info = getattr(text_encoder, "info", None)
    dim = _as_positive_int(getattr(info, "hidden_size", None))
    if dim is not None:
        return dim
    cfg = getattr(text_encoder, "config", None)
    dim = _as_positive_int(_get_cfg_value(cfg, "hidden_size"))
    if dim is not None:
        return dim
    dim = _as_positive_int(_get_cfg_value(_get_cfg_value(cfg, "text_config"), "hidden_size"))
    if dim is not None:
        return dim
    return _as_positive_int(getattr(text_encoder, "hidden_size", None))


def _is_mistral3_text_encoder(text_encoder: Any) -> bool:
    info = getattr(text_encoder, "info", None)
    info_arch = str(getattr(info, "arch", "") or "").lower()
    if info_arch.startswith(("mistral", "pixtral")):
        return True
    cfg = getattr(text_encoder, "config", None)
    for candidate_cfg in (cfg, _get_cfg_value(cfg, "text_config")):
        model_type = str(_get_cfg_value(candidate_cfg, "model_type") or "").lower()
        if "mistral" in model_type or "pixtral" in model_type:
            return True
        archs = _get_cfg_value(candidate_cfg, "architectures")
        if isinstance(archs, Sequence) and not isinstance(archs, str | bytes):
            if any("mistral" in str(a).lower() or "pixtral" in str(a).lower() for a in archs):
                return True
    cls_name = type(text_encoder).__name__.lower()
    return "mistral" in cls_name or "pixtral" in cls_name


def _select_flux2_hidden_layers(
    text_encoder: Any,
    explicit_layers: Sequence[int] | None,
) -> tuple[int, ...]:
    if explicit_layers is not None:
        if isinstance(explicit_layers, str | bytes | bytearray) or not isinstance(explicit_layers, Sequence):
            raise ValueError("FLUX.2 text_encoder_out_layers must be a non-empty sequence of non-negative ints")
        layers = tuple(explicit_layers)
        if not layers or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in layers):
            raise ValueError(f"FLUX.2 text_encoder_out_layers must contain non-negative ints, got {explicit_layers!r}")
        return layers
    if _is_mistral3_text_encoder(text_encoder):
        return FLUX2_MISTRAL3_HIDDEN_LAYERS
    return FLUX2_QWEN3_HIDDEN_LAYERS


def _tokenize_flux2_prompts(
    tokenizer: Any,
    texts: list[str],
    *,
    is_mistral3: bool,
    max_sequence_length: int,
) -> Any:
    base_texts = [t.replace("[IMG]", "") for t in texts] if is_mistral3 else list(texts)
    apply_chat = getattr(tokenizer, "apply_chat_template", None)
    has_template = not (hasattr(tokenizer, "chat_template") and tokenizer.chat_template is None)
    formatted = base_texts
    if callable(apply_chat) and has_template:
        if is_mistral3:
            messages_batch = [
                [
                    {"role": "system", "content": [{"type": "text", "text": _FLUX2_MISTRAL3_SYSTEM_MESSAGE}]},
                    {"role": "user", "content": [{"type": "text", "text": ct}]},
                ]
                for ct in base_texts
            ]
            try:
                return apply_chat(
                    messages_batch,
                    add_generation_prompt=False,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=max_sequence_length,
                )
            except (TypeError, ValueError):
                str_messages_batch = [
                    [
                        {"role": "system", "content": _FLUX2_MISTRAL3_SYSTEM_MESSAGE},
                        {"role": "user", "content": ct},
                    ]
                    for ct in base_texts
                ]
                try:
                    formatted = [
                        apply_chat(msgs, tokenize=False, add_generation_prompt=False)
                        for msgs in str_messages_batch
                    ]
                except (TypeError, ValueError):
                    formatted = base_texts
        else:
            formatted = []
            for t in base_texts:
                messages = [{"role": "user", "content": t}]
                try:
                    formatted.append(
                        apply_chat(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                    )
                except (TypeError, ValueError):
                    try:
                        formatted.append(
                            apply_chat(
                                messages,
                                tokenize=False,
                                add_generation_prompt=True,
                            )
                        )
                    except (TypeError, ValueError):
                        formatted.append(t)

    try:
        return tokenizer(
            formatted,
            padding="max_length",
            truncation=True,
            max_length=max_sequence_length,
            return_tensors="pt",
        )
    except TypeError:
        try:
            return tokenizer(formatted, padding=True, return_tensors="pt")
        except TypeError:
            return tokenizer(formatted)


def _extract_flux2_token_tensors(tokens: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(tokens, Mapping):
        input_ids = tokens.get("input_ids")
        attn_mask = tokens.get("attention_mask")
    elif torch.is_tensor(tokens):
        input_ids = tokens
        attn_mask = None
    else:
        raise RuntimeError(f"Unsupported FLUX.2 tokenizer output type: {type(tokens).__name__}")
    if input_ids is None:
        raise RuntimeError("FLUX.2 tokenizer output missing 'input_ids'")
    return input_ids, attn_mask


def _extract_flux2_layer_slices(hidden_states: Any, layers: tuple[int, ...]) -> tuple[Any, ...]:
    if torch.is_tensor(hidden_states) and hidden_states.ndim == 4:
        total_layers = int(hidden_states.shape[1])
        bad = [idx for idx in layers if idx < 0 or idx >= total_layers]
        if bad:
            raise ValueError(
                f"FLUX.2 text_encoder returned {total_layers} hidden state layer(s), "
                f"cannot extract required layer index(es) {bad} from {layers}"
            )
        return tuple(hidden_states[:, idx] for idx in layers)
    if isinstance(hidden_states, Sequence) and not isinstance(hidden_states, str | bytes):
        total_layers = len(hidden_states)
        bad = [idx for idx in layers if idx < 0 or idx >= total_layers]
        if bad:
            raise ValueError(
                f"FLUX.2 text_encoder returned {total_layers} hidden state layer(s), "
                f"cannot extract required layer index(es) {bad} from {layers}"
            )
        return tuple(hidden_states[idx] for idx in layers)
    raise ValueError(
        f"FLUX.2 text_encoder hidden_states must be a sequence or 4D tensor, got {type(hidden_states).__name__}"
    )


def _write_flux2_layer_slices(
    selected: tuple[Any, ...],
    layers: tuple[int, ...],
    *,
    expected_dim: int | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    norm_slices: list[torch.Tensor] = []
    for idx, state in zip(layers, selected, strict=True):
        if not torch.is_tensor(state):
            raise ValueError(f"FLUX.2 text_encoder hidden_states[{idx}] must be a Tensor, got {type(state).__name__}")
        if state.ndim == 2:
            state = state.unsqueeze(0)
        if state.ndim != 3:
            raise ValueError(
                f"FLUX.2 text_encoder hidden_states[{idx}] must be 3D [B, L, H], got {tuple(state.shape)}"
            )
        norm_slices.append(state)
    base_b, base_l = int(norm_slices[0].shape[0]), int(norm_slices[0].shape[1])
    total_h = 0
    for idx, state in zip(layers, norm_slices, strict=True):
        if int(state.shape[0]) != base_b or int(state.shape[1]) != base_l:
            raise ValueError(
                f"FLUX.2 text_encoder hidden_states[{idx}] shape {tuple(state.shape)} "
                f"incompatible with ({base_b}, {base_l}, *)"
            )
        total_h += int(state.shape[-1])
    if expected_dim is not None and total_h != expected_dim:
        raise ValueError(
            f"FLUX.2 concatenated hidden states from layers {layers} produced dim {total_h}, "
            f"expected context_in_dim={expected_dim}"
        )
    out = torch.empty((base_b, base_l, total_h), device=device, dtype=dtype)
    offset = 0
    for state in norm_slices:
        width = int(state.shape[-1])
        out[:, :, offset : offset + width].copy_(state)
        offset += width
    del norm_slices, selected
    return out


def _encode_flux2_prompt_with_text_encoder(
    tokenizer: Any,
    text_encoder: Any,
    prompt: str | Sequence[str],
    *,
    device: torch.device,
    dtype: torch.dtype,
    expected_dim: int | None = None,
    max_sequence_length: int = FLUX2_DEFAULT_MAX_SEQUENCE_LENGTH,
    text_encoder_out_layers: Sequence[int] | None = None,
) -> torch.Tensor:
    if tokenizer is None or text_encoder is None:
        raise ValueError(
            "FLUX.2 prompt encoding requires precomputed `prompt_embeds` or loaded `tokenizer` and `text_encoder`."
        )
    texts = [prompt] if isinstance(prompt, str) else list(prompt)
    if not texts or any(not isinstance(t, str) for t in texts):
        raise ValueError(f"FLUX.2 prompt must be str or Sequence[str], got {prompt!r}")
    if isinstance(max_sequence_length, bool) or not isinstance(max_sequence_length, int) or max_sequence_length <= 0:
        raise ValueError(f"FLUX.2 max_sequence_length must be a positive int, got {max_sequence_length!r}")

    layers = _select_flux2_hidden_layers(text_encoder, text_encoder_out_layers)
    is_mistral3 = _is_mistral3_text_encoder(text_encoder)
    tokens = _tokenize_flux2_prompts(
        tokenizer,
        texts,
        is_mistral3=is_mistral3,
        max_sequence_length=max_sequence_length,
    )
    input_ids, attn_mask = _extract_flux2_token_tensors(tokens)
    del tokens

    clip_info = getattr(text_encoder, "info", None)
    clip_hidden_size = _as_positive_int(getattr(clip_info, "hidden_size", None))
    is_fast_clip = (
        callable(getattr(text_encoder, "encode", None))
        and clip_hidden_size is not None
        and not callable(getattr(text_encoder, "forward", None))
    )
    if is_fast_clip:
        assert clip_hidden_size is not None
        use_taps = text_encoder_out_layers is not None or (
            expected_dim is not None and expected_dim == len(layers) * clip_hidden_size
        )
        if use_taps:
            clip_num_layers = _as_positive_int(getattr(clip_info, "num_layers", None))
            if clip_num_layers is not None and max(layers) > clip_num_layers:
                raise ValueError(
                    f"FLUX.2 FastClipEncoder has {clip_num_layers} layer(s), "
                    f"cannot extract required tap_layers={layers}"
                )
            with torch.no_grad():
                stacked = text_encoder.encode(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    tap_layers=layers,
                )
            if isinstance(stacked, tuple):
                stacked = stacked[0]
            if not torch.is_tensor(stacked) or stacked.ndim != 4 or int(stacked.shape[1]) != len(layers):
                raise ValueError(
                    f"FLUX.2 FastClipEncoder tap_layers={layers} returned invalid shape "
                    f"{tuple(stacked.shape) if torch.is_tensor(stacked) else type(stacked).__name__}"
                )
            b_sz, n_taps, seq_len, h_dim = (int(d) for d in stacked.shape)
            embeds = stacked.to(device=device, dtype=dtype).permute(0, 2, 1, 3).reshape(b_sz, seq_len, n_taps * h_dim)
        else:
            with torch.no_grad():
                raw_out = text_encoder.encode(input_ids=input_ids, attention_mask=attn_mask)
            embeds = raw_out[0] if isinstance(raw_out, tuple) else raw_out
            if not torch.is_tensor(embeds):
                raise RuntimeError(f"FLUX.2 FastClipEncoder returned non-tensor output: {type(embeds).__name__}")
            if embeds.ndim == 2:
                embeds = embeds.unsqueeze(0)
            embeds = embeds.to(device=device, dtype=dtype)
        if expected_dim is not None and int(embeds.shape[-1]) != expected_dim:
            raise ValueError(
                f"FLUX.2 text_encoder output dim {int(embeds.shape[-1])} != expected context_in_dim={expected_dim} "
                f"(layers {layers})"
            )
        return embeds

    te_dev, _ = infer_module_device_dtype(text_encoder)
    call_kw: dict[str, Any] = {
        "input_ids": input_ids.to(te_dev) if torch.is_tensor(input_ids) and te_dev is not None else input_ids
    }
    if attn_mask is not None and _callable_accepts_kwarg(text_encoder, "attention_mask"):
        call_kw["attention_mask"] = (
            attn_mask.to(te_dev) if torch.is_tensor(attn_mask) and te_dev is not None else attn_mask
        )
    del input_ids, attn_mask

    h_dim_hint = _resolve_text_encoder_hidden_size(text_encoder)
    want_multi_layer = text_encoder_out_layers is not None or (
        expected_dim is not None and h_dim_hint is not None and expected_dim == len(layers) * h_dim_hint
    )
    need_hidden_states = want_multi_layer or h_dim_hint is None or (
        expected_dim is not None and h_dim_hint != expected_dim
    )
    if need_hidden_states and _callable_accepts_kwarg(text_encoder, "output_hidden_states"):
        call_kw["output_hidden_states"] = True
    if _callable_accepts_kwarg(text_encoder, "use_cache"):
        call_kw["use_cache"] = False

    with torch.no_grad():
        enc_out = text_encoder(**call_kw)
    del call_kw

    hs = getattr(enc_out, "hidden_states", None)
    if hs is not None and (
        (isinstance(hs, Sequence) and not isinstance(hs, str | bytes) and len(hs) > 0)
        or (torch.is_tensor(hs) and hs.ndim == 4)
    ):
        hs_last_dim = int(hs.shape[-1]) if torch.is_tensor(hs) else (
            int(hs[-1].shape[-1]) if torch.is_tensor(hs[-1]) and hs[-1].ndim >= 1 else None
        )
        if want_multi_layer or (
            expected_dim is not None and hs_last_dim is not None and expected_dim == len(layers) * hs_last_dim
        ):
            selected = _extract_flux2_layer_slices(hs, layers)
            del hs, enc_out
            return _write_flux2_layer_slices(
                selected,
                layers,
                expected_dim=expected_dim,
                device=device,
                dtype=dtype,
            )

    if want_multi_layer:
        del hs, enc_out
        raise ValueError(
            f"FLUX.2 text_encoder must return `hidden_states` containing layers {layers} "
            f"(expected concatenated context_in_dim={expected_dim}, single hidden_size={h_dim_hint})"
        )

    if hasattr(enc_out, "last_hidden_state") and enc_out.last_hidden_state is not None:
        embeds = enc_out.last_hidden_state
    elif hs is not None and isinstance(hs, Sequence) and not isinstance(hs, str | bytes) and len(hs) > 0:
        embeds = hs[-1]
    elif isinstance(enc_out, tuple) and enc_out:
        embeds = enc_out[0]
    else:
        embeds = enc_out
    del hs, enc_out

    if not torch.is_tensor(embeds):
        raise RuntimeError(f"FLUX.2 text_encoder returned non-tensor output: {type(embeds).__name__}")
    if embeds.ndim == 2:
        embeds = embeds.unsqueeze(0)
    embeds = embeds.to(device=device, dtype=dtype)
    if expected_dim is not None and int(embeds.shape[-1]) != expected_dim:
        raise ValueError(
            f"FLUX.2 text_encoder output dim {int(embeds.shape[-1])} != expected context_in_dim={expected_dim}; "
            f"FLUX.2 requires concatenating 3 intermediate hidden layers {layers}"
        )
    return embeds




class QuantFuncFlux2Pipeline(BaseQuantFuncPipeline):
    """Native FLUX.2 (Klein 4B/9B & Dev 32B) T2I & multi-reference edit pipeline."""

    def __init__(
        self,
        *,
        transformer: QuantFuncFlux2Transformer2DModel,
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
                shift=1.0,
                sampler_mode="euler",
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

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncFlux2Pipeline:
        self.transformer.to(*args, **kwargs)
        for comp in (self.vae, self.text_encoder):
            if comp is not None and callable(getattr(comp, "to", None)):
                comp.to(*args, **kwargs)
        return self

    def _prepare_scheduler(self, sigmas: list[float], device: torch.device) -> Any:
        sched = self.scheduler
        num_steps = len(sigmas) - 1
        set_fn = getattr(sched, "set_timesteps", None)
        if not callable(set_fn):
            raise RuntimeError("FLUX.2 pipeline scheduler missing set_timesteps().")

        is_qf_sched = isinstance(sched, FlowMatchResMultistepScheduler)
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
                kw["sigmas"] = sigmas if is_qf_sched else sigmas[:-1]
            set_fn(num_steps, **kw)
        return sched

    def _encode_prompt(
        self,
        prompt: str | Sequence[str],
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_sequence_length: int = FLUX2_DEFAULT_MAX_SEQUENCE_LENGTH,
        text_encoder_out_layers: Sequence[int] | None = None,
    ) -> torch.Tensor:
        return _encode_flux2_prompt_with_text_encoder(
            self.tokenizer,
            self.text_encoder,
            prompt,
            device=device,
            dtype=dtype,
            expected_dim=_resolve_flux2_expected_context_dim(self.transformer),
            max_sequence_length=max_sequence_length,
            text_encoder_out_layers=text_encoder_out_layers,
        )

    def _build_refine_backend(
        self,
        *,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        negative_encoder_attention_mask: torch.Tensor | None = None,
        guidance: float | None = None,
        **extra: Any,
    ) -> SdkRefineBackend:
        return build_flux2_refine_backend(
            self,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            encoder_attention_mask=encoder_attention_mask,
            negative_encoder_attention_mask=negative_encoder_attention_mask,
            guidance=guidance,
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
            label="QuantFuncFlux2Pipeline",
            **backend_kwargs,
        )

    def __call__(
        self,
        prompt: str | Sequence[str] | None = None,
        *,
        negative_prompt: str | Sequence[str] | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        negative_encoder_attention_mask: torch.Tensor | None = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        mu: float = FLUX2_DEFAULT_MU,
        guidance: float | None = None,
        guidance_scale: float = FLUX2_DEFAULT_GUIDANCE_SCALE,
        sigmas: Sequence[float] | None = None,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | Sequence[torch.Generator] | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        ref_latents_method: str | None = None,
        rope_options: Mapping[str, float] | None = None,
        image: Any | None = None,
        ref_pixels: Sequence[Any] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        output_type: str = "pil",
        return_dict: bool = True,
        callback_on_step_end: Callable[..., Any] | None = None,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
        max_sequence_length: int | None = None,
        text_encoder_out_layers: Sequence[int] | None = None,
    ) -> Any:
        if not isinstance(output_type, str) or output_type not in _VALID_OUTPUT_TYPES:
            raise ValueError(
                f"Unsupported FLUX.2 output_type {output_type!r}; expected one of {_VALID_OUTPUT_TYPES}"
            )
        _, active_refine_cfg = validate_face_refine_args(
            face_refine,
            region_track,
            output_type=output_type,
            label="QuantFuncFlux2Pipeline",
        )
        for dim_name, dim_val in (("width", width), ("height", height)):
            if isinstance(dim_val, bool) or not isinstance(dim_val, int) or dim_val <= 0:
                raise ValueError(f"FLUX.2 {dim_name} must be a positive int, got {dim_val!r}")
        scale = self.transformer._spatial_scale()
        if (width % scale) != 0 or (height % scale) != 0:
            raise ValueError(
                f"FLUX.2 width/height {(width, height)} must be multiples of spatial scale {scale}"
            )
        if image is not None and ref_latents is not None:
            raise ValueError("Specify at most one of `image` or `ref_latents`, not both")

        eff_steps = (
            int(num_inference_steps)
            if num_inference_steps is not None
            else (FLUX2_DEV_DEFAULT_STEPS if self.transformer.guidance_embed else FLUX2_DEFAULT_STEPS)
        )
        if sigmas is not None:
            if isinstance(sigmas, str | bytes | bytearray) or not isinstance(sigmas, Sequence):
                raise ValueError(f"FLUX.2 sigmas must be a Sequence[float], got {type(sigmas).__name__}")
            eff_sigmas = [float(s) for s in sigmas]
            if len(eff_sigmas) < 2 or eff_sigmas[-1] != 0.0 or eff_sigmas[0] <= 0.0:
                raise ValueError("FLUX.2 explicit sigmas must have >= 2 positive-start entries ending with 0.0")
        else:
            eff_sigmas = build_flux2_sigmas(num_steps=eff_steps, mu=mu)

        if prompt_embeds is None and (
            prompt is None or self.tokenizer is None or self.text_encoder is None
        ):
            raise ValueError(
                "FLUX.2 pipeline requires precomputed `prompt_embeds` or `prompt` with loaded `tokenizer` and `text_encoder`."
            )

        try:
            t_dtype = getattr(self.transformer, "dtype", torch.bfloat16)
            if not isinstance(t_dtype, torch.dtype) or not t_dtype.is_floating_point:
                t_dtype = torch.bfloat16

            exec_dev = resolve_pipeline_execution_device(
                self.transformer,
                latents=latents,
                prompt_embeds=prompt_embeds,
            )
            exec_dtype = t_dtype

            if max_sequence_length is None:
                raw_target_len = getattr(self.transformer, "target_text_len", FLUX2_DEFAULT_MAX_SEQUENCE_LENGTH)
                eff_max_seq_len = int(raw_target_len) if raw_target_len else FLUX2_DEFAULT_MAX_SEQUENCE_LENGTH
            else:
                eff_max_seq_len = max_sequence_length

            if prompt_embeds is not None:
                pos_embeds = prompt_embeds.unsqueeze(0) if prompt_embeds.ndim == 2 else prompt_embeds
                pos_embeds = pos_embeds.to(device=exec_dev, dtype=exec_dtype)
            else:
                assert prompt is not None
                pos_embeds = self._encode_prompt(
                    prompt,
                    device=exec_dev,
                    dtype=exec_dtype,
                    max_sequence_length=eff_max_seq_len,
                    text_encoder_out_layers=text_encoder_out_layers,
                )

            do_cfg = float(guidance_scale) > 1.0 and (
                negative_prompt_embeds is not None
                or (negative_prompt is not None and self.tokenizer is not None and self.text_encoder is not None)
            )
            neg_embeds: torch.Tensor | None = None
            if do_cfg:
                if negative_prompt_embeds is not None:
                    neg_embeds = (
                        negative_prompt_embeds.unsqueeze(0)
                        if negative_prompt_embeds.ndim == 2
                        else negative_prompt_embeds
                    )
                    neg_embeds = neg_embeds.to(device=exec_dev, dtype=exec_dtype)
                elif negative_prompt is not None:
                    neg_embeds = self._encode_prompt(
                        negative_prompt,
                        device=exec_dev,
                        dtype=exec_dtype,
                        max_sequence_length=eff_max_seq_len,
                        text_encoder_out_layers=text_encoder_out_layers,
                    )

            batch = int(pos_embeds.shape[0])
            lat_h = height // scale
            lat_w = width // scale
            latent_ch = self.transformer.latent_channels
            if latents is None:
                gen = generator[0] if isinstance(generator, Sequence) else generator
                gen_dev = gen.device if isinstance(gen, torch.Generator) else exec_dev
                sample_latents = torch.randn(
                    (batch, latent_ch, lat_h, lat_w),
                    generator=gen,
                    device=gen_dev,
                    dtype=torch.float32,
                ).to(device=exec_dev, dtype=torch.float32)
            else:
                if not torch.is_tensor(latents) or latents.ndim != 4:
                    raise ValueError(f"FLUX.2 latents must be 4D [B, C, H, W], got {type(latents).__name__}")
                if not latents.is_floating_point():
                    raise ValueError(f"FLUX.2 latents must be floating-point, got {latents.dtype}")
                sample_latents = latents.to(device=exec_dev, dtype=torch.float32)

            image_list: list[Any] = []
            if image is not None:
                image_list = (
                    list(image)
                    if (isinstance(image, Sequence) and not isinstance(image, str | bytes | bytearray))
                    else [image]
                )

            eff_refs: list[torch.Tensor] | None = None
            if ref_latents is not None:
                raw_refs = [ref_latents] if torch.is_tensor(ref_latents) else list(ref_latents)
                eff_refs = [r.to(device=exec_dev, dtype=exec_dtype) if torch.is_tensor(r) else r for r in raw_refs]
            elif image_list:
                eff_refs = [
                    encode_flux2_latent(self.vae, im, device=exec_dev, dtype=exec_dtype)
                    for im in image_list
                ]
            eff_pos_mask = encoder_attention_mask.to(device=exec_dev) if torch.is_tensor(encoder_attention_mask) else encoder_attention_mask
            eff_neg_mask = (
                negative_encoder_attention_mask.to(device=exec_dev)
                if torch.is_tensor(negative_encoder_attention_mask)
                else negative_encoder_attention_mask
            )

            eff_ref_pixels: Sequence[Any] | None = ref_pixels
            if eff_ref_pixels is None and image_list:
                eff_cs = self.transformer.effective_condition_select()
                if condition_select is not None:
                    eff_cs = (
                        ConditionSelectConfig.from_dict(condition_select)
                        if isinstance(condition_select, Mapping)
                        else condition_select
                    )
                if eff_cs is not None and bool(eff_cs.enabled):
                    eff_ref_pixels = [_normalize_ref_pixels_01(im) for im in image_list]

            common_kw: dict[str, Any] = {}
            if guidance is not None:
                common_kw["guidance"] = guidance
            if ref_latents_method is not None:
                common_kw["ref_latents_method"] = ref_latents_method
            if rope_options is not None:
                common_kw["rope_options"] = rope_options
            if eff_ref_pixels is not None:
                common_kw["ref_pixels"] = eff_ref_pixels
            if ref_keep_masks is not None:
                common_kw["ref_keep_masks"] = ref_keep_masks
            if condition_keep_plan is not None:
                common_kw["condition_keep_plan"] = condition_keep_plan
            if condition_select is not None:
                common_kw["condition_select"] = condition_select

            sched = self._prepare_scheduler(eff_sigmas, exec_dev)
            timesteps = getattr(sched, "timesteps", None)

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

                    if do_cfg and neg_embeds is not None:
                        with self.transformer.cache_context("cond"):
                            pred_pos = self.transformer(
                                sample_latents,
                                encoder_hidden_states=pos_embeds,
                                timestep=t_model,
                                encoder_attention_mask=eff_pos_mask,
                                ref_latents=eff_refs,
                                return_dict=False,
                                **common_kw,
                            )[0]
                        with self.transformer.cache_context("uncond"):
                            pred_neg = self.transformer(
                                sample_latents,
                                encoder_hidden_states=neg_embeds,
                                timestep=t_model,
                                encoder_attention_mask=eff_neg_mask,
                                ref_latents=eff_refs,
                                return_dict=False,
                                **common_kw,
                            )[0]
                        pred = pred_neg + float(guidance_scale) * (pred_pos - pred_neg)
                    else:
                        pred = self.transformer(
                            sample_latents,
                            encoder_hidden_states=pos_embeds,
                            timestep=t_model,
                            encoder_attention_mask=eff_pos_mask,
                            ref_latents=eff_refs,
                            return_dict=False,
                            **common_kw,
                        )[0]

                    sample_latents = sched.step(pred.float(), t_sched, sample_latents, return_dict=False)[0]
                    if callback_on_step_end is not None:
                        callback_on_step_end(self, step_idx, t_sched, {"latents": sample_latents})

            if output_type == "latent":
                output_images: Any = sample_latents
            else:
                decoded = decode_flux2_latent(self.vae, sample_latents)
                if output_type == "pt":
                    output_images = (decoded * 0.5 + 0.5).clamp(0.0, 1.0)
                elif output_type == "np":
                    norm = (decoded * 0.5 + 0.5).clamp(0.0, 1.0)
                    output_images = norm.permute(0, 2, 3, 1).detach().cpu().float().numpy()
                else:
                    output_images = tensor_to_pil_list(decoded * 0.5 + 0.5)

                if active_refine_cfg is not None:
                    output_images = apply_optional_face_refine(
                        output_images,
                        face_refine=face_refine,
                        region_track=region_track,
                        ref_images=ref_images,
                        backend_factory=lambda: self._build_refine_backend(
                            prompt_embeds=pos_embeds,
                            negative_prompt_embeds=neg_embeds,
                            encoder_attention_mask=encoder_attention_mask,
                            negative_encoder_attention_mask=negative_encoder_attention_mask,
                            guidance=guidance,
                        ),
                        lib=getattr(self, "_enhance_lib", None),
                        is_video=False,
                        label="QuantFuncFlux2Pipeline",
                    )

            if return_dict:
                return SimpleNamespace(images=output_images)
            return (output_images,)
        finally:
            self.transformer.reset_request_state()

    generate = __call__


def load_flux2_pipeline(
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
    scheduler: str | None = "euler",
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    transformer: QuantFuncFlux2Transformer2DModel | None = None,
    vae: Any | None = None,
    text_encoder: Any | None = None,
    tokenizer: Any | None = None,
    pipeline_cls: Any | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    **kwargs: Any,
) -> Any:
    """Load a FLUX.2 pipeline backed by ``QuantFuncFlux2Transformer2DModel``."""
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_flux2_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_flux2_pipeline()",
    )
    if not isinstance(refs_speedup, bool):
        raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
    eff_scheduler = "keep" if scheduler is None else scheduler
    if not isinstance(eff_scheduler, str) or eff_scheduler not in _VALID_SCHEDULERS:
        raise ValueError(
            f"Unsupported FLUX.2 scheduler {scheduler!r}; expected one of {_VALID_SCHEDULERS}"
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
            raise ValueError("load_flux2_pipeline requires `model_id_or_path` or `transformer_path`")
        transformer = QuantFuncFlux2Transformer2DModel.from_pretrained(
            src_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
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
                    label="FLUX.2 VAE",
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
                        label="FLUX.2 VAE",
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
            shift=1.0,
            sampler_mode=("res_multistep" if eff_scheduler == "res_multistep" else "euler"),
        )
        pipe = QuantFuncFlux2Pipeline(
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
            build_flux2_refine_backend,
            is_video=False,
            label="Flux2Pipeline",
        )
    return pipe


__all__ = [
    "FLUX2_DEFAULT_GUIDANCE",
    "FLUX2_DEFAULT_GUIDANCE_SCALE",
    "FLUX2_DEFAULT_MU",
    "FLUX2_DEFAULT_STEPS",
    "FLUX2_DEV_DEFAULT_STEPS",
    "QuantFuncFlux2Pipeline",
    "build_flux2_sigmas",
    "decode_flux2_latent",
    "encode_flux2_latent",
    "load_flux2_pipeline",
]
