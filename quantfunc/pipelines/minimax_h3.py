"""MiniMax-H3 AV pipeline loader, Flex sigmas, image encoding, and two-stage helpers."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Literal

import torch

from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.cond_select_providers import resolve_mask_provider, submit_condition_masks
from quantfunc.models.base import _build_vlm_text_keep_plan
from quantfunc.models.minimax_h3 import (
    QuantFuncMiniMaxH3Transformer3DModel,
    _derive_text_vision_row_ranges,
)
from quantfunc.pipelines._common import (
    align_size,
    apply_loader_cond_select_options,
    finalize_pipeline_load,
    import_diffusers_class,
    infer_module_device_dtype,
)
from quantfunc.pipelines.h3_upscaler import MiniMaxH3NeuralLatentUpscaler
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

H3_FLEX_STEP_CHOICES: tuple[int, ...] = (6, 7, 8, 9, 10)
H3_FLEX_SCHEDULES: dict[str, tuple[float, ...]] = {
    "standard": (1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0),
    "two_stage_sharp": (1.0, 0.80, 0.60, 0.42, 0.15, 0.03, 0.0),
}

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
    """Build MiniMax-H3 Flex sigmas (6–10 steps) matching ``qf_h3_flex_scheduler``.

    Accepts integer or string ``steps`` in ``{6, 7, 8, 9, 10}`` and ``schedule``
    in ``("standard", "two_stage_sharp")``. Returns ``steps + 1`` strictly
    decreasing float64 sigmas starting at ``1.0`` and ending at ``0.0``.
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
) -> tuple[list[dict[str, Any]], ConditionKeepPlan | None]:
    """Encode MiniMax-H3 visual conditions while overlapping CPU condition mask calculation with VAE encode.

    When ``config`` is ``None`` or ``config.enabled`` is ``False``, encodes latents with zero
    selection overhead and returns ``(conds, None)``. When enabled, submits mask jobs to a bounded
    ``ThreadPoolExecutor`` before invoking ``vae.encode()`` so CPU mask computation overlaps with
    GPU VAE encoding.
    """
    pt, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    conds_out: list[dict[str, Any]] = []
    if not items:
        return conds_out, None

    select_active = config is not None and bool(config.enabled)
    mask_tasks: list[dict[str, Any]] = []
    task_to_cond_idx: list[int] = []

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

    vis_slot_counter = 0
    task_to_vis_slot: list[int] = []
    if select_active:
        assert config is not None
        for idx, item in enumerate(items):
            kind = str(item.get("kind", "image"))
            if kind == "audio":
                continue
            cur_vis_slot = vis_slot_counter
            vis_slot_counter += 1
            has_px = item.get("pixels") is not None or item.get("image") is not None
            has_mask = item.get("mask") is not None or (
                config.provider == "custom_mask" and config.custom_masks is not None
            )
            if not (has_px or has_mask):
                continue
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

    eff_provider = (
        provider
        if provider is not None
        else (resolve_mask_provider(config) if select_active and config is not None else None)
    )
    workers = (
        min(len(mask_tasks), max(1, min(2, int(config.max_workers))))
        if (select_active and config is not None and mask_tasks)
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

    if not select_active or not mask_tasks:
        return _encode_all(), None

    assert config is not None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = submit_condition_masks(pool, mask_tasks, config=config, provider=eff_provider)
        conds_out = _encode_all()
        entries = tuple(
            dataclasses.replace(f.result(), vis_slot=vslot)
            for f, vslot in zip(futures, task_to_vis_slot, strict=True)
        )

    plan = ConditionKeepPlan(
        provider=eff_provider.name if eff_provider is not None else config.provider,
        entries=entries,
        schedule=config.resolved_schedule,
    )
    for idx_pos, ent in zip(task_to_cond_idx, entries, strict=True):
        conds_out[idx_pos]["keep_mask_b64"] = ent.keep_mask_b64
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
    upscaler_sharpness: int = 3,
    cas_strength: float | None = None,
    cas_chunk_frames: int = 2,
    stage2_conditioning_builder: Callable[
        [Any, StageSpec, LatentBundle | None, dict[str, Any]], dict[str, Any] | None
    ]
    | None = None,
) -> list[StageSpec]:
    """Create a 2-stage MiniMax-H3 AV schedule with Flex/linear sigmas, video-only upscaling, and CAS."""
    if variant not in ("fl2va", "ref2va"):
        raise ValueError(f"variant must be 'fl2va' or 'ref2va', got {variant!r}.")

    if scale_by is None:
        eff_scale = 1.5 if variant == "ref2va" else 2.0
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
        or isinstance(upscaler, MiniMaxH3NeuralLatentUpscaler)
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
            full_sigmas = build_h3_flex_sigmas(total_steps, schedule="two_stage_sharp", shift=shift)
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
    stage1_steps = len(stage1_sigmas) - 1
    stage2_steps = len(stage2_sigmas) - 1

    eff_upscaler: LatentUpscaler
    if upscaler is None:
        if upscaler_model_path is not None:
            eff_upscaler = MiniMaxH3NeuralLatentUpscaler(
                model_path=upscaler_model_path,
                sharpness=upscaler_sharpness,
            )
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
    elif callable(upscaler):
        eff_upscaler = video_only_upscaler(upscaler)
    else:
        raise ValueError(
            f"Unsupported upscaler {upscaler!r}; expected 'interp', 'neural', a LatentUpscaler, or None."
        )

    def _stage1_adapter(
        pipe: Any,
        stage: StageSpec,
        bundle: LatentBundle | None,
        call_kwargs: dict[str, Any],
    ) -> Any:
        del stage, bundle
        with _stage_refs_speedup_scope(pipe, num_steps=stage1_steps, is_terminal_stage=False):
            raw = _invoke_modular_stage(pipe, call_kwargs, want_latents_only=True)
        if isinstance(raw, Mapping) and "latents" in raw:
            return SimpleNamespace(frames=raw["latents"], audio=raw.get("audio_latents"))
        return raw

    def _stage2_adapter(
        pipe: Any,
        stage: StageSpec,
        bundle: LatentBundle | None,
        call_kwargs: dict[str, Any],
    ) -> Any:
        del stage, bundle
        with _stage_refs_speedup_scope(pipe, num_steps=stage2_steps, is_terminal_stage=True):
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
            return _apply_h3_post_decode_cas(
                output,
                strength=cas_strength_f,
                chunk_frames=cas_chunk_frames,
            )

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


def load_minimax_h3_pipeline(
    model_id_or_path: str,
    *,
    transformer_path: str | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    vae_dtype: torch.dtype | str | None = None,
    vae_attention_mode: str = "auto",
    vae_pinned_memory: bool = False,
    vae_offload_mode: str = "auto",
    vae_vram_budget_mb: int = 0,
    vae_lazy: bool = True,
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    scheduler: str | None = "res_multistep",
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    pipeline_cls: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Load a MiniMax-H3 AV modular pipeline with a QuantFunc transformer and optional QuantFunc VAE.

    Pass ``vae_path`` to auto-detect and load a MiniMax-H3 video/image VAE
    (INT8 ConvRot or FP16/BF16 video/image VAE) via
    ``QuantFuncMiniMaxH3VideoVAE.from_pretrained()``, or pass an already
    constructed VAE via ``vae=...``. Providing both raises ``ValueError``.
    """
    if not isinstance(refs_speedup, bool):
        raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
    _validate_h3_vae_args(kwargs.get("vae"), vae_path)

    cls = pipeline_cls or import_diffusers_class(
        "diffusers",
        "MiniMaxH3ModularPipeline",
        repo_hint="https://github.com/MiniMax-AI/MiniMax-H3",
    )

    pipe_kwargs: dict[str, Any] = dict(kwargs)
    transformer = pipe_kwargs.pop("transformer", None)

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
                pinned_memory=vae_pinned_memory,
                offload_mode=vae_offload_mode,
                vram_budget_mb=vae_vram_budget_mb,
                lazy=vae_lazy,
            )
            pipe_kwargs["vae"] = created_vae

        if transformer is None:
            transformer = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
                transformer_path or model_id_or_path,
                torch_dtype=torch_dtype,
                attention_backend=attention_backend,
                refs_speedup=refs_speedup,
                condition_select=condition_select,
            )
            created_transformer = transformer
        else:
            apply_loader_cond_select_options(
                transformer,
                refs_speedup=refs_speedup,
                condition_select=condition_select,
            )

        if torch_dtype is not None:
            pipe_kwargs["torch_dtype"] = torch_dtype
        pipe = cls.from_pretrained(model_id_or_path, transformer=transformer, **pipe_kwargs)

        return finalize_pipeline_load(
            pipe,
            attach_hooks=attach_hooks,
            offload=offload_mode,
            scheduler=scheduler,
        )
    except BaseException:
        for obj in (created_vae, created_transformer):
            if obj is not None and callable(getattr(obj, "close", None)):
                try:
                    obj.close()
                except Exception:
                    pass
        raise
