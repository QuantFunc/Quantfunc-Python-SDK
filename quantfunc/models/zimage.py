"""Drop-in Z-Image (Turbo / Base / Omni) 4D transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from quantfunc.core.checkpoint import (
    PresetMetadata,
    bundled_preset_dir,
    probe_or_verify_sealed_family_header,
    sniff_safetensors_header,
)
from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.registry import register_model
from quantfunc.models.base import (
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.capi import QF_MAX_STEP_REF_AREA, QF_MAX_STEP_REFS

_RANK_2D = 2
_RANK_3D = 3
_RANK_4D = 4

_REQUIRED_HEADER_KEYS: tuple[str, ...] = ("cap_pad_token", "x_pad_token")
_EXCLUDED_HEADER_HINTS: tuple[str, ...] = (
    "dec_net.cond_embed.weight",
    "clip_text_pooled_proj.0.weight",
    "__ming_image__",
)
_STRIP_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
)
_DISALLOWED_KWARGS: tuple[str, ...] = (
    "siglip_feats",
    "ref_contexts",
    "clip_vision_outputs",
    "unclip_conditioning",
    "reference_latents_text_embeds",
    "pooled_output",
    "clip_text_pooled",
    "audio_hidden_states",
    "av_conditions",
    "control",
    "controlnet_block_samples",
    "controlnet_single_block_samples",
    "concat_latent_image",
    "control_latents",
    "c_concat",
    "ref_latents_method",
    "rope_options",
    "context_attention_bias",
    "denoise_mask",
    "inpaint_mask",
    "connectors_path",
)


def _load_zimage_preset_doc() -> dict[str, Any]:
    path = bundled_preset_dir("zimage") / "preset.json"
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return doc if isinstance(doc, dict) else {}


def _strip_prefix(key: str) -> str:
    for prefix in _STRIP_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _resolve_positive_int(config: Mapping[str, Any], key: str, default: Any = None) -> int:
    val = config.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Z-Image config missing positive int {key!r}: {val!r}")
    return int(val)


def validate_zimage_checkpoint(
    weights_path: str | None,
    *,
    config: Mapping[str, Any] | None = None,
    lib: Any = None,
) -> None:
    """Fail-closed safetensors header check: accepts Z-Image, rejects Lumina-2.0/PixelSpace/NewBie/MingImage."""
    if not (
        isinstance(weights_path, str)
        and weights_path
        and weights_path.lower().endswith(".safetensors")
        and os.path.isfile(weights_path)
    ):
        return

    probe = probe_or_verify_sealed_family_header(weights_path, "zimage", lib=lib)
    if probe["is_sealed"]:
        return

    header = sniff_safetensors_header(weights_path)
    if not header:
        raise ValueError(f"Z-Image checkpoint header could not be read or is empty: {weights_path}")

    stripped: dict[str, Any] = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        stripped[_strip_prefix(k)] = v

    for hint in _EXCLUDED_HEADER_HINTS:
        if hint in stripped or any(hint in sk for sk in stripped):
            raise ValueError(
                f"Z-Image checkpoint matches excluded variant hint {hint!r} "
                f"(ZImagePixelSpace / NewBie / MingImage are unsupported): {weights_path}"
            )

    missing = [k for k in _REQUIRED_HEADER_KEYS if k not in stripped]
    if missing:
        raise ValueError(
            f"Z-Image checkpoint missing required tensor(s) {missing} "
            f"(Lumina-2.0 checkpoints are unsupported): {weights_path}"
        )

    has_attn = (
        "layers.0.attention.qkv.weight" in stripped
        or "layers.0.attention.to_q.weight" in stripped
    )
    has_noise_refiner = any(k.startswith("noise_refiner.0.") for k in stripped)
    has_ctx_refiner = any(k.startswith("context_refiner.0.") for k in stripped)
    if not (has_attn and has_noise_refiner and has_ctx_refiner):
        raise ValueError(
            f"Z-Image checkpoint lacks expected transformer/refiner blocks: {weights_path}"
        )

    if isinstance(config, Mapping):
        def _in_dim_matches(entry: Mapping[str, Any], stem: str, expected_in: int) -> bool:
            shape = entry.get("shape")
            if not isinstance(shape, list) or len(shape) != _RANK_2D:
                return False
            actual_in = int(shape[1])
            if actual_in == expected_in:
                return True
            dtype_s = str(entry.get("dtype", "")).upper()
            is_packed_4bit = dtype_s in ("U8", "I8") and (
                f"{stem}.comfy_quant" in stripped or f"{stem}.qweight" in stripped
            )
            return is_packed_4bit and expected_in % 2 == 0 and actual_in == expected_in // 2

        dim = config.get("dim")
        cap_dim = config.get("cap_feat_dim")
        cap_entry = stripped.get("cap_embedder.1.weight")
        if isinstance(cap_entry, Mapping) and dim is not None and cap_dim is not None:
            shape = cap_entry.get("shape")
            if (
                not isinstance(shape, list)
                or len(shape) != _RANK_2D
                or int(shape[0]) != int(dim)
                or not _in_dim_matches(cap_entry, "cap_embedder.1", int(cap_dim))
            ):
                raise ValueError(
                    f"Z-Image cap_embedder.1.weight shape {shape!r} != [{int(dim)}, {int(cap_dim)}] "
                    f"(unsupported NextDiT/Lumina variant): {weights_path}"
                )
        t_mid = config.get("t_embed_mid_dim")
        t_in = config.get("t_embed_in_dim")
        t_entry = stripped.get("t_embedder.mlp.0.weight")
        if isinstance(t_entry, Mapping) and t_mid is not None and t_in is not None:
            shape = t_entry.get("shape")
            if (
                not isinstance(shape, list)
                or len(shape) != _RANK_2D
                or int(shape[0]) != int(t_mid)
                or not _in_dim_matches(t_entry, "t_embedder.mlp.0", int(t_in))
            ):
                raise ValueError(
                    f"Z-Image t_embedder.mlp.0.weight shape {shape!r} != [{int(t_mid)}, {int(t_in)}] "
                    f"(unsupported NextDiT/Lumina variant): {weights_path}"
                )


@register_model(
    arch="zimage",
    pipeline_classes=("ZImagePipeline", "QuantFuncZImagePipeline"),
    transformer_classes=("ZImageTransformer2DModel", "QuantFuncZImageTransformer2DModel"),
    engine_arch="zimage",
    supports_vae_path=True,
    supports_refs_speedup=True,
)
class QuantFuncZImageTransformer2DModel(QuantFuncBaseTransformer):
    """Drop-in Z-Image transformer supporting Turbo/Base/Omni in both 4D tensor and diffusers list formats."""

    model_arch: str = "zimage"
    _supports_condition_select: bool = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        preset_doc = _load_zimage_preset_doc()
        self._in_channels_val: int = _resolve_positive_int(self.config, "in_channels")
        self._dim_val: int = _resolve_positive_int(self.config, "dim")
        self._cap_feat_dim_val: int = _resolve_positive_int(self.config, "cap_feat_dim")
        preset_rps = getattr(self._preset, "ref_patch_size", None) if self._preset is not None else None
        fallback_rps = preset_doc.get("ref_patch_size", preset_rps if preset_rps is not None else 2)
        self._ref_patch_size_val: int = _resolve_positive_int(self.config, "ref_patch_size", fallback_rps)
        validate_zimage_checkpoint(self._weights_path, config=self.config, lib=self._lib)

    @property
    def in_channels(self) -> int:
        return self._in_channels_val

    @property
    def latent_channels(self) -> int:
        return self._in_channels_val

    @property
    def dim(self) -> int:
        return self._dim_val

    @property
    def cap_feat_dim(self) -> int:
        return self._cap_feat_dim_val

    @property
    def ref_patch_size(self) -> int:
        return self._ref_patch_size_val

    @classmethod
    def _build_extra_create_config(
        cls,
        *,
        weights_path: str | None,
        config: Mapping[str, Any],
        config_path: str | None,
        preset: PresetMetadata | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        _ = (config_path, preset, kwargs)
        _resolve_positive_int(config, "in_channels")
        _resolve_positive_int(config, "dim")
        _resolve_positive_int(config, "cap_feat_dim")
        validate_zimage_checkpoint(weights_path, config=config, lib=kwargs.get("_native_lib"))
        return {}

    def _validate_ref_latents(
        self,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None,
        *,
        batch: int,
    ) -> list[torch.Tensor]:
        if ref_latents is None:
            return []
        if torch.is_tensor(ref_latents):
            refs = [ref_latents]
        elif isinstance(ref_latents, Sequence) and not isinstance(ref_latents, str | bytes | bytearray):
            refs = list(ref_latents)
        else:
            raise ValueError(
                f"Z-Image ref_latents must be a Tensor or Sequence[Tensor], got {type(ref_latents).__name__}"
            )
        if not refs:
            return []
        if len(refs) > QF_MAX_STEP_REFS:
            raise ValueError(
                f"Z-Image ref_latents count ({len(refs)}) exceeds QF_MAX_STEP_REFS ({QF_MAX_STEP_REFS})"
            )
        in_ch = self._in_channels_val
        total_area = 0
        for idx, ref in enumerate(refs):
            if not torch.is_tensor(ref) or ref.ndim != _RANK_4D:
                raise ValueError(f"Z-Image ref_latents[{idx}] must be a 4D Tensor [B, C, H, W]")
            if not ref.is_floating_point():
                raise ValueError(f"Z-Image ref_latents[{idx}] must be floating point, got {ref.dtype}")
            rb, rc, rh, rw = (int(d) for d in ref.shape)
            if rb not in (1, batch) or rc != in_ch or rh <= 0 or rw <= 0:
                raise ValueError(
                    f"Z-Image ref_latents[{idx}] shape {tuple(ref.shape)} invalid "
                    f"(expected B in {{1, {batch}}}, C={in_ch}, positive H/W)"
                )
            total_area += rh * rw
            if total_area > QF_MAX_STEP_REF_AREA:
                raise ValueError(
                    f"Z-Image total ref_latents area ({total_area}) exceeds {QF_MAX_STEP_REF_AREA}"
                )
        return refs

    def _has_active_cond_select_inputs(
        self,
        *,
        ref_keep_masks: Sequence[Any] | None,
        ref_pixels: Sequence[Any] | None,
        condition_keep_plan: ConditionKeepPlan | None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None,
    ) -> bool:
        if (
            ref_keep_masks is not None
            or self._active_ref_keep_masks is not None
            or condition_keep_plan is not None
            or self._active_condition_keep_plan is not None
            or ref_pixels is not None
            or self._active_ref_pixels is not None
            or condition_select is not None
        ):
            return True
        cfg, _ = self._resolve_effective_condition_select(None)
        return bool(cfg is not None and cfg.enabled)

    def _forward_diffusers_list(
        self,
        x_list: Sequence[torch.Tensor],
        t: torch.Tensor | float | int,
        cap_feats: Sequence[torch.Tensor],
        *,
        refs: list[torch.Tensor],
        step_ref_keep_masks: list[dict[str, Any] | None] | None,
        cond_select_schedule: dict[str, Any] | None,
        return_dict: bool,
    ) -> Transformer2DModelOutput | tuple[list[torch.Tensor]]:
        """Diffusers ZImagePipeline calling convention: x=[C,1,H,W] list, t=1-sigma, output negated."""
        batch = len(x_list)
        if batch < 1:
            raise ValueError("Z-Image diffusers list input x must be non-empty")
        if not isinstance(cap_feats, Sequence) or len(cap_feats) != batch:
            raise ValueError(
                f"Z-Image cap_feats must be a sequence of length {batch}, got {type(cap_feats).__name__}"
            )
        t_vals = self._extract_batch_sigmas(t, batch)
        sigmas = [max(0.0, min(1.0, 1.0 - tv)) for tv in t_vals]
        spatial_scale = self._spatial_scale()
        has_refs = len(refs) > 0
        zero_slots = [0] * len(refs)
        select_sig = (
            tuple(
                (int(m["orig_tokens"]), str(m["keep_mask_b64"])) if m is not None else None
                for m in step_ref_keep_masks
            )
            if step_ref_keep_masks is not None
            else None
        )
        sched_sig = (
            (str(cond_select_schedule["mode"]), int(cond_select_schedule.get("dense_tail_steps", 0)))
            if cond_select_schedule is not None
            else None
        )
        out_list: list[torch.Tensor] = []

        if self._can_attempt_cfg_parallel_b2(batch=batch, sigmas=sigmas):
            item0, item1 = x_list[0], x_list[1]
            cap0, cap1 = cap_feats[0], cap_feats[1]
            for idx_chk, (it_chk, cap_chk) in enumerate(((item0, cap0), (item1, cap1))):
                if not torch.is_tensor(it_chk) or it_chk.ndim != _RANK_4D or int(it_chk.shape[1]) != 1:
                    raise ValueError(
                        f"Z-Image diffusers list x[{idx_chk}] must be 4D [C, 1, H, W], got "
                        f"{tuple(it_chk.shape) if torch.is_tensor(it_chk) else type(it_chk).__name__}"
                    )
                cc, _, lh, lw = (int(d) for d in it_chk.shape)
                if cc != self._in_channels_val or lh <= 0 or lw <= 0:
                    raise ValueError(f"Z-Image diffusers list x[{idx_chk}] invalid shape {tuple(it_chk.shape)}")
                if not torch.is_tensor(cap_chk) or cap_chk.ndim != _RANK_2D or int(cap_chk.shape[1]) != self._cap_feat_dim_val:
                    raise ValueError(
                        f"Z-Image cap_feats[{idx_chk}] must be 2D [S, {self._cap_feat_dim_val}], got "
                        f"{tuple(cap_chk.shape) if torch.is_tensor(cap_chk) else type(cap_chk).__name__}"
                    )
            if tuple(item0.shape) == tuple(item1.shape) and item0.device == item1.device and item0.dtype == item1.dtype:
                orig_dtype = item0.dtype
                dev = item0.device
                c, _, lat_h, lat_w = (int(d) for d in item0.shape)
                act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_dtype
                x_b2 = torch.cat(
                    [it.squeeze(1).unsqueeze(0).to(device=dev, dtype=act_dtype) for it in (item0, item1)],
                    dim=0,
                ).contiguous()
                c0 = cap0.unsqueeze(0).to(device=dev, dtype=act_dtype)
                c1 = cap1.unsqueeze(0).to(device=dev, dtype=act_dtype)
                fp0 = self._context_fingerprint(cap0, 0)
                fp1 = self._context_fingerprint(cap1, 1)
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=False,
                )
                if step_ref_keep_masks is not None:
                    opts["step_ref_keep_masks"] = [
                        (dict(m) if m is not None else None) for m in step_ref_keep_masks
                    ]
                if cond_select_schedule is not None:
                    opts["cond_select_schedule"] = dict(cond_select_schedule)
                geom_key = (c, lat_h, lat_w, has_refs, int(c0.shape[2]), select_sig, sched_sig)
                sig0 = float(sigmas[0])
                stream_ptr = self._producer_stream_ptr(x_b2)
                b2_out_list: list[torch.Tensor] = []

                def _exec_zimg_list_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                    out_b2 = torch.empty_like(x_b2)
                    if has_refs:
                        ref_b2 = [r.to(device=dev, dtype=x_b2.dtype).contiguous() for r in refs]
                        self._run_step_refs(
                            latent_in=x_b2,
                            velocity_out=out_b2,
                            sigma=sig0,
                            step_index=step_idx,
                            total_steps=total_steps,
                            context=packed_ctx,
                            ref_latents=ref_b2,
                            image_slots=zero_slots,
                            cfg_context_key=ctx_key,
                            producer_stream=stream_ptr,
                        )
                    else:
                        self._run_step(
                            latent_in=x_b2,
                            velocity_out=out_b2,
                            sigma=sig0,
                            step_index=step_idx,
                            total_steps=total_steps,
                            context=packed_ctx,
                            cfg_context_key=ctx_key,
                            producer_stream=stream_ptr,
                        )
                    b2_out_list.extend(
                        (-out_b2[idx_b].unsqueeze(1)).to(dtype=orig_dtype).contiguous()
                        for idx_b in range(batch)
                    )

                if self._run_cfg_parallel_b2(
                    c0=c0,
                    c1=c1,
                    sig0_id=fp0,
                    sig1_id=fp1,
                    sigma=sig0,
                    opts=opts,
                    geometry_key=geom_key,
                    width=lat_w * spatial_scale,
                    height=lat_h * spatial_scale,
                    producer_stream=stream_ptr,
                    prepare_and_run=_exec_zimg_list_b2,
                ):
                    if return_dict:
                        return Transformer2DModelOutput(sample=b2_out_list)
                    return (b2_out_list,)

        for i in range(batch):
            item = x_list[i]
            if not torch.is_tensor(item) or item.ndim != _RANK_4D or int(item.shape[1]) != 1:
                raise ValueError(
                    f"Z-Image diffusers list x[{i}] must be 4D [C, 1, H, W], got "
                    f"{tuple(item.shape) if torch.is_tensor(item) else type(item).__name__}"
                )
            c, _, lat_h, lat_w = (int(d) for d in item.shape)
            if c != self._in_channels_val or lat_h <= 0 or lat_w <= 0:
                raise ValueError(f"Z-Image diffusers list x[{i}] invalid shape {tuple(item.shape)}")
            cap = cap_feats[i]
            if not torch.is_tensor(cap) or cap.ndim != _RANK_2D or int(cap.shape[1]) != self._cap_feat_dim_val:
                raise ValueError(
                    f"Z-Image cap_feats[{i}] must be 2D [S, {self._cap_feat_dim_val}], got "
                    f"{tuple(cap.shape) if torch.is_tensor(cap) else type(cap).__name__}"
                )

            orig_dtype = item.dtype
            dev = item.device
            act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_dtype
            xi = item.squeeze(1).unsqueeze(0).to(device=dev, dtype=act_dtype).contiguous()
            ci = cap.unsqueeze(0).to(device=dev, dtype=act_dtype).contiguous()
            stream_ptr = self._producer_stream_ptr(xi)
            geom_key = (c, lat_h, lat_w, has_refs, int(ci.shape[2]), select_sig, sched_sig)

            with self._step_error_cleanup():
                oi = self._ensure_scratch("zimage_out", tuple(xi.shape), xi.dtype, dev)
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=(batch == 1),
                )
                if step_ref_keep_masks is not None:
                    opts["step_ref_keep_masks"] = [
                        (dict(m) if m is not None else None) for m in step_ref_keep_masks
                    ]
                if cond_select_schedule is not None:
                    opts["cond_select_schedule"] = dict(cond_select_schedule)
                step_idx, total_steps, ctx_key = self._ensure_session_step(
                    width=lat_w * spatial_scale,
                    height=lat_h * spatial_scale,
                    sigma=sigmas[i],
                    max_context_dims=self._max_context_dims_for(ci),
                    cond_dtype=_torch_dtype_to_qf(ci.dtype),
                    options=opts,
                    geometry_key=geom_key,
                    ctx_identity_factory=lambda cap_ref=cap, idx=i: self._context_fingerprint(cap_ref, idx),
                    producer_stream=stream_ptr,
                )
                if has_refs:
                    ref_i = [
                        (r[i : i + 1] if int(r.shape[0]) > 1 else r)
                        .to(device=dev, dtype=xi.dtype)
                        .contiguous()
                        for r in refs
                    ]
                    self._run_step_refs(
                        latent_in=xi,
                        velocity_out=oi,
                        sigma=sigmas[i],
                        step_index=step_idx,
                        total_steps=total_steps,
                        context=ci,
                        ref_latents=ref_i,
                        image_slots=zero_slots,
                        cfg_context_key=ctx_key,
                        producer_stream=stream_ptr,
                    )
                else:
                    self._run_step(
                        latent_in=xi,
                        velocity_out=oi,
                        sigma=sigmas[i],
                        step_index=step_idx,
                        total_steps=total_steps,
                        context=ci,
                        cfg_context_key=ctx_key,
                        producer_stream=stream_ptr,
                    )
                # Diffusers ZImagePipeline negates transformer output after forward(); negate here so
                # (-(-v)) == v matches ComfyUI/QuantFunc flow velocity sign.
                out_i = (-oi.squeeze(0).unsqueeze(1)).to(dtype=orig_dtype).contiguous()
            out_list.append(out_i)

        if return_dict:
            return Transformer2DModelOutput(sample=out_list)
        return (out_list,)

    def forward(
        self,
        hidden_states: torch.Tensor | Sequence[torch.Tensor],
        encoder_hidden_states: torch.Tensor | Sequence[torch.Tensor] | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        cap_feats: Sequence[torch.Tensor] | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        image_slots: Sequence[int] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        ref_pixels: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        return_dict: bool = True,
        **extra_kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[Any]:
        """Run one Z-Image denoising step (Turbo, Base CFG, or Omni ref_latents)."""
        for k in _DISALLOWED_KWARGS:
            val = extra_kwargs.pop(k, None)
            if val is not None and (not isinstance(val, list | tuple) or len(val) > 0):
                raise ValueError(f"Z-Image does not support '{k}'")
        if extra_kwargs:
            raise ValueError(f"Z-Image unsupported forward kwargs: {sorted(extra_kwargs)}")

        # Diffusers ZImagePipeline calls transformer(x_list, t, cap_feats, return_dict=False).
        if isinstance(hidden_states, list | tuple):
            if cap_feats is not None:
                t_in = encoder_hidden_states if encoder_hidden_states is not None else timestep
                caps_in = cap_feats
            elif isinstance(timestep, list | tuple):
                t_in = encoder_hidden_states
                caps_in = timestep
            else:
                t_in = None
                caps_in = None
            if t_in is None or caps_in is None:
                raise ValueError("Z-Image diffusers list call requires (x_list, t, cap_feats)")
            refs = self._validate_ref_latents(ref_latents, batch=len(hidden_states))
            if image_slots is not None and (
                len(image_slots) != len(refs)
                or any(isinstance(s, bool) or not isinstance(s, int) or s != 0 for s in image_slots)
            ):
                raise ValueError("Z-Image uses slotless reference latents (image_slots must be None or all zeros)")
            step_ref_keep_masks: list[dict[str, Any] | None] | None = None
            cond_select_schedule: dict[str, Any] | None = None
            if self._has_active_cond_select_inputs(
                ref_keep_masks=ref_keep_masks,
                ref_pixels=ref_pixels,
                condition_keep_plan=condition_keep_plan,
                condition_select=condition_select,
            ):
                step_ref_keep_masks, cond_select_schedule = self._resolve_step_ref_select_options(
                    refs=refs,
                    ref_keep_masks=ref_keep_masks,
                    ref_pixels=ref_pixels,
                    condition_keep_plan=condition_keep_plan,
                    condition_select=condition_select,
                    ref_patch_size=self._ref_patch_size_val,
                )
            return self._forward_diffusers_list(
                hidden_states,
                t_in,
                caps_in,
                refs=refs,
                step_ref_keep_masks=step_ref_keep_masks,
                cond_select_schedule=cond_select_schedule,
                return_dict=return_dict,
            )

        _ = encoder_attention_mask
        if not torch.is_tensor(hidden_states) or hidden_states.ndim != _RANK_4D:
            raise ValueError(
                "Z-Image expects 4D hidden_states [B, C, H, W], got "
                f"{tuple(hidden_states.shape) if torch.is_tensor(hidden_states) else type(hidden_states).__name__}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(f"Z-Image hidden_states must be floating point, got {hidden_states.dtype}")
        if encoder_hidden_states is None or not torch.is_tensor(encoder_hidden_states):
            raise ValueError("Z-Image requires 3D Tensor encoder_hidden_states [B, S, cap_feat_dim]")
        if timestep is None:
            raise ValueError("Z-Image forward requires timestep")

        batch, raw_c, lat_h, lat_w = (int(d) for d in hidden_states.shape)
        if batch < 1 or raw_c != self._in_channels_val or lat_h <= 0 or lat_w <= 0:
            raise ValueError(
                f"Z-Image invalid hidden_states shape {tuple(hidden_states.shape)}; "
                f"expected [B>=1, {self._in_channels_val}, H>0, W>0]"
            )
        if encoder_hidden_states.ndim != _RANK_3D:
            raise ValueError(
                f"Z-Image encoder_hidden_states must be 3D [B, S, {self._cap_feat_dim_val}], got "
                f"{tuple(encoder_hidden_states.shape)}"
            )
        cb, _, cdim = (int(d) for d in encoder_hidden_states.shape)
        if cb not in (1, batch) or cdim != self._cap_feat_dim_val:
            raise ValueError(
                f"Z-Image encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} invalid "
                f"(expected B in {{1, {batch}}}, D={self._cap_feat_dim_val})"
            )

        refs = self._validate_ref_latents(ref_latents, batch=batch)
        has_refs = len(refs) > 0
        if image_slots is not None:
            if len(image_slots) != len(refs) or any(
                isinstance(s, bool) or not isinstance(s, int) or s != 0 for s in image_slots
            ):
                raise ValueError(
                    "Z-Image uses slotless reference latents (image_slots must be None or all zeros)"
                )

        step_ref_keep_masks = None
        cond_select_schedule = None
        if self._has_active_cond_select_inputs(
            ref_keep_masks=ref_keep_masks,
            ref_pixels=ref_pixels,
            condition_keep_plan=condition_keep_plan,
            condition_select=condition_select,
        ):
            step_ref_keep_masks, cond_select_schedule = self._resolve_step_ref_select_options(
                refs=refs,
                ref_keep_masks=ref_keep_masks,
                ref_pixels=ref_pixels,
                condition_keep_plan=condition_keep_plan,
                condition_select=condition_select,
                ref_patch_size=self._ref_patch_size_val,
            )

        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_dtype
        x_in = hidden_states if hidden_states.dtype == act_dtype else hidden_states.to(dtype=act_dtype)
        ctx_in = (
            encoder_hidden_states
            if (encoder_hidden_states.dtype == act_dtype and encoder_hidden_states.device == dev)
            else encoder_hidden_states.to(device=dev, dtype=act_dtype)
        )

        sigmas = self._extract_batch_sigmas(timestep, batch)
        spatial_scale = self._spatial_scale()
        pixel_h = lat_h * spatial_scale
        pixel_w = lat_w * spatial_scale
        select_sig = (
            tuple(
                (int(m["orig_tokens"]), str(m["keep_mask_b64"])) if m is not None else None
                for m in step_ref_keep_masks
            )
            if step_ref_keep_masks is not None
            else None
        )
        sched_sig = (
            (str(cond_select_schedule["mode"]), int(cond_select_schedule.get("dense_tail_steps", 0)))
            if cond_select_schedule is not None
            else None
        )
        geom_key = (raw_c, lat_h, lat_w, has_refs, cdim, select_sig, sched_sig)
        stream_ptr = self._producer_stream_ptr(x_in)
        cond_qf_dtype = _torch_dtype_to_qf(ctx_in.dtype)
        out4d = torch.empty_like(x_in)
        zero_slots = [0] * len(refs)

        if self._can_attempt_cfg_parallel_b2(batch=batch, sigmas=sigmas):
            sig0 = float(sigmas[0])
            idx1 = 1 if cb > 1 else 0
            c0, c1 = self._slice_b2_cfg_contexts(ctx_in)
            fp0 = self._context_fingerprint(encoder_hidden_states, 0)
            fp1 = self._context_fingerprint(encoder_hidden_states, idx1)
            opts = self._build_base_session_options(
                has_refs=has_refs,
                batch=batch,
                single_cond_group=False,
            )
            if step_ref_keep_masks is not None:
                opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in step_ref_keep_masks
                ]
            if cond_select_schedule is not None:
                opts["cond_select_schedule"] = dict(cond_select_schedule)

            def _exec_zimg_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                x_b2 = x_in.contiguous()
                if has_refs:
                    ref_b2 = [r.to(device=dev, dtype=x_b2.dtype).contiguous() for r in refs]
                    self._run_step_refs(
                        latent_in=x_b2,
                        velocity_out=out4d,
                        sigma=sig0,
                        step_index=step_idx,
                        total_steps=total_steps,
                        context=packed_ctx,
                        ref_latents=ref_b2,
                        image_slots=zero_slots,
                        cfg_context_key=ctx_key,
                        producer_stream=stream_ptr,
                    )
                else:
                    self._run_step(
                        latent_in=x_b2,
                        velocity_out=out4d,
                        sigma=sig0,
                        step_index=step_idx,
                        total_steps=total_steps,
                        context=packed_ctx,
                        cfg_context_key=ctx_key,
                        producer_stream=stream_ptr,
                    )

            if self._run_cfg_parallel_b2(
                c0=c0,
                c1=c1,
                sig0_id=fp0,
                sig1_id=fp1,
                sigma=sig0,
                opts=opts,
                geometry_key=geom_key,
                width=pixel_w,
                height=pixel_h,
                producer_stream=stream_ptr,
                prepare_and_run=_exec_zimg_b2,
            ):
                sample = out4d.to(dtype=orig_dtype)
                if return_dict:
                    return Transformer2DModelOutput(sample=sample)
                return (sample,)

        for i in range(batch):
            with self._step_error_cleanup():
                xi = x_in[i : i + 1].contiguous()
                oi = self._ensure_scratch("zimage_out", tuple(xi.shape), xi.dtype, dev)
                ci = (ctx_in[i : i + 1] if cb > 1 else ctx_in[0:1]).contiguous()
                sig_i = sigmas[i]
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=(batch == 1),
                )
                if step_ref_keep_masks is not None:
                    opts["step_ref_keep_masks"] = [
                        (dict(m) if m is not None else None) for m in step_ref_keep_masks
                    ]
                if cond_select_schedule is not None:
                    opts["cond_select_schedule"] = dict(cond_select_schedule)
                step_idx, total_steps, ctx_key = self._ensure_session_step(
                    width=pixel_w,
                    height=pixel_h,
                    sigma=sig_i,
                    max_context_dims=self._max_context_dims_for(ci),
                    cond_dtype=cond_qf_dtype,
                    options=opts,
                    geometry_key=geom_key,
                    ctx_identity_factory=lambda idx=i: self._context_fingerprint(encoder_hidden_states, idx),
                    producer_stream=stream_ptr,
                )
                if has_refs:
                    ref_i = [
                        (r[i : i + 1] if int(r.shape[0]) > 1 else r)
                        .to(device=dev, dtype=xi.dtype)
                        .contiguous()
                        for r in refs
                    ]
                    self._run_step_refs(
                        latent_in=xi,
                        velocity_out=oi,
                        sigma=sig_i,
                        step_index=step_idx,
                        total_steps=total_steps,
                        context=ci,
                        ref_latents=ref_i,
                        image_slots=zero_slots,
                        cfg_context_key=ctx_key,
                        producer_stream=stream_ptr,
                    )
                else:
                    self._run_step(
                        latent_in=xi,
                        velocity_out=oi,
                        sigma=sig_i,
                        step_index=step_idx,
                        total_steps=total_steps,
                        context=ci,
                        cfg_context_key=ctx_key,
                        producer_stream=stream_ptr,
                    )
            out4d[i : i + 1] = oi

        sample = out4d.to(dtype=orig_dtype)
        if return_dict:
            return Transformer2DModelOutput(sample=sample)
        return (sample,)


__all__ = [
    "QuantFuncZImageTransformer2DModel",
    "validate_zimage_checkpoint",
]
