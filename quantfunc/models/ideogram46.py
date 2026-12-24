"""Drop-in Ideogram 4.6 dev 4D transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from quantfunc.core.checkpoint import (
    PresetMetadata,
    bundled_preset_dir,
    probe_or_verify_sealed_family_header,
    sniff_safetensors_header,
)
from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.config import DEFAULT_MAX_CONTEXT_SEQ
from quantfunc.core.registry import register_model
from quantfunc.models.base import (
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.capi import QF_MAX_STEP_REF_AREA, QF_MAX_STEP_REFS

_RANK_1D = 1
_RANK_2D = 2
_RANK_3D = 3
_RANK_4D = 4

_EXPECTED_SOURCE_CLASS = "Ideogram46Transformer2DModel"
_REQUIRED_HEADER_KEYS: tuple[str, ...] = (
    "ref_latent_proj.weight",
    "reference_latent_indicator.weight",
    "embed_image_indicator.weight",
    "input_proj.weight",
)
_STRIP_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
)
_DISALLOWED_KWARGS: tuple[str, ...] = (
    "audio_hidden_states",
    "audio_encoder_hidden_states",
    "audio_timestep",
    "av_conditions",
    "av_conds",
    "control",
    "controlnet_block_samples",
    "controlnet_single_block_samples",
    "concat_latent_image",
    "control_latents",
    "c_concat",
    "ref_latents_method",
    "rope_options",
    "context_attention_bias",
    "pooled_output",
    "siglip_feats",
    "ref_contexts",
    "clip_vision_outputs",
    "unclip_conditioning",
    "denoise_mask",
    "inpaint_mask",
    "connectors_path",
)


def load_ideogram46_preset_doc() -> dict[str, Any]:
    """Load the bundled Ideogram 4.6 dev preset.json metadata dict."""
    preset_path = Path(bundled_preset_dir("ideogram46")) / "preset.json"
    if not preset_path.is_file():
        raise FileNotFoundError(f"Ideogram 4.6 preset.json missing: {preset_path}")
    with open(preset_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError(f"Ideogram 4.6 preset.json must be a JSON object: {preset_path}")
    return doc


def _strip_prefix(key: str) -> str:
    for prefix in _STRIP_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _resolve_positive_int(config: Mapping[str, Any], key: str, fallback: Any = None) -> int:
    val = config.get(key)
    if val is None:
        val = fallback
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Ideogram 4.6 config missing positive int {key!r}: {val!r}")
    return int(val)


def validate_ideogram46_checkpoint(
    weights_path: str | None,
    *,
    expected_in_channels: int | None = None,
    lib: Any = None,
) -> None:
    """Fail-closed safetensors header check: accepts Ideogram 4.6 dev, rejects legacy Ideogram 4.0."""
    if not (
        isinstance(weights_path, str)
        and weights_path
        and weights_path.lower().endswith(".safetensors")
        and os.path.isfile(weights_path)
    ):
        return

    probe = probe_or_verify_sealed_family_header(weights_path, "ideogram46", lib=lib)
    if probe["is_sealed"]:
        return

    header = sniff_safetensors_header(weights_path)
    if not header:
        raise ValueError(f"Ideogram 4.6 checkpoint header could not be read or is empty: {weights_path}")

    meta = header.get("__metadata__")
    if isinstance(meta, Mapping) and "source_config" in meta:
        raw_sc = meta.get("source_config")
        if isinstance(raw_sc, str):
            try:
                sc = json.loads(raw_sc)
            except ValueError as exc:
                raise ValueError(
                    f"Ideogram 4.6 checkpoint has invalid metadata.source_config JSON: {weights_path}"
                ) from exc
        elif isinstance(raw_sc, Mapping):
            sc = raw_sc
        else:
            sc = None
        if not isinstance(sc, Mapping):
            raise ValueError(
                f"Ideogram 4.6 checkpoint metadata.source_config must be a JSON object: {weights_path}"
            )
        cls_name = sc.get("_class_name")
        if cls_name is not None and str(cls_name) != _EXPECTED_SOURCE_CLASS:
            raise ValueError(
                f"Ideogram 4.6 checkpoint metadata.source_config._class_name={cls_name!r} "
                f"!= {_EXPECTED_SOURCE_CLASS!r} (legacy Ideogram 4.0 is unsupported)"
            )

    stripped: dict[str, Any] = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        stripped[_strip_prefix(k)] = v

    missing = [k for k in _REQUIRED_HEADER_KEYS if k not in stripped]
    if missing:
        raise ValueError(
            f"Ideogram 4.6 checkpoint missing required tensor(s) {missing} "
            f"(legacy Ideogram 4.0 is unsupported): {weights_path}"
        )

    if expected_in_channels is not None:
        entry = stripped.get("input_proj.weight")
        shape = entry.get("shape") if isinstance(entry, Mapping) else None
        if (
            not isinstance(shape, list)
            or len(shape) != _RANK_2D
            or isinstance(shape[1], bool)
            or not isinstance(shape[1], int)
            or int(shape[1]) != int(expected_in_channels)
        ):
            raise ValueError(
                f"Ideogram 4.6 checkpoint input_proj.weight shape {shape!r} does not match "
                f"in_channels={expected_in_channels}"
            )


def _trim_context_by_mask(
    ctx_row: torch.Tensor,
    mask_row: torch.Tensor | None,
    *,
    has_refs: bool,
    assistant_prompt_tokens: int,
) -> tuple[torch.Tensor | None, int]:
    seq_len = int(ctx_row.shape[1])
    if mask_row is None:
        if has_refs and seq_len <= assistant_prompt_tokens:
            raise ValueError(
                f"Ideogram 4.6 context length ({seq_len}) must exceed assistant_prompt_tokens "
                f"({assistant_prompt_tokens}) when ref_latents are provided"
            )
        return ctx_row.contiguous(), seq_len

    cpu_mask = mask_row.detach().to(device="cpu")
    if cpu_mask.is_floating_point() and not bool(torch.isfinite(cpu_mask).all().item()):
        raise ValueError("Ideogram 4.6 encoder_attention_mask contains non-finite values")
    active = cpu_mask != 0
    eff_len = int(active.sum().item())
    if eff_len == 0:
        if has_refs:
            raise ValueError(
                "Ideogram 4.6 all-zero encoder_attention_mask (eff_len=0) cannot be used with ref_latents"
            )
        return None, 0
    if not bool(active[:eff_len].all().item()):
        raise ValueError(
            "Ideogram 4.6 encoder_attention_mask contains a non-trailing zero hole; only contiguous "
            "prefix masks with trailing zero padding are supported"
        )
    if has_refs and eff_len <= assistant_prompt_tokens:
        raise ValueError(
            f"Ideogram 4.6 effective context length ({eff_len}) must exceed assistant_prompt_tokens "
            f"({assistant_prompt_tokens}) when ref_latents are provided"
        )
    if eff_len == seq_len:
        return ctx_row.contiguous(), eff_len
    return ctx_row[:, :eff_len, :].contiguous(), eff_len


@register_model(
    arch="ideogram46",
    pipeline_classes=("Ideogram46Pipeline", "QuantFuncIdeogram46Pipeline"),
    transformer_classes=("Ideogram46Transformer2DModel", "QuantFuncIdeogram46Transformer2DModel"),
    engine_arch="ideogram46",
    supports_vae_path=True,
    supports_refs_speedup=True,
)
class QuantFuncIdeogram46Transformer2DModel(QuantFuncBaseTransformer):
    """Drop-in Ideogram 4.6 dev 4D transformer supporting T2I, image-only, and multi-reference editing."""

    model_arch: str = "ideogram46"
    _supports_condition_select: bool = True
    _DENSE_REFINE_ATTENTION_BACKEND: str = "fp16"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        preset_doc = load_ideogram46_preset_doc()
        self._in_channels_val: int = _resolve_positive_int(self.config, "in_channels")
        self._llm_dim_val: int = _resolve_positive_int(self.config, "llm_features_dim")
        self._assistant_prompt_tokens_val: int = _resolve_positive_int(
            self.config, "assistant_prompt_tokens", preset_doc.get("assistant_prompt_tokens")
        )
        self._ref_patch_size_val: int = _resolve_positive_int(
            self.config, "ref_patch_size", preset_doc.get("ref_patch_size")
        )
        validate_ideogram46_checkpoint(self._weights_path, expected_in_channels=self._in_channels_val, lib=self._lib)

    @property
    def in_channels(self) -> int:
        return self._in_channels_val

    @property
    def latent_channels(self) -> int:
        return self._in_channels_val

    @property
    def llm_features_dim(self) -> int:
        return self._llm_dim_val

    @property
    def assistant_prompt_tokens(self) -> int:
        return self._assistant_prompt_tokens_val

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
        in_ch = _resolve_positive_int(config, "in_channels")
        _resolve_positive_int(config, "llm_features_dim")
        validate_ideogram46_checkpoint(weights_path, expected_in_channels=in_ch, lib=kwargs.get("_native_lib"))
        return {}

    def _build_base_session_options(
        self,
        *,
        has_refs: bool = False,
        batch: int = 1,
        single_cond_group: bool = True,
        sigmas: Sequence[float] | None = None,
        total_steps: int | None = None,
    ) -> dict[str, Any]:
        opts = super()._build_base_session_options(
            has_refs=has_refs,
            batch=batch,
            single_cond_group=single_cond_group,
            sigmas=sigmas,
            total_steps=total_steps,
        )
        # Map 'auto' -> 'fp16' for head_dim=256 exact attention; forward explicit quantized backends verbatim
        # so the engine fails closed with CA_OPT_AB_D256.
        if opts.get("attention_backend") == "auto":
            opts["attention_backend"] = "fp16"
        return opts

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
                f"Ideogram 4.6 ref_latents must be a Tensor or Sequence[Tensor], got {type(ref_latents).__name__}"
            )
        if not refs:
            return []
        if len(refs) > QF_MAX_STEP_REFS:
            raise ValueError(
                f"Ideogram 4.6 ref_latents count ({len(refs)}) exceeds QF_MAX_STEP_REFS ({QF_MAX_STEP_REFS})"
            )
        in_ch = self._in_channels_val
        total_area = 0
        for idx, ref in enumerate(refs):
            if not torch.is_tensor(ref) or ref.ndim != _RANK_4D:
                raise ValueError(f"Ideogram 4.6 ref_latents[{idx}] must be a 4D Tensor [B, C, H, W]")
            if not ref.is_floating_point():
                raise ValueError(f"Ideogram 4.6 ref_latents[{idx}] must be floating point, got {ref.dtype}")
            rb, rc, rh, rw = (int(d) for d in ref.shape)
            if rb not in (1, batch) or rc != in_ch or rh <= 0 or rw <= 0:
                raise ValueError(
                    f"Ideogram 4.6 ref_latents[{idx}] shape {tuple(ref.shape)} invalid "
                    f"(expected B in {{1, {batch}}}, C={in_ch}, positive H/W)"
                )
            total_area += rh * rw
            if total_area > QF_MAX_STEP_REF_AREA:
                raise ValueError(
                    f"Ideogram 4.6 total ref_latents area ({total_area}) exceeds {QF_MAX_STEP_REF_AREA}"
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        encoder_attention_mask: torch.Tensor | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        image_slots: Sequence[int] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        ref_pixels: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        return_dict: bool = True,
        **extra_kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        """Run one Ideogram 4.6 dev denoising step (T2I, image-only unconditional, or multi-reference edit)."""
        for k in _DISALLOWED_KWARGS:
            if extra_kwargs.pop(k, None) is not None:
                raise ValueError(f"Ideogram 4.6 does not support '{k}'")
        if extra_kwargs:
            raise ValueError(f"Ideogram 4.6 unsupported forward kwargs: {sorted(extra_kwargs)}")

        if not torch.is_tensor(hidden_states) or hidden_states.ndim != _RANK_4D:
            raise ValueError(
                "Ideogram 4.6 expects 4D hidden_states [B, C, H, W], got "
                f"{tuple(hidden_states.shape) if torch.is_tensor(hidden_states) else type(hidden_states).__name__}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(f"Ideogram 4.6 hidden_states must be floating point, got {hidden_states.dtype}")
        if timestep is None:
            raise ValueError("Ideogram 4.6 forward requires timestep")

        batch, raw_c, lat_h, lat_w = (int(d) for d in hidden_states.shape)
        if batch < 1 or raw_c != self._in_channels_val or lat_h <= 0 or lat_w <= 0:
            raise ValueError(
                f"Ideogram 4.6 invalid hidden_states shape {tuple(hidden_states.shape)}; "
                f"expected [B>=1, {self._in_channels_val}, H>0, W>0]"
            )

        refs = self._validate_ref_latents(ref_latents, batch=batch)
        has_refs = len(refs) > 0
        if image_slots is not None:
            if len(image_slots) != len(refs) or any(
                isinstance(s, bool) or not isinstance(s, int) or s != 0 for s in image_slots
            ):
                raise ValueError(
                    "Ideogram 4.6 uses slotless reference latents (image_slots must be None or all zeros)"
                )
        if encoder_hidden_states is None and has_refs:
            raise ValueError("Ideogram 4.6 ref_latents require encoder_hidden_states")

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

        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_dtype
        x_in = hidden_states if hidden_states.dtype == act_dtype else hidden_states.to(dtype=act_dtype)

        trimmed_rows: list[torch.Tensor | None] = []
        if encoder_hidden_states is not None:
            if not torch.is_tensor(encoder_hidden_states) or encoder_hidden_states.ndim != _RANK_3D:
                raise ValueError(
                    f"Ideogram 4.6 encoder_hidden_states must be 3D [B, S, {self._llm_dim_val}]"
                )
            cb, seq_len, cdim = (int(d) for d in encoder_hidden_states.shape)
            if cb not in (1, batch) or cdim != self._llm_dim_val:
                raise ValueError(
                    f"Ideogram 4.6 encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} "
                    f"invalid (expected B in {{1, {batch}}}, D={self._llm_dim_val})"
                )
            ctx_in = (
                encoder_hidden_states
                if (encoder_hidden_states.dtype == act_dtype and encoder_hidden_states.device == dev)
                else encoder_hidden_states.to(device=dev, dtype=act_dtype)
            )
            if encoder_attention_mask is not None:
                if not torch.is_tensor(encoder_attention_mask):
                    raise ValueError(
                        f"Ideogram 4.6 encoder_attention_mask must be a Tensor, got {type(encoder_attention_mask).__name__}"
                    )
                if encoder_attention_mask.ndim not in (_RANK_1D, _RANK_2D):
                    raise ValueError(
                        f"Ideogram 4.6 encoder_attention_mask must be 1D or 2D, got {tuple(encoder_attention_mask.shape)}"
                    )
                if encoder_attention_mask.ndim == _RANK_2D and int(encoder_attention_mask.shape[0]) not in (1, batch):
                    raise ValueError(
                        f"Ideogram 4.6 encoder_attention_mask batch ({int(encoder_attention_mask.shape[0])}) "
                        f"must be 1 or {batch}"
                    )
                if int(encoder_attention_mask.shape[-1]) != seq_len:
                    raise ValueError(
                        f"Ideogram 4.6 encoder_attention_mask length ({int(encoder_attention_mask.shape[-1])}) "
                        f"!= encoder_hidden_states length ({seq_len})"
                    )
            for i in range(batch):
                row_ctx = ctx_in[i : i + 1] if cb > 1 else ctx_in[0:1]
                mask_row: torch.Tensor | None = None
                if encoder_attention_mask is not None:
                    mask_row = (
                        encoder_attention_mask
                        if encoder_attention_mask.ndim == _RANK_1D
                        else (encoder_attention_mask[i] if int(encoder_attention_mask.shape[0]) > 1 else encoder_attention_mask[0])
                    )
                ci, _ = _trim_context_by_mask(
                    row_ctx,
                    mask_row,
                    has_refs=has_refs,
                    assistant_prompt_tokens=self._assistant_prompt_tokens_val,
                )
                trimmed_rows.append(ci)
        else:
            trimmed_rows = [None] * batch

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
        geom_key = (raw_c, lat_h, lat_w, has_refs, select_sig, sched_sig)
        stream_ptr = self._producer_stream_ptr(x_in)
        out4d = torch.empty_like(x_in)
        zero_slots = [0] * len(refs)

        if self._can_attempt_cfg_parallel_b2(batch=batch, sigmas=sigmas):
            sig0 = float(sigmas[0])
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

            def _exec_ideo_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor | None) -> None:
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

            b2_ok = False
            if trimmed_rows[0] is not None and trimmed_rows[1] is not None and encoder_hidden_states is not None:
                idx1 = 1 if int(encoder_hidden_states.shape[0]) > 1 else 0
                fp0 = self._context_fingerprint((encoder_hidden_states, encoder_attention_mask), 0)
                fp1 = self._context_fingerprint((encoder_hidden_states, encoder_attention_mask), idx1)
                b2_ok = self._run_cfg_parallel_b2(
                    c0=trimmed_rows[0],
                    c1=trimmed_rows[1],
                    sig0_id=fp0,
                    sig1_id=fp1,
                    sigma=sig0,
                    opts=opts,
                    geometry_key=geom_key,
                    width=pixel_w,
                    height=pixel_h,
                    producer_stream=stream_ptr,
                    prepare_and_run=_exec_ideo_b2,
                )
            elif trimmed_rows[0] is None and trimmed_rows[1] is None:
                cond_qf_dtype = _torch_dtype_to_qf(x_in.dtype)
                pair_sig: Any = (
                    (self._active_cache_context, "image_only")
                    if self._active_cache_context is not None
                    else ("image_only", "b2")
                )
                with self._step_error_cleanup():
                    step_idx, total_steps, ctx_key = self._ensure_session_step(
                        width=pixel_w,
                        height=pixel_h,
                        sigma=sig0,
                        max_context_dims=(0, 0, 0),
                        cond_dtype=cond_qf_dtype,
                        options=opts,
                        geometry_key=geom_key,
                        ctx_identity=pair_sig,
                        producer_stream=stream_ptr,
                        preserve_ctx_state_on_options_rotate=True,
                    )
                    _exec_ideo_b2(step_idx, total_steps, ctx_key, None)
                b2_ok = True

            if b2_ok:
                sample = out4d.to(dtype=orig_dtype)
                if return_dict:
                    return Transformer2DModelOutput(sample=sample)
                return (sample,)

        for i in range(batch):
            with self._step_error_cleanup():
                xi = x_in[i : i + 1].contiguous()
                oi = self._ensure_scratch("ideogram46_out", tuple(xi.shape), xi.dtype, dev)
                ci = trimmed_rows[i]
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

                if ci is not None:
                    max_ctx_dims = (1, max(int(ci.shape[1]), int(DEFAULT_MAX_CONTEXT_SEQ)), int(ci.shape[2]))
                    cond_qf_dtype = _torch_dtype_to_qf(ci.dtype)

                    def _ctx_id(idx: int = i) -> Any:
                        return self._context_fingerprint(
                            (encoder_hidden_states, encoder_attention_mask), idx
                        )
                else:
                    max_ctx_dims = (0, 0, 0)
                    cond_qf_dtype = _torch_dtype_to_qf(xi.dtype)

                    def _ctx_id(idx: int = i) -> Any:
                        if self._active_cache_context is not None:
                            return (self._active_cache_context, idx)
                        return ("image_only", idx)

                step_idx, total_steps, ctx_key = self._ensure_session_step(
                    width=pixel_w,
                    height=pixel_h,
                    sigma=sig_i,
                    max_context_dims=max_ctx_dims,
                    cond_dtype=cond_qf_dtype,
                    options=opts,
                    geometry_key=geom_key,
                    ctx_identity_factory=_ctx_id,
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
    "QuantFuncIdeogram46Transformer2DModel",
    "load_ideogram46_preset_doc",
    "validate_ideogram46_checkpoint",
]
