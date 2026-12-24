"""Drop-in FLUX.3 Image (5.6B Base & Distilled) 4D transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import json
import math
import os
import re
import struct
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
from quantfunc.core.session import SamplingSession
from quantfunc.models.base import (
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.capi import (
    QF_MAX_STEP_REF_AREA,
    QF_MAX_STEP_REFS,
)
from quantfunc.native.handle import (
    FLOAT32_MAX,
    FLUX3_REF_LATENTS_METHODS,
    MAX_SAMPLE_SIGMAS_LEN,
    MIN_SAMPLE_SIGMAS_LEN,
)
from quantfunc.native.loader import device_supports_native_bf16

_RANK_1D = 1
_RANK_2D = 2
_RANK_3D = 3
_RANK_4D = 4

_FLUX3_REF_LATENTS_METHODS: frozenset[str] = FLUX3_REF_LATENTS_METHODS

_STRIP_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
)

_BLOCK_PREFIX_RE = re.compile(
    r"^((?:content_mode_blocks\.(?:image|image_cond)|txt_mode_blocks|single_blocks)\.\d+\.)"
)

_DISALLOWED_KWARGS: tuple[str, ...] = (
    "guidance",
    "rope_options",
    "audio_hidden_states",
    "audio_encoder_hidden_states",
    "audio_timestep",
    "audio_dims",
    "audio_scale",
    "audio_cond_noise_aug",
    "audio_reference_active",
    "av_conditions",
    "av_conds",
    "av_sigma_shift_video",
    "av_sigma_shift_audio",
    "text_vision_row_ranges",
    "control",
    "controlnet_block_samples",
    "controlnet_single_block_samples",
    "concat_latent_image",
    "control_latents",
    "c_concat",
    "context_attention_bias",
    "context_attention_biases",
    "pooled_output",
    "siglip_feats",
    "ref_contexts",
    "clip_vision_outputs",
    "unclip_conditioning",
    "denoise_mask",
    "inpaint_mask",
    "connectors_path",
    "attention_mask",
    "attention_mask_img_shape",
    "view_grid",
    "token_masks",
    "reference_views",
    "keyframes",
)


def load_flux3_preset_doc() -> dict[str, Any]:
    """Load the bundled FLUX.3 preset.json metadata dict."""
    preset_path = Path(bundled_preset_dir("flux3")) / "preset.json"
    if not preset_path.is_file():
        raise FileNotFoundError(f"FLUX.3 preset.json missing: {preset_path}")
    with open(preset_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError(f"FLUX.3 preset.json must be a JSON object: {preset_path}")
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
        raise ValueError(f"FLUX.3 config missing positive int {key!r}: {val!r}")
    return int(val)


def _to_finite_f32(val: Any, *, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"FLUX.3 {field} must be a finite number, got {val!r}")
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"FLUX.3 {field} out of float range: {val!r}") from exc
    if not math.isfinite(fval) or abs(fval) > FLOAT32_MAX:
        raise ValueError(f"FLUX.3 {field} must be finite in float32 range, got {val!r}")
    try:
        packed = struct.pack("<f", fval)
    except OverflowError as exc:
        raise ValueError(f"FLUX.3 {field} exceeds float32 range: {val!r}") from exc
    out = struct.unpack("<f", packed)[0]
    if not math.isfinite(out) or abs(out) > FLOAT32_MAX:
        raise ValueError(f"FLUX.3 {field} exceeds float32 finite bounds: {val!r}")
    return 0.0 if out == 0.0 else out


def _validate_ref_latents_method(method: Any) -> str | None:
    if method is None:
        return None
    if not isinstance(method, str):
        raise ValueError(
            f"FLUX.3 ref_latents_method must be a string in {sorted(_FLUX3_REF_LATENTS_METHODS)}, got {method!r}"
        )
    norm = method.strip()
    if norm not in _FLUX3_REF_LATENTS_METHODS:
        raise ValueError(
            f"Unsupported FLUX.3 ref_latents_method {method!r}; "
            f"allowed: {sorted(_FLUX3_REF_LATENTS_METHODS)}"
        )
    return norm


def _validate_sample_sigmas(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if torch.is_tensor(raw):
        if raw.dtype == torch.bool or not raw.is_floating_point() or raw.ndim != _RANK_1D:
            raise ValueError(
                f"FLUX.3 sample_sigmas tensor must be 1D floating point, got dtype={raw.dtype} ndim={raw.ndim}"
            )
        seq = raw.detach().to(device="cpu", dtype=torch.float32).tolist()
    elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        seq = list(raw)
    else:
        raise ValueError(f"FLUX.3 sample_sigmas must be a Sequence[float] or 1D Tensor, got {type(raw).__name__}")

    if not (MIN_SAMPLE_SIGMAS_LEN <= len(seq) <= MAX_SAMPLE_SIGMAS_LEN):
        raise ValueError(
            f"FLUX.3 sample_sigmas length ({len(seq)}) must be in "
            f"[{MIN_SAMPLE_SIGMAS_LEN}, {MAX_SAMPLE_SIGMAS_LEN}]"
        )
    out: list[float] = []
    prev: float | None = None
    for idx, el in enumerate(seq):
        f32 = _to_finite_f32(el, field=f"sample_sigmas[{idx}]")
        if f32 < 0.0:
            raise ValueError(f"FLUX.3 sample_sigmas[{idx}] must be >= 0.0, got {f32!r}")
        if prev is not None and prev < f32:
            raise ValueError(
                f"FLUX.3 sample_sigmas must be monotonically non-increasing "
                f"(index {idx - 1}: {prev} < index {idx}: {f32})"
            )
        prev = f32
        out.append(f32)
    return out


def _extract_2d_shape(header: Mapping[str, Any], candidates: Sequence[str]) -> tuple[int, int] | None:
    for name in candidates:
        entry = header.get(name)
        shape = entry.get("shape") if isinstance(entry, Mapping) else None
        if (
            isinstance(shape, list)
            and len(shape) == _RANK_2D
            and not isinstance(shape[0], bool)
            and not isinstance(shape[1], bool)
            and isinstance(shape[0], int)
            and isinstance(shape[1], int)
            and shape[0] > 0
            and shape[1] > 0
        ):
            return (int(shape[0]), int(shape[1]))
    return None


def probe_flux3_header_metadata(
    weights_path: str | None,
    *,
    header: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read lightweight FLUX.3 shape and variant flags (Base vs Distilled flow_map, fused_qkv)."""
    if header is None:
        if not (
            isinstance(weights_path, str)
            and weights_path
            and weights_path.lower().endswith(".safetensors")
            and os.path.isfile(weights_path)
        ):
            return {}
        header = sniff_safetensors_header(weights_path)
    if not header:
        return {}
    stripped = {_strip_prefix(k): v for k, v in header.items() if k != "__metadata__"}
    info: dict[str, Any] = {}
    img_shape = _extract_2d_shape(stripped, ("img_in.weight", "x_embedder.weight"))
    if img_shape is not None:
        info["hidden_size"] = img_shape[0]
        info["in_channels"] = img_shape[1]
    txt_shape = _extract_2d_shape(stripped, ("txt_in.weight", "context_embedder.weight"))
    if txt_shape is not None:
        info["context_in_dim"] = txt_shape[1]
        info.setdefault("hidden_size", txt_shape[0])
    info["flow_map"] = any(
        k.startswith(("target_time_in.", "target_timestep_embedder.")) for k in stripped
    )
    info["fused_qkv"] = any(".qkv." in k or ".to_qkv." in k for k in stripped)
    return info


def validate_flux3_checkpoint(
    weights_path: str | None,
    *,
    expected_in_channels: int | None = None,
    lib: Any = None,
) -> dict[str, Any]:
    """Fail-closed safetensors header check: validates FLUX.3 anchors and rejects mixed fused+split QKV blocks."""
    if not (
        isinstance(weights_path, str)
        and weights_path
        and weights_path.lower().endswith(".safetensors")
        and os.path.isfile(weights_path)
    ):
        return {}

    probe = probe_or_verify_sealed_family_header(weights_path, "flux3", lib=lib)
    if probe["is_sealed"]:
        return {"sealed": True, "tier": probe["tier"]}

    header = sniff_safetensors_header(weights_path)
    if not header:
        raise ValueError(f"FLUX.3 checkpoint header could not be read or is empty: {weights_path}")

    preset_doc = load_flux3_preset_doc()
    all_groups = preset_doc.get("all_tensor_hints") or ()
    exclude_hints = tuple(preset_doc.get("exclude_tensor_hints") or ())

    stripped = {_strip_prefix(k): v for k, v in header.items() if k != "__metadata__"}
    keys = list(stripped.keys())

    for ex in exclude_hints:
        if any(ex in k for k in keys):
            raise ValueError(
                f"FLUX.3 checkpoint contains excluded non-FLUX.3 tensor pattern {ex!r}: {weights_path}"
            )

    missing_groups: list[list[str]] = []
    for grp in all_groups:
        alts = [grp] if isinstance(grp, str) else list(grp)
        matched = any(k.startswith(pfx) for k in keys for pfx in alts)
        if not matched:
            missing_groups.append(alts)
    if missing_groups:
        raise ValueError(
            f"FLUX.3 checkpoint missing required conjunctive anchor groups {missing_groups}: {weights_path}"
        )

    block_flags: dict[str, list[bool]] = {}
    for k in keys:
        m = _BLOCK_PREFIX_RE.match(k)
        if m is None:
            continue
        blk = m.group(1)
        tail = k[len(blk) :]
        flags = block_flags.setdefault(blk, [False, False])
        if ".qkv." in tail or tail.startswith("qkv.") or ".to_qkv." in tail:
            flags[0] = True
        if any(tok in tail for tok in (".q_proj.", ".k_proj.", ".v_proj.", ".to_q.", ".to_k.", ".to_v.")):
            flags[1] = True

    mixed_blocks = sorted(blk for blk, (has_f, has_s) in block_flags.items() if has_f and has_s)
    if mixed_blocks:
        raise ValueError(
            f"FLUX.3 checkpoint mixes fused .qkv and split .q_proj/.k_proj/.v_proj in block(s) "
            f"{mixed_blocks}: {weights_path}"
        )

    info = probe_flux3_header_metadata(weights_path, header=header)
    if expected_in_channels is not None and "in_channels" in info:
        if int(info["in_channels"]) != int(expected_in_channels):
            raise ValueError(
                f"FLUX.3 checkpoint img_in/x_embedder in_channels={info['in_channels']} "
                f"does not match expected {expected_in_channels}"
            )
    return info


@register_model(
    arch="flux3",
    pipeline_classes=("Flux3Pipeline", "QuantFuncFlux3Pipeline"),
    transformer_classes=("Flux3Transformer2DModel", "QuantFuncFlux3Transformer2DModel"),
    engine_arch="flux3",
    supports_vae_path=True,
    supports_refs_speedup=True,
    supports_ref_latents_method=True,
)
class QuantFuncFlux3Transformer2DModel(QuantFuncBaseTransformer):
    """Drop-in FLUX.3 Image (5.6B Base & Distilled flow-map) 4D transformer."""

    model_arch: str = "flux3"
    _supports_condition_select: bool = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        header_info = validate_flux3_checkpoint(self._weights_path, lib=self._lib)

        self._in_channels_val: int = _resolve_positive_int(
            self.config, "in_channels", header_info.get("in_channels")
        )
        if "in_channels" in header_info and int(header_info["in_channels"]) != self._in_channels_val:
            raise ValueError(
                f"FLUX.3 checkpoint in_channels={header_info['in_channels']} != config {self._in_channels_val}"
            )
        self._context_in_dim_val: int = _resolve_positive_int(
            {"context_in_dim": header_info.get("context_in_dim")},
            "context_in_dim",
            self.config.get("context_in_dim"),
        )
        self._flow_map_val: bool = bool(
            header_info["flow_map"]
            if "flow_map" in header_info
            else self.config.get("flow_map", False)
        )
        self._fused_qkv_val: bool = bool(
            header_info["fused_qkv"]
            if "fused_qkv" in header_info
            else self.config.get("fused_qkv", False)
        )
        self._active_sample_sigmas: list[float] | None = None
        self._active_ref_latents_method: str | None = None
        self._persistent_ref_latents_method: str | None = None

    @property
    def in_channels(self) -> int:
        return self._in_channels_val

    @property
    def latent_channels(self) -> int:
        return self._in_channels_val

    @property
    def context_in_dim(self) -> int:
        return self._context_in_dim_val

    @property
    def flow_map(self) -> bool:
        return self._flow_map_val

    @property
    def fused_qkv(self) -> bool:
        return self._fused_qkv_val

    def set_sample_sigmas(self, sample_sigmas: Sequence[float] | torch.Tensor | None) -> list[float] | None:
        self._active_sample_sigmas = _validate_sample_sigmas(sample_sigmas)
        return list(self._active_sample_sigmas) if self._active_sample_sigmas is not None else None

    def set_ref_latents_method(self, method: str | None, *, persistent: bool = False) -> str | None:
        validated = _validate_ref_latents_method(method)
        self._active_ref_latents_method = validated
        if persistent:
            self._persistent_ref_latents_method = validated
        return validated

    def reset_request_state(self) -> None:
        super().reset_request_state()
        self._active_sample_sigmas = None
        self._active_ref_latents_method = self._persistent_ref_latents_method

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
        validate_flux3_checkpoint(weights_path, expected_in_channels=in_ch, lib=kwargs.get("_native_lib"))
        return {}

    def _step_input_dtype(self, tensor: torch.Tensor) -> torch.dtype:
        """Select native execution dtype; force FP32 IO when GPU lacks native BF16 support."""
        if not device_supports_native_bf16(
            tensor.device,
            lib=self._lib,
            device_id=self._device_id,
        ):
            return torch.float32
        if self.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return self.dtype
        return tensor.dtype

    def _resolve_effective_sample_sigmas(
        self,
        explicit_sigmas: Sequence[float] | torch.Tensor | None,
    ) -> list[float] | None:
        if explicit_sigmas is not None:
            return _validate_sample_sigmas(explicit_sigmas)
        if self._active_sample_sigmas is not None:
            return list(self._active_sample_sigmas)
        explicit_sess = getattr(self._session_tracker, "_explicit_session", None)
        if explicit_sess is not None and getattr(explicit_sess, "sigmas", None) is not None:
            return _validate_sample_sigmas(explicit_sess.sigmas)
        if self._staged_schedule is not None and self._staged_schedule.sigmas is not None:
            return _validate_sample_sigmas(self._staged_schedule.sigmas)
        if self._sol_sigmas is not None:
            return _validate_sample_sigmas(self._sol_sigmas)
        return None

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
                f"FLUX.3 ref_latents must be a Tensor or Sequence[Tensor], got {type(ref_latents).__name__}"
            )
        if not refs:
            return []
        if len(refs) > QF_MAX_STEP_REFS:
            raise ValueError(
                f"FLUX.3 ref_latents count ({len(refs)}) exceeds QF_MAX_STEP_REFS ({QF_MAX_STEP_REFS})"
            )
        in_ch = self._in_channels_val
        total_area = 0
        for idx, ref in enumerate(refs):
            if not torch.is_tensor(ref) or ref.ndim != _RANK_4D:
                raise ValueError(f"FLUX.3 ref_latents[{idx}] must be a 4D Tensor [B, C, H, W]")
            if not ref.is_floating_point():
                raise ValueError(f"FLUX.3 ref_latents[{idx}] must be floating point, got {ref.dtype}")
            rb, rc, rh, rw = (int(d) for d in ref.shape)
            if rb not in (1, batch) or rc != in_ch or rh <= 0 or rw <= 0:
                raise ValueError(
                    f"FLUX.3 ref_latents[{idx}] shape {tuple(ref.shape)} invalid "
                    f"(expected B in {{1, {batch}}}, C={in_ch}, positive H/W)"
                )
            total_area += rh * rw
            if total_area > QF_MAX_STEP_REF_AREA:
                raise ValueError(
                    f"FLUX.3 total ref_latents area ({total_area}) exceeds {QF_MAX_STEP_REF_AREA}"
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

    def sampling_session(
        self,
        *,
        width: int,
        height: int,
        num_steps: int,
        max_context_dims: tuple[int, int, int] = (0, 0, 0),
        cond_dtype: torch.dtype | int | None = None,
        options: Mapping[str, Any] | None = None,
        sigmas: Sequence[float] | None = None,
        do_cfg: bool = False,
        has_refs: bool = False,
        batch: int = 1,
        sample_sigmas: Sequence[float] | torch.Tensor | None = None,
    ) -> SamplingSession:
        extra_opts: dict[str, Any] = dict(options) if options else {}
        eff_ss = _validate_sample_sigmas(sample_sigmas if sample_sigmas is not None else sigmas)
        if eff_ss is not None:
            extra_opts.setdefault("sample_sigmas", eff_ss)
        elif self._flow_map_val and "sample_sigmas" not in extra_opts:
            raise ValueError("F3_SSIG_REQ: FLUX.3 Distilled (flow_map=True) requires sample_sigmas")
        return super().sampling_session(
            width=width,
            height=height,
            num_steps=num_steps,
            max_context_dims=max_context_dims,
            cond_dtype=cond_dtype,
            options=extra_opts,
            sigmas=eff_ss if eff_ss is not None else sigmas,
            do_cfg=do_cfg,
            has_refs=has_refs,
            batch=batch,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        sample_sigmas: Sequence[float] | torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        ref_latents_method: str | None = None,
        image_slots: Sequence[int] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        ref_pixels: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        return_dict: bool = True,
        **extra_kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        """Run one FLUX.3 denoising step (Base variable-length CFG or Distilled flow_map)."""
        for k in _DISALLOWED_KWARGS:
            if extra_kwargs.pop(k, None) is not None:
                raise ValueError(f"FLUX.3 does not support '{k}'")
        if extra_kwargs:
            raise ValueError(f"FLUX.3 unsupported forward kwargs: {sorted(extra_kwargs)}")

        if not torch.is_tensor(hidden_states) or hidden_states.ndim != _RANK_4D:
            raise ValueError(
                "FLUX.3 expects 4D hidden_states [B, C, H, W], got "
                f"{tuple(hidden_states.shape) if torch.is_tensor(hidden_states) else type(hidden_states).__name__}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(f"FLUX.3 hidden_states must be floating point, got {hidden_states.dtype}")
        if timestep is None:
            raise ValueError("FLUX.3 forward requires timestep")
        if not torch.is_tensor(encoder_hidden_states) or encoder_hidden_states.ndim != _RANK_3D:
            raise ValueError(
                f"FLUX.3 requires 3D encoder_hidden_states [B, L, {self._context_in_dim_val}]"
            )
        if not encoder_hidden_states.is_floating_point():
            raise ValueError(
                f"FLUX.3 encoder_hidden_states must be floating point, got {encoder_hidden_states.dtype}"
            )

        batch, raw_c, lat_h, lat_w = (int(d) for d in hidden_states.shape)
        if batch < 1 or raw_c != self._in_channels_val or lat_h <= 0 or lat_w <= 0:
            raise ValueError(
                f"FLUX.3 invalid hidden_states shape {tuple(hidden_states.shape)}; "
                f"expected [B>=1, {self._in_channels_val}, H>0, W>0]"
            )

        cb, seq_len, cdim = (int(d) for d in encoder_hidden_states.shape)
        if cb not in (1, batch) or seq_len <= 0 or cdim != self._context_in_dim_val:
            raise ValueError(
                f"FLUX.3 encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} "
                f"invalid (expected B in {{1, {batch}}}, L>0, D={self._context_in_dim_val})"
            )

        eff_sample_sigmas = self._resolve_effective_sample_sigmas(sample_sigmas)
        if self._flow_map_val and not eff_sample_sigmas:
            raise ValueError(
                "F3_SSIG_REQ: FLUX.3 Distilled (flow_map=True) requires non-empty sample_sigmas"
            )

        eff_ref_method = (
            _validate_ref_latents_method(ref_latents_method)
            if ref_latents_method is not None
            else self._active_ref_latents_method
        )
        refs = self._validate_ref_latents(ref_latents, batch=batch)
        has_refs = len(refs) > 0
        if image_slots is not None:
            if isinstance(image_slots, str | bytes) or not isinstance(image_slots, Sequence):
                raise ValueError(f"FLUX.3 image_slots must be Sequence[int], got {type(image_slots).__name__}")
            if len(image_slots) != len(refs) or any(
                isinstance(s, bool) or not isinstance(s, int) or s != 0 for s in image_slots
            ):
                raise ValueError(
                    "FLUX.3 uses slotless reference latents (image_slots must be None or all zeros)"
                )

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
            )

        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        act_dtype = self._step_input_dtype(hidden_states)
        x_in = hidden_states if hidden_states.dtype == act_dtype else hidden_states.to(dtype=act_dtype)
        ctx_in = (
            encoder_hidden_states
            if (encoder_hidden_states.dtype == act_dtype and encoder_hidden_states.device == dev)
            else encoder_hidden_states.to(device=dev, dtype=act_dtype)
        )

        if encoder_attention_mask is not None:
            if not torch.is_tensor(encoder_attention_mask) or encoder_attention_mask.ndim not in (
                _RANK_1D,
                _RANK_2D,
            ):
                raise ValueError("FLUX.3 encoder_attention_mask must be a 1D or 2D Tensor")
            if encoder_attention_mask.ndim == _RANK_2D and int(encoder_attention_mask.shape[0]) not in (
                1,
                batch,
            ):
                raise ValueError(
                    f"FLUX.3 encoder_attention_mask batch ({int(encoder_attention_mask.shape[0])}) "
                    f"must be 1 or {batch}"
                )
            if int(encoder_attention_mask.shape[-1]) != seq_len:
                raise ValueError(
                    f"FLUX.3 encoder_attention_mask length ({int(encoder_attention_mask.shape[-1])}) "
                    f"!= encoder_hidden_states length ({seq_len})"
                )

        # FLUX.3 strictly forbids fixed-length zero padding: pass exact unpadded variable-length text tokens.
        prepared_rows: list[torch.Tensor] = []
        for i in range(batch):
            row_ctx = ctx_in[i : i + 1] if cb > 1 else ctx_in[0:1]
            if encoder_attention_mask is not None:
                m_row = (
                    encoder_attention_mask
                    if encoder_attention_mask.ndim == _RANK_1D
                    else (
                        encoder_attention_mask[i]
                        if int(encoder_attention_mask.shape[0]) > 1
                        else encoder_attention_mask[0]
                    )
                )
                active = m_row.detach().to(device="cpu") != 0
                eff_len = int(active.sum().item())
                if eff_len <= 0 or not bool(active[:eff_len].all().item()):
                    raise ValueError(
                        "FLUX.3 encoder_attention_mask must contain >=1 contiguous leading active tokens"
                    )
                row_ctx = row_ctx[:, :eff_len, :]
            prepared_rows.append(row_ctx.contiguous())

        sigmas = self._extract_batch_sigmas(timestep, batch)
        spatial_scale = self._spatial_scale()
        pixel_h = lat_h * spatial_scale
        pixel_w = lat_w * spatial_scale

        ref_geom_key = tuple((int(r.shape[1]), int(r.shape[2]), int(r.shape[3])) for r in refs)
        ss_sig = tuple(eff_sample_sigmas) if eff_sample_sigmas is not None else None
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
        geom_key = (
            raw_c,
            lat_h,
            lat_w,
            has_refs,
            ref_geom_key,
            eff_ref_method,
            ss_sig,
            select_sig,
            sched_sig,
            _torch_dtype_to_qf(act_dtype),
        )
        stream_ptr = self._producer_stream_ptr(x_in)
        out4d = torch.empty_like(x_in)
        zero_slots = [0] * len(refs)

        if self._can_attempt_cfg_parallel_b2(batch=batch, sigmas=sigmas):
            sig0 = float(sigmas[0])
            idx1 = 1 if cb > 1 else 0
            fp0 = self._context_fingerprint((encoder_hidden_states, encoder_attention_mask), 0)
            fp1 = self._context_fingerprint((encoder_hidden_states, encoder_attention_mask), idx1)
            opts = self._build_base_session_options(
                has_refs=has_refs,
                batch=batch,
                single_cond_group=False,
                sigmas=eff_sample_sigmas,
            )
            if eff_sample_sigmas is not None:
                opts["sample_sigmas"] = list(eff_sample_sigmas)
            if eff_ref_method is not None:
                opts["ref_latents_method"] = eff_ref_method
            if step_ref_keep_masks is not None:
                opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in step_ref_keep_masks
                ]
            if cond_select_schedule is not None:
                opts["cond_select_schedule"] = dict(cond_select_schedule)

            def _exec_flux3_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                x_b2 = x_in.contiguous()
                if has_refs:
                    ref_b2 = [r.to(device=dev, dtype=act_dtype).contiguous() for r in refs]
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
                c0=prepared_rows[0],
                c1=prepared_rows[1],
                sig0_id=fp0,
                sig1_id=fp1,
                sigma=sig0,
                opts=opts,
                geometry_key=geom_key,
                width=pixel_w,
                height=pixel_h,
                producer_stream=stream_ptr,
                prepare_and_run=_exec_flux3_b2,
            ):
                sample = out4d if out4d.dtype == orig_dtype else out4d.to(dtype=orig_dtype)
                if return_dict:
                    return Transformer2DModelOutput(sample=sample)
                return (sample,)

        for i in range(batch):
            with self._step_error_cleanup():
                xi = x_in[i : i + 1].contiguous()
                oi = self._ensure_scratch("flux3_out", tuple(xi.shape), xi.dtype, dev)
                ci = prepared_rows[i]
                sig_i = sigmas[i]
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=(batch == 1),
                    sigmas=eff_sample_sigmas,
                )
                if eff_sample_sigmas is not None:
                    opts["sample_sigmas"] = list(eff_sample_sigmas)
                if eff_ref_method is not None:
                    opts["ref_latents_method"] = eff_ref_method
                if step_ref_keep_masks is not None:
                    opts["step_ref_keep_masks"] = [
                        (dict(m) if m is not None else None) for m in step_ref_keep_masks
                    ]
                if cond_select_schedule is not None:
                    opts["cond_select_schedule"] = dict(cond_select_schedule)

                max_ctx_dims = (
                    1,
                    max(int(ci.shape[1]), int(DEFAULT_MAX_CONTEXT_SEQ)),
                    int(ci.shape[2]),
                )
                cond_qf_dtype = _torch_dtype_to_qf(ci.dtype)

                def _ctx_id(idx: int = i) -> Any:
                    return self._context_fingerprint(
                        (encoder_hidden_states, encoder_attention_mask), idx
                    )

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
                        .to(device=dev, dtype=act_dtype)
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

        sample = out4d if out4d.dtype == orig_dtype else out4d.to(dtype=orig_dtype)
        if return_dict:
            return Transformer2DModelOutput(sample=sample)
        return (sample,)


__all__ = [
    "QuantFuncFlux3Transformer2DModel",
    "load_flux3_preset_doc",
    "probe_flux3_header_metadata",
    "validate_flux3_checkpoint",
]
