"""Drop-in Qwen-Image / Qwen-Image-Edit (60L) & Layered transformer backed by QuantFunc PC Engine."""

from __future__ import annotations

import json
import os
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
from quantfunc.core.cond_select import (
    ConditionKeepPlan,
    ConditionSelectConfig,
)
from quantfunc.core.config import DEFAULT_MAX_CONTEXT_SEQ
from quantfunc.core.lora import LoRACompatibilityPolicy
from quantfunc.core.registry import register_model
from quantfunc.models.base import (
    _LORA_FAMILY_ALIASES,
    _LORA_FAMILY_EXCLUDE_ALIASES,
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.capi import QF_MAX_STEP_REF_AREA, QF_MAX_STEP_REFS
from quantfunc.native.errors import InvalidArgError
from quantfunc.native.handle import (
    FLOAT32_MAX,
    MAX_CONTEXT_BIAS_ENTRIES,
    MAX_CONTEXT_BIAS_LEN,
)

_RANK_1D = 1
_RANK_2D = 2
_RANK_3D = 3
_RANK_4D = 4
_RANK_5D = 5
_SIGMA_UPJUMP_TOL = 1e-6

_STRIP_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_REQUIRED_HEADER_KEYS: tuple[str, ...] = (
    "img_in.weight",
    "txt_norm.weight",
    "txt_in.weight",
)
_EXCLUDED_HEADER_HINTS: tuple[str, ...] = (
    "txt_in.text_norm.weight",
    "modulation.1.weight",
)
_ZERO_COND_T_KEY = "__index_timestep_zero__"
_ADDITION_T_EMBED_KEY = "time_text_embed.addition_t_embedding.weight"

QWEN_IMAGE_REF_LATENTS_METHODS: frozenset[str] = frozenset(
    {
        "index",
        "index_timestep_zero",
        "negative_index",
        "offset",
    }
)
_DEFAULT_REF_LATENTS_METHOD = "index"

_QWEN_IMAGE_LORA_ALIASES: tuple[str, ...] = (
    "qwen-image",
    "qwen_image",
    "qwenimage",
    "qwen-image-edit",
    "qwen_image_edit",
    "qwen-image-2512",
    "qwen-image-2511",
    "qwen-image-2509",
    "qwen-image-layered",
)
_QWEN_IMAGE21_EXCLUDE_ALIASES: tuple[str, ...] = (
    "qwen-image-2.1",
    "qwen_image_2.1",
    "qwen-image-21",
    "qwen_image_21",
    "qwenimage21",
    "qi21",
)

_DISALLOWED_KWARGS: tuple[str, ...] = (
    "rope_options",
    "frame_t_scales",
    "audio_frame_t_scales",
    "audio_hidden_states",
    "audio_encoder_hidden_states",
    "audio_timestep",
    "audio_dims",
    "av_conditions",
    "av_conds",
    "control",
    "controlnet_block_samples",
    "controlnet_single_block_samples",
    "concat_latent_image",
    "control_latents",
    "c_concat",
    "pooled_output",
    "denoise_mask",
    "inpaint_mask",
    "connectors_path",
    "sample_sigmas",
    "text_vision_row_ranges",
    "text_keep_plan",
    "audio_ref_step_gating",
    "audio_cond_noise_aug",
)


def load_qwen_image_preset_doc() -> dict[str, Any]:
    """Load the bundled Qwen-Image 60L preset.json metadata dict."""
    preset_path = Path(bundled_preset_dir("qwen_image")) / "preset.json"
    if not preset_path.is_file():
        raise FileNotFoundError(f"Qwen-Image preset.json missing: {preset_path}")
    with open(preset_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError(f"Qwen-Image preset.json must be a JSON object: {preset_path}")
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
        raise ValueError(f"Qwen-Image config missing positive int {key!r}: {val!r}")
    return int(val)


def _parse_meta_dict(raw_val: Any, label: str, weights_path: str) -> dict[str, Any] | None:
    if raw_val is None:
        return None
    if isinstance(raw_val, Mapping):
        return dict(raw_val)
    if isinstance(raw_val, str):
        stripped = raw_val.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
        except ValueError as exc:
            raise ValueError(f"Qwen-Image checkpoint invalid metadata.{label} JSON: {weights_path}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Qwen-Image checkpoint metadata.{label} must be a JSON object: {weights_path}")
        return parsed
    raise ValueError(f"Qwen-Image checkpoint metadata.{label} must be JSON string or object: {weights_path}")


def _metadata_has_zero_cond_t(meta: Any, weights_path: str) -> bool:
    if not isinstance(meta, Mapping):
        return False
    for key in ("config", "source_config"):
        if key not in meta:
            continue
        doc = _parse_meta_dict(meta.get(key), key, weights_path)
        if not isinstance(doc, Mapping):
            continue
        if doc.get("zero_cond_t") is True:
            return True
        nested = doc.get("transformer")
        if isinstance(nested, Mapping) and nested.get("zero_cond_t") is True:
            return True
    return False


def validate_qwen_image_checkpoint(
    weights_path: str | None,
    *,
    lib: Any = None,
) -> dict[str, Any]:
    """Fail-closed header check and variant probe (T2I 2512, Edit 2509/2511, Layered)."""
    default_info: dict[str, Any] = {
        "default_ref_method": _DEFAULT_REF_LATENTS_METHOD,
        "zero_cond_t": False,
        "use_additional_t_cond": False,
    }
    if not (
        isinstance(weights_path, str)
        and weights_path
        and weights_path.lower().endswith(".safetensors")
        and os.path.isfile(weights_path)
    ):
        return default_info

    probe = probe_or_verify_sealed_family_header(
        weights_path,
        "qwen_image",
        lib=lib,
        accepted_family_aliases=("qwen_image_2511",),
    )
    if probe["is_sealed"]:
        out = dict(default_info)
        out["sealed"] = True
        out["tier"] = probe["tier"]
        return out

    header = sniff_safetensors_header(weights_path)
    if not header:
        raise ValueError(f"Qwen-Image checkpoint header could not be read or is empty: {weights_path}")

    stripped: dict[str, Any] = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        stripped[_strip_prefix(k)] = v

    for hint in _EXCLUDED_HEADER_HINTS:
        if hint in stripped or any(hint in sk for sk in stripped):
            raise ValueError(
                f"Qwen-Image checkpoint matches excluded Qwen-Image-2.1 hint {hint!r}: {weights_path}"
            )

    missing = [k for k in _REQUIRED_HEADER_KEYS if k not in stripped]
    if missing:
        raise ValueError(f"Qwen-Image checkpoint missing required tensor(s) {missing}: {weights_path}")

    if not any(k.startswith("transformer_blocks.0.") for k in stripped):
        raise ValueError(f"Qwen-Image checkpoint lacks expected transformer_blocks.0.* weights: {weights_path}")

    zero_cond_t = (_ZERO_COND_T_KEY in stripped) or _metadata_has_zero_cond_t(
        header.get("__metadata__"), weights_path
    )
    use_additional_t_cond = _ADDITION_T_EMBED_KEY in stripped
    if use_additional_t_cond:
        default_ref_method = "negative_index"
    elif zero_cond_t:
        default_ref_method = "index_timestep_zero"
    else:
        default_ref_method = _DEFAULT_REF_LATENTS_METHOD

    return {
        "default_ref_method": default_ref_method,
        "zero_cond_t": bool(zero_cond_t),
        "use_additional_t_cond": bool(use_additional_t_cond),
    }


def validate_qwen_image_ref_latents_method(method: Any) -> str | None:
    """Validate Qwen-Image 60L ``ref_latents_method`` against its 4-value arch whitelist."""
    if method is None:
        return None
    if not isinstance(method, str):
        raise ValueError(
            f"Qwen-Image ref_latents_method must be a string in {sorted(QWEN_IMAGE_REF_LATENTS_METHODS)}, "
            f"got {method!r}"
        )
    norm = method.strip()
    if norm not in QWEN_IMAGE_REF_LATENTS_METHODS:
        raise ValueError(
            f"Unsupported Qwen-Image ref_latents_method {method!r}; "
            f"allowed: {sorted(QWEN_IMAGE_REF_LATENTS_METHODS)}"
        )
    return norm


def _validate_additional_t_cond(raw_val: Any, *, allow_one: bool) -> int | None:
    if raw_val is None:
        return None
    if torch.is_tensor(raw_val):
        if raw_val.numel() != 1 or raw_val.dtype == torch.bool or raw_val.is_floating_point():
            raise ValueError(
                f"Qwen-Image additional_t_cond tensor must be a 1-element integer tensor, "
                f"got dtype={raw_val.dtype} shape={tuple(raw_val.shape)}"
            )
        val = int(raw_val.detach().to(device="cpu").item())
    elif isinstance(raw_val, bool) or not isinstance(raw_val, int):
        raise ValueError(f"Qwen-Image additional_t_cond must be strict int 0 or 1, got {raw_val!r}")
    else:
        val = int(raw_val)
    if val not in (0, 1):
        raise ValueError(f"Qwen-Image additional_t_cond must be 0 or 1, got {val}")
    if val == 1 and not allow_one:
        raise ValueError(
            "Qwen-Image additional_t_cond=1 requires a Layered checkpoint with addition_t_embedding"
        )
    return val


def _slice_bias_or_mask_rows(
    tensor: Any,
    *,
    batch: int,
    txt_len: int,
    label: str,
) -> list[torch.Tensor]:
    if not torch.is_tensor(tensor):
        raise ValueError(f"Qwen-Image {label} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim not in (_RANK_1D, _RANK_2D):
        raise ValueError(f"Qwen-Image {label} must be 1D [S] or 2D [B, S], got shape {tuple(tensor.shape)}")
    if tensor.ndim == _RANK_2D and int(tensor.shape[0]) not in (1, batch):
        raise ValueError(f"Qwen-Image {label} batch ({int(tensor.shape[0])}) must be 1 or {batch}")
    s_len = int(tensor.shape[-1])
    if s_len < 1 or s_len > MAX_CONTEXT_BIAS_LEN:
        raise ValueError(f"Qwen-Image {label} length ({s_len}) must be in [1, {MAX_CONTEXT_BIAS_LEN}]")
    if s_len != txt_len:
        raise ValueError(
            f"Qwen-Image {label} length ({s_len}) must match encoder_hidden_states length ({txt_len})"
        )
    rows: list[torch.Tensor] = []
    for i in range(batch):
        if tensor.ndim == _RANK_1D:
            rows.append(tensor)
        elif int(tensor.shape[0]) > 1:
            rows.append(tensor[i])
        else:
            rows.append(tensor[0])
    return rows


def _attention_mask_to_biases(
    mask: torch.Tensor,
    *,
    batch: int,
    txt_len: int,
    bias_dtype: torch.dtype,
) -> list[tuple[list[float], bytes] | None]:
    """Validate and convert attention_mask into per-row (f32_list, digest) or None when all-zero."""
    rows = _slice_bias_or_mask_rows(mask, batch=batch, txt_len=txt_len, label="attention_mask")
    out: list[tuple[list[float], bytes] | None] = []
    for row in rows:
        row_cpu = row.detach().to(device="cpu").contiguous()
        if row_cpu.is_floating_point():
            if bool(torch.isnan(row_cpu).any().item()) or bool(torch.isposinf(row_cpu).any().item()):
                raise ValueError("Qwen-Image attention_mask contains NaN or +inf values")
            finite = torch.isfinite(row_cpu)
            if bool(finite.any().item()) and bool((row_cpu[finite].abs() > FLOAT32_MAX).any().item()):
                raise ValueError("Qwen-Image attention_mask contains finite values exceeding float32 range")
            neg_cap = -torch.finfo(bias_dtype).max
            saturated = torch.where(
                torch.isneginf(row_cpu),
                torch.full_like(row_cpu, neg_cap),
                row_cpu,
            )
            f32_cpu = saturated.to(dtype=torch.float32).contiguous()
        elif row_cpu.dtype == torch.bool:
            f32_cpu = (
                ((row_cpu.to(bias_dtype) - 1.0) * torch.finfo(bias_dtype).max)
                .to(dtype=torch.float32)
                .contiguous()
            )
        else:
            if row_cpu.is_complex():
                raise ValueError(f"Qwen-Image attention_mask complex dtype {row_cpu.dtype} is unsupported")
            if not bool(((row_cpu == 0) | (row_cpu == 1)).all().item()):
                raise ValueError("Qwen-Image integer attention_mask values must be strictly 0 or 1")
            f32_cpu = (
                ((row_cpu.to(bias_dtype) - 1.0) * torch.finfo(bias_dtype).max)
                .to(dtype=torch.float32)
                .contiguous()
            )
        if not bool(torch.isfinite(f32_cpu).all().item()):
            raise ValueError("Qwen-Image converted attention_mask contains non-finite float32 values")
        if bool((f32_cpu == 0.0).all().item()):
            out.append(None)
        else:
            vals = [0.0 if float(v) == 0.0 else float(v) for v in f32_cpu.tolist()]
            out.append((vals, struct.pack(f"<{len(vals)}f", *vals)))
    return out


def _context_bias_to_biases(
    bias: torch.Tensor,
    *,
    batch: int,
    txt_len: int,
) -> list[tuple[list[float], bytes] | None]:
    rows = _slice_bias_or_mask_rows(bias, batch=batch, txt_len=txt_len, label="context_attention_bias")
    if bias.dtype == torch.bool or not bias.is_floating_point():
        raise ValueError(f"Qwen-Image context_attention_bias must be non-bool float tensor, got {bias.dtype}")
    out: list[tuple[list[float], bytes] | None] = []
    for row in rows:
        row_cpu = row.detach().to(device="cpu").contiguous()
        if not bool(torch.isfinite(row_cpu).all().item()):
            raise ValueError("Qwen-Image context_attention_bias contains non-finite values")
        if bool((row_cpu.abs() > FLOAT32_MAX).any().item()):
            raise ValueError("Qwen-Image context_attention_bias exceeds float32 finite range")
        f32_cpu = row_cpu.to(dtype=torch.float32).contiguous()
        if bool((f32_cpu == 0.0).all().item()):
            out.append(None)
        else:
            vals = [0.0 if float(v) == 0.0 else float(v) for v in f32_cpu.tolist()]
            out.append((vals, struct.pack(f"<{len(vals)}f", *vals)))
    return out


def _build_qwen_image_lora_policy(weights_path: str | None) -> LoRACompatibilityPolicy:
    aliases = dict(_LORA_FAMILY_ALIASES)
    aliases["qwen_image"] = _QWEN_IMAGE_LORA_ALIASES
    aliases["qwenimage21"] = _QWEN_IMAGE21_EXCLUDE_ALIASES
    excludes = dict(_LORA_FAMILY_EXCLUDE_ALIASES)
    excludes["qwen_image"] = _QWEN_IMAGE21_EXCLUDE_ALIASES
    base_name = os.path.basename(weights_path) if weights_path else ""
    return LoRACompatibilityPolicy(
        model_family="qwen_image",
        model_name=base_name,
        family_aliases=aliases,
        family_exclude_aliases=excludes,
    )


@register_model(
    arch="qwen_image",
    pipeline_classes=(
        "QwenImagePipeline",
        "QwenImageEditPipeline",
        "QwenImageEditPlusPipeline",
        "QwenImageLayeredPipeline",
        "QuantFuncQwenImagePipeline",
    ),
    transformer_classes=(
        "QwenImageTransformer2DModel",
        "QuantFuncQwenImageTransformer2DModel",
    ),
    engine_arch="qwen_image",
    supports_vae_path=True,
    supports_refs_speedup=True,
    supports_ref_latents_method=True,
)
class QuantFuncQwenImageTransformer2DModel(QuantFuncBaseTransformer):
    """Drop-in Qwen-Image 60L transformer supporting T2I (2512), Edit (2509/2511), Layered, and 2x2 refs."""

    model_arch: str = "qwen_image"
    _supports_condition_select: bool = True
    _ref_patch_hw: tuple[int, int] = (2, 2)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        preset_doc = load_qwen_image_preset_doc()
        self._latent_channels_val: int = _resolve_positive_int(
            self.config, "latent_channels", self.config.get("out_channels")
        )
        self._joint_attention_dim_val: int = _resolve_positive_int(
            self.config, "joint_attention_dim", self.config.get("context_in_dim")
        )
        ps = _resolve_positive_int(self.config, "patch_size", preset_doc.get("ref_patch_size", 2))
        self._ref_patch_hw = (ps, ps)

        probe = validate_qwen_image_checkpoint(self._weights_path, lib=self._lib)
        self._default_ref_method_val: str = str(
            self.config.get("default_ref_method", probe["default_ref_method"])
            if probe["default_ref_method"] == _DEFAULT_REF_LATENTS_METHOD
            else probe["default_ref_method"]
        )
        self._zero_cond_t_val: bool = bool(probe["zero_cond_t"] or self.config.get("zero_cond_t", False))
        self._use_additional_t_cond_val: bool = bool(
            probe["use_additional_t_cond"] or self.config.get("use_additional_t_cond", False)
        )
        if self._use_additional_t_cond_val and self._default_ref_method_val == _DEFAULT_REF_LATENTS_METHOD:
            self._default_ref_method_val = "negative_index"
        elif self._zero_cond_t_val and self._default_ref_method_val == _DEFAULT_REF_LATENTS_METHOD:
            self._default_ref_method_val = "index_timestep_zero"

        # Enforce bidirectional LoRA isolation between qwen_image (60L) and qwenimage21.
        self._lora_manager._compatibility_policy = _build_qwen_image_lora_policy(self._weights_path)
        self._ctx_biases_by_key: dict[int, tuple[list[float], bytes]] = {}
        self._active_ref_latents_method: str | None = None
        self._persistent_ref_latents_method: str | None = None

    @property
    def latent_channels(self) -> int:
        return self._latent_channels_val

    @property
    def in_channels(self) -> int:
        return self._latent_channels_val

    @property
    def joint_attention_dim(self) -> int:
        return self._joint_attention_dim_val

    @property
    def default_ref_method(self) -> str:
        return self._default_ref_method_val

    @property
    def zero_cond_t(self) -> bool:
        return self._zero_cond_t_val

    @property
    def use_additional_t_cond(self) -> bool:
        return self._use_additional_t_cond_val

    def set_ref_latents_method(self, method: str | None, *, persistent: bool = False) -> str | None:
        validated = validate_qwen_image_ref_latents_method(method)
        self._active_ref_latents_method = validated
        if persistent:
            self._persistent_ref_latents_method = validated
        return validated

    def reset_request_state(self) -> None:
        self._ctx_biases_by_key.clear()
        self._active_ref_latents_method = self._persistent_ref_latents_method
        super().reset_request_state()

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
        _resolve_positive_int(config, "latent_channels", config.get("out_channels"))
        _resolve_positive_int(config, "joint_attention_dim", config.get("context_in_dim"))
        validate_qwen_image_checkpoint(weights_path, lib=kwargs.get("_native_lib"))
        return {}

    def _patched_ref_grid(self, ref: torch.Tensor) -> tuple[int, int]:
        ph, pw = self._ref_patch_hw
        rh, rw = int(ref.shape[-2]), int(ref.shape[-1])
        return (rh + ph - 1) // ph, (rw + pw - 1) // pw

    def _validate_ref_latents(
        self,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None,
        *,
        batch: int,
    ) -> list[torch.Tensor]:
        if ref_latents is None:
            return []
        if torch.is_tensor(ref_latents):
            raw_refs = [ref_latents]
        elif isinstance(ref_latents, Sequence) and not isinstance(ref_latents, str | bytes | bytearray):
            raw_refs = list(ref_latents)
        else:
            raise ValueError(
                f"Qwen-Image ref_latents must be Tensor or Sequence[Tensor], got {type(ref_latents).__name__}"
            )
        if not raw_refs:
            return []
        if len(raw_refs) > QF_MAX_STEP_REFS:
            raise ValueError(
                f"Qwen-Image ref_latents count ({len(raw_refs)}) exceeds QF_MAX_STEP_REFS ({QF_MAX_STEP_REFS})"
            )
        ch = self._latent_channels_val
        total_area = 0
        out: list[torch.Tensor] = []
        for idx, ref in enumerate(raw_refs):
            if not torch.is_tensor(ref) or not ref.is_floating_point():
                raise ValueError(f"Qwen-Image ref_latents[{idx}] must be a floating-point Tensor")
            if ref.ndim == _RANK_5D:
                if int(ref.shape[2]) != 1:
                    raise ValueError(
                        f"Qwen-Image 5D ref_latents[{idx}] temporal dim T={int(ref.shape[2])} must be 1"
                    )
                ref4 = ref.squeeze(2)
            elif ref.ndim == _RANK_4D:
                ref4 = ref
            else:
                raise ValueError(
                    f"Qwen-Image ref_latents[{idx}] must be 4D [B,C,H,W] or 5D [B,C,1,H,W], "
                    f"got {tuple(ref.shape)}"
                )
            rb, rc, rh, rw = (int(d) for d in ref4.shape)
            if rb not in (1, batch) or rc != ch or rh <= 0 or rw <= 0:
                raise ValueError(
                    f"Qwen-Image ref_latents[{idx}] invalid shape {tuple(ref.shape)} "
                    f"(expected B in {{1, {batch}}}, C={ch}, positive H/W)"
                )
            total_area += rh * rw
            if total_area > QF_MAX_STEP_REF_AREA:
                raise ValueError(
                    f"Qwen-Image total ref_latents area ({total_area}) exceeds {QF_MAX_STEP_REF_AREA}"
                )
            out.append(ref4)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        context_attention_bias: torch.Tensor | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        ref_latents_method: str | None = None,
        additional_t_cond: int | torch.Tensor | None = None,
        image_slots: Sequence[int] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        ref_pixels: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        return_dict: bool = True,
        **extra_kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        """Run one Qwen-Image 60L denoising step (T2I, Edit 2509/2511, Layered, Offset)."""
        for k in _DISALLOWED_KWARGS:
            if extra_kwargs.pop(k, None) is not None:
                raise ValueError(f"Qwen-Image does not support '{k}'")
        if extra_kwargs:
            raise ValueError(f"Qwen-Image unsupported forward kwargs: {sorted(extra_kwargs)}")

        if attention_mask is not None and encoder_attention_mask is not None:
            raise ValueError("Qwen-Image: specify at most one of attention_mask or encoder_attention_mask")
        eff_mask = attention_mask if attention_mask is not None else encoder_attention_mask
        if eff_mask is not None and context_attention_bias is not None:
            raise ValueError("Qwen-Image: attention_mask and context_attention_bias cannot both be provided")

        if not torch.is_tensor(hidden_states) or hidden_states.ndim not in (_RANK_4D, _RANK_5D):
            raise ValueError(
                "Qwen-Image expects 4D [B,C,H,W] or 5D [B,C,T,H,W] hidden_states, got "
                f"{tuple(hidden_states.shape) if torch.is_tensor(hidden_states) else type(hidden_states).__name__}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(f"Qwen-Image hidden_states must be floating point, got {hidden_states.dtype}")
        if encoder_hidden_states is None or not torch.is_tensor(encoder_hidden_states):
            raise ValueError("Qwen-Image requires 3D Tensor encoder_hidden_states [B, S, joint_attention_dim]")
        if timestep is None:
            raise ValueError("Qwen-Image forward requires timestep")

        batch = int(hidden_states.shape[0])
        ch = int(hidden_states.shape[1])
        lat_t = int(hidden_states.shape[2]) if hidden_states.ndim == _RANK_5D else 1
        lat_h = int(hidden_states.shape[-2])
        lat_w = int(hidden_states.shape[-1])
        if batch < 1 or ch != self._latent_channels_val or lat_t < 1 or lat_h <= 0 or lat_w <= 0:
            raise ValueError(
                f"Qwen-Image invalid hidden_states shape {tuple(hidden_states.shape)}; "
                f"expected C={self._latent_channels_val}, T>=1, H>0, W>0"
            )

        if encoder_hidden_states.ndim != _RANK_3D:
            raise ValueError(
                f"Qwen-Image encoder_hidden_states must be 3D [B, S, {self._joint_attention_dim_val}], "
                f"got {tuple(encoder_hidden_states.shape)}"
            )
        cb, txt_len, cdim = (int(d) for d in encoder_hidden_states.shape)
        if cb not in (1, batch) or txt_len < 1 or cdim != self._joint_attention_dim_val:
            raise ValueError(
                f"Qwen-Image encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} invalid "
                f"(expected B in {{1, {batch}}}, S>=1, D={self._joint_attention_dim_val})"
            )

        canon_method = (
            validate_qwen_image_ref_latents_method(ref_latents_method)
            if ref_latents_method is not None
            else self._active_ref_latents_method
        )
        add_t = _validate_additional_t_cond(additional_t_cond, allow_one=self._use_additional_t_cond_val)
        refs = self._validate_ref_latents(ref_latents, batch=batch)
        has_refs = len(refs) > 0
        if image_slots is not None:
            if len(image_slots) != len(refs) or any(
                isinstance(s, bool) or not isinstance(s, int) or s != 0 for s in image_slots
            ):
                raise ValueError("Qwen-Image uses slotless reference latents (image_slots must be None or all zeros)")

        step_ref_keep_masks, cond_select_schedule = self._resolve_step_ref_select_options(
            refs=refs,
            ref_keep_masks=ref_keep_masks,
            ref_pixels=ref_pixels,
            condition_keep_plan=condition_keep_plan,
            condition_select=condition_select,
            ref_patch_size=self._ref_patch_hw[0],
        )

        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        bias_dtype = orig_dtype if orig_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        biases_per_sample: list[tuple[list[float], bytes] | None] | None = None
        if eff_mask is not None:
            biases_per_sample = _attention_mask_to_biases(
                eff_mask, batch=batch, txt_len=txt_len, bias_dtype=bias_dtype
            )
        elif context_attention_bias is not None:
            biases_per_sample = _context_bias_to_biases(
                context_attention_bias, batch=batch, txt_len=txt_len
            )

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
        cond_qf_dtype = _torch_dtype_to_qf(ctx_in.dtype)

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
        ref_geom_key = tuple((int(r.shape[1]), int(r.shape[2]), int(r.shape[3])) for r in refs)
        geom_key = (
            ch,
            lat_t,
            lat_h,
            lat_w,
            has_refs,
            ref_geom_key,
            canon_method,
            add_t,
            select_sig,
            sched_sig,
            cond_qf_dtype,
        )
        stream_ptr = self._producer_stream_ptr(x_in)
        out_buf = torch.empty_like(x_in)
        zero_slots = [0] * len(refs)

        if self._can_attempt_cfg_parallel_b2(
            batch=batch,
            sigmas=sigmas,
            sigma_eps=_SIGMA_UPJUMP_TOL,
            allow_explicit_session=False,
        ):
            sig0 = float(sigmas[0])
            idx1 = 1 if cb > 1 else 0
            if biases_per_sample is not None:
                c0 = ctx_in[0:1]
                c1 = ctx_in[idx1 : idx1 + 1]
                bias0 = biases_per_sample[0]
                bias1 = biases_per_sample[1]
            else:
                c0, c1 = self._slice_b2_cfg_contexts(ctx_in)
                bias0 = None
                bias1 = None
            fp0 = self._context_fingerprint(encoder_hidden_states, 0)
            fp1 = self._context_fingerprint(encoder_hidden_states, idx1)
            opts = self._build_base_session_options(
                has_refs=has_refs,
                batch=batch,
                single_cond_group=False,
            )
            if canon_method is not None:
                opts["ref_latents_method"] = canon_method
            if add_t is not None:
                opts["additional_t_cond"] = int(add_t)
            if step_ref_keep_masks is not None:
                opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in step_ref_keep_masks
                ]
            if cond_select_schedule is not None:
                opts["cond_select_schedule"] = dict(cond_select_schedule)

            def _exec_qimg_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                if x_in.ndim == _RANK_5D and int(x_in.shape[2]) == 1:
                    x_b2_step = x_in.squeeze(2).contiguous()
                    o_b2_step = out_buf.squeeze(2)
                else:
                    x_b2_step = x_in.contiguous()
                    o_b2_step = out_buf
                if has_refs:
                    ref_b2 = [r.to(device=dev, dtype=x_b2_step.dtype).contiguous() for r in refs]
                    self._run_step_refs(
                        latent_in=x_b2_step,
                        velocity_out=o_b2_step,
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
                        latent_in=x_b2_step,
                        velocity_out=o_b2_step,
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
                prepare_and_run=_exec_qimg_b2,
                bias0=bias0,
                bias1=bias1,
            ):
                sample = out_buf.to(dtype=orig_dtype)
                if return_dict:
                    return Transformer2DModelOutput(sample=sample)
                return (sample,)

        for i in range(batch):
            with self._step_error_cleanup():
                sig_i = sigmas[i]
                xi = x_in[i : i + 1].contiguous()
                oi = self._ensure_scratch("qwen_image_out", tuple(xi.shape), xi.dtype, dev)
                if xi.ndim == _RANK_5D and int(xi.shape[2]) == 1:
                    xi_step = xi.squeeze(2).contiguous()
                    oi_step = oi.squeeze(2)
                else:
                    xi_step = xi
                    oi_step = oi
                src_ctx_idx = i if cb > 1 else 0
                ci = ctx_in[src_ctx_idx : src_ctx_idx + 1].contiguous()

                bias_i = biases_per_sample[i] if biases_per_sample is not None else None
                base_fp = self._context_fingerprint(encoder_hidden_states, src_ctx_idx)
                sig_id: Any = (base_fp, bias_i[1]) if (cb == 1 and bias_i is not None) else base_fp

                tracker = self._session_tracker
                bound_seq = int(tracker.bound_max_ctx_seq or 0)
                eff_seq = max(int(DEFAULT_MAX_CONTEXT_SEQ), txt_len, bound_seq)
                max_ctx_dims = (1, eff_seq, self._joint_attention_dim_val)
                sess_alive = bool(tracker._session_open) and (self._handle.current_session is not None)
                last_sig = tracker._last_sigma
                sigma_upjump = last_sig is not None and sig_i > last_sig + _SIGMA_UPJUMP_TOL
                if (not sess_alive) or (geom_key != tracker._bound_geom_key) or (eff_seq > bound_seq) or sigma_upjump:
                    self._end_session_if_open()
                    self._ctx_biases_by_key.clear()

                pre_key = tracker.assign_ctx_key(sig_id)
                if bias_i is not None:
                    if pre_key not in self._ctx_biases_by_key and len(self._ctx_biases_by_key) >= MAX_CONTEXT_BIAS_ENTRIES:
                        raise InvalidArgError(
                            f"Qwen-Image active context_attention_biases exceed {MAX_CONTEXT_BIAS_ENTRIES}"
                        )
                    self._ctx_biases_by_key[pre_key] = bias_i
                else:
                    self._ctx_biases_by_key.pop(pre_key, None)

                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=(batch == 1),
                )
                if canon_method is not None:
                    opts["ref_latents_method"] = canon_method
                if add_t is not None:
                    opts["additional_t_cond"] = int(add_t)
                if self._ctx_biases_by_key:
                    opts["context_attention_biases"] = [
                        {"cfg_context_key": k, "bias": list(self._ctx_biases_by_key[k][0])}
                        for k in sorted(self._ctx_biases_by_key)
                    ]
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
                    max_context_dims=max_ctx_dims,
                    cond_dtype=cond_qf_dtype,
                    options=opts,
                    geometry_key=geom_key,
                    ctx_identity=sig_id,
                    producer_stream=stream_ptr,
                    preserve_ctx_state_on_options_rotate=True,
                )

                if has_refs:
                    ref_i = [
                        (r[i : i + 1] if int(r.shape[0]) > 1 else r)
                        .to(device=dev, dtype=xi_step.dtype)
                        .contiguous()
                        for r in refs
                    ]
                    self._run_step_refs(
                        latent_in=xi_step,
                        velocity_out=oi_step,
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
                        latent_in=xi_step,
                        velocity_out=oi_step,
                        sigma=sig_i,
                        step_index=step_idx,
                        total_steps=total_steps,
                        context=ci,
                        cfg_context_key=ctx_key,
                        producer_stream=stream_ptr,
                    )
                out_buf[i : i + 1] = oi

        sample = out_buf.to(dtype=orig_dtype)
        if return_dict:
            return Transformer2DModelOutput(sample=sample)
        return (sample,)


__all__ = [
    "QWEN_IMAGE_REF_LATENTS_METHODS",
    "QuantFuncQwenImageTransformer2DModel",
    "load_qwen_image_preset_doc",
    "validate_qwen_image_checkpoint",
    "validate_qwen_image_ref_latents_method",
]
