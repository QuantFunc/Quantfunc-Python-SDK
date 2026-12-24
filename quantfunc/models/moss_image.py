"""Drop-in MOSS-Image 4D transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import logging
import math
import os
import struct
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from quantfunc.core.checkpoint import PresetMetadata, sniff_safetensors_header
from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.config import DEFAULT_MAX_CONTEXT_SEQ
from quantfunc.core.registry import register_model
from quantfunc.core.session import SamplingSession
from quantfunc.models.base import (
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.capi import QF_MAX_STEP_REF_AREA, QF_MAX_STEP_REFS, QF_UINT64_MAX
from quantfunc.native.errors import InvalidArgError
from quantfunc.native.handle import (
    FLOAT32_MAX,
    MAX_CONTEXT_BIAS_ENTRIES,
    MAX_CONTEXT_BIAS_LEN,
    REF_LATENTS_METHODS,
    ROPE_OPTIONS_SUBKEY_ALLOWLIST,
    ROPE_SCALE_MAX,
    ROPE_SCALE_MIN,
)

logger = logging.getLogger(__name__)

_RANK_1D = 1
_RANK_2D = 2
_RANK_3D = 3
_RANK_4D = 4
_MAX_IN_CHANNEL_MULT = 4
_SIGMA_UPJUMP_TOL = 1e-6

_ROPE_SCALE_MIN_F32 = struct.unpack("<f", struct.pack("<f", float(ROPE_SCALE_MIN)))[0]
_ROPE_SCALE_MAX_F32 = struct.unpack("<f", struct.pack("<f", float(ROPE_SCALE_MAX)))[0]

_DEFAULT_REF_LATENTS_METHOD = "index_timestep_zero_isolated"

_DISALLOWED_EXTRA_KWARGS: tuple[str, ...] = (
    "audio_cond_noise_aug",
    "audio_reference_active",
    "audio_encoder_hidden_states",
    "audio_timestep",
    "audio_dims",
    "audio_scale",
    "av_conds",
    "av_sigma_shift_video",
    "av_sigma_shift_audio",
    "keyframes",
    "denoise_mask",
    "mask",
    "inpaint_mask",
    "connectors_path",
)


def _to_finite_f32(val: Any, *, field: str) -> float:
    """Convert a non-bool scalar number to exact IEEE float32 (normalizing -0.0 to 0.0)."""
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"MOSS-Image {field} must be a finite number, got {val!r}")
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"MOSS-Image {field} out of float range: {val!r}") from exc
    if not math.isfinite(fval) or abs(fval) > FLOAT32_MAX:
        raise ValueError(f"MOSS-Image {field} must be finite in float32 range, got {val!r}")
    try:
        packed = struct.pack("<f", fval)
    except OverflowError as exc:
        raise ValueError(f"MOSS-Image {field} exceeds float32 range: {val!r}") from exc
    out = struct.unpack("<f", packed)[0]
    if not math.isfinite(out) or abs(out) > FLOAT32_MAX:
        raise ValueError(f"MOSS-Image {field} exceeds float32 finite bounds: {val!r}")
    return 0.0 if out == 0.0 else out


def _validate_rope_options(raw: Any) -> dict[str, float] | None:
    """Validate and normalize MOSS-Image ``rope_options``."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"MOSS-Image rope_options must be a Mapping, got {type(raw).__name__}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or k not in ROPE_OPTIONS_SUBKEY_ALLOWLIST:
            raise ValueError(
                f"MOSS-Image rope_options contains unsupported key {k!r}; "
                f"allowed: {sorted(ROPE_OPTIONS_SUBKEY_ALLOWLIST)}"
            )
        f32 = _to_finite_f32(v, field=f"rope_options[{k!r}]")
        if k in ("scale_x", "scale_y"):
            if f32 != 0.0 and not (_ROPE_SCALE_MIN_F32 <= f32 <= _ROPE_SCALE_MAX_F32):
                raise ValueError(
                    f"MOSS-Image rope_options[{k!r}] must be 0.0 or in [{ROPE_SCALE_MIN}, {ROPE_SCALE_MAX}], got {f32!r}"
                )
        out[k] = f32
    return dict(sorted(out.items()))


def _validate_ref_latents_method(method: Any) -> str | None:
    """Validate MOSS-Image ``ref_latents_method`` against the 4-value whitelist (rejects 'offset')."""
    if method is None:
        return None
    if not isinstance(method, str):
        raise ValueError(
            f"MOSS-Image ref_latents_method must be a string in {sorted(REF_LATENTS_METHODS)}, got {method!r}"
        )
    norm = method.strip()
    if norm not in REF_LATENTS_METHODS:
        raise ValueError(
            f"Unsupported MOSS-Image ref_latents_method {method!r}; "
            f"allowed: {sorted(REF_LATENTS_METHODS)}"
        )
    return norm


def _find_header_tensor_key(header: Mapping[str, Any], suffix_name: str) -> str | None:
    if suffix_name in header and suffix_name != "__metadata__":
        return suffix_name
    dot_suffix = f".{suffix_name}"
    matches = sorted(
        (k for k in header if k != "__metadata__" and k.endswith(dot_suffix)),
        key=lambda s: (len(s), s),
    )
    return matches[0] if matches else None


def _resolve_latent_channels(config: Mapping[str, Any], preset: PresetMetadata | None) -> int:
    val = config.get("latent_channels")
    if val is None and preset is not None:
        val = getattr(preset, "latent_channels", None)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"MOSS-Image config missing positive 'latent_channels': {val!r}")
    return int(val)


def _resolve_text_dim(config: Mapping[str, Any]) -> int:
    val = config.get("text_dim")
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"MOSS-Image config missing positive 'text_dim': {val!r}")
    return int(val)


def _probe_moss_channels(
    *,
    weights_path: str | None,
    config: Mapping[str, Any],
    preset: PresetMetadata | None,
) -> tuple[int, int]:
    """Dynamically probe MOSS-Image ``(latent_channels, in_channels)`` from header & config."""
    latent_ch = _resolve_latent_channels(config, preset)
    probed_in: int | None = None

    if (
        isinstance(weights_path, str)
        and weights_path
        and weights_path.lower().endswith(".safetensors")
        and os.path.isfile(weights_path)
    ):
        header = sniff_safetensors_header(weights_path)
        fl_key = _find_header_tensor_key(header, "final_linear_video.weight")
        if fl_key is not None:
            fl_entry = header.get(fl_key)
            fl_shape = fl_entry.get("shape") if isinstance(fl_entry, Mapping) else None
            if (
                not isinstance(fl_shape, list)
                or len(fl_shape) != _RANK_2D
                or isinstance(fl_shape[0], bool)
                or not isinstance(fl_shape[0], int)
                or int(fl_shape[0]) != latent_ch
            ):
                raise ValueError(
                    f"MOSS-Image checkpoint {fl_key!r} shape {fl_shape!r} does not match "
                    f"latent_channels={latent_ch}"
                )

        ve_key = _find_header_tensor_key(header, "video_embedder.weight")
        if ve_key is not None:
            ve_entry = header.get(ve_key)
            ve_shape = ve_entry.get("shape") if isinstance(ve_entry, Mapping) else None
            if (
                not isinstance(ve_shape, list)
                or len(ve_shape) != _RANK_2D
                or isinstance(ve_shape[1], bool)
                or not isinstance(ve_shape[1], int)
                or int(ve_shape[1]) <= 0
            ):
                raise ValueError(
                    f"MOSS-Image checkpoint {ve_key!r} has invalid 2D shape {ve_shape!r}"
                )
            probed_in = int(ve_shape[1])

    if probed_in is None:
        cfg_in = config.get("in_channels")
        if cfg_in is not None:
            if isinstance(cfg_in, bool) or not isinstance(cfg_in, int) or cfg_in <= 0:
                raise ValueError(f"MOSS-Image config 'in_channels' must be positive int, got {cfg_in!r}")
            probed_in = int(cfg_in)
        else:
            probed_in = latent_ch

    if probed_in < latent_ch or (probed_in % latent_ch) != 0:
        raise ValueError(
            f"MOSS-Image in_channels ({probed_in}) must be an integer multiple of "
            f"latent_channels ({latent_ch})"
        )
    mult = probed_in // latent_ch
    if mult < 1 or mult > _MAX_IN_CHANNEL_MULT:
        raise ValueError(
            f"MOSS-Image in_channels ({probed_in}) must be 1..{_MAX_IN_CHANNEL_MULT}x "
            f"latent_channels ({latent_ch})"
        )
    return latent_ch, probed_in


def _bias_vals_and_digest(raw_vals: Sequence[Any], *, field: str) -> tuple[list[float], bytes]:
    if len(raw_vals) == 0 or len(raw_vals) > MAX_CONTEXT_BIAS_LEN:
        raise ValueError(
            f"MOSS-Image {field} length {len(raw_vals)} must be in [1, {MAX_CONTEXT_BIAS_LEN}]"
        )
    f32_list = [_to_finite_f32(v, field=f"{field}[{idx}]") for idx, v in enumerate(raw_vals)]
    digest = struct.pack(f"<{len(f32_list)}f", *f32_list)
    return f32_list, digest


def _normalize_step_bias_tensor(
    bias: Any,
    *,
    batch: int,
    seq_lens: Sequence[int],
    padded_seq_len: int | None = None,
) -> list[tuple[list[float], bytes]] | None:
    if bias is None:
        return None
    if not torch.is_tensor(bias):
        raise ValueError(
            f"MOSS-Image context_attention_bias must be a torch.Tensor, got {type(bias).__name__}"
        )
    if bias.dtype == torch.bool or not bias.is_floating_point():
        raise ValueError(
            f"MOSS-Image context_attention_bias must be a non-bool floating-point tensor, got {bias.dtype}"
        )
    if bias.ndim not in (_RANK_1D, _RANK_2D):
        raise ValueError(
            f"MOSS-Image context_attention_bias must be 1D [S] or 2D [B, S], got shape {tuple(bias.shape)}"
        )
    if bias.ndim == _RANK_2D and int(bias.shape[0]) not in (1, batch):
        raise ValueError(
            f"MOSS-Image context_attention_bias batch ({int(bias.shape[0])}) must be 1 or {batch}"
        )
    s_len = int(bias.shape[-1])
    if s_len < 1 or s_len > MAX_CONTEXT_BIAS_LEN:
        raise ValueError(
            f"MOSS-Image context_attention_bias length ({s_len}) must be in [1, {MAX_CONTEXT_BIAS_LEN}]"
        )
    crop_to_seq_lens = (
        padded_seq_len is not None
        and s_len == padded_seq_len
        and all(1 <= txt_len <= s_len for txt_len in seq_lens)
        and any(s_len != txt_len for txt_len in seq_lens)
    )
    if not crop_to_seq_lens:
        for b_idx, txt_len in enumerate(seq_lens):
            if s_len != txt_len:
                raise ValueError(
                    f"MOSS-Image context_attention_bias length ({s_len}) must match "
                    f"encoder_hidden_states[{b_idx}] sequence length ({txt_len})"
                )

    cpu_f32 = bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(cpu_f32).all().item()):
        raise ValueError("MOSS-Image context_attention_bias contains NaN or Inf values")

    out: list[tuple[list[float], bytes]] = []
    for i in range(batch):
        row = cpu_f32 if cpu_f32.ndim == _RANK_1D else (cpu_f32[i] if cpu_f32.shape[0] > 1 else cpu_f32[0])
        if crop_to_seq_lens:
            row = row[: seq_lens[i]]
        vals = [0.0 if float(x) == 0.0 else float(x) for x in row.tolist()]
        out.append((vals, struct.pack(f"<{len(vals)}f", *vals)))
    return out


def _normalize_bias_mapping_or_list(raw: Any) -> dict[int, tuple[list[float], bytes]]:
    if raw is None:
        return {}
    entries: dict[int, tuple[list[float], bytes]] = {}
    if isinstance(raw, Mapping):
        if len(raw) > MAX_CONTEXT_BIAS_ENTRIES:
            raise ValueError(
                f"MOSS-Image context_attention_biases count ({len(raw)}) exceeds {MAX_CONTEXT_BIAS_ENTRIES}"
            )
        for ck, bval in raw.items():
            if isinstance(ck, bool) or not isinstance(ck, int) or not (0 <= ck <= QF_UINT64_MAX):
                raise ValueError(f"MOSS-Image cfg_context_key must be uint64, got {ck!r}")
            if torch.is_tensor(bval):
                if bval.dtype == torch.bool or not bval.is_floating_point() or bval.ndim != _RANK_1D:
                    raise ValueError(
                        f"MOSS-Image bias tensor for key {ck} must be 1D non-bool float tensor, "
                        f"got dtype={bval.dtype} shape={tuple(bval.shape)}"
                    )
                seq_vals = bval.detach().to(device="cpu", dtype=torch.float32).contiguous().tolist()
            elif isinstance(bval, Sequence) and not isinstance(bval, str | bytes | bytearray):
                seq_vals = list(bval)
            else:
                raise ValueError(
                    f"MOSS-Image bias for key {ck} must be 1D tensor or numeric sequence, got {type(bval).__name__}"
                )
            entries[int(ck)] = _bias_vals_and_digest(seq_vals, field=f"context_attention_biases[{ck}]")
    elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        if len(raw) > MAX_CONTEXT_BIAS_ENTRIES:
            raise ValueError(
                f"MOSS-Image context_attention_biases count ({len(raw)}) exceeds {MAX_CONTEXT_BIAS_ENTRIES}"
            )
        for idx, item in enumerate(raw):
            if not isinstance(item, Mapping) or set(item.keys()) != {"cfg_context_key", "bias"}:
                raise ValueError(
                    f"MOSS-Image context_attention_biases[{idx}] must have exact keys "
                    "'cfg_context_key' and 'bias'"
                )
            ck = item["cfg_context_key"]
            if isinstance(ck, bool) or not isinstance(ck, int) or not (0 <= ck <= QF_UINT64_MAX):
                raise ValueError(
                    f"MOSS-Image context_attention_biases[{idx}].cfg_context_key must be uint64, got {ck!r}"
                )
            if int(ck) in entries:
                raise ValueError(f"Duplicate cfg_context_key {ck} in context_attention_biases")
            bval = item["bias"]
            if torch.is_tensor(bval):
                if bval.dtype == torch.bool or not bval.is_floating_point() or bval.ndim != _RANK_1D:
                    raise ValueError(
                        f"MOSS-Image context_attention_biases[{idx}].bias must be 1D float tensor"
                    )
                seq_vals = bval.detach().to(device="cpu", dtype=torch.float32).contiguous().tolist()
            elif isinstance(bval, Sequence) and not isinstance(bval, str | bytes | bytearray):
                seq_vals = list(bval)
            else:
                raise ValueError(
                    f"MOSS-Image context_attention_biases[{idx}].bias must be list or 1D tensor"
                )
            entries[int(ck)] = _bias_vals_and_digest(seq_vals, field=f"context_attention_biases[{idx}].bias")
    else:
        raise ValueError(
            f"MOSS-Image context_attention_biases must be a Mapping or Sequence, got {type(raw).__name__}"
        )
    return dict(sorted(entries.items()))


@register_model(
    arch="moss_image",
    pipeline_classes=("QuantFuncMOSSImagePipeline", "MOSSImagePipeline"),
    transformer_classes=("QuantFuncMOSSImageTransformer2DModel", "MOSSImageTransformer2DModel"),
    engine_arch="moss_image",
    supports_vae_path=True,
    supports_refs_speedup=True,
    supports_ref_latents_method=True,
    supports_rope_scale=True,
)
class QuantFuncMOSSImageTransformer2DModel(QuantFuncBaseTransformer):
    """Drop-in 4D MOSS-Image transformer with dynamic control width, RoPE scaling, refs, and CA bias."""

    model_arch: str = "moss_image"
    _supports_condition_select: bool = True
    _ENGINE_HAS_DEFAULT_REFINE: bool = True
    _DEFAULT_REFINE_OPTIONS: tuple[float, str] | None = (5.0, "first")

    def __init__(
        self,
        *,
        default_ref_latents_method: str | None = None,
        default_rope_options: Mapping[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        validated_default_method = _validate_ref_latents_method(default_ref_latents_method)
        validated_default_rope = _validate_rope_options(default_rope_options)
        super().__init__(**kwargs)

        latent_ch, in_ch = _probe_moss_channels(
            weights_path=self._weights_path,
            config=self.config,
            preset=self._preset,
        )
        self._latent_channels_val: int = latent_ch
        self._in_channels_val: int = in_ch
        self._text_dim_val: int = _resolve_text_dim(self.config)

        if getattr(self.config, "in_channels", None) != in_ch or getattr(self.config, "latent_channels", None) != latent_ch:
            merged_cfg = dict(self.config)
            merged_cfg["in_channels"] = in_ch
            merged_cfg["latent_channels"] = latent_ch
            try:
                self.config = type(self.config)(merged_cfg)
            except Exception:
                pass

        # Persistent constructor/serving defaults (preserved by reset_request_state()).
        self._default_ref_latents_method: str | None = validated_default_method
        self._default_rope_options: dict[str, float] | None = validated_default_rope

        # Per-request transient overrides & active state (cleared by reset_request_state()).
        self._req_ref_latents_method: str | None = None
        self._req_rope_options: dict[str, float] | None = None
        self._active_ref_latents: tuple[torch.Tensor, ...] | None = None
        self._ctx_biases_by_key: dict[int, tuple[list[float], bytes]] = {}
        self._ctx_biases_explicit: bool = False
        self._bound_session_bias_digests: dict[int, bytes] | None = None
        self._bound_session_biases_wire: list[dict[str, Any]] | None = None

    @property
    def latent_channels(self) -> int:
        return self._latent_channels_val

    @property
    def in_channels(self) -> int:
        return self._in_channels_val

    @property
    def text_dim(self) -> int:
        return self._text_dim_val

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
        _ = (config_path, kwargs)
        latent_ch, in_ch = _probe_moss_channels(
            weights_path=weights_path,
            config=config,
            preset=preset,
        )
        _resolve_text_dim(config)
        if isinstance(config, dict):
            config["latent_channels"] = latent_ch
            config["in_channels"] = in_ch
        return {}

    # ── Persistent & per-request state mutators ───────────────────────────

    def set_rope_options(
        self,
        rope_options: Mapping[str, float] | None = None,
        *,
        persistent: bool = False,
    ) -> None:
        """Configure MOSS-Image RoPE scaling/shifting (persistent or per-request transient)."""
        validated = _validate_rope_options(rope_options)
        if persistent:
            self._default_rope_options = validated
        else:
            self._req_rope_options = validated

    def set_ref_latents_method(
        self,
        method: str | None = None,
        *,
        persistent: bool = False,
    ) -> None:
        """Configure MOSS-Image reference latents method (persistent or per-request transient)."""
        validated = _validate_ref_latents_method(method)
        if persistent:
            self._default_ref_latents_method = validated
        else:
            self._req_ref_latents_method = validated

    def set_ref_latents(
        self,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
    ) -> None:
        """Bind transient reference latents (cleared by ``reset_request_state()``)."""
        if ref_latents is None:
            self._active_ref_latents = None
            return
        validated = self._validate_ref_latents_list(ref_latents)
        self._active_ref_latents = tuple(validated) if validated else None

    def set_context_attention_biases(
        self,
        biases: Mapping[int, torch.Tensor | Sequence[float]] | Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Pre-bind ``context_attention_biases`` keyed by ``cfg_context_key``."""
        parsed = _normalize_bias_mapping_or_list(biases)
        if self._session_tracker.explicit_session is not None:
            new_digests = {k: d for k, (_, d) in parsed.items()}
            bound = self._bound_session_bias_digests or {}
            if new_digests != bound:
                raise InvalidArgError(
                    "MOSS-Image cannot modify context_attention_biases inside an active SamplingSession"
                )
            return
        self._ctx_biases_by_key = parsed
        self._ctx_biases_explicit = bool(parsed)

    def reset_request_state(self) -> None:
        """Clear per-request transient state while keeping persistent construction defaults."""
        self._req_rope_options = None
        self._req_ref_latents_method = None
        self._active_ref_latents = None
        self._ctx_biases_by_key.clear()
        self._ctx_biases_explicit = False
        self._bound_session_bias_digests = None
        self._bound_session_biases_wire = None
        super().reset_request_state()

    # ── Explicit SamplingSession (Tier-3) ─────────────────────────────────

    def _effective_rope_options(self, step_rope: Mapping[str, float] | None) -> dict[str, float] | None:
        if step_rope is not None:
            return _validate_rope_options(step_rope)
        if self._req_rope_options is not None:
            return dict(self._req_rope_options)
        if self._default_rope_options is not None:
            return dict(self._default_rope_options)
        return None

    def _effective_ref_latents_method(
        self,
        step_method: str | None,
        *,
        has_refs: bool,
    ) -> str | None:
        if step_method is not None:
            return _validate_ref_latents_method(step_method)
        if self._req_ref_latents_method is not None:
            return self._req_ref_latents_method
        if self._default_ref_latents_method is not None:
            return self._default_ref_latents_method
        return _DEFAULT_REF_LATENTS_METHOD if has_refs else None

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
    ) -> SamplingSession:
        """Create a Tier-3 SamplingSession binding MOSS-Image options and anti-stale bias digests."""
        qf_cond_dtype = (
            _torch_dtype_to_qf(self.dtype)
            if cond_dtype is None
            else (
                _torch_dtype_to_qf(cond_dtype)
                if isinstance(cond_dtype, torch.dtype)
                else int(cond_dtype)
            )
        )
        merged_opts = self._build_base_session_options(
            has_refs=has_refs,
            batch=batch,
            single_cond_group=not do_cfg and batch == 1,
            sigmas=sigmas,
            total_steps=int(num_steps),
        )
        eff_rope = self._effective_rope_options(None)
        if eff_rope:
            merged_opts["rope_options"] = dict(eff_rope)
        eff_ref_method = self._effective_ref_latents_method(None, has_refs=has_refs)
        if eff_ref_method is not None:
            merged_opts["ref_latents_method"] = eff_ref_method
        if self._ctx_biases_by_key:
            merged_opts["context_attention_biases"] = [
                {"cfg_context_key": k, "bias": list(self._ctx_biases_by_key[k][0])}
                for k in sorted(self._ctx_biases_by_key)
            ]
        if self._active_ref_latents:
            srkm_s, cps_s = self._resolve_step_ref_select_options(refs=self._active_ref_latents)
            if srkm_s is not None:
                merged_opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in srkm_s
                ]
            if cps_s is not None:
                merged_opts["cond_select_schedule"] = dict(cps_s)

        if options:
            opt_copy = dict(options)
            if "rope_options" in opt_copy:
                norm_rope = _validate_rope_options(opt_copy["rope_options"])
                if norm_rope:
                    opt_copy["rope_options"] = norm_rope
                else:
                    opt_copy.pop("rope_options", None)
            if "ref_latents_method" in opt_copy:
                norm_rm = _validate_ref_latents_method(opt_copy["ref_latents_method"])
                if norm_rm is None:
                    opt_copy.pop("ref_latents_method", None)
                else:
                    opt_copy["ref_latents_method"] = norm_rm
            if "context_attention_biases" in opt_copy:
                parsed_biases = _normalize_bias_mapping_or_list(opt_copy["context_attention_biases"])
                if parsed_biases:
                    opt_copy["context_attention_biases"] = [
                        {"cfg_context_key": k, "bias": list(parsed_biases[k][0])}
                        for k in sorted(parsed_biases)
                    ]
                else:
                    opt_copy.pop("context_attention_biases", None)
            merged_opts.update(opt_copy)
        self._validate_cond_select_wire_options(merged_opts)

        raw_wire_biases = merged_opts.get("context_attention_biases")
        parsed_bound = _normalize_bias_mapping_or_list(raw_wire_biases)
        bound_digests = {k: d for k, (_, d) in parsed_bound.items()}
        bound_wire = (
            [
                {"cfg_context_key": k, "bias": list(parsed_bound[k][0])}
                for k in sorted(parsed_bound)
            ]
            if parsed_bound
            else None
        )
        self._bound_session_bias_digests = bound_digests
        self._bound_session_biases_wire = bound_wire

        self_ref = weakref.ref(self)
        entered = [False]

        def _on_explicit_session_end() -> None:
            owner = self_ref()
            if owner is None:
                return
            owner._clear_session_bind_caches()
            # SamplingSession.__enter__ runs on_session_end once before opening; keep bound state until exit/abort.
            if entered[0]:
                owner._bound_session_bias_digests = None
                owner._bound_session_biases_wire = None
            else:
                entered[0] = True

        eff_mcd = tuple(int(d) for d in max_context_dims)
        if eff_mcd == (0, 0, 0):
            eff_mcd = (1, int(DEFAULT_MAX_CONTEXT_SEQ), self._text_dim_val)

        sess = SamplingSession(
            handle=self._handle,
            tracker=self._session_tracker,
            width=int(width),
            height=int(height),
            num_steps=int(num_steps),
            max_context_dims=eff_mcd,
            cond_dtype=qf_cond_dtype,
            options=merged_opts,
            sigmas=sigmas,
            do_cfg=do_cfg,
            on_session_end=_on_explicit_session_end,
        )
        sess._moss_bound_bias_digests = bound_digests
        sess._moss_bound_biases_wire = bound_wire
        return sess

    def _clear_subclass_vram_caches(self) -> None:
        self._active_ref_latents = None

    # ── Validation helpers ────────────────────────────────────────────────

    def _validate_ref_latents_list(
        self,
        raw_refs: Sequence[torch.Tensor] | torch.Tensor,
        *,
        batch: int | None = None,
    ) -> list[torch.Tensor]:
        if torch.is_tensor(raw_refs):
            refs_seq: list[torch.Tensor] = [raw_refs]
        elif isinstance(raw_refs, Sequence) and not isinstance(raw_refs, str | bytes | bytearray):
            refs_seq = list(raw_refs)
        else:
            raise ValueError(
                f"MOSS-Image ref_latents must be a Tensor or Sequence[Tensor], got {type(raw_refs).__name__}"
            )
        if not refs_seq:
            return []
        if len(refs_seq) > QF_MAX_STEP_REFS:
            raise ValueError(
                f"MOSS-Image ref_latents count ({len(refs_seq)}) exceeds QF_MAX_STEP_REFS ({QF_MAX_STEP_REFS})"
            )

        latent_ch = self._latent_channels_val
        in_ch = self._in_channels_val
        total_area = 0
        for idx, r in enumerate(refs_seq):
            if not torch.is_tensor(r) or r.ndim != _RANK_4D:
                raise ValueError(
                    f"MOSS-Image ref_latents[{idx}] must be a 4D Tensor [B, C, H, W], "
                    f"got {type(r).__name__} {tuple(r.shape) if torch.is_tensor(r) else ''}"
                )
            if not r.is_floating_point():
                raise ValueError(f"MOSS-Image ref_latents[{idx}] must be floating point, got {r.dtype}")
            rb, rc, rh, rw = (int(d) for d in r.shape)
            if rb != 1 and (batch is None or rb != batch):
                raise ValueError(
                    f"MOSS-Image ref_latents[{idx}] batch dim ({rb}) must be 1"
                    + (f" or {batch}" if batch is not None else "")
                )
            if rh <= 0 or rw <= 0:
                raise ValueError(
                    f"MOSS-Image ref_latents[{idx}] spatial dims must be positive, got {(rh, rw)}"
                )
            if rc not in (latent_ch, in_ch):
                raise ValueError(
                    f"MOSS-Image ref_latents[{idx}] channels ({rc}) must equal "
                    f"latent_channels ({latent_ch}) or in_channels ({in_ch})"
                )
            total_area += rh * rw
            if total_area > QF_MAX_STEP_REF_AREA:
                raise ValueError(
                    f"MOSS-Image total ref_latents spatial area ({total_area}) exceeds {QF_MAX_STEP_REF_AREA}"
                )
        return refs_seq

    def _validate_timestep_input(self, timestep: Any, batch: int) -> None:
        if timestep is None or isinstance(timestep, bool):
            raise ValueError(f"MOSS-Image timestep must be a finite number or tensor, got {timestep!r}")
        max_scale = self._timestep_scale_multiplier()
        if torch.is_tensor(timestep):
            if timestep.dtype == torch.bool:
                raise ValueError("MOSS-Image timestep cannot be a bool tensor")
            if timestep.ndim not in (0, _RANK_1D):
                raise ValueError(f"MOSS-Image timestep tensor must be 0D or 1D, got {timestep.ndim}D")
            n = int(timestep.numel())
            if n not in (1, batch):
                raise ValueError(f"MOSS-Image timestep length ({n}) must be 1 or batch ({batch})")
            vals = timestep.detach().float().reshape(-1).cpu().tolist()
        elif isinstance(timestep, int | float):
            vals = [float(timestep)]
        else:
            raise ValueError(f"MOSS-Image timestep must be scalar or Tensor, got {type(timestep).__name__}")

        for v in vals:
            if not math.isfinite(v) or v < 0.0 or v > max_scale:
                raise ValueError(
                    f"MOSS-Image timestep must be finite in [0, {max_scale}], got {v!r}"
                )

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        concat_latent_image: torch.Tensor | None = None,
        control_latents: torch.Tensor | None = None,
        c_concat: torch.Tensor | None = None,
        rope_options: Mapping[str, float] | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        ref_latents_method: str | None = None,
        image_slots: Sequence[int] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        ref_pixels: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        context_attention_bias: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        return_dict: bool = True,
        audio_hidden_states: Any = None,
        sample_sigmas: Any = None,
        av_conditions: Any = None,
        text_vision_row_ranges: Any = None,
        control: Any = None,
        controlnet_block_samples: Any = None,
        **extra_kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        # Fail-closed rejections for foreign-architecture arguments.
        for bad_name, bad_val in (
            ("audio_hidden_states", audio_hidden_states),
            ("sample_sigmas", sample_sigmas),
            ("av_conditions", av_conditions),
            ("text_vision_row_ranges", text_vision_row_ranges),
            ("control", control),
            ("controlnet_block_samples", controlnet_block_samples),
        ):
            if bad_val is not None:
                raise ValueError(f"MOSS-Image does not support '{bad_name}'")
        for k in _DISALLOWED_EXTRA_KWARGS:
            if extra_kwargs.pop(k, None) is not None:
                raise ValueError(f"MOSS-Image does not support '{k}'")
        if extra_kwargs:
            raise ValueError(f"MOSS-Image unsupported forward kwargs: {sorted(extra_kwargs)}")

        # 1. Validate primary 4D spatial input + optional control concatenation.
        if not torch.is_tensor(hidden_states) or hidden_states.ndim != _RANK_4D:
            raise ValueError(
                "MOSS-Image expects 4D hidden_states [B, C, H, W], got "
                f"{tuple(hidden_states.shape) if torch.is_tensor(hidden_states) else type(hidden_states).__name__}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(f"MOSS-Image hidden_states must be floating point, got {hidden_states.dtype}")

        batch, raw_c, lat_h, lat_w = (int(d) for d in hidden_states.shape)
        if batch < 1 or lat_h <= 0 or lat_w <= 0:
            raise ValueError(f"MOSS-Image invalid hidden_states shape {tuple(hidden_states.shape)}")

        ctrl_candidates = [
            c for c in (concat_latent_image, control_latents, c_concat) if c is not None
        ]
        if len(ctrl_candidates) > 1:
            raise ValueError(
                "Specify at most one of concat_latent_image, control_latents, or c_concat"
            )
        ctrl = ctrl_candidates[0] if ctrl_candidates else None

        in_ch = self._in_channels_val
        latent_ch = self._latent_channels_val
        if ctrl is not None:
            if in_ch <= latent_ch:
                raise ValueError(
                    f"MOSS-Image checkpoint has in_channels={in_ch} == latent_channels={latent_ch}; "
                    "control conditioning requires a wider control-adapted checkpoint"
                )
            if not torch.is_tensor(ctrl) or ctrl.ndim != _RANK_4D or not ctrl.is_floating_point():
                raise ValueError(
                    f"MOSS-Image control latent must be a floating-point 4D Tensor, got {type(ctrl).__name__}"
                )
            cb, cc, ch, cw = (int(d) for d in ctrl.shape)
            if cb not in (1, batch) or (ch, cw) != (lat_h, lat_w) or (raw_c + cc) != in_ch:
                raise ValueError(
                    f"MOSS-Image control latent shape {tuple(ctrl.shape)} incompatible with "
                    f"hidden_states {tuple(hidden_states.shape)} and in_channels={in_ch}"
                )
        elif raw_c != in_ch:
            raise ValueError(
                f"MOSS-Image expected hidden_states channels == {in_ch}, got {raw_c}"
            )

        # 2. Validate 3D text context & optional attention mask.
        if not torch.is_tensor(encoder_hidden_states) or encoder_hidden_states.ndim != _RANK_3D:
            raise ValueError(
                "MOSS-Image requires 3D encoder_hidden_states [B, S, D], got "
                f"{tuple(encoder_hidden_states.shape) if torch.is_tensor(encoder_hidden_states) else type(encoder_hidden_states).__name__}"
            )
        if not encoder_hidden_states.is_floating_point():
            raise ValueError(
                f"MOSS-Image encoder_hidden_states must be floating point, got {encoder_hidden_states.dtype}"
            )
        ctx_b, ctx_s, ctx_d = (int(d) for d in encoder_hidden_states.shape)
        if ctx_b not in (1, batch) or ctx_s < 1 or ctx_d != self._text_dim_val:
            raise ValueError(
                f"MOSS-Image encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} incompatible "
                f"with batch={batch}, text_dim={self._text_dim_val}"
            )

        sample_seq_lens = [ctx_s] * batch
        if encoder_attention_mask is not None:
            if not torch.is_tensor(encoder_attention_mask) or encoder_attention_mask.ndim != _RANK_2D:
                raise ValueError("MOSS-Image encoder_attention_mask must be 2D [B, S]")
            mb, ms = (int(d) for d in encoder_attention_mask.shape)
            if mb not in (1, batch) or ms != ctx_s:
                raise ValueError(
                    f"MOSS-Image encoder_attention_mask shape {tuple(encoder_attention_mask.shape)} "
                    f"must match [1|{batch}, {ctx_s}]"
                )
            for i in range(batch):
                row_m = encoder_attention_mask[i] if mb > 1 else encoder_attention_mask[0]
                nonzero = row_m.detach().bool()
                if not bool(nonzero.all().item()):
                    kept = int(nonzero.sum().item())
                    if kept < 1 or not bool(nonzero[:kept].all().item()):
                        raise ValueError(
                            "MOSS-Image encoder_attention_mask must have >=1 contiguous leading active tokens"
                        )
                    sample_seq_lens[i] = kept

        # 3. Validate timestep/sigmas, RoPE options, refs, image_slots, and CA bias.
        self._validate_timestep_input(timestep, batch)
        sigmas = self._extract_batch_sigmas(timestep, batch)

        eff_rope = self._effective_rope_options(rope_options)
        raw_refs = ref_latents if ref_latents is not None else self._active_ref_latents
        refs_seq = self._validate_ref_latents_list(raw_refs, batch=batch) if raw_refs is not None else []
        has_refs = bool(refs_seq)

        if image_slots is not None:
            if isinstance(image_slots, str | bytes) or not isinstance(image_slots, Sequence):
                raise ValueError(f"MOSS-Image image_slots must be a Sequence[int], got {type(image_slots).__name__}")
            for slot in image_slots:
                if isinstance(slot, bool) or not isinstance(slot, int) or slot != 0:
                    raise ValueError(
                        f"MOSS-Image only supports all-zero image_slots (0); got {list(image_slots)!r}"
                    )
            if has_refs and len(image_slots) != len(refs_seq):
                raise ValueError(
                    f"MOSS-Image image_slots length ({len(image_slots)}) must match ref_latents ({len(refs_seq)})"
                )

        eff_ref_method = self._effective_ref_latents_method(ref_latents_method, has_refs=has_refs)
        step_ref_keep_masks, cond_select_schedule = self._resolve_step_ref_select_options(
            refs=refs_seq,
            ref_keep_masks=ref_keep_masks,
            ref_pixels=ref_pixels,
            condition_keep_plan=condition_keep_plan,
            condition_select=condition_select,
        )
        if encoder_attention_mask is not None:
            biases_per_sample = _normalize_step_bias_tensor(
                context_attention_bias,
                batch=batch,
                seq_lens=sample_seq_lens,
                padded_seq_len=ctx_s,
            )
        else:
            biases_per_sample = _normalize_step_bias_tensor(
                context_attention_bias,
                batch=batch,
                seq_lens=sample_seq_lens,
            )

        # 4. Prepare execution dtype/device & output buffer [B, latent_ch, lat_h, lat_w].
        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        _ = _torch_dtype_to_qf(orig_dtype)
        act_torch_dtype = orig_dtype

        scale = self._spatial_scale()
        pixel_h = lat_h * scale
        pixel_w = lat_w * scale

        out_latent = torch.empty((batch, latent_ch, lat_h, lat_w), dtype=act_torch_dtype, device=dev)
        rope_key = tuple(sorted(eff_rope.items())) if eff_rope else ()
        ref_geom_key = tuple((int(r.shape[1]), int(r.shape[2]), int(r.shape[3])) for r in refs_seq)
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
        geom_key = (pixel_h, pixel_w, in_ch, len(refs_seq), ref_geom_key, rope_key, select_sig, sched_sig)
        stream_ptr = self._producer_stream_ptr(hidden_states)

        # 5. Distributed B=2 CFG parallel dispatch (>= 0.0.30) or per-sample B=1 fallback.
        if self._can_attempt_cfg_parallel_b2(
            batch=batch,
            sigmas=sigmas,
            sigma_eps=_SIGMA_UPJUMP_TOL,
            allow_explicit_session=False,
        ):
            sig0 = float(sigmas[0])
            idx1 = 1 if ctx_b > 1 else 0
            c0 = encoder_hidden_states[0:1, : sample_seq_lens[0], :].to(device=dev, dtype=act_torch_dtype)
            c1 = encoder_hidden_states[idx1 : idx1 + 1, : sample_seq_lens[1], :].to(device=dev, dtype=act_torch_dtype)
            fp0 = self._context_fingerprint(encoder_hidden_states, 0)
            fp1 = self._context_fingerprint(encoder_hidden_states, idx1)
            if encoder_attention_mask is not None and sample_seq_lens[0] != ctx_s:
                fp0 = (fp0, sample_seq_lens[0])
            if encoder_attention_mask is not None and sample_seq_lens[1] != ctx_s:
                fp1 = (fp1, sample_seq_lens[1])
            bias0 = biases_per_sample[0] if biases_per_sample is not None else None
            bias1 = biases_per_sample[1] if biases_per_sample is not None else None
            opts = self._build_base_session_options(
                has_refs=has_refs,
                batch=batch,
                single_cond_group=False,
            )
            if eff_rope:
                opts["rope_options"] = dict(eff_rope)
            if eff_ref_method is not None:
                opts["ref_latents_method"] = eff_ref_method
            if step_ref_keep_masks is not None:
                opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in step_ref_keep_masks
                ]
            if cond_select_schedule is not None:
                opts["cond_select_schedule"] = dict(cond_select_schedule)
            cond_qf_dtype = _torch_dtype_to_qf(c0.dtype)
            sample_geom_key = geom_key + (cond_qf_dtype,)

            def _exec_moss_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                x_base = hidden_states.to(device=dev, dtype=act_torch_dtype)
                if ctrl is not None:
                    c_ctrl = ctrl.to(device=dev, dtype=act_torch_dtype)
                    if int(c_ctrl.shape[0]) == 1:
                        c_ctrl = c_ctrl.expand(batch, -1, -1, -1)
                    x_b2 = torch.cat([x_base, c_ctrl], dim=1).contiguous()
                else:
                    x_b2 = x_base.contiguous()
                if has_refs:
                    ref_b2: list[torch.Tensor] = []
                    for r in refs_seq:
                        ri = r.to(device=dev, dtype=act_torch_dtype)
                        rc = int(ri.shape[1])
                        if rc < in_ch:
                            pad = torch.zeros(
                                (int(ri.shape[0]), in_ch - rc, int(ri.shape[2]), int(ri.shape[3])),
                                dtype=act_torch_dtype,
                                device=dev,
                            )
                            ri = torch.cat([ri, pad], dim=1)
                        ref_b2.append(ri.contiguous())
                    self._run_step_refs(
                        latent_in=x_b2,
                        velocity_out=out_latent,
                        sigma=sig0,
                        step_index=step_idx,
                        total_steps=total_steps,
                        context=packed_ctx,
                        ref_latents=ref_b2,
                        image_slots=[0] * len(ref_b2),
                        cfg_context_key=ctx_key,
                        producer_stream=stream_ptr,
                    )
                else:
                    self._run_step(
                        latent_in=x_b2,
                        velocity_out=out_latent,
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
                geometry_key=sample_geom_key,
                width=pixel_w,
                height=pixel_h,
                producer_stream=stream_ptr,
                prepare_and_run=_exec_moss_b2,
                bias0=bias0,
                bias1=bias1,
            ):
                sample = out_latent.to(dtype=orig_dtype)
                if return_dict:
                    return Transformer2DModelOutput(sample=sample)
                return (sample,)

        for i in range(batch):
            sig_i = float(sigmas[i])
            xi_base = hidden_states[i : i + 1].to(device=dev, dtype=act_torch_dtype)
            if ctrl is not None:
                ci_ctrl = (ctrl[i : i + 1] if ctrl.shape[0] > 1 else ctrl).to(
                    device=dev, dtype=act_torch_dtype
                )
                xi = torch.cat([xi_base, ci_ctrl], dim=1).contiguous()
            else:
                xi = xi_base.contiguous()

            src_ctx_idx = i if ctx_b > 1 else 0
            seq_i = sample_seq_lens[i]
            ci = encoder_hidden_states[src_ctx_idx : src_ctx_idx + 1, :seq_i, :].contiguous()
            cond_qf_dtype = _torch_dtype_to_qf(ci.dtype)
            sample_geom_key = geom_key + (cond_qf_dtype,)

            bias_i = biases_per_sample[i] if biases_per_sample is not None else None
            # Keep distinct key identity if B=2 shares encoder_hidden_states but splits bias per row.
            base_fp = self._context_fingerprint(encoder_hidden_states, src_ctx_idx)
            if ctx_b == 1 and context_attention_bias is not None and context_attention_bias.ndim == _RANK_2D and int(context_attention_bias.shape[0]) > 1:
                sig_id: Any = (base_fp, bias_i[1] if bias_i is not None else None)
            elif encoder_attention_mask is not None and seq_i != ctx_s:
                sig_id = (base_fp, seq_i)
            else:
                sig_id = base_fp

            explicit_sess = self._session_tracker.explicit_session
            if explicit_sess is not None:
                snap = self._session_tracker._ctx_assigner.snapshot()
                pre_key = self._session_tracker.assign_ctx_key(sig_id)
                bound = (
                    self._bound_session_bias_digests
                    if self._bound_session_bias_digests is not None
                    else getattr(explicit_sess, "_moss_bound_bias_digests", {})
                )
                bound_wire = (
                    self._bound_session_biases_wire
                    if self._bound_session_biases_wire is not None
                    else getattr(explicit_sess, "_moss_bound_biases_wire", None)
                )
                if bias_i is not None:
                    if pre_key not in bound or bound[pre_key] != bias_i[1]:
                        self._session_tracker._ctx_assigner.restore(snap)
                        raise InvalidArgError(
                            f"MOSS-Image explicit SamplingSession mismatch for context_attention_bias "
                            f"at cfg_context_key={pre_key}"
                        )
                elif pre_key in bound:
                    self._session_tracker._ctx_assigner.restore(snap)
                    raise InvalidArgError(
                        f"MOSS-Image explicit SamplingSession missing required context_attention_bias "
                        f"for cfg_context_key={pre_key}"
                    )

                exp_steps = (
                    int(explicit_sess.num_steps)
                    if explicit_sess.num_steps is not None
                    else self._session_tracker.bound_total_steps
                )
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=not explicit_sess.do_cfg and batch == 1,
                    sigmas=explicit_sess.sigmas,
                    total_steps=exp_steps,
                )
                if eff_rope:
                    opts["rope_options"] = dict(eff_rope)
                if eff_ref_method is not None:
                    opts["ref_latents_method"] = eff_ref_method
                if bound_wire is not None:
                    opts["context_attention_biases"] = [
                        {"cfg_context_key": e["cfg_context_key"], "bias": list(e["bias"])}
                        for e in bound_wire
                    ]
                if step_ref_keep_masks is not None:
                    opts["step_ref_keep_masks"] = [
                        (dict(m) if m is not None else None) for m in step_ref_keep_masks
                    ]
                if cond_select_schedule is not None:
                    opts["cond_select_schedule"] = dict(cond_select_schedule)
                exp_mcd = explicit_sess.max_context_dims
                if exp_mcd is not None and any(int(d) > 0 for d in exp_mcd):
                    max_ctx_dims = (int(exp_mcd[0]), int(exp_mcd[1]), int(exp_mcd[2]))
                else:
                    max_ctx_dims = (1, max(int(DEFAULT_MAX_CONTEXT_SEQ), seq_i), self._text_dim_val)
            else:
                tracker = self._session_tracker
                bound_seq = int(tracker.bound_max_ctx_seq or 0)
                eff_seq = max(int(DEFAULT_MAX_CONTEXT_SEQ), seq_i, bound_seq)
                max_ctx_dims = (1, eff_seq, self._text_dim_val)

                sess_alive = bool(tracker._session_open) and (self._handle.current_session is not None)
                schedule, planned_steps = tracker._active_schedule_and_total_steps()
                last_sig = tracker._last_sigma
                same_sigma = last_sig is not None and abs(sig_i - last_sig) <= _SIGMA_UPJUMP_TOL
                sigma_upjump = last_sig is not None and sig_i > last_sig + _SIGMA_UPJUMP_TOL
                steps_exhausted = (not same_sigma) and last_sig is not None and (
                    tracker._step_index + 1 >= tracker._bound_total_steps
                )
                will_hard_reset = (
                    (not sess_alive)
                    or (sample_geom_key != tracker._bound_geom_key)
                    or (eff_seq > bound_seq)
                    or (schedule is None and (sigma_upjump or steps_exhausted))
                    or (schedule is not None and planned_steps > tracker._bound_total_steps)
                )
                if will_hard_reset:
                    self._end_session_if_open()
                    if not self._ctx_biases_explicit:
                        self._ctx_biases_by_key.clear()

                pre_key = tracker.assign_ctx_key(sig_id)
                if bias_i is not None:
                    if pre_key not in self._ctx_biases_by_key and len(self._ctx_biases_by_key) >= MAX_CONTEXT_BIAS_ENTRIES:
                        raise InvalidArgError(
                            f"MOSS-Image active context_attention_biases exceed {MAX_CONTEXT_BIAS_ENTRIES}"
                        )
                    self._ctx_biases_by_key[pre_key] = bias_i
                elif not self._ctx_biases_explicit:
                    self._ctx_biases_by_key.pop(pre_key, None)

                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=(batch == 1),
                )
                if eff_rope:
                    opts["rope_options"] = dict(eff_rope)
                if eff_ref_method is not None:
                    opts["ref_latents_method"] = eff_ref_method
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

            oi = torch.empty((1, latent_ch, lat_h, lat_w), dtype=act_torch_dtype, device=dev)
            step_idx, total_steps, ctx_key = self._ensure_session_step(
                width=pixel_w,
                height=pixel_h,
                sigma=sig_i,
                max_context_dims=max_ctx_dims,
                cond_dtype=cond_qf_dtype,
                options=opts,
                geometry_key=sample_geom_key,
                ctx_identity=sig_id,
                producer_stream=stream_ptr,
                preserve_ctx_state_on_options_rotate=True,
            )
            if has_refs:
                ref_i: list[torch.Tensor] = []
                for r in refs_seq:
                    ri = (r[i : i + 1] if int(r.shape[0]) > 1 else r).to(
                        device=dev, dtype=act_torch_dtype
                    )
                    rc = int(ri.shape[1])
                    if rc < in_ch:
                        pad = torch.zeros(
                            (1, in_ch - rc, int(ri.shape[2]), int(ri.shape[3])),
                            dtype=act_torch_dtype,
                            device=dev,
                        )
                        ri = torch.cat([ri, pad], dim=1)
                    ref_i.append(ri.contiguous())
                self._run_step_refs(
                    latent_in=xi,
                    velocity_out=oi,
                    sigma=sig_i,
                    step_index=step_idx,
                    total_steps=total_steps,
                    context=ci,
                    ref_latents=ref_i,
                    image_slots=[0] * len(ref_i),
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
            out_latent[i : i + 1] = oi

        sample = out_latent.to(dtype=orig_dtype)
        if return_dict:
            return Transformer2DModelOutput(sample=sample)
        return (sample,)
