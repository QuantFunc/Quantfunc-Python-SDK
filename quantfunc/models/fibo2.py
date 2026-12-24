"""Drop-in FIBO 2.0 (Dev & Edit-Turbo) 4D transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import json
import logging
import math
import os
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from quantfunc.core.checkpoint import (
    PresetMetadata,
    probe_or_verify_sealed_family_header,
    sniff_safetensors_header,
)
from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.config import DEFAULT_MAX_CONTEXT_SEQ
from quantfunc.core.registry import register_model
from quantfunc.core.session import SamplingSession, _make_weak_method_callback
from quantfunc.models.base import (
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.capi import QF_MAX_STEP_REF_AREA, QF_MAX_STEP_REFS
from quantfunc.native.handle import (
    FLOAT32_MAX,
    ROPE_OPTIONS_SUBKEY_ALLOWLIST,
    ROPE_SCALE_MAX,
    ROPE_SCALE_MIN,
)

logger = logging.getLogger(__name__)

_RANK_1D = 1
_RANK_2D = 2
_RANK_3D = 3
_RANK_4D = 4
_SIGMA_UPJUMP_TOL = 1e-6
_EXPECTED_CONVROT_GROUPSIZE = 256
_MAX_ATTN_CONFIG_BYTES = 4096
_CFG_B2_MAX_BATCH = 2
_CFG_B2_MIN_VRAM_BUDGET_MB = 12288  # < 12 GB budget auto-falls back to serial B=1x2 (6/8/10 GB OOM safety)
_CFG_B2_MIN_FREE_VRAM_BYTES = 2147483648  # 2 GiB physical free VRAM floor for B=2 CFG batching
_CFG_B2_MIN_TOTAL_VRAM_BYTES = 11811160064  # 11 GiB floor (real 12 GB cards pass; 6/8/10 GB cards fall back)
_MAX_PACKED_B2_CTX_CACHE = 4

# Tagged 64-bit cfg_context_key wire encoding for variable-length (S_pos != S_neg) B=2 CFG
# over the frozen C-API (must match Fibo2Transformer::kFibo2VarlenCtxKeyMagic):
#   bits [63:40] = 24-bit magic 0xF2B256
#   bit  [39]    = no_cache flag (1 => transient slot, 0 => ContextCache)
#   bits [38:23] = 16-bit s_txt_0 in [1, 65535]
#   bits [22:0]  = 23-bit base session context key (non-zero when cached)
_VARLEN_CTX_KEY_MAGIC = 0xF2B2560000000000
_VARLEN_NO_CACHE_BIT = 1 << 39
_VARLEN_LEN_SHIFT = 23
_VARLEN_MAX_SEQ_LEN = 0xFFFF
_VARLEN_BASE_KEY_MASK = (1 << 23) - 1


def _encode_varlen_ctx_key(s_txt_0: int, base_key: int) -> int:
    len_bits = (int(s_txt_0) & _VARLEN_MAX_SEQ_LEN) << _VARLEN_LEN_SHIFT
    eff_base = int(base_key)
    if eff_base <= 0 or eff_base > _VARLEN_BASE_KEY_MASK:
        return _VARLEN_CTX_KEY_MAGIC | _VARLEN_NO_CACHE_BIT | len_bits
    return _VARLEN_CTX_KEY_MAGIC | len_bits | eff_base

_ROPE_SCALE_MIN_F32 = struct.unpack("<f", struct.pack("<f", float(ROPE_SCALE_MIN)))[0]
_ROPE_SCALE_MAX_F32 = struct.unpack("<f", struct.pack("<f", float(ROPE_SCALE_MAX)))[0]

_STRIP_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
)
_REQUIRED_ANCHOR_GROUPS: tuple[tuple[str, ...], ...] = (
    ("perceiver.latent_queries",),
    ("layers.0.attention.qkv.", "layers.0.attention.to_q."),
    ("final_layer.linear.",),
)
_EXCLUDED_HEADER_HINTS: tuple[str, ...] = (
    "cap_embedder.",
    "cap_pad_token",
    "x_pad_token",
    "context_refiner.",
    "shared_block_modulation.",
    "video_head_modulation.",
)
_COMFY_ATTN_CONFIG_SUFFIX = ".comfy_attention.config"

_DISALLOWED_SESSION_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "audio_dims",
        "av_conds",
        "text_vision_row_ranges",
        "ref_latents_method",
        "context_attention_biases",
        "text_keep_plan",
        "audio_ref_step_gating",
        "audio_cond_noise_aug",
        "audio_frame_t_scales",
        "av_sigma_shift_video",
        "av_sigma_shift_audio",
    }
)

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
    "text_vision_row_ranges",
    "ref_latents_method",
    "reference_latents_method",
    "context_attention_bias",
    "context_attention_biases",
    "pooled_output",
    "keyframes",
    "denoise_mask",
    "mask",
    "inpaint_mask",
    "concat_latent_image",
    "control_latents",
    "c_concat",
    "control",
    "controlnet_block_samples",
    "controlnet_single_block_samples",
    "connectors_path",
)


def _strip_prefix(key: str) -> str:
    for prefix in _STRIP_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _anchor_matches(stripped_keys: Mapping[str, Any], hint: str) -> bool:
    if hint.endswith("."):
        return any(sk.startswith(hint) for sk in stripped_keys)
    return hint in stripped_keys


def _to_finite_f32(val: Any, *, field: str) -> float:
    """Convert a non-bool scalar number to exact IEEE float32 (normalizing -0.0 to 0.0)."""
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"FIBO 2.0 {field} must be a finite number, got {val!r}")
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"FIBO 2.0 {field} out of float range: {val!r}") from exc
    if not math.isfinite(fval) or abs(fval) > FLOAT32_MAX:
        raise ValueError(f"FIBO 2.0 {field} must be finite in float32 range, got {val!r}")
    try:
        packed = struct.pack("<f", fval)
    except OverflowError as exc:
        raise ValueError(f"FIBO 2.0 {field} exceeds float32 range: {val!r}") from exc
    out = struct.unpack("<f", packed)[0]
    if not math.isfinite(out) or abs(out) > FLOAT32_MAX:
        raise ValueError(f"FIBO 2.0 {field} exceeds float32 finite bounds: {val!r}")
    return 0.0 if out == 0.0 else out


def _validate_fibo2_rope_options(raw: Any) -> dict[str, float] | None:
    """Validate and normalize FIBO 2.0 ``rope_options``; fail-closed on non-zero ``shift_t``."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"FIBO 2.0 rope_options must be a Mapping, got {type(raw).__name__}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or k not in ROPE_OPTIONS_SUBKEY_ALLOWLIST:
            raise ValueError(
                f"FIBO 2.0 rope_options contains unsupported key {k!r}; "
                f"allowed: {sorted(ROPE_OPTIONS_SUBKEY_ALLOWLIST)}"
            )
        f32 = _to_finite_f32(v, field=f"rope_options[{k!r}]")
        if k == "shift_t" and f32 != 0.0:
            raise ValueError(
                f"FIBO 2.0 rope_options['shift_t']={f32!r} is unsupported (only 0.0 is allowed)"
            )
        if k in ("scale_x", "scale_y"):
            if f32 != 0.0 and not (_ROPE_SCALE_MIN_F32 <= f32 <= _ROPE_SCALE_MAX_F32):
                raise ValueError(
                    f"FIBO 2.0 rope_options[{k!r}] must be 0.0 or in "
                    f"[{ROPE_SCALE_MIN}, {ROPE_SCALE_MAX}], got {f32!r}"
                )
        out[k] = f32
    return dict(sorted(out.items())) if out else None


def _validate_quant_entry(obj: Any, source: str) -> None:
    if not isinstance(obj, Mapping):
        raise ValueError(f"FIBO 2.0 malformed quant metadata entry in {source}")
    fmt = obj.get("format")
    if not isinstance(fmt, str) or not fmt:
        raise ValueError(f"FIBO 2.0 missing quant 'format' in {source}")
    if obj.get("convrot") is True and "convrot_groupsize" in obj:
        gs = obj["convrot_groupsize"]
        if isinstance(gs, bool) or not isinstance(gs, int) or gs != _EXPECTED_CONVROT_GROUPSIZE:
            raise ValueError(
                f"FIBO 2.0 unsupported convrot_groupsize={gs!r} in {source}; "
                f"expected integer {_EXPECTED_CONVROT_GROUPSIZE}"
            )


def _resolve_positive_int(config: Mapping[str, Any], key: str) -> int:
    val = config.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"FIBO 2.0 config missing positive int {key!r}: {val!r}")
    return int(val)


def _resolve_injection_layers(config: Mapping[str, Any], n_layers: int) -> tuple[int, ...]:
    raw = config.get("injection_layers")
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        raise ValueError(f"FIBO 2.0 config missing sequence 'injection_layers': {raw!r}")
    layers: list[int] = []
    prev = -1
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"FIBO 2.0 injection_layers entries must be int, got {item!r}")
        if item < 0 or item >= n_layers or item <= prev:
            raise ValueError(
                f"FIBO 2.0 injection_layers must be strictly increasing in [0, {n_layers}), got {list(raw)!r}"
            )
        layers.append(int(item))
        prev = int(item)
    return tuple(layers)


def validate_fibo2_checkpoint(
    weights_path: str | None,
    *,
    config: Mapping[str, Any] | None = None,
    lib: Any = None,
) -> None:
    """Fail-closed header check: accepts Repacked & Diffusers single-file FIBO 2.0; rejects shards & foreign models."""
    if not (isinstance(weights_path, str) and weights_path):
        return
    low = weights_path.lower()
    if low.endswith(".safetensors.index.json"):
        raise ValueError(
            f"FIBO 2.0 sharded index files are not directly loadable; merge shards via converter first: {weights_path}"
        )
    if not (low.endswith(".safetensors") and os.path.isfile(weights_path)):
        return

    probe = probe_or_verify_sealed_family_header(weights_path, "fibo2", lib=lib)
    if probe["is_sealed"]:
        return

    header = sniff_safetensors_header(weights_path)
    if not header:
        raise ValueError(f"FIBO 2.0 checkpoint header could not be read or is empty: {weights_path}")

    stripped: dict[str, Any] = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        stripped[_strip_prefix(k)] = v
    if not stripped:
        raise ValueError(f"FIBO 2.0 checkpoint contains no tensors: {weights_path}")

    for hint in _EXCLUDED_HEADER_HINTS:
        if any(hint in sk for sk in stripped):
            raise ValueError(
                f"FIBO 2.0 checkpoint matches excluded architecture hint {hint!r}: {weights_path}"
            )

    missing_groups = [
        grp for grp in _REQUIRED_ANCHOR_GROUPS if not any(_anchor_matches(stripped, h) for h in grp)
    ]
    if missing_groups:
        raise ValueError(
            f"FIBO 2.0 checkpoint missing required tensor anchor(s) {missing_groups} "
            f"(partial 2-shard files must be merged via checkpoint converter first): {weights_path}"
        )

    meta = header.get("__metadata__")
    if meta is not None and not isinstance(meta, Mapping):
        raise ValueError(f"FIBO 2.0 safetensors __metadata__ must be a JSON object: {weights_path}")
    if isinstance(meta, Mapping) and "_quantization_metadata" in meta:
        raw_qm = meta["_quantization_metadata"]
        try:
            qm = json.loads(raw_qm) if isinstance(raw_qm, str) else raw_qm
        except ValueError as exc:
            raise ValueError(f"FIBO 2.0 invalid _quantization_metadata JSON: {exc}") from exc
        layers = qm.get("layers") if isinstance(qm, Mapping) else None
        if not isinstance(layers, Mapping) or not layers:
            raise ValueError(f"FIBO 2.0 empty or malformed _quantization_metadata.layers: {weights_path}")
        for layer_name, layer_cfg in layers.items():
            _validate_quant_entry(layer_cfg, f"_quantization_metadata[{layer_name!r}]")

    for sk, info in stripped.items():
        if sk.endswith(_COMFY_ATTN_CONFIG_SUFFIX):
            if not isinstance(info, Mapping) or info.get("dtype") != "U8":
                raise ValueError(f"FIBO 2.0 malformed comfy_attention.config dtype for {sk!r}")
            offsets = info.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != _RANK_2D
                or isinstance(offsets[0], bool)
                or isinstance(offsets[1], bool)
                or not isinstance(offsets[0], int)
                or not isinstance(offsets[1], int)
                or offsets[0] < 0
                or offsets[1] <= offsets[0]
                or (offsets[1] - offsets[0]) > _MAX_ATTN_CONFIG_BYTES
            ):
                raise ValueError(f"FIBO 2.0 invalid comfy_attention.config byte range for {sk!r}")

    if isinstance(config, Mapping):
        in_ch = config.get("in_channels")
        x_entry = stripped.get("x_embedder.weight")
        if isinstance(x_entry, Mapping) and isinstance(in_ch, int) and not isinstance(in_ch, bool):
            shape = x_entry.get("shape")
            if not isinstance(shape, list) or len(shape) != _RANK_2D or int(shape[1]) != int(in_ch):
                raise ValueError(
                    f"FIBO 2.0 x_embedder.weight shape {shape!r} incompatible with in_channels={in_ch}"
                )
        fl_entry = stripped.get("final_layer.linear.weight")
        if isinstance(fl_entry, Mapping) and isinstance(in_ch, int) and not isinstance(in_ch, bool):
            shape = fl_entry.get("shape")
            if not isinstance(shape, list) or len(shape) != _RANK_2D or int(shape[0]) != int(in_ch):
                raise ValueError(
                    f"FIBO 2.0 final_layer.linear.weight shape {shape!r} incompatible with in_channels={in_ch}"
                )


def _validate_session_options_for_fibo2(opts: Mapping[str, Any]) -> dict[str, Any]:
    clean = dict(opts)
    for bad_key in _DISALLOWED_SESSION_OPTION_KEYS:
        if bad_key in clean and clean[bad_key] is not None:
            raise ValueError(f"FIBO 2.0 does not support session option {bad_key!r}")
    if "rope_options" in clean:
        norm_rope = _validate_fibo2_rope_options(clean["rope_options"])
        if norm_rope:
            clean["rope_options"] = norm_rope
        else:
            clean.pop("rope_options", None)
    return clean


@register_model(
    arch="fibo2",
    pipeline_classes=("Fibo2Pipeline", "BriaFibo2Pipeline", "QuantFuncFibo2Pipeline"),
    transformer_classes=(
        "BriaFibo2Transformer2DModel",
        "QuantFuncFibo2Transformer",
        "QuantFuncFibo2Transformer2DModel",
    ),
    engine_arch="fibo2",
    supports_vae_path=True,
    supports_refs_speedup=True,
    supports_rope_scale=True,
)
class QuantFuncFibo2Transformer(QuantFuncBaseTransformer):
    """Drop-in FIBO 2.0 (Dev & Edit-Turbo) 4D transformer supporting T2I, text_render, and multi-ref edit."""

    model_arch: str = "fibo2"
    _supports_condition_select: bool = True

    def __init__(
        self,
        *,
        default_rope_options: Mapping[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._in_channels_val: int = _resolve_positive_int(self.config, "in_channels")
        self._dim_val: int = _resolve_positive_int(self.config, "dim")
        self._n_layers_val: int = _resolve_positive_int(self.config, "n_layers")
        self._cap_feat_dim_val: int = _resolve_positive_int(self.config, "cap_feat_dim")
        self._injection_layers_val: tuple[int, ...] = _resolve_injection_layers(
            self.config, self._n_layers_val
        )
        self._context_dim_val: int = (1 + len(self._injection_layers_val)) * self._cap_feat_dim_val
        self._default_rope_options: dict[str, float] | None = _validate_fibo2_rope_options(
            default_rope_options
        )
        self._req_rope_options: dict[str, float] | None = None
        self._active_ref_latents: list[torch.Tensor] | None = None
        self._packed_b2_ctx_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        validate_fibo2_checkpoint(self._weights_path, config=self.config, lib=self._lib)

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
    def context_dim(self) -> int:
        return self._context_dim_val

    @property
    def injection_layers(self) -> tuple[int, ...]:
        return self._injection_layers_val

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
        _ = (config_path, preset)
        in_ch = _resolve_positive_int(config, "in_channels")
        _ = in_ch
        _resolve_positive_int(config, "dim")
        n_layers = _resolve_positive_int(config, "n_layers")
        _resolve_positive_int(config, "cap_feat_dim")
        _resolve_injection_layers(config, n_layers)
        validate_fibo2_checkpoint(weights_path, config=config, lib=kwargs.get("_native_lib"))
        if "default_rope_options" in kwargs:
            kwargs["default_rope_options"] = _validate_fibo2_rope_options(
                kwargs["default_rope_options"]
            )
        return {}

    def set_rope_options(
        self,
        rope_options: Mapping[str, float] | None,
        *,
        persistent: bool = False,
    ) -> None:
        """Set per-request or persistent default RoPE options (strictly rejects non-zero ``shift_t``)."""
        norm = _validate_fibo2_rope_options(rope_options)
        if persistent:
            self._default_rope_options = norm
        else:
            self._req_rope_options = norm

    def set_reference_latents(self, ref_latents: Sequence[torch.Tensor] | torch.Tensor | None) -> None:
        if ref_latents is None:
            self._active_ref_latents = None
            return
        self._active_ref_latents = self._validate_ref_latents_list(ref_latents, batch=1)

    def _clear_session_bind_caches(self) -> None:
        super()._clear_session_bind_caches()
        self._packed_b2_ctx_cache.clear()

    def _clear_session_ctx_caches(self) -> None:
        self._clear_session_bind_caches()

    def _clear_subclass_vram_caches(self) -> None:
        self._packed_b2_ctx_cache.clear()
        self._active_ref_latents = None

    def _can_use_batched_cfg_b2(self, device: torch.device) -> bool:
        """Return True iff VRAM budget/headroom safely supports native B=2 CFG batching.

        Automatically falls back to serial B=1x2 on tight/6/8/10 GB budgets (vram_budget_mb < 12288),
        explicit block offload, or tight physical CUDA VRAM headroom.
        """
        cfg = getattr(self, "_engine_config", None)
        if cfg is not None:
            offload = str(getattr(cfg, "offload_mode", "auto") or "auto").strip().lower()
            if offload in ("block", "block_offload"):
                return False
            raw_budget = getattr(cfg, "vram_budget_mb", 0)
            if isinstance(raw_budget, int) and not isinstance(raw_budget, bool):
                if 0 < raw_budget < _CFG_B2_MIN_VRAM_BUDGET_MB:
                    return False
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            except RuntimeError:
                return False
            if int(total_bytes) < _CFG_B2_MIN_TOTAL_VRAM_BYTES or int(free_bytes) < _CFG_B2_MIN_FREE_VRAM_BYTES:
                return False
        return True

    def can_batch_cfg_pair(
        self,
        pos_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        *,
        device: torch.device | None = None,
    ) -> bool:
        """Return True iff a [1, S_pos, D] + [1, S_neg, D] CFG pair can run as a single B=2 step."""
        if not (torch.is_tensor(pos_embeds) and torch.is_tensor(neg_embeds)):
            return False
        if pos_embeds.ndim != _RANK_3D or neg_embeds.ndim != _RANK_3D:
            return False
        if not (pos_embeds.is_floating_point() and neg_embeds.is_floating_point()):
            return False
        if pos_embeds.dtype != neg_embeds.dtype:
            return False
        pb, ps, pd = (int(d) for d in pos_embeds.shape)
        nb, ns, nd = (int(d) for d in neg_embeds.shape)
        if pb != 1 or nb != 1 or pd != self._context_dim_val or nd != self._context_dim_val:
            return False
        if ps < 1 or ns < 1:
            return False
        if ps != ns and ps > _VARLEN_MAX_SEQ_LEN:
            return False
        eff_dev = device if device is not None else pos_embeds.device
        return self._can_use_batched_cfg_b2(eff_dev)

    def reset_request_state(self) -> None:
        self._req_rope_options = None
        self._active_ref_latents = None
        self._packed_b2_ctx_cache.clear()
        super().reset_request_state()

    def _effective_rope_options(
        self, step_rope: Mapping[str, float] | None
    ) -> dict[str, float] | None:
        if step_rope is not None:
            return _validate_fibo2_rope_options(step_rope)
        if self._req_rope_options is not None:
            return dict(self._req_rope_options)
        if self._default_rope_options is not None:
            return dict(self._default_rope_options)
        return None

    def _validate_ref_latents_list(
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
                f"FIBO 2.0 ref_latents must be a Tensor or Sequence[Tensor], got {type(ref_latents).__name__}"
            )
        if not refs:
            return []
        if len(refs) > QF_MAX_STEP_REFS:
            raise ValueError(
                f"FIBO 2.0 supports at most {QF_MAX_STEP_REFS} reference latents, got {len(refs)}"
            )
        total_area = 0
        for idx, ref in enumerate(refs):
            if not torch.is_tensor(ref) or ref.ndim != _RANK_4D or not ref.is_floating_point():
                raise ValueError(
                    f"FIBO 2.0 ref_latents[{idx}] must be a floating-point 4D Tensor [B, C, H, W], "
                    f"got {type(ref).__name__}"
                )
            rb, rc, rh, rw = (int(d) for d in ref.shape)
            if rb not in (1, batch):
                raise ValueError(
                    f"FIBO 2.0 ref_latents[{idx}] batch={rb} incompatible with batch={batch}"
                )
            if rc != self._in_channels_val:
                raise ValueError(
                    f"FIBO 2.0 ref_latents[{idx}] channels={rc} != expected {self._in_channels_val}"
                )
            if rh <= 0 or rw <= 0:
                raise ValueError(
                    f"FIBO 2.0 ref_latents[{idx}] spatial shape must be > 0, got {(rh, rw)}"
                )
            total_area += rh * rw
        if total_area > QF_MAX_STEP_REF_AREA:
            raise ValueError(
                f"FIBO 2.0 total reference area {total_area} exceeds limit {QF_MAX_STEP_REF_AREA}"
            )
        return refs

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
        """Create a Tier-3 SamplingSession binding FIBO 2.0 options."""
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
        if self._active_ref_latents:
            srkm_s, cps_s = self._resolve_step_ref_select_options(refs=self._active_ref_latents)
            if srkm_s is not None:
                merged_opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in srkm_s
                ]
            if cps_s is not None:
                merged_opts["cond_select_schedule"] = dict(cps_s)
        if options:
            merged_opts.update(_validate_session_options_for_fibo2(options))
        merged_opts = _validate_session_options_for_fibo2(merged_opts)
        self._validate_cond_select_wire_options(merged_opts)

        eff_mcd = tuple(int(d) for d in max_context_dims)
        if eff_mcd == (0, 0, 0):
            eff_mcd = (1, int(DEFAULT_MAX_CONTEXT_SEQ), self._context_dim_val)

        return SamplingSession(
            handle=self._handle,
            tracker=self._session_tracker,
            width=int(width),
            height=int(height),
            num_steps=int(num_steps),
            max_context_dims=eff_mcd,
            cond_dtype=qf_cond_dtype,
            options=merged_opts,
            sigmas=sigmas,
            do_cfg=bool(do_cfg),
            on_session_end=_make_weak_method_callback(self._clear_session_bind_caches),
        )

    def _validate_timestep_input(self, timestep: Any, batch: int) -> None:
        if timestep is None or isinstance(timestep, bool):
            raise ValueError(f"FIBO 2.0 timestep must be a finite number or tensor, got {timestep!r}")
        max_scale = self._timestep_scale_multiplier()
        if torch.is_tensor(timestep):
            if timestep.dtype == torch.bool:
                raise ValueError("FIBO 2.0 timestep cannot be a bool tensor")
            if timestep.ndim not in (0, _RANK_1D):
                raise ValueError(f"FIBO 2.0 timestep tensor must be 0D or 1D, got {timestep.ndim}D")
            n = int(timestep.numel())
            if n not in (1, batch):
                raise ValueError(f"FIBO 2.0 timestep length ({n}) must be 1 or batch ({batch})")
            vals = timestep.detach().float().reshape(-1).cpu().tolist()
        elif isinstance(timestep, int | float):
            vals = [float(timestep)]
        else:
            raise ValueError(f"FIBO 2.0 timestep must be scalar or Tensor, got {type(timestep).__name__}")

        for v in vals:
            if not math.isfinite(v) or v < 0.0 or v > max_scale:
                raise ValueError(
                    f"FIBO 2.0 timestep must be finite in [0, {max_scale}], got {v!r}"
                )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        encoder_attention_mask: torch.Tensor | None = None,
        ref_latents: Sequence[torch.Tensor] | torch.Tensor | None = None,
        image_slots: Sequence[int] | None = None,
        rope_options: Mapping[str, float] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        ref_pixels: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        return_dict: bool = True,
        **extra_kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        """Run one denoising forward step via ``qf_xfm_step`` or ``qf_xfm_step_refs``."""
        for k in _DISALLOWED_EXTRA_KWARGS:
            if extra_kwargs.pop(k, None) is not None:
                raise ValueError(f"FIBO 2.0 does not support '{k}'")
        if extra_kwargs:
            raise ValueError(f"FIBO 2.0 unsupported forward kwargs: {sorted(extra_kwargs)}")

        # 1. Validate 4D latent input.
        if not torch.is_tensor(hidden_states) or hidden_states.ndim != _RANK_4D:
            raise ValueError(
                "FIBO 2.0 expects 4D hidden_states [B, C, H, W], got "
                f"{tuple(hidden_states.shape) if torch.is_tensor(hidden_states) else type(hidden_states).__name__}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(
                f"FIBO 2.0 hidden_states must be floating point, got {hidden_states.dtype}"
            )
        batch, raw_c, lat_h, lat_w = (int(d) for d in hidden_states.shape)
        if batch < 1 or lat_h <= 0 or lat_w <= 0:
            raise ValueError(f"FIBO 2.0 invalid hidden_states shape {tuple(hidden_states.shape)}")
        if raw_c != self._in_channels_val:
            raise ValueError(
                f"FIBO 2.0 expected hidden_states channels == {self._in_channels_val}, got {raw_c}"
            )

        # 2. Validate 3D 6-bundle context [B|1, S_txt, (1+len(inj))*cap_feat_dim].
        if not torch.is_tensor(encoder_hidden_states) or encoder_hidden_states.ndim != _RANK_3D:
            raise ValueError(
                "FIBO 2.0 requires 3D encoder_hidden_states [B, S, D], got "
                f"{tuple(encoder_hidden_states.shape) if torch.is_tensor(encoder_hidden_states) else type(encoder_hidden_states).__name__}"
            )
        if not encoder_hidden_states.is_floating_point():
            raise ValueError(
                f"FIBO 2.0 encoder_hidden_states must be floating point, got {encoder_hidden_states.dtype}"
            )
        ctx_b, ctx_s, ctx_d = (int(d) for d in encoder_hidden_states.shape)
        if ctx_b not in (1, batch) or ctx_s < 1 or ctx_d != self._context_dim_val:
            raise ValueError(
                f"FIBO 2.0 encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} incompatible "
                f"with batch={batch}, context_dim={self._context_dim_val}"
            )

        sample_seq_lens = [ctx_s] * batch
        if encoder_attention_mask is not None:
            if not torch.is_tensor(encoder_attention_mask) or encoder_attention_mask.ndim != _RANK_2D:
                raise ValueError("FIBO 2.0 encoder_attention_mask must be 2D [B, S]")
            mb, ms = (int(d) for d in encoder_attention_mask.shape)
            if mb not in (1, batch) or ms != ctx_s:
                raise ValueError(
                    f"FIBO 2.0 encoder_attention_mask shape {tuple(encoder_attention_mask.shape)} "
                    f"must match [1|{batch}, {ctx_s}]"
                )
            for i in range(batch):
                row_m = encoder_attention_mask[i] if mb > 1 else encoder_attention_mask[0]
                nonzero = row_m.detach().bool()
                if not bool(nonzero.all().item()):
                    kept = int(nonzero.sum().item())
                    if kept < 1 or not bool(nonzero[:kept].all().item()):
                        raise ValueError(
                            "FIBO 2.0 encoder_attention_mask must have >=1 contiguous leading active tokens"
                        )
                    sample_seq_lens[i] = kept

        # 3. Validate timestep, RoPE options, ref_latents, image_slots, and refs_speedup.
        self._validate_timestep_input(timestep, batch)
        sigmas = self._extract_batch_sigmas(timestep, batch)

        eff_rope = self._effective_rope_options(rope_options)
        raw_refs = ref_latents if ref_latents is not None else self._active_ref_latents
        refs_seq = self._validate_ref_latents_list(raw_refs, batch=batch) if raw_refs is not None else []
        has_refs = bool(refs_seq)

        if image_slots is not None:
            if isinstance(image_slots, str | bytes) or not isinstance(image_slots, Sequence):
                raise ValueError(
                    f"FIBO 2.0 image_slots must be a Sequence[int], got {type(image_slots).__name__}"
                )
            for slot in image_slots:
                if isinstance(slot, bool) or not isinstance(slot, int) or slot != 0:
                    raise ValueError(
                        f"FIBO 2.0 only supports all-zero image_slots (0); got {list(image_slots)!r}"
                    )
            if has_refs and len(image_slots) != len(refs_seq):
                raise ValueError(
                    f"FIBO 2.0 image_slots length ({len(image_slots)}) must match ref_latents ({len(refs_seq)})"
                )

        step_ref_keep_masks, cond_select_schedule = self._resolve_step_ref_select_options(
            refs=refs_seq,
            ref_keep_masks=ref_keep_masks,
            ref_pixels=ref_pixels,
            condition_keep_plan=condition_keep_plan,
            condition_select=condition_select,
        )

        # 4. Prepare execution buffers & check all-zero initial latent guard.
        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        _ = _torch_dtype_to_qf(orig_dtype)
        act_torch_dtype = orig_dtype

        scale = self._spatial_scale()
        pixel_h = lat_h * scale
        pixel_w = lat_w * scale

        out_latent = torch.empty(
            (batch, self._in_channels_val, lat_h, lat_w), dtype=act_torch_dtype, device=dev
        )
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
        geom_key = (
            pixel_h,
            pixel_w,
            self._in_channels_val,
            len(refs_seq),
            ref_geom_key,
            rope_key,
            select_sig,
            sched_sig,
        )
        stream_ptr = self._producer_stream_ptr(hidden_states)

        tracker = self._session_tracker
        session_was_open = bool(tracker._session_open) and (self._handle.current_session is not None)
        if not session_was_open:
            self._packed_b2_ctx_cache.clear()
            if float(hidden_states.detach().abs().max().item()) == 0.0:
                raise ValueError(
                    "FIBO 2.0 initial latent is ALL ZEROS; denoising pure zeros cannot produce a valid image."
                )

        # 5. Native B=2 CFG batched dispatch (supports BOTH equal-length and variable-length S_pos != S_neg
        #    via zero-ABI tagged cfg_context_key); automatically falls back to serial B=1x2 on tight VRAM (< 12 GB)
        #    or mismatched sigmas / non-broadcast refs / insufficient explicit session max_context_dims.
        explicit_sess = tracker.explicit_session
        seq0 = sample_seq_lens[0] if batch >= 1 else 0
        seq1 = sample_seq_lens[1] if batch >= _CFG_B2_MAX_BATCH else 0
        eff_b2_parallel = self._can_attempt_cfg_parallel_b2(
            batch=batch,
            sigmas=sigmas,
            sigma_eps=_SIGMA_UPJUMP_TOL,
        )
        b2_parallel_attempted = False
        if eff_b2_parallel:
            b2_parallel_attempted = True
            sig0 = float(sigmas[0])
            idx1 = 1 if ctx_b > 1 else 0
            c0 = encoder_hidden_states[0:1, :seq0, :]
            c1 = encoder_hidden_states[idx1 : idx1 + 1, :seq1, :]
            fp0 = (self._context_fingerprint((encoder_hidden_states, encoder_attention_mask), 0), int(seq0))
            fp1 = (self._context_fingerprint((encoder_hidden_states, encoder_attention_mask), idx1), int(seq1))
            cond_qf_dtype = _torch_dtype_to_qf(c0.dtype)
            sample_geom_key = geom_key + (cond_qf_dtype, batch)
            if explicit_sess is not None:
                exp_steps = (
                    int(explicit_sess.num_steps)
                    if explicit_sess.num_steps is not None
                    else tracker.bound_total_steps
                )
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=not explicit_sess.do_cfg and batch == 1,
                    sigmas=explicit_sess.sigmas,
                    total_steps=exp_steps,
                )
            else:
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=False,
                )
            if eff_rope:
                opts["rope_options"] = dict(eff_rope)
            if step_ref_keep_masks is not None:
                opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in step_ref_keep_masks
                ]
            if cond_select_schedule is not None:
                opts["cond_select_schedule"] = dict(cond_select_schedule)

            def _exec_fibo_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                x_b2 = hidden_states.to(device=dev, dtype=act_torch_dtype).contiguous()
                if has_refs:
                    ref_b2 = [r.to(device=dev, dtype=act_torch_dtype).contiguous() for r in refs_seq]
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
                prepare_and_run=_exec_fibo_b2,
            ):
                sample = out_latent.to(dtype=orig_dtype)
                if return_dict:
                    return Transformer2DModelOutput(sample=sample)
                return (sample,)

        packed_seq = seq0 + seq1
        can_dispatch_b2 = (
            not b2_parallel_attempted
            and batch == _CFG_B2_MAX_BATCH
            and self._can_use_batched_cfg_b2(dev)
            and abs(float(sigmas[0]) - float(sigmas[1])) <= _SIGMA_UPJUMP_TOL
            and (seq0 == seq1 or seq0 <= _VARLEN_MAX_SEQ_LEN)
            and all(int(r.shape[0]) == 1 for r in refs_seq)
        )
        if can_dispatch_b2 and explicit_sess is not None:
            exp_mcd = explicit_sess.max_context_dims
            if exp_mcd is not None and any(int(d) > 0 for d in exp_mcd):
                if int(exp_mcd[1]) < packed_seq:
                    can_dispatch_b2 = False

        if can_dispatch_b2:
            is_varlen = seq0 != seq1
            sig0 = float(sigmas[0])
            idx1 = 1 if ctx_b > 1 else 0
            fp0 = self._context_fingerprint(encoder_hidden_states, 0)
            fp1 = self._context_fingerprint(encoder_hidden_states, idx1)
            if (
                not is_varlen
                and ctx_b == _CFG_B2_MAX_BATCH
                and seq0 == ctx_s
                and encoder_hidden_states.is_contiguous()
            ):
                packed_ctx = encoder_hidden_states.reshape(1, packed_seq, self._context_dim_val)
            else:
                pack_key = (fp0, fp1, seq0, seq1)
                cached_packed = self._packed_b2_ctx_cache.get(pack_key)
                if cached_packed is None:
                    c0 = encoder_hidden_states[0:1, :seq0, :]
                    c1 = encoder_hidden_states[idx1 : idx1 + 1, :seq1, :]
                    cached_packed = torch.cat([c0, c1], dim=1).contiguous()
                    if len(self._packed_b2_ctx_cache) >= _MAX_PACKED_B2_CTX_CACHE:
                        self._packed_b2_ctx_cache.clear()
                    self._packed_b2_ctx_cache[pack_key] = cached_packed
                packed_ctx = cached_packed

            cond_qf_dtype = _torch_dtype_to_qf(packed_ctx.dtype)
            sample_geom_key = geom_key + (cond_qf_dtype, batch)
            sig_id: Any = ("b2_cfg", fp0, fp1, seq0, seq1)

            if explicit_sess is not None:
                exp_steps = (
                    int(explicit_sess.num_steps)
                    if explicit_sess.num_steps is not None
                    else tracker.bound_total_steps
                )
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=not explicit_sess.do_cfg and batch == 1,
                    sigmas=explicit_sess.sigmas,
                    total_steps=exp_steps,
                )
                exp_mcd = explicit_sess.max_context_dims
                if exp_mcd is not None and any(int(d) > 0 for d in exp_mcd):
                    max_ctx_dims = (int(exp_mcd[0]), int(exp_mcd[1]), int(exp_mcd[2]))
                else:
                    max_ctx_dims = (1, max(int(DEFAULT_MAX_CONTEXT_SEQ), packed_seq), self._context_dim_val)
            else:
                bound_seq = int(tracker.bound_max_ctx_seq or 0)
                eff_seq = max(int(DEFAULT_MAX_CONTEXT_SEQ), packed_seq, bound_seq)
                max_ctx_dims = (1, eff_seq, self._context_dim_val)
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=(batch == 1),
                )

            if eff_rope:
                opts["rope_options"] = dict(eff_rope)
            if step_ref_keep_masks is not None:
                opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in step_ref_keep_masks
                ]
            if cond_select_schedule is not None:
                opts["cond_select_schedule"] = dict(cond_select_schedule)

            step_idx, total_steps, ctx_key = self._ensure_session_step(
                width=pixel_w,
                height=pixel_h,
                sigma=sig0,
                max_context_dims=max_ctx_dims,
                cond_dtype=cond_qf_dtype,
                options=opts,
                geometry_key=sample_geom_key,
                ctx_identity=sig_id,
                producer_stream=stream_ptr,
                preserve_ctx_state_on_options_rotate=True,
            )
            wire_ctx_key = _encode_varlen_ctx_key(seq0, ctx_key) if is_varlen else ctx_key
            # Keep packed context tensor pinned in keepalive so its data_ptr stays stable across steps.
            ptr_p = int(packed_ctx.data_ptr())
            if ptr_p not in self._session_ctx_keepalive and len(self._session_ctx_keepalive) < _MAX_PACKED_B2_CTX_CACHE:
                self._session_ctx_keepalive[ptr_p] = packed_ctx

            x_b2 = hidden_states.to(device=dev, dtype=act_torch_dtype).contiguous()
            if has_refs:
                ref_b2 = [r.to(device=dev, dtype=act_torch_dtype).contiguous() for r in refs_seq]
                self._run_step_refs(
                    latent_in=x_b2,
                    velocity_out=out_latent,
                    sigma=sig0,
                    step_index=step_idx,
                    total_steps=total_steps,
                    context=packed_ctx,
                    ref_latents=ref_b2,
                    image_slots=[0] * len(ref_b2),
                    cfg_context_key=wire_ctx_key,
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
                    cfg_context_key=wire_ctx_key,
                    producer_stream=stream_ptr,
                )
            sample = out_latent.to(dtype=orig_dtype)
            if return_dict:
                return Transformer2DModelOutput(sample=sample)
            return (sample,)

        # 6. Per-sample B=1 serial fallback dispatch to PC Engine.
        for i in range(batch):
            sig_i = float(sigmas[i])
            xi = hidden_states[i : i + 1].to(device=dev, dtype=act_torch_dtype).contiguous()
            src_ctx_idx = i if ctx_b > 1 else 0
            seq_i = sample_seq_lens[i]
            ci = encoder_hidden_states[src_ctx_idx : src_ctx_idx + 1, :seq_i, :].contiguous()
            cond_qf_dtype = _torch_dtype_to_qf(ci.dtype)
            sample_geom_key = geom_key + (cond_qf_dtype,)

            base_fp = self._context_fingerprint(encoder_hidden_states, src_ctx_idx)
            sig_id: Any = (base_fp, seq_i) if (encoder_attention_mask is not None and seq_i != ctx_s) else base_fp

            explicit_sess = tracker.explicit_session
            if explicit_sess is not None:
                exp_steps = (
                    int(explicit_sess.num_steps)
                    if explicit_sess.num_steps is not None
                    else tracker.bound_total_steps
                )
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=not explicit_sess.do_cfg and batch == 1,
                    sigmas=explicit_sess.sigmas,
                    total_steps=exp_steps,
                )
                exp_mcd = explicit_sess.max_context_dims
                if exp_mcd is not None and any(int(d) > 0 for d in exp_mcd):
                    max_ctx_dims = (int(exp_mcd[0]), int(exp_mcd[1]), int(exp_mcd[2]))
                else:
                    max_ctx_dims = (1, max(int(DEFAULT_MAX_CONTEXT_SEQ), seq_i), self._context_dim_val)
            else:
                bound_seq = int(tracker.bound_max_ctx_seq or 0)
                eff_seq = max(int(DEFAULT_MAX_CONTEXT_SEQ), seq_i, bound_seq)
                max_ctx_dims = (1, eff_seq, self._context_dim_val)
                opts = self._build_base_session_options(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=(batch == 1),
                )

            if eff_rope:
                opts["rope_options"] = dict(eff_rope)
            if step_ref_keep_masks is not None:
                opts["step_ref_keep_masks"] = [
                    (dict(m) if m is not None else None) for m in step_ref_keep_masks
                ]
            if cond_select_schedule is not None:
                opts["cond_select_schedule"] = dict(cond_select_schedule)

            oi = torch.empty((1, self._in_channels_val, lat_h, lat_w), dtype=act_torch_dtype, device=dev)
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
                ref_i = [
                    (r[i : i + 1] if int(r.shape[0]) > 1 else r)
                    .to(device=dev, dtype=act_torch_dtype)
                    .contiguous()
                    for r in refs_seq
                ]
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


QuantFuncFibo2Transformer2DModel = QuantFuncFibo2Transformer

__all__ = [
    "QuantFuncFibo2Transformer",
    "QuantFuncFibo2Transformer2DModel",
    "validate_fibo2_checkpoint",
]
