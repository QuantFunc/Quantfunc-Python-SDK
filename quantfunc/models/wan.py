"""Drop-in Wan 2.2 ONLY (A14B T2V/I2V & TI2V-5B) 3D transformer backed by QuantFunc PC Engine."""

from __future__ import annotations

import json
import math
import os
import re
import struct
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from quantfunc.core.checkpoint import (
    PresetMetadata,
    bundled_preset_dir,
    probe_or_verify_sealed_family_header,
    sniff_safetensors_header,
)
from quantfunc.core.config import DEFAULT_MAX_CONTEXT_SEQ
from quantfunc.core.lora import LoRACompatibilityPolicy
from quantfunc.core.memory import validate_unload_bytes, validate_unload_mode
from quantfunc.core.registry import register_model
from quantfunc.core.sol import SolConfig
from quantfunc.models.base import (
    _LORA_FAMILY_ALIASES,
    _LORA_FAMILY_EXCLUDE_ALIASES,
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.handle import (
    FLOAT32_MAX,
    ROPE_SCALE_MAX,
    ROPE_SCALE_MIN,
)

_RANK_1D = 1
_RANK_2D = 2
_RANK_3D = 3
_RANK_5D = 5
_FRAME_SCALE_TOL = 1e-4
_FULL_DENOISE_EPS = 0.9999
_SIGMA_UPJUMP_TOL = 1e-6
_CFG_B2_MAX_BATCH = 2
_CFG_B2_MIN_VRAM_BUDGET_MB = 12288  # < 12 GB budget auto-falls back to serial B=1x2 (6/8/10 GB OOM safety)
_CFG_B2_MIN_FREE_VRAM_BYTES = 2147483648  # 2 GiB physical free VRAM floor for B=2 CFG batching
_CFG_B2_MIN_TOTAL_VRAM_BYTES = 11811160064  # 11 GiB floor (real 12 GB cards pass; 6/8/10 GB cards fall back)
_MAX_PACKED_B2_CTX_CACHE = 4

_ROPE_SCALE_MIN_F32 = struct.unpack("<f", struct.pack("<f", float(ROPE_SCALE_MIN)))[0]
_ROPE_SCALE_MAX_F32 = struct.unpack("<f", struct.pack("<f", float(ROPE_SCALE_MAX)))[0]

WAN_ROPE_OPTION_SUBKEYS: frozenset[str] = frozenset(
    {
        "scale_t",
        "scale_x",
        "scale_y",
        "shift_t",
        "shift_y",
        "shift_x",
    }
)
_WAN_ROPE_SCALE_KEYS: frozenset[str] = frozenset({"scale_t", "scale_x", "scale_y"})

_STRIP_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_BLOCK_IDX_RE = re.compile(r"^blocks\.(\d+)\.")

_WAN22_LORA_ALIASES: tuple[str, ...] = (
    "wan2.2",
    "wan_2.2",
    "wan-2.2",
    "wan22",
    "wan-22",
    "wan_22",
    "wan",
)
_WAN21_EXCLUDE_ALIASES: tuple[str, ...] = (
    "wan2.1",
    "wan_2.1",
    "wan-2.1",
    "wan21",
    "wan-21",
    "wan_21",
)

_DISALLOWED_KWARGS: tuple[str, ...] = (
    "clip_vision_output",
    "clip_fea",
    "encoder_hidden_states_image",
    "time_dim_concat",
    "ref_latents",
    "reference_latents",
    "reference_latent",
    "context_latents",
    "vace_context",
    "vace_strength",
    "camera_conditions",
    "audio_embed",
    "audio_hidden_states",
    "audio_encoder_hidden_states",
    "audio_timestep",
    "audio_frame_t_scales",
    "av_conditions",
    "av_conds",
    "control",
    "controlnet_block_samples",
    "controlnet_single_block_samples",
    "context_attention_bias",
    "context_attention_biases",
    "ref_latents_method",
    "additional_t_cond",
    "step_ref_keep_masks",
    "cond_select_schedule",
    "condition_select",
    "ref_keep_masks",
    "ref_pixels",
    "condition_keep_plan",
    "connectors_path",
    "sample_sigmas",
    "text_vision_row_ranges",
    "text_keep_plan",
    "audio_ref_step_gating",
    "audio_cond_noise_aug",
)


def load_wan_preset_doc() -> dict[str, Any]:
    """Load the bundled Wan 2.2 preset.json metadata dict."""
    preset_path = Path(bundled_preset_dir("wan")) / "preset.json"
    if not preset_path.is_file():
        raise FileNotFoundError(f"Wan 2.2 preset.json missing: {preset_path}")
    with open(preset_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError(f"Wan 2.2 preset.json must be a JSON object: {preset_path}")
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
        raise ValueError(f"Wan 2.2 config missing positive int {key!r}: {val!r}")
    return int(val)


def _to_finite_f32(val: Any, *, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"Wan 2.2 {field} must be a finite number, got {val!r}")
    try:
        f64 = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Wan 2.2 {field} out of float range: {val!r}") from exc
    if not math.isfinite(f64) or abs(f64) > FLOAT32_MAX:
        raise ValueError(f"Wan 2.2 {field} must be finite in float32 range, got {val!r}")
    try:
        f32 = struct.unpack("<f", struct.pack("<f", f64))[0]
    except OverflowError as exc:
        raise ValueError(f"Wan 2.2 {field} overflows float32: {val!r}") from exc
    if not math.isfinite(f32):
        raise ValueError(f"Wan 2.2 {field} must be finite in float32 range, got {val!r}")
    return 0.0 if f32 == 0.0 else f32


def validate_wan_rope_options(raw: Any) -> dict[str, float] | None:
    """Validate Wan 2.2 ``rope_options`` (including ``scale_t``)."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"Wan 2.2 rope_options must be a Mapping, got {type(raw).__name__}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or k not in WAN_ROPE_OPTION_SUBKEYS:
            raise ValueError(
                f"Wan 2.2 rope_options contains unsupported key {k!r}; "
                f"allowed: {sorted(WAN_ROPE_OPTION_SUBKEYS)}"
            )
        f32 = _to_finite_f32(v, field=f"rope_options[{k!r}]")
        if k in _WAN_ROPE_SCALE_KEYS:
            if f32 != 0.0 and not (_ROPE_SCALE_MIN_F32 <= f32 <= _ROPE_SCALE_MAX_F32):
                raise ValueError(
                    f"Wan 2.2 rope_options[{k!r}] must be 0.0 or in [{ROPE_SCALE_MIN}, {ROPE_SCALE_MAX}], got {f32!r}"
                )
        out[k] = f32
    return dict(sorted(out.items())) if out else None


def _match_wan22_geometry(
    preset_doc: Mapping[str, Any],
    *,
    dim: int,
    in_dim: int,
    out_dim: int,
) -> dict[str, Any] | None:
    for entry in preset_doc.get("allowed_geometries") or ():
        if (
            int(entry["dim"]) == dim
            and int(entry["in_dim"]) == in_dim
            and int(entry["out_dim"]) == out_dim
        ):
            return dict(entry)
    return None


def validate_wan22_checkpoint(
    weights_path: str | None,
    *,
    config: Mapping[str, Any] | None = None,
    lib: Any = None,
) -> dict[str, Any]:
    """Fail-closed header check: accepts ONLY Wan 2.2 (ComfyUI & Diffusers naming), rejects Wan 2.1/extensions."""
    preset_doc = load_wan_preset_doc()
    geoms = list(preset_doc.get("allowed_geometries") or ())
    if not geoms:
        raise ValueError("Wan 2.2 preset.json missing allowed_geometries")

    if not (
        isinstance(weights_path, str)
        and weights_path
        and weights_path.lower().endswith(".safetensors")
        and os.path.isfile(weights_path)
    ):
        cfg = config or {}
        dim = int(cfg.get("dim", geoms[0]["dim"]))
        in_dim = int(cfg.get("in_dim", geoms[0]["in_dim"]))
        out_dim = int(cfg.get("out_dim", geoms[0]["out_dim"]))
        matched = _match_wan22_geometry(preset_doc, dim=dim, in_dim=in_dim, out_dim=out_dim)
        if matched is None:
            raise ValueError(
                f"Wan 2.2 unsupported geometry (dim={dim}, in_dim={in_dim}, out_dim={out_dim}); "
                "Wan 2.1 1.3B and non-Wan-2.2 configurations are refused fail-closed"
            )
        matched["naming"] = "comfy"
        return matched

    probe = probe_or_verify_sealed_family_header(
        weights_path,
        "wan",
        lib=lib,
        accepted_family_aliases=("wan22",),
    )
    if probe["is_sealed"]:
        cfg = config or {}
        dim = int(cfg.get("dim", geoms[0]["dim"]))
        in_dim = int(cfg.get("in_dim", geoms[0]["in_dim"]))
        out_dim = int(cfg.get("out_dim", geoms[0]["out_dim"]))
        matched = _match_wan22_geometry(preset_doc, dim=dim, in_dim=in_dim, out_dim=out_dim)
        if matched is None:
            raise ValueError(
                f"Wan 2.2 unsupported geometry (dim={dim}, in_dim={in_dim}, out_dim={out_dim}); "
                "Wan 2.1 1.3B and non-Wan-2.2 configurations are refused fail-closed"
            )
        matched["naming"] = "comfy"
        matched["sealed"] = True
        matched["tier"] = probe["tier"]
        return matched

    header = sniff_safetensors_header(weights_path)
    if not header:
        raise ValueError(f"Wan 2.2 checkpoint header could not be read or is empty: {weights_path}")

    stripped: dict[str, Any] = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        stripped[_strip_prefix(k)] = v

    for hint in preset_doc.get("exclude_tensor_hints") or ():
        if hint in stripped or any(hint in sk for sk in stripped):
            raise ValueError(
                f"Wan 2.2 checkpoint matches unsupported Wan 2.1 / extension hint {hint!r}: {weights_path}"
            )

    has_comfy = "head.modulation" in stripped and "head.head.weight" in stripped
    has_diffusers = "scale_shift_table" in stripped and "proj_out.weight" in stripped
    if not (has_comfy or has_diffusers):
        raise ValueError(
            f"Wan 2.2 checkpoint lacks head/output tensors (ComfyUI or Diffusers naming): {weights_path}"
        )
    naming = "comfy" if has_comfy else "diffusers"

    pe_entry = stripped.get("patch_embedding.weight")
    pe_shape = pe_entry.get("shape") if isinstance(pe_entry, Mapping) else None
    if (
        not isinstance(pe_shape, list)
        or len(pe_shape) != _RANK_5D
        or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in pe_shape)
    ):
        raise ValueError(f"Wan 2.2 patch_embedding.weight has invalid 5D shape {pe_shape!r}: {weights_path}")
    dim = int(pe_shape[0])
    in_dim = int(pe_shape[1])
    patch_area = int(pe_shape[2]) * int(pe_shape[3]) * int(pe_shape[4])

    head_key = "head.head.weight" if has_comfy else "proj_out.weight"
    head_entry = stripped.get(head_key)
    head_shape = head_entry.get("shape") if isinstance(head_entry, Mapping) else None
    if (
        not isinstance(head_shape, list)
        or len(head_shape) != _RANK_2D
        or int(head_shape[1]) != dim
        or (int(head_shape[0]) % patch_area) != 0
    ):
        raise ValueError(f"Wan 2.2 {head_key} shape {head_shape!r} incompatible with dim={dim}: {weights_path}")
    out_dim = int(head_shape[0]) // patch_area

    has_attn = any(
        k in stripped
        for k in (
            "blocks.0.self_attn.q.weight",
            "blocks.0.self_attn.q.qweight",
            "blocks.0.attn1.to_q.weight",
            "blocks.0.attn1.to_q.qweight",
        )
    )
    if not has_attn:
        raise ValueError(f"Wan 2.2 checkpoint lacks expected blocks.0 attention weights: {weights_path}")

    matched = _match_wan22_geometry(preset_doc, dim=dim, in_dim=in_dim, out_dim=out_dim)
    if matched is None:
        raise ValueError(
            f"Wan 2.2 unsupported geometry (dim={dim}, in_dim={in_dim}, out_dim={out_dim}); "
            f"Wan 2.1 1.3B and non-Wan-2.2 checkpoints are refused fail-closed: {weights_path}"
        )

    for ffn_key in (
        "blocks.0.ffn.0.weight",
        "blocks.0.ffn.0.qweight",
        "blocks.0.ffn.net.0.proj.weight",
        "blocks.0.ffn.net.0.proj.qweight",
    ):
        ffn_entry = stripped.get(ffn_key)
        if isinstance(ffn_entry, Mapping):
            ffn_shape = ffn_entry.get("shape")
            if isinstance(ffn_shape, list) and len(ffn_shape) == _RANK_2D:
                if int(ffn_shape[0]) != int(matched["ffn_dim"]):
                    raise ValueError(
                        f"Wan 2.2 {ffn_key} ffn_dim={int(ffn_shape[0])} != expected "
                        f"{int(matched['ffn_dim'])} for {matched['variant']}: {weights_path}"
                    )
            break

    block_indices: set[int] = set()
    for sk in stripped:
        m = _BLOCK_IDX_RE.match(sk)
        if m is not None:
            block_indices.add(int(m.group(1)))
    if len(block_indices) > 1 and len(block_indices) != int(matched["num_layers"]):
        raise ValueError(
            f"Wan 2.2 block count {len(block_indices)} != expected {int(matched['num_layers'])} "
            f"for {matched['variant']}: {weights_path}"
        )

    matched["naming"] = naming
    return matched


def _normalize_frame_t_scales(
    frame_t_scales: Sequence[float] | torch.Tensor | None,
    *,
    num_latent_frames: int,
) -> list[float] | None:
    if frame_t_scales is None:
        return None
    if torch.is_tensor(frame_t_scales):
        if frame_t_scales.ndim != _RANK_1D:
            raise ValueError(
                f"Wan 2.2 frame_t_scales tensor must be 1D [T], got shape {tuple(frame_t_scales.shape)}"
            )
        raw = frame_t_scales.detach().to(device="cpu", dtype=torch.float32).tolist()
    elif isinstance(frame_t_scales, Sequence) and not isinstance(frame_t_scales, str | bytes | bytearray):
        raw = list(frame_t_scales)
    else:
        raise ValueError(f"Wan 2.2 frame_t_scales must be a Sequence or 1D Tensor, got {type(frame_t_scales).__name__}")

    if len(raw) != num_latent_frames:
        raise ValueError(
            f"Wan 2.2 frame_t_scales length ({len(raw)}) must match latent frame count T ({num_latent_frames})"
        )
    vals: list[float] = []
    for idx, elem in enumerate(raw):
        v = _to_finite_f32(elem, field=f"frame_t_scales[{idx}]")
        if v < 0.0 or v > 1.0:
            raise ValueError(f"Wan 2.2 frame_t_scales[{idx}]={v!r} must be in [0.0, 1.0]")
        vals.append(v)
    if all(v >= _FULL_DENOISE_EPS for v in vals):
        return None
    return vals


def _extract_ti2v_scales_from_mask(dm: torch.Tensor, *, num_latent_frames: int) -> list[float] | None:
    if not torch.is_tensor(dm) or dm.ndim != _RANK_5D:
        raise ValueError("Wan 2.2 TI2V denoise_mask must be a 5D Tensor [B, C, T, H, W]")
    if not bool(torch.isfinite(dm).all().item()):
        raise ValueError("Wan 2.2 TI2V denoise_mask must be finite")
    if int(dm.shape[2]) != num_latent_frames:
        raise ValueError(
            f"Wan 2.2 TI2V denoise_mask temporal dim ({int(dm.shape[2])}) != latent T ({num_latent_frames})"
        )
    if int(dm.shape[0]) > 1:
        first = _extract_ti2v_scales_from_mask(dm[0:1], num_latent_frames=num_latent_frames)
        for i in range(1, int(dm.shape[0])):
            if _extract_ti2v_scales_from_mask(dm[i : i + 1], num_latent_frames=num_latent_frames) != first:
                raise ValueError("Wan 2.2 TI2V batch entries must share identical per-frame denoise_mask scales")
        return first
    m = dm[0]
    scales: list[float] = []
    for f in range(num_latent_frames):
        mf = m[:, f]
        lo = float(mf.min().item())
        hi = float(mf.max().item())
        if hi - lo > _FRAME_SCALE_TOL:
            raise ValueError(f"Wan 2.2 TI2V denoise_mask varies within frame {f}; per-frame masks only")
        scales.append(max(0.0, min(1.0, hi)))
    if all(v >= _FULL_DENOISE_EPS for v in scales):
        return None
    return scales


def _build_wan_lora_policy(weights_path: str | None) -> LoRACompatibilityPolicy:
    aliases = dict(_LORA_FAMILY_ALIASES)
    aliases["wan"] = _WAN22_LORA_ALIASES
    excludes = dict(_LORA_FAMILY_EXCLUDE_ALIASES)
    excludes["wan"] = _WAN21_EXCLUDE_ALIASES
    base_name = os.path.basename(weights_path) if weights_path else ""
    return LoRACompatibilityPolicy(
        model_family="wan",
        model_name=base_name,
        family_aliases=aliases,
        family_exclude_aliases=excludes,
    )


@register_model(
    arch="wan",
    pipeline_classes=("WanPipeline", "WanImageToVideoPipeline", "QuantFuncWanPipeline"),
    transformer_classes=("WanTransformer3DModel", "QuantFuncWanTransformer3DModel"),
    engine_arch="wan",
    supports_vae_path=True,
    supports_rope_scale=True,
)
class QuantFuncWanTransformer3DModel(QuantFuncBaseTransformer):
    """Drop-in Wan 2.2 ONLY 5D video transformer (A14B T2V/I2V High/Low & TI2V-5B)."""

    model_arch: str = "wan"
    _supports_condition_select: bool = False

    def __init__(
        self,
        *,
        default_rope_options: Mapping[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        validated_rope = validate_wan_rope_options(default_rope_options)
        super().__init__(**kwargs)
        info = validate_wan22_checkpoint(self._weights_path, config=self.config, lib=self._lib)
        self._variant_val: str = str(info["variant"])
        self._dim_val: int = int(info["dim"])
        self._in_channels_val: int = int(info["in_dim"])
        self._out_channels_val: int = int(info["out_dim"])
        self._ffn_dim_val: int = int(info["ffn_dim"])
        self._num_layers_val: int = int(info["num_layers"])
        self._spatial_compression_val: int = int(info["spatial_compression"])
        self._naming_val: str = str(info["naming"])
        self._text_dim_val: int = _resolve_positive_int(self.config, "text_dim")

        self._default_rope_options: dict[str, float] | None = validated_rope
        self._req_rope_options: dict[str, float] | None = None
        self._packed_b2_ctx_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._lora_manager._compatibility_policy = _build_wan_lora_policy(self._weights_path)

    @property
    def variant(self) -> str:
        return self._variant_val

    @property
    def dim(self) -> int:
        return self._dim_val

    @property
    def in_channels(self) -> int:
        return self._in_channels_val

    @property
    def out_channels(self) -> int:
        return self._out_channels_val

    @property
    def latent_channels(self) -> int:
        return self._out_channels_val

    @property
    def text_dim(self) -> int:
        return self._text_dim_val

    @property
    def naming(self) -> str:
        return self._naming_val

    def _spatial_scale(self) -> int:
        return self._spatial_compression_val

    def set_rope_options(self, rope_options: Mapping[str, float] | None) -> None:
        self._req_rope_options = validate_wan_rope_options(rope_options)

    def _clear_session_bind_caches(self) -> None:
        super()._clear_session_bind_caches()
        self._packed_b2_ctx_cache.clear()

    def _clear_session_ctx_caches(self) -> None:
        self._clear_session_bind_caches()

    def _clear_subclass_vram_caches(self) -> None:
        self._packed_b2_ctx_cache.clear()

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
        """Return True iff a [1, S_txt, text_dim] pos/neg CFG pair can safely run as a single B=2 step."""
        if not (torch.is_tensor(pos_embeds) and torch.is_tensor(neg_embeds)):
            return False
        if pos_embeds.ndim != _RANK_3D or neg_embeds.ndim != _RANK_3D:
            return False
        if not (pos_embeds.is_floating_point() and neg_embeds.is_floating_point()):
            return False
        if pos_embeds.dtype != neg_embeds.dtype or pos_embeds.shape != neg_embeds.shape:
            return False
        if int(pos_embeds.shape[0]) != 1 or int(pos_embeds.shape[1]) < 1:
            return False
        if int(pos_embeds.shape[2]) != self._text_dim_val:
            return False
        eff_dev = device if device is not None else pos_embeds.device
        return self._can_use_batched_cfg_b2(eff_dev)

    def reset_request_state(self) -> None:
        self._req_rope_options = None
        self._packed_b2_ctx_cache.clear()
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
        _resolve_positive_int(config, "text_dim")
        info = validate_wan22_checkpoint(weights_path, config=config, lib=kwargs.get("_native_lib"))
        if isinstance(config, dict):
            config["dim"] = int(info["dim"])
            config["in_dim"] = int(info["in_dim"])
            config["out_dim"] = int(info["out_dim"])
            config["ffn_dim"] = int(info["ffn_dim"])
            config["num_layers"] = int(info["num_layers"])
        return {}

    def _effective_rope_options(self, call_opts: Mapping[str, float] | None) -> dict[str, float] | None:
        if call_opts is not None:
            return validate_wan_rope_options(call_opts)
        if self._req_rope_options is not None:
            return dict(self._req_rope_options)
        if self._default_rope_options is not None:
            return dict(self._default_rope_options)
        return None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        concat_latent_image: torch.Tensor | None = None,
        c_concat: torch.Tensor | None = None,
        frame_t_scales: Sequence[float] | torch.Tensor | None = None,
        denoise_mask: torch.Tensor | None = None,
        rope_options: Mapping[str, float] | None = None,
        concat_mask_index: int | None = None,
        return_dict: bool = True,
        **extra_kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        """Run one Wan 2.2 video denoising step (A14B T2V, A14B I2V 36->16ch, or TI2V-5B 48->48ch)."""
        raw_attn_mask = extra_kwargs.pop("attention_mask", None)
        if raw_attn_mask is None:
            raw_attn_mask = extra_kwargs.pop("encoder_attention_mask", None)
        else:
            extra_kwargs.pop("encoder_attention_mask", None)
        for k in _DISALLOWED_KWARGS:
            val = extra_kwargs.pop(k, None)
            if val is not None and (not isinstance(val, list | tuple) or len(val) > 0):
                raise ValueError(f"Wan 2.2 does not support '{k}'")
        if extra_kwargs:
            raise ValueError(f"Wan 2.2 unsupported forward kwargs: {sorted(extra_kwargs)}")

        if concat_mask_index is not None:
            if isinstance(concat_mask_index, bool) or not isinstance(concat_mask_index, int) or concat_mask_index != 0:
                raise ValueError(f"Wan 2.2 does not support non-zero concat_mask_index={concat_mask_index!r}")

        if not torch.is_tensor(hidden_states) or hidden_states.ndim != _RANK_5D:
            raise ValueError(
                "Wan 2.2 expects 5D hidden_states [B, C, T, H, W], got "
                f"{tuple(hidden_states.shape) if torch.is_tensor(hidden_states) else type(hidden_states).__name__}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(f"Wan 2.2 hidden_states must be floating point, got {hidden_states.dtype}")
        if encoder_hidden_states is None or not torch.is_tensor(encoder_hidden_states):
            raise ValueError("Wan 2.2 requires 3D Tensor encoder_hidden_states [B, S, text_dim]")
        if timestep is None:
            raise ValueError("Wan 2.2 forward requires timestep")

        batch, raw_c, lat_t, lat_h, lat_w = (int(d) for d in hidden_states.shape)
        if batch < 1 or lat_t < 1 or lat_h <= 0 or lat_w <= 0:
            raise ValueError(f"Wan 2.2 invalid hidden_states shape {tuple(hidden_states.shape)}")

        if encoder_hidden_states.ndim != _RANK_3D:
            raise ValueError(
                f"Wan 2.2 encoder_hidden_states must be 3D [B, S, {self._text_dim_val}], "
                f"got {tuple(encoder_hidden_states.shape)}"
            )
        cb, txt_len, cdim = (int(d) for d in encoder_hidden_states.shape)
        if cb not in (1, batch) or txt_len < 1 or cdim != self._text_dim_val:
            raise ValueError(
                f"Wan 2.2 encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} invalid "
                f"(expected B in {{1, {batch}}}, S>=1, D={self._text_dim_val})"
            )

        if concat_latent_image is not None and c_concat is not None:
            raise ValueError("Wan 2.2: specify at most one of concat_latent_image or c_concat")
        extra_concat = concat_latent_image if concat_latent_image is not None else c_concat
        if extra_concat is not None:
            if self._in_channels_val <= self._out_channels_val:
                raise ValueError(
                    f"Wan 2.2 variant '{self._variant_val}' does not accept channel-concat conditioning "
                    f"(in_channels={self._in_channels_val}, out_channels={self._out_channels_val})"
                )
            if not torch.is_tensor(extra_concat) or extra_concat.ndim != _RANK_5D or not extra_concat.is_floating_point():
                raise ValueError("Wan 2.2 concat conditioning must be a floating-point 5D Tensor [B, C_ext, T, H, W]")
            eb, ec, et, eh, ew = (int(d) for d in extra_concat.shape)
            if eb not in (1, batch) or (et, eh, ew) != (lat_t, lat_h, lat_w) or (raw_c + ec) != self._in_channels_val:
                raise ValueError(
                    f"Wan 2.2 concat conditioning shape {tuple(extra_concat.shape)} incompatible with "
                    f"hidden_states {tuple(hidden_states.shape)} and in_channels={self._in_channels_val}"
                )
        elif raw_c != self._in_channels_val:
            raise ValueError(
                f"Wan 2.2 variant '{self._variant_val}' expects hidden_states channels == {self._in_channels_val}, "
                f"got {raw_c}"
            )

        if frame_t_scales is not None and denoise_mask is not None:
            raise ValueError("Wan 2.2: specify at most one of frame_t_scales or denoise_mask")
        if denoise_mask is not None:
            if self._variant_val != "ti2v_5b":
                raise ValueError(
                    f"Wan 2.2 denoise_mask per-frame modulation is only supported on 'ti2v_5b' "
                    f"(got variant '{self._variant_val}')"
                )
            eff_frame_scales = _extract_ti2v_scales_from_mask(denoise_mask, num_latent_frames=lat_t)
        else:
            eff_frame_scales = _normalize_frame_t_scales(frame_t_scales, num_latent_frames=lat_t)

        eff_rope = self._effective_rope_options(rope_options)
        sigmas = self._extract_batch_sigmas(timestep, batch)

        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_dtype
        x_in = hidden_states if hidden_states.dtype == act_dtype else hidden_states.to(dtype=act_dtype)
        ctx_in = (
            encoder_hidden_states
            if (encoder_hidden_states.dtype == act_dtype and encoder_hidden_states.device == dev)
            else encoder_hidden_states.to(device=dev, dtype=act_dtype)
        )

        spatial_scale = self._spatial_scale()
        pixel_h = lat_h * spatial_scale
        pixel_w = lat_w * spatial_scale
        num_frames = (
            self._preset.frames_from_latent_t(lat_t)
            if self._preset is not None
            else (lat_t - 1) * 4 + 1
        )
        cond_qf_dtype = _torch_dtype_to_qf(ctx_in.dtype)

        rope_key = tuple(sorted(eff_rope.items())) if eff_rope else ()
        scales_key = tuple(eff_frame_scales) if eff_frame_scales is not None else None
        geom_key = (self._in_channels_val, self._out_channels_val, lat_t, lat_h, lat_w, rope_key, scales_key, cond_qf_dtype)
        stream_ptr = self._producer_stream_ptr(x_in)
        out5d = torch.empty((batch, self._out_channels_val, lat_t, lat_h, lat_w), dtype=act_dtype, device=dev)

        tracker = self._session_tracker
        session_was_open = bool(tracker._session_open) and (self._handle.current_session is not None)
        if not session_was_open:
            self._packed_b2_ctx_cache.clear()

        # Native B=2 CFG batched dispatch when VRAM headroom & geometry allow;
        # automatically falls back to serial B=1x2 on tight/6/8/10 GB VRAM or mismatched sigmas.
        explicit_sess = tracker.explicit_session
        eff_b2_parallel = self._can_attempt_cfg_parallel_b2(
            batch=batch,
            sigmas=sigmas,
            sigma_eps=_SIGMA_UPJUMP_TOL,
        )
        b2_parallel_attempted = False
        if eff_b2_parallel:
            b2_parallel_attempted = True
            c0_slice, c1_slice = self._slice_b2_cfg_contexts(ctx_in, attention_mask=raw_attn_mask)
            sig0 = float(sigmas[0])
            idx1 = 1 if cb > 1 else 0
            mask_t = raw_attn_mask if isinstance(raw_attn_mask, torch.Tensor) else None
            fp0 = (self._context_fingerprint((encoder_hidden_states, mask_t), 0), int(c0_slice.shape[1]))
            fp1 = (self._context_fingerprint((encoder_hidden_states, mask_t), idx1), int(c1_slice.shape[1]))
            opts = self._build_base_session_options(
                has_refs=False,
                batch=batch,
                single_cond_group=False,
            )
            opts["num_frames"] = int(num_frames)
            if eff_rope:
                opts["rope_options"] = dict(eff_rope)
            if eff_frame_scales is not None:
                opts["frame_t_scales"] = list(eff_frame_scales)
            sample_geom_key = geom_key + (batch,)

            def _exec_wan_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                if extra_concat is not None:
                    ec_t = extra_concat.to(device=dev, dtype=act_dtype)
                    if int(ec_t.shape[0]) == 1:
                        ec_t = ec_t.expand(batch, -1, -1, -1, -1)
                    x_b2 = torch.cat([x_in, ec_t], dim=1).contiguous()
                else:
                    x_b2 = x_in.contiguous()
                self._run_step(
                    latent_in=x_b2,
                    velocity_out=out5d,
                    sigma=sig0,
                    step_index=step_idx,
                    total_steps=total_steps,
                    context=packed_ctx,
                    cfg_context_key=ctx_key,
                    producer_stream=stream_ptr,
                )

            b2_handled = self._run_cfg_parallel_b2(
                c0=c0_slice,
                c1=c1_slice,
                sig0_id=fp0,
                sig1_id=fp1,
                sigma=sig0,
                opts=opts,
                geometry_key=sample_geom_key,
                width=pixel_w,
                height=pixel_h,
                producer_stream=stream_ptr,
                prepare_and_run=_exec_wan_b2,
            )
            if b2_handled:
                sample = out5d.to(dtype=orig_dtype)
                if return_dict:
                    return Transformer2DModelOutput(sample=sample)
                return (sample,)

        packed_seq = txt_len + txt_len
        can_dispatch_b2 = (
            not b2_parallel_attempted
            and batch == _CFG_B2_MAX_BATCH
            and self._can_use_batched_cfg_b2(dev)
            and abs(float(sigmas[0]) - float(sigmas[1])) <= _SIGMA_UPJUMP_TOL
        )
        if can_dispatch_b2 and explicit_sess is not None:
            exp_mcd = explicit_sess.max_context_dims
            if exp_mcd is not None and any(int(d) > 0 for d in exp_mcd):
                if int(exp_mcd[1]) < packed_seq:
                    can_dispatch_b2 = False

        if can_dispatch_b2:
            with self._step_error_cleanup():
                sig0 = float(sigmas[0])
                if extra_concat is not None:
                    ec_t = extra_concat.to(device=dev, dtype=act_dtype)
                    if int(ec_t.shape[0]) == 1:
                        ec_t = ec_t.expand(batch, -1, -1, -1, -1)
                    x_b2 = torch.cat([x_in, ec_t], dim=1).contiguous()
                else:
                    x_b2 = x_in.contiguous()

                idx1 = 1 if cb > 1 else 0
                fp0 = self._context_fingerprint(encoder_hidden_states, 0)
                fp1 = self._context_fingerprint(encoder_hidden_states, idx1)
                if cb == _CFG_B2_MAX_BATCH and ctx_in.is_contiguous():
                    packed_ctx = ctx_in.reshape(1, packed_seq, self._text_dim_val)
                else:
                    pack_key = (fp0, fp1, txt_len)
                    cached_packed = self._packed_b2_ctx_cache.get(pack_key)
                    if cached_packed is None:
                        c0 = ctx_in[0:1]
                        c1 = ctx_in[idx1 : idx1 + 1]
                        cached_packed = torch.cat([c0, c1], dim=1).contiguous()
                        if len(self._packed_b2_ctx_cache) >= _MAX_PACKED_B2_CTX_CACHE:
                            self._packed_b2_ctx_cache.clear()
                        self._packed_b2_ctx_cache[pack_key] = cached_packed
                    packed_ctx = cached_packed

                opts = self._build_base_session_options(
                    has_refs=False,
                    batch=batch,
                    single_cond_group=(batch == 1),
                )
                opts["num_frames"] = int(num_frames)
                if eff_rope:
                    opts["rope_options"] = dict(eff_rope)
                if eff_frame_scales is not None:
                    opts["frame_t_scales"] = list(eff_frame_scales)

                if explicit_sess is not None:
                    exp_mcd = explicit_sess.max_context_dims
                    if exp_mcd is not None and any(int(d) > 0 for d in exp_mcd):
                        max_ctx_dims = (int(exp_mcd[0]), int(exp_mcd[1]), int(exp_mcd[2]))
                    else:
                        max_ctx_dims = (1, max(int(DEFAULT_MAX_CONTEXT_SEQ), packed_seq), self._text_dim_val)
                else:
                    bound_seq = int(tracker.bound_max_ctx_seq or 0)
                    eff_seq = max(int(DEFAULT_MAX_CONTEXT_SEQ), packed_seq, bound_seq)
                    max_ctx_dims = (1, eff_seq, self._text_dim_val)

                sample_geom_key = geom_key + (batch,)
                sig_id: Any = ("b2_cfg", fp0, fp1, txt_len)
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
                )
                ptr_p = int(packed_ctx.data_ptr())
                if ptr_p not in self._session_ctx_keepalive and len(self._session_ctx_keepalive) < _MAX_PACKED_B2_CTX_CACHE:
                    self._session_ctx_keepalive[ptr_p] = packed_ctx

                self._run_step(
                    latent_in=x_b2,
                    velocity_out=out5d,
                    sigma=sig0,
                    step_index=step_idx,
                    total_steps=total_steps,
                    context=packed_ctx,
                    cfg_context_key=ctx_key,
                    producer_stream=stream_ptr,
                )
            sample = out5d.to(dtype=orig_dtype)
            if return_dict:
                return Transformer2DModelOutput(sample=sample)
            return (sample,)

        for i in range(batch):
            with self._step_error_cleanup():
                sig_i = sigmas[i]
                xi_base = x_in[i : i + 1]
                if extra_concat is not None:
                    ec_i = (extra_concat[i : i + 1] if int(extra_concat.shape[0]) > 1 else extra_concat).to(
                        device=dev, dtype=act_dtype
                    )
                    xi = torch.cat([xi_base, ec_i], dim=1).contiguous()
                else:
                    xi = xi_base.contiguous()
                oi = self._ensure_scratch(
                    "wan_out", (1, self._out_channels_val, lat_t, lat_h, lat_w), act_dtype, dev
                )
                src_ctx_idx = i if cb > 1 else 0
                ci = ctx_in[src_ctx_idx : src_ctx_idx + 1].contiguous()

                opts = self._build_base_session_options(
                    has_refs=False,
                    batch=batch,
                    single_cond_group=(batch == 1),
                )
                opts["num_frames"] = int(num_frames)
                if eff_rope:
                    opts["rope_options"] = dict(eff_rope)
                if eff_frame_scales is not None:
                    opts["frame_t_scales"] = list(eff_frame_scales)

                step_idx, total_steps, ctx_key = self._ensure_session_step(
                    width=pixel_w,
                    height=pixel_h,
                    sigma=sig_i,
                    max_context_dims=self._max_context_dims_for(ci),
                    cond_dtype=cond_qf_dtype,
                    options=opts,
                    geometry_key=geom_key,
                    ctx_identity_factory=lambda idx=src_ctx_idx: self._context_fingerprint(
                        encoder_hidden_states, idx
                    ),
                    producer_stream=stream_ptr,
                )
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
                out5d[i : i + 1] = oi

        sample = out5d.to(dtype=orig_dtype)
        if return_dict:
            return Transformer2DModelOutput(sample=sample)
        return (sample,)


class Wan22DualExpertRouter:
    """Thin dual-expert helper routing Wan 2.2 A14B High/Low experts on isolated engine handles."""

    def __init__(
        self,
        high_noise_transformer: QuantFuncWanTransformer3DModel,
        low_noise_transformer: QuantFuncWanTransformer3DModel,
        *,
        boundary_ratio: float = 0.875,
    ) -> None:
        if isinstance(boundary_ratio, bool) or not isinstance(boundary_ratio, int | float):
            raise ValueError(f"boundary_ratio must be a finite float in (0.0, 1.0), got {boundary_ratio!r}")
        br = float(boundary_ratio)
        if not math.isfinite(br) or not (0.0 < br < 1.0):
            raise ValueError(f"boundary_ratio must be in (0.0, 1.0), got {boundary_ratio!r}")
        self.high_noise_transformer = high_noise_transformer
        self.low_noise_transformer = low_noise_transformer
        self.boundary_ratio = br

    def select_expert(self, sigma: float) -> QuantFuncWanTransformer3DModel:
        """Select high-noise expert when sigma >= boundary_ratio, else low-noise expert."""
        return self.high_noise_transformer if float(sigma) >= self.boundary_ratio else self.low_noise_transformer

    def __call__(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        **kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        if timestep is None:
            raise ValueError("Wan22DualExpertRouter requires timestep")
        if torch.is_tensor(timestep):
            sig = float(timestep.detach().float().reshape(-1)[0].item())
        else:
            sig = float(timestep)
        if sig > 1.0:
            sig = sig / 1000.0
        expert = self.select_expert(sig)
        return expert(hidden_states, encoder_hidden_states, timestep=timestep, **kwargs)

    def set_cache(
        self,
        block_cache: float | None = None,
        step_cache: float | None = None,
        step_cache_diff_beta: float | None = None,
    ) -> None:
        """Configure step-cache, block-cache, and diff-beta thresholds atomically on both experts."""
        from quantfunc.core._pipe_hooks import (  # noqa: PLC0415
            _restore_cache_snapshot,
            _snapshot_cache_full,
        )

        touched = frozenset(
            k
            for k, v in (
                ("block_cache", block_cache),
                ("step_cache", step_cache),
                ("step_cache_diff_beta", step_cache_diff_beta),
            )
            if v is not None
        )
        prev_hi = _snapshot_cache_full(self.high_noise_transformer)
        prev_lo = _snapshot_cache_full(self.low_noise_transformer)
        call_kw: dict[str, float | None] = {
            "block_cache": block_cache,
            "step_cache": step_cache,
        }
        if step_cache_diff_beta is not None:
            call_kw["step_cache_diff_beta"] = step_cache_diff_beta
        try:
            self.high_noise_transformer.set_cache(**call_kw)
            self.low_noise_transformer.set_cache(**call_kw)
        except Exception:
            for expert, snap in (
                (self.low_noise_transformer, prev_lo),
                (self.high_noise_transformer, prev_hi),
            ):
                try:
                    _restore_cache_snapshot(expert, snap, touched_override=touched)
                except Exception:
                    pass
            raise

    def set_sol(self, sol_config: SolConfig | str | None) -> None:
        """Configure sparse attention policy atomically on both experts."""
        prev_sol = self.high_noise_transformer.sol_config
        self.high_noise_transformer.set_sol(sol_config)
        try:
            self.low_noise_transformer.set_sol(sol_config)
        except Exception:
            self.high_noise_transformer.set_sol(prev_sol)
            raise

    def set_attention_backend(self, backend: str) -> None:
        """Set attention backend dial atomically on both experts."""
        prev_backend = self.high_noise_transformer.attention_backend
        self.high_noise_transformer.set_attention_backend(backend)
        try:
            self.low_noise_transformer.set_attention_backend(backend)
        except Exception:
            self.high_noise_transformer.set_attention_backend(prev_backend)
            raise

    def set_quality_enhance(self, enabled: bool) -> None:
        """Toggle quality enhancement mode atomically on both experts."""
        if not isinstance(enabled, bool):
            raise ValueError(f"quality_enhance must be bool, got {enabled!r}")
        prev_qe = self.high_noise_transformer.quality_enhance
        self.high_noise_transformer.set_quality_enhance(enabled)
        try:
            self.low_noise_transformer.set_quality_enhance(enabled)
        except Exception:
            self.high_noise_transformer.set_quality_enhance(prev_qe)
            raise

    def _snapshot_refine_options(self) -> tuple[float | None, str | None]:
        """Return the current ``(refine_step_pct, refine_step_anchor)`` pair from high-noise expert."""
        snap_fn = getattr(self.high_noise_transformer, "_snapshot_refine_options", None)
        if callable(snap_fn):
            return snap_fn()
        return (
            getattr(self.high_noise_transformer, "refine_step_pct", None),
            getattr(self.high_noise_transformer, "refine_step_anchor", None),
        )

    def _snapshot_refine_state(self) -> tuple[int | None, float | None, str | None]:
        """Return the current ``(refine_steps, refine_step_pct, refine_step_anchor)`` triple from high-noise expert."""
        state_fn = getattr(self.high_noise_transformer, "_snapshot_refine_state", None)
        if callable(state_fn):
            return state_fn()
        pct, anchor = self._snapshot_refine_options()
        return (
            getattr(self.high_noise_transformer, "refine_steps", None),
            pct,
            anchor,
        )

    def set_refine_options(
        self,
        *,
        refine_steps: int | None = None,
        refine_step_pct: float | None = None,
        refine_step_anchor: str | None = None,
    ) -> None:
        """Configure step-level activation refinement atomically on both experts with full 3-field rollback."""
        prev_steps, prev_pct, prev_anchor = self._snapshot_refine_state()
        self.high_noise_transformer.set_refine_options(
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )
        try:
            self.low_noise_transformer.set_refine_options(
                refine_steps=refine_steps,
                refine_step_pct=refine_step_pct,
                refine_step_anchor=refine_step_anchor,
            )
        except Exception:
            self.high_noise_transformer.set_refine_options(
                refine_steps=prev_steps,
                refine_step_pct=prev_pct,
                refine_step_anchor=prev_anchor,
            )
            raise

    @contextmanager
    def cache_context(self, name: str) -> Iterator[None]:
        """Activate an isolated cache context across both high-noise and low-noise experts."""
        with (
            self.high_noise_transformer.cache_context(name),
            self.low_noise_transformer.cache_context(name),
        ):
            yield

    @property
    def quality_enhance(self) -> bool:
        return self.high_noise_transformer.quality_enhance

    @quality_enhance.setter
    def quality_enhance(self, enabled: bool) -> None:
        self.set_quality_enhance(enabled)

    @property
    def attention_backend(self) -> str:
        return self.high_noise_transformer.attention_backend

    @attention_backend.setter
    def attention_backend(self, backend: str) -> None:
        self.set_attention_backend(backend)

    @property
    def block_cache(self) -> float:
        return self.high_noise_transformer.block_cache

    @block_cache.setter
    def block_cache(self, threshold: float) -> None:
        self.set_cache(block_cache=threshold)

    @property
    def step_cache(self) -> float:
        return self.high_noise_transformer.step_cache

    @step_cache.setter
    def step_cache(self, threshold: float) -> None:
        self.set_cache(step_cache=threshold)

    @property
    def step_cache_diff_beta(self) -> float:
        return self.high_noise_transformer.step_cache_diff_beta

    @step_cache_diff_beta.setter
    def step_cache_diff_beta(self, beta: float) -> None:
        self.set_cache(step_cache_diff_beta=beta)

    @property
    def sol_config(self) -> SolConfig | None:
        return self.high_noise_transformer.sol_config

    @sol_config.setter
    def sol_config(self, config: SolConfig | str | None) -> None:
        self.set_sol(config)

    @property
    def refine_steps(self) -> int | None:
        return self._snapshot_refine_state()[0]

    @refine_steps.setter
    def refine_steps(self, value: int | None) -> None:
        _, cur_pct, cur_anchor = self._snapshot_refine_state()
        self.set_refine_options(
            refine_steps=value,
            refine_step_pct=None if value is not None else cur_pct,
            refine_step_anchor=cur_anchor,
        )

    @property
    def refine_step_pct(self) -> float | None:
        return self._snapshot_refine_options()[0]

    @refine_step_pct.setter
    def refine_step_pct(self, value: float | None) -> None:
        cur_steps, _, cur_anchor = self._snapshot_refine_state()
        self.set_refine_options(
            refine_steps=None if value is not None else cur_steps,
            refine_step_pct=value,
            refine_step_anchor=cur_anchor,
        )

    @property
    def refine_step_anchor(self) -> str | None:
        return self._snapshot_refine_options()[1]

    @refine_step_anchor.setter
    def refine_step_anchor(self, value: str | None) -> None:
        cur_steps, cur_pct, _ = self._snapshot_refine_state()
        self.set_refine_options(
            refine_steps=cur_steps,
            refine_step_pct=cur_pct,
            refine_step_anchor=value,
        )

    def reset_request_state(self) -> None:
        self.high_noise_transformer.reset_request_state()
        self.low_noise_transformer.reset_request_state()

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
        nonblocking: bool = False,
    ) -> int:
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        first_err: BaseException | None = None
        total_freed = 0
        for comp in (self.high_noise_transformer, self.low_noise_transformer):
            if comp is None:
                continue
            try:
                if nonblocking:
                    total_freed += int(comp.unload_vram(req, mode=eff_mode, nonblocking=True) or 0)
                else:
                    total_freed += int(comp.unload_vram(req, mode=eff_mode) or 0)
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
        return total_freed

    def close(self) -> None:
        first_err: BaseException | None = None
        for comp in (self.high_noise_transformer, self.low_noise_transformer):
            if comp is None:
                continue
            try:
                comp.close()
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err


__all__ = [
    "WAN_ROPE_OPTION_SUBKEYS",
    "QuantFuncWanTransformer3DModel",
    "Wan22DualExpertRouter",
    "load_wan_preset_doc",
    "validate_wan22_checkpoint",
    "validate_wan_rope_options",
]
