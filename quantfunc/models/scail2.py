"""Drop-in SCAIL-2 (14B video-only) 3D transformer backed by QuantFunc PC Engine."""

from __future__ import annotations

import ctypes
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
from quantfunc.core.registry import register_model
from quantfunc.models.base import (
    _CFG_B2_BATCH,
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.errors import UnsupportedError
from quantfunc.native.handle import (
    FLOAT32_MAX,
    ROPE_SCALE_MAX,
    ROPE_SCALE_MIN,
)
from quantfunc.native.loader import resolve_effective_engine_version

_RANK_2D = 2
_RANK_3D = 3
_RANK_5D = 5
_INT32_MAX = (1 << 31) - 1
_SIGMA_UPJUMP_TOL = 1e-6

_ROPE_SCALE_MIN_F32 = struct.unpack("<f", struct.pack("<f", float(ROPE_SCALE_MIN)))[0]
_ROPE_SCALE_MAX_F32 = struct.unpack("<f", struct.pack("<f", float(ROPE_SCALE_MAX)))[0]

SCAIL2_ROPE_OPTION_SUBKEYS: frozenset[str] = frozenset(
    {
        "scale_t",
        "scale_x",
        "scale_y",
        "shift_t",
        "shift_y",
        "shift_x",
    }
)
_SCAIL2_ROPE_SCALE_KEYS: frozenset[str] = frozenset({"scale_t", "scale_x", "scale_y"})
_ALLOWED_AV_COND_KINDS: frozenset[str] = frozenset(
    {
        "ref_latent",
        "pose_latent",
        "ref_mask",
        "driving_mask",
        "clip_vision_fea",
    }
)

_STRIP_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_BLOCK_IDX_RE = re.compile(r"^blocks\.(\d+)\.")

_DISALLOWED_KWARGS: tuple[str, ...] = (
    "frame_t_scales",
    "denoise_mask",
    "concat_latent_image",
    "c_concat",
    "concat_mask_index",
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
    "refs_speedup",
    "additional_t_cond",
    "guidance",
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

_MIN_ENGINE_VERSION_SCAIL2_DEFAULT: tuple[int, int, int] = (0, 0, 31)


def load_scail2_preset_doc() -> dict[str, Any]:
    """Load the bundled SCAIL-2 preset.json metadata dict."""
    preset_path = Path(bundled_preset_dir("scail2")) / "preset.json"
    if not preset_path.is_file():
        raise FileNotFoundError(f"SCAIL-2 preset.json missing: {preset_path}")
    with open(preset_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError(f"SCAIL-2 preset.json must be a JSON object: {preset_path}")
    return doc


def _parse_version_tuple(raw: Any) -> tuple[int, int, int]:
    if isinstance(raw, str):
        parts = raw.strip().split(".")
        if len(parts) == _RANK_3D and all(p.isdigit() for p in parts):
            return (int(parts[0]), int(parts[1]), int(parts[2]))
    return _MIN_ENGINE_VERSION_SCAIL2_DEFAULT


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
        raise ValueError(f"SCAIL-2 config missing positive int {key!r}: {val!r}")
    return int(val)


def _to_finite_f32(val: Any, *, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"SCAIL-2 {field} must be a finite number, got {val!r}")
    try:
        f64 = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"SCAIL-2 {field} out of float range: {val!r}") from exc
    if not math.isfinite(f64) or abs(f64) > FLOAT32_MAX:
        raise ValueError(f"SCAIL-2 {field} must be finite in float32 range, got {val!r}")
    try:
        f32 = struct.unpack("<f", struct.pack("<f", f64))[0]
    except OverflowError as exc:
        raise ValueError(f"SCAIL-2 {field} overflows float32: {val!r}") from exc
    if not math.isfinite(f32):
        raise ValueError(f"SCAIL-2 {field} must be finite in float32 range, got {val!r}")
    return 0.0 if f32 == 0.0 else f32


def validate_scail2_rope_options(raw: Any) -> dict[str, float] | None:
    """Validate SCAIL-2 ``rope_options`` with strict ``scale > 0`` domain check."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"SCAIL-2 rope_options must be a Mapping, got {type(raw).__name__}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or k not in SCAIL2_ROPE_OPTION_SUBKEYS:
            raise ValueError(
                f"SCAIL-2 rope_options contains unsupported key {k!r}; "
                f"allowed: {sorted(SCAIL2_ROPE_OPTION_SUBKEYS)}"
            )
        f32 = _to_finite_f32(v, field=f"rope_options[{k!r}]")
        if k in _SCAIL2_ROPE_SCALE_KEYS:
            if not (_ROPE_SCALE_MIN_F32 <= f32 <= _ROPE_SCALE_MAX_F32):
                raise ValueError(
                    f"SCAIL-2 rope_options[{k!r}] must be strictly positive in "
                    f"[{ROPE_SCALE_MIN}, {ROPE_SCALE_MAX}], got {f32!r}"
                )
        out[k] = f32
    return dict(sorted(out.items())) if out else None


def _contains_unsupported_format_meta(meta: Any) -> bool:
    if not isinstance(meta, Mapping):
        return False
    raw_qm = meta.get("_quantization_metadata")
    if raw_qm is None:
        return False
    if isinstance(raw_qm, str):
        try:
            qm = json.loads(raw_qm)
        except ValueError:
            return "mxfp8" in raw_qm.lower()
    elif isinstance(raw_qm, Mapping):
        qm = raw_qm
    else:
        return False
    if not isinstance(qm, Mapping):
        return False
    layers = qm.get("layers")
    if isinstance(layers, Mapping):
        for entry in layers.values():
            if isinstance(entry, Mapping):
                fmt = str(entry.get("format", "")).strip().lower()
                if "mxfp8" in fmt:
                    return True
    for entry in qm.values():
        if isinstance(entry, Mapping):
            fmt = str(entry.get("format", "")).strip().lower()
            if "mxfp8" in fmt:
                return True
    return False


def _match_scail2_geometry(
    preset_doc: Mapping[str, Any],
    *,
    dim: int,
    in_dim: int,
    mask_dim: int,
    out_dim: int,
    patch_size: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    for entry in preset_doc.get("allowed_geometries") or ():
        if (
            int(entry["dim"]) == dim
            and int(entry["in_dim"]) == in_dim
            and int(entry["mask_dim"]) == mask_dim
            and int(entry["out_dim"]) == out_dim
        ):
            if patch_size is not None:
                exp_patch = entry.get("patch_size")
                if (
                    not isinstance(exp_patch, list | tuple)
                    or len(exp_patch) != _RANK_3D
                    or len(patch_size) != _RANK_3D
                    or any(isinstance(d, bool) or not isinstance(d, int) for d in patch_size)
                    or [int(d) for d in patch_size] != [int(d) for d in exp_patch]
                ):
                    continue
            return dict(entry)
    return None


def _require_5d_shape(stripped: Mapping[str, Any], key: str, weights_path: str) -> list[int]:
    entry = stripped.get(key)
    shape = entry.get("shape") if isinstance(entry, Mapping) else None
    if (
        not isinstance(shape, list)
        or len(shape) != _RANK_5D
        or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
    ):
        raise ValueError(f"SCAIL-2 {key} has invalid 5D shape {shape!r}: {weights_path}")
    return [int(d) for d in shape]


def validate_scail2_checkpoint(
    weights_path: str | None,
    *,
    config: Mapping[str, Any] | None = None,
    lib: Any = None,
    preset_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed header check: accepts only SCAIL-2 14B checkpoints with all 6 anchors."""
    eff_preset = preset_doc if preset_doc is not None else load_scail2_preset_doc()
    geoms = list(eff_preset.get("allowed_geometries") or ())
    if not geoms:
        raise ValueError("SCAIL-2 preset.json missing allowed_geometries")
    default_geom = geoms[0]

    def _cfg_patch_size(cfg_map: Mapping[str, Any]) -> list[int] | None:
        raw_ps = cfg_map.get("patch_size")
        if raw_ps is None:
            return None
        if (
            not isinstance(raw_ps, list | tuple)
            or len(raw_ps) != _RANK_3D
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in raw_ps)
        ):
            raise ValueError(f"SCAIL-2 invalid patch_size {raw_ps!r}")
        return [int(d) for d in raw_ps]

    if not (
        isinstance(weights_path, str)
        and weights_path
        and weights_path.lower().endswith(".safetensors")
        and os.path.isfile(weights_path)
    ):
        cfg = config or {}
        dim = int(cfg.get("dim", default_geom["dim"]))
        in_dim = int(cfg.get("in_dim", default_geom["in_dim"]))
        mask_dim = int(cfg.get("mask_dim", default_geom["mask_dim"]))
        out_dim = int(cfg.get("out_dim", default_geom["out_dim"]))
        cfg_patch = _cfg_patch_size(cfg)
        matched = _match_scail2_geometry(
            eff_preset,
            dim=dim,
            in_dim=in_dim,
            mask_dim=mask_dim,
            out_dim=out_dim,
            patch_size=cfg_patch,
        )
        if matched is None:
            raise ValueError(
                f"SCAIL-2 unsupported geometry (dim={dim}, in_dim={in_dim}, "
                f"mask_dim={mask_dim}, out_dim={out_dim}, patch_size={cfg_patch!r}); "
                "only whitelisted 14B checkpoints are accepted"
            )
        return matched

    probe = probe_or_verify_sealed_family_header(
        weights_path,
        "scail2",
        lib=lib,
        accepted_family_aliases=("scail-2", "scail_2"),
    )
    if probe["is_sealed"]:
        cfg = config or {}
        dim = int(cfg.get("dim", default_geom["dim"]))
        in_dim = int(cfg.get("in_dim", default_geom["in_dim"]))
        mask_dim = int(cfg.get("mask_dim", default_geom["mask_dim"]))
        out_dim = int(cfg.get("out_dim", default_geom["out_dim"]))
        cfg_patch = _cfg_patch_size(cfg)
        matched = _match_scail2_geometry(
            eff_preset,
            dim=dim,
            in_dim=in_dim,
            mask_dim=mask_dim,
            out_dim=out_dim,
            patch_size=cfg_patch,
        )
        if matched is None:
            raise ValueError(
                f"SCAIL-2 unsupported geometry (dim={dim}, in_dim={in_dim}, "
                f"mask_dim={mask_dim}, out_dim={out_dim}, patch_size={cfg_patch!r}); "
                "only whitelisted 14B checkpoints are accepted"
            )
        matched["sealed"] = True
        matched["tier"] = probe["tier"]
        return matched

    header = sniff_safetensors_header(weights_path)
    if not header:
        raise ValueError(f"SCAIL-2 checkpoint header could not be read or is empty: {weights_path}")

    if _contains_unsupported_format_meta(header.get("__metadata__")):
        raise ValueError(
            f"SCAIL-2 checkpoint uses unsupported mxfp8 / mixed mxfp8 format (LD_FMT_UNS): {weights_path}"
        )

    stripped: dict[str, Any] = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        stripped[_strip_prefix(k)] = v

    for hint in eff_preset.get("exclude_tensor_hints") or ():
        if hint in stripped or any(hint in sk for sk in stripped):
            raise ValueError(
                f"SCAIL-2 checkpoint matches forbidden extension hint {hint!r}: {weights_path}"
            )

    anchor_groups = list(eff_preset.get("all_tensor_hints") or ())
    if not anchor_groups:
        raise ValueError("SCAIL-2 preset.json missing all_tensor_hints")
    for group in anchor_groups:
        if not any(key in stripped for key in group):
            raise ValueError(
                f"SCAIL-2 checkpoint missing required anchor tensor {list(group)!r}: {weights_path}"
            )

    pe_shape = _require_5d_shape(stripped, "patch_embedding.weight", weights_path)
    pose_shape = _require_5d_shape(stripped, "patch_embedding_pose.weight", weights_path)
    mask_shape = _require_5d_shape(stripped, "patch_embedding_mask.weight", weights_path)

    dim, in_dim, pt, ph, pw = pe_shape
    if pose_shape != pe_shape:
        raise ValueError(
            f"SCAIL-2 patch_embedding_pose.weight shape {pose_shape!r} != "
            f"patch_embedding.weight shape {pe_shape!r}: {weights_path}"
        )
    if mask_shape[0] != dim or mask_shape[2:] != [pt, ph, pw]:
        raise ValueError(
            f"SCAIL-2 patch_embedding_mask.weight shape {mask_shape!r} incompatible with "
            f"patch_embedding.weight shape {pe_shape!r}: {weights_path}"
        )
    mask_dim = mask_shape[1]
    patch_area = pt * ph * pw

    head_entry = stripped.get("head.head.weight")
    head_shape = head_entry.get("shape") if isinstance(head_entry, Mapping) else None
    if (
        not isinstance(head_shape, list)
        or len(head_shape) != _RANK_2D
        or int(head_shape[1]) != dim
        or (int(head_shape[0]) % patch_area) != 0
    ):
        raise ValueError(
            f"SCAIL-2 head.head.weight shape {head_shape!r} incompatible with dim={dim}: {weights_path}"
        )
    out_dim = int(head_shape[0]) // patch_area

    matched = _match_scail2_geometry(
        eff_preset,
        dim=dim,
        in_dim=in_dim,
        mask_dim=mask_dim,
        out_dim=out_dim,
        patch_size=[pt, ph, pw],
    )
    if matched is None:
        raise ValueError(
            f"SCAIL-2 unsupported geometry (dim={dim}, in_dim={in_dim}, "
            f"mask_dim={mask_dim}, out_dim={out_dim}, patch_size={[pt, ph, pw]!r}): {weights_path}"
        )

    for ffn_key in ("blocks.0.ffn.0.weight", "blocks.0.ffn.0.qweight"):
        ffn_entry = stripped.get(ffn_key)
        if isinstance(ffn_entry, Mapping):
            ffn_shape = ffn_entry.get("shape")
            if isinstance(ffn_shape, list) and len(ffn_shape) == _RANK_2D:
                if int(ffn_shape[0]) != int(matched["ffn_dim"]):
                    raise ValueError(
                        f"SCAIL-2 {ffn_key} ffn_dim={int(ffn_shape[0])} != expected "
                        f"{int(matched['ffn_dim'])}: {weights_path}"
                    )
            break

    block_indices: set[int] = set()
    for sk in stripped:
        m = _BLOCK_IDX_RE.match(sk)
        if m is not None:
            block_indices.add(int(m.group(1)))
    expected_layers = int(matched["num_layers"])
    expected_set = set(range(expected_layers))
    if block_indices != expected_set:
        raise ValueError(
            f"SCAIL-2 block indices mismatch (found {len(block_indices)}, expected {expected_layers}): "
            f"{weights_path}"
        )
    for blk_idx in sorted(block_indices):
        if (
            f"blocks.{blk_idx}.cross_attn.k_img.weight" not in stripped
            and f"blocks.{blk_idx}.cross_attn.k_img.qweight" not in stripped
        ):
            raise ValueError(
                f"SCAIL-2 checkpoint missing blocks.{blk_idx}.cross_attn.k_img weight: {weights_path}"
            )

    return matched


def _extract_clip_vision_tensor(
    *,
    clip_fea: torch.Tensor | None,
    clip_vision_output: Any,
) -> torch.Tensor | None:
    if clip_fea is not None and clip_vision_output is not None:
        raise ValueError("SCAIL-2: specify at most one of clip_fea or clip_vision_output")
    raw = clip_fea if clip_fea is not None else clip_vision_output
    if raw is None:
        return None
    if torch.is_tensor(raw):
        return raw
    if isinstance(raw, Mapping):
        for field in ("last_hidden_state", "penultimate_hidden_states"):
            cand = raw.get(field)
            if cand is not None:
                if not torch.is_tensor(cand):
                    raise ValueError(f"SCAIL-2 clip_vision_output[{field!r}] must be a Tensor")
                return cand
        raise ValueError(
            "SCAIL-2 clip_vision_output mapping missing 'last_hidden_state' or 'penultimate_hidden_states'"
        )
    for field in ("last_hidden_state", "penultimate_hidden_states"):
        cand = getattr(raw, field, None)
        if cand is not None:
            if not torch.is_tensor(cand):
                raise ValueError(f"SCAIL-2 clip_vision_output.{field} must be a Tensor")
            return cand
    raise ValueError(f"SCAIL-2 unsupported clip_vision_output type: {type(raw).__name__}")


def _tensor_cache_token(t: torch.Tensor) -> tuple[Any, ...] | None:
    """Return a versioned cache token for ``t``, or ``None`` if in-place mutations cannot be tracked."""
    if t.is_inference():
        return None
    ver = getattr(t, "_version", -1)
    if isinstance(ver, bool) or not isinstance(ver, int) or ver < 0:
        return None
    return (
        int(t.data_ptr()),
        int(ver),
        tuple(int(d) for d in t.shape),
        t.dtype,
        t.device,
    )


@register_model(
    arch="scail2",
    pipeline_classes=("QuantFuncScail2Pipeline",),
    transformer_classes=(
        "SCAIL2WanModel",
        "WanSCAILModel",
        "QuantFuncScail2Transformer3DModel",
    ),
    engine_arch="scail2",
    supports_vae_path=True,
    supports_rope_scale=True,
)
class QuantFuncScail2Transformer3DModel(QuantFuncBaseTransformer):
    """Drop-in SCAIL-2 (14B video-only) 5D transformer with in-context pose/mask/CLIP conditioning."""

    model_arch: str = "scail2"
    _supports_condition_select: bool = False

    def __init__(
        self,
        *,
        default_rope_options: Mapping[str, float] | None = None,
        _scail2_prevalidated: tuple[dict[str, Any], dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        validated_rope = validate_scail2_rope_options(default_rope_options)
        super().__init__(**kwargs)
        if _scail2_prevalidated is not None:
            preset_doc, info = _scail2_prevalidated
        else:
            preset_doc = load_scail2_preset_doc()
            info = validate_scail2_checkpoint(
                self._weights_path, config=self.config, lib=self._lib, preset_doc=preset_doc
            )
        self._dim_val: int = int(info["dim"])
        self._in_channels_val: int = int(info["in_dim"])
        self._mask_channels_val: int = int(info["mask_dim"])
        self._out_channels_val: int = int(info["out_dim"])
        self._ffn_dim_val: int = int(info["ffn_dim"])
        self._num_layers_val: int = int(info["num_layers"])
        self._spatial_compression_val: int = int(info["spatial_compression"])
        self._temporal_compression_val: int = int(info["temporal_compression"])
        self._text_dim_val: int = _resolve_positive_int(
            self.config, "text_dim", fallback=info.get("text_dim")
        )
        self._clip_dim_val: int = _resolve_positive_int(
            self.config, "clip_dim", fallback=info.get("clip_dim")
        )
        raw_patch = info.get("patch_size") or self.config.get("patch_size")
        if not isinstance(raw_patch, list | tuple) or len(raw_patch) != _RANK_3D:
            raise ValueError(f"SCAIL-2 preset missing valid 3D patch_size: {raw_patch!r}")
        self._patch_size_val: tuple[int, int, int] = (
            int(raw_patch[0]),
            int(raw_patch[1]),
            int(raw_patch[2]),
        )
        self._max_av_conds: int = int(preset_doc["max_av_conds"])
        self._max_text_seq: int = int(preset_doc["max_text_seq"])
        self._max_clip_seq: int = int(preset_doc["max_clip_seq"])
        self._min_engine_version: tuple[int, int, int] = _parse_version_tuple(
            preset_doc.get("min_engine_version")
        )

        self._default_rope_options: dict[str, float] | None = validated_rope
        self._req_rope_options: dict[str, float] | None = None
        self._scail2_cond_keepalive: dict[str, torch.Tensor] = {}
        self._scail2_cond_device_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def dim(self) -> int:
        return self._dim_val

    @property
    def in_channels(self) -> int:
        return self._in_channels_val

    @property
    def mask_channels(self) -> int:
        return self._mask_channels_val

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
    def clip_dim(self) -> int:
        return self._clip_dim_val

    def _spatial_scale(self) -> int:
        return self._spatial_compression_val

    def _temporal_scale(self) -> int:
        return self._temporal_compression_val

    def supports_cfg_parallel(self) -> bool:
        """SCAIL-2 supports CFG-parallel strictly on 2-GPU world_size == 2."""
        par = self.parallel_config
        if par is None or not par.is_distributed:
            return False
        return len(par.devices) == _CFG_B2_BATCH and par.strategy in ("cfg_parallel", "auto")

    def can_batch_cfg_pair(
        self,
        pos_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        *,
        device: torch.device | None = None,
    ) -> bool:
        """Return True iff a [1, S_txt, text_dim] pos/neg CFG pair can run as a 2-GPU B=2 CFG-parallel step."""
        _ = device
        if not (
            self.supports_cfg_parallel()
            and self._parallel_rank_pin is None
            and not getattr(self, "_ctx_biases_explicit", False)
            and self._engine_supports_cfg_context_pairs()
        ):
            return False
        if not (torch.is_tensor(pos_embeds) and torch.is_tensor(neg_embeds)):
            return False
        if pos_embeds.ndim != _RANK_3D or neg_embeds.ndim != _RANK_3D:
            return False
        if not (pos_embeds.is_floating_point() and neg_embeds.is_floating_point()):
            return False
        if pos_embeds.dtype != neg_embeds.dtype or pos_embeds.shape != neg_embeds.shape:
            return False
        if int(pos_embeds.shape[0]) != 1 or not (1 <= int(pos_embeds.shape[1]) <= self._max_text_seq):
            return False
        if int(pos_embeds.shape[2]) != self._text_dim_val:
            return False
        return True

    def set_rope_options(self, rope_options: Mapping[str, float] | None) -> None:
        self._req_rope_options = validate_scail2_rope_options(rope_options)

    def _clear_session_bind_caches(self) -> None:
        super()._clear_session_bind_caches()
        self._scail2_cond_keepalive.clear()
        self._scail2_cond_device_cache.clear()

    def _clear_session_ctx_caches(self) -> None:
        self._clear_session_bind_caches()

    def _clear_subclass_vram_caches(self) -> None:
        self._scail2_cond_keepalive.clear()
        self._scail2_cond_device_cache.clear()

    def reset_request_state(self) -> None:
        self._req_rope_options = None
        self._scail2_cond_keepalive.clear()
        self._scail2_cond_device_cache.clear()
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
        _ = (config_path, preset)
        preset_doc = load_scail2_preset_doc()
        info = validate_scail2_checkpoint(
            weights_path, config=config, lib=kwargs.get("_native_lib"), preset_doc=preset_doc
        )
        _resolve_positive_int(config, "text_dim", fallback=info.get("text_dim"))
        _resolve_positive_int(config, "clip_dim", fallback=info.get("clip_dim"))
        if isinstance(config, dict):
            config["dim"] = int(info["dim"])
            config["in_dim"] = int(info["in_dim"])
            config["mask_dim"] = int(info["mask_dim"])
            config["out_dim"] = int(info["out_dim"])
            config["ffn_dim"] = int(info["ffn_dim"])
            config["num_layers"] = int(info["num_layers"])
        kwargs["_scail2_prevalidated"] = (preset_doc, info)
        return {}

    def _effective_rope_options(self, call_opts: Mapping[str, float] | None) -> dict[str, float] | None:
        if call_opts is not None:
            return validate_scail2_rope_options(call_opts)
        if self._req_rope_options is not None:
            return dict(self._req_rope_options)
        if self._default_rope_options is not None:
            return dict(self._default_rope_options)
        return None

    def _check_engine_supports_scail2(self) -> None:
        lib = getattr(self, "_lib", None)
        if lib is None:
            return
        is_versioned = (
            isinstance(lib, ctypes.CDLL)
            or callable(getattr(lib, "qf_version", None))
            or getattr(lib, "_qf_engine_version", None) is not None
            or getattr(lib, "_qf_marker_version", None) is not None
        )
        if not is_versioned:
            return
        eff_ver = resolve_effective_engine_version(lib)
        if eff_ver is None or eff_ver < self._min_engine_version:
            min_str = ".".join(str(x) for x in self._min_engine_version)
            ver_str = ".".join(str(x) for x in eff_ver) if eff_ver is not None else "unknown"
            raise UnsupportedError(
                f"SCAIL-2 (incl. ref_mask_flag) requires QuantFunc native engine >= {min_str}, "
                f"got {ver_str}"
            )

    def _validate_parallel_batch_policy(self, batch: int) -> None:
        par = self.parallel_config
        if par is None or not par.is_distributed:
            return
        world = len(par.devices)
        if par.strategy == "hybrid_cfg_sp":
            raise ValueError(
                "SCAIL-2 does not support hybrid_cfg_sp; use 2-GPU cfg_parallel (B=2), "
                "ulysses_sp (B=1), or stage_split (B=1)"
            )
        if batch == _CFG_B2_BATCH:
            if par.strategy == "cfg_parallel" and world != _CFG_B2_BATCH:
                raise ValueError(
                    f"SCAIL-2 cfg_parallel B=2 requires exactly 2 GPUs, got world_size={world}"
                )
            if par.strategy == "auto" and world > _CFG_B2_BATCH and (world % _CFG_B2_BATCH) == 1:
                raise ValueError(
                    f"SCAIL-2 does not support odd world_size={world} with B=2; "
                    "use stage_split with B=1 or 2-GPU cfg_parallel"
                )

    def _validate_cond_batch_slice(
        self,
        tensor: torch.Tensor,
        *,
        name: str,
        batch: int,
        require_shared_across_b2: bool,
        batch_index: int | None = None,
    ) -> torch.Tensor:
        tb = int(tensor.shape[0])
        if tb == 1:
            return tensor
        if tb != batch:
            raise ValueError(
                f"SCAIL-2 {name} batch dim ({tb}) must be 1 or match hidden_states batch ({batch})"
            )
        if require_shared_across_b2:
            if not torch.equal(tensor[0:1], tensor[1:2]):
                raise ValueError(
                    f"SCAIL-2 {name} must be identical across CFG branches for session-wide av_conds"
                )
            return tensor[0:1]
        if batch_index is not None:
            return tensor[batch_index : batch_index + 1]
        return tensor[0:1]

    def _build_av_conds(
        self,
        *,
        ref_latent: torch.Tensor | None,
        ref_mask: torch.Tensor | None,
        pose_latent: torch.Tensor | None,
        driving_mask: torch.Tensor | None,
        clip_fea: torch.Tensor | None,
        batch: int,
        device: torch.device,
        act_dtype: torch.dtype,
        require_shared_across_b2: bool,
        batch_index: int | None = None,
        cache_sink: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] | None = None,
        call_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor]]:
        raw_items: list[tuple[str, torch.Tensor | None, torch.dtype]] = [
            ("ref_latent", ref_latent, act_dtype),
            ("ref_mask", ref_mask, act_dtype),
            ("pose_latent", pose_latent, act_dtype),
            ("driving_mask", driving_mask, act_dtype),
            ("clip_vision_fea", clip_fea, act_dtype),
        ]
        seen_kinds: set[str] = set()
        conds: list[dict[str, Any]] = []
        keepalive: dict[str, torch.Tensor] = {}
        dev_str = str(device)
        for kind, raw_t, target_dtype in raw_items:
            if raw_t is None:
                continue
            if kind not in _ALLOWED_AV_COND_KINDS:
                raise ValueError(f"SCAIL-2 disallowed av_conds kind {kind!r}")
            if kind in seen_kinds:
                raise ValueError(f"SCAIL-2 duplicate av_conds kind {kind!r}")
            seen_kinds.add(kind)
            sliced = self._validate_cond_batch_slice(
                raw_t,
                name=kind,
                batch=batch,
                require_shared_across_b2=require_shared_across_b2,
                batch_index=batch_index,
            )
            tok = _tensor_cache_token(raw_t)
            eff_batch_idx = None if int(raw_t.shape[0]) == 1 else batch_index
            if tok is not None:
                cache_key = (kind, id(raw_t), tok, eff_batch_idx, target_dtype, dev_str)
                cached_entry = self._scail2_cond_device_cache.get(cache_key)
                if cached_entry is None and cache_sink is not None:
                    cached_entry = cache_sink.get(cache_key)
                if cached_entry is not None and cached_entry[0] is raw_t:
                    contig = cached_entry[1]
                else:
                    contig = sliced.to(device=device, dtype=target_dtype).contiguous()
                if cache_sink is not None:
                    cache_sink[cache_key] = (raw_t, contig)
            else:
                call_key = (kind, id(raw_t), eff_batch_idx, target_dtype, dev_str)
                call_hit = call_cache.get(call_key) if call_cache is not None else None
                if call_hit is not None and call_hit[0] is raw_t:
                    contig = call_hit[1]
                else:
                    contig = sliced.to(device=device, dtype=target_dtype).contiguous()
                    if call_cache is not None:
                        call_cache[call_key] = (raw_t, contig)
            keepalive[kind] = contig
            conds.append(
                {
                    "kind": kind,
                    "latent_ptr": hex(contig.data_ptr()),
                    "latent_dims": [int(d) for d in contig.shape],
                    "latent_dtype": int(_torch_dtype_to_qf(contig.dtype)),
                }
            )
        if len(conds) > self._max_av_conds:
            raise ValueError(
                f"SCAIL-2 av_conds count ({len(conds)}) exceeds limit ({self._max_av_conds})"
            )
        return conds, keepalive

    def _validate_and_prepare_inputs(
        self,
        *,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        timestep: torch.Tensor | float | int | None,
        history_mask: torch.Tensor | None,
        clip_fea: torch.Tensor | None,
        clip_vision_output: Any,
        reference_latent: torch.Tensor | None,
        pose_latents: torch.Tensor | None,
        ref_mask_latents: torch.Tensor | None,
        sam_latents: torch.Tensor | None,
        driving_mask_28ch: torch.Tensor | None,
        ref_mask_28ch: torch.Tensor | None,
        ref_mask_flag: bool,
    ) -> dict[str, Any]:
        if not isinstance(ref_mask_flag, bool):
            raise ValueError(
                f"SCAIL-2 ref_mask_flag must be a strict bool, got {ref_mask_flag!r}"
            )
        if sam_latents is not None and driving_mask_28ch is not None:
            raise ValueError("SCAIL-2: specify at most one of sam_latents or driving_mask_28ch")
        if ref_mask_latents is not None and ref_mask_28ch is not None:
            raise ValueError("SCAIL-2: specify at most one of ref_mask_latents or ref_mask_28ch")

        if not torch.is_tensor(hidden_states) or hidden_states.ndim != _RANK_5D:
            raise ValueError(
                "SCAIL-2 expects 5D hidden_states [B, C, T, H, W], got "
                f"{tuple(hidden_states.shape) if torch.is_tensor(hidden_states) else type(hidden_states).__name__}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(f"SCAIL-2 hidden_states must be floating point, got {hidden_states.dtype}")
        if encoder_hidden_states is None or not torch.is_tensor(encoder_hidden_states):
            raise ValueError("SCAIL-2 requires 3D Tensor encoder_hidden_states [B, S, text_dim]")
        if timestep is None:
            raise ValueError("SCAIL-2 forward requires timestep")

        batch, raw_c, lat_t, lat_h, lat_w = (int(d) for d in hidden_states.shape)
        if batch < 1 or lat_t < 1 or lat_h <= 0 or lat_w <= 0:
            raise ValueError(f"SCAIL-2 invalid hidden_states shape {tuple(hidden_states.shape)}")
        self._validate_parallel_batch_policy(batch)

        hist_ch = self._in_channels_val - self._out_channels_val
        if raw_c == self._in_channels_val:
            if history_mask is not None:
                raise ValueError(
                    "SCAIL-2 history_mask cannot be combined with already-concatenated "
                    f"{self._in_channels_val}-channel hidden_states"
                )
        elif raw_c == self._out_channels_val:
            if history_mask is not None:
                if (
                    not torch.is_tensor(history_mask)
                    or history_mask.ndim != _RANK_5D
                    or not history_mask.is_floating_point()
                ):
                    raise ValueError(
                        "SCAIL-2 history_mask must be a floating-point 5D Tensor [B, C_mask, T, H, W]"
                    )
                hb, hc, ht, hh, hw = (int(d) for d in history_mask.shape)
                if hb not in (1, batch) or hc != hist_ch or (ht, hh, hw) != (lat_t, lat_h, lat_w):
                    raise ValueError(
                        f"SCAIL-2 history_mask shape {tuple(history_mask.shape)} incompatible with "
                        f"hidden_states {tuple(hidden_states.shape)} (expected C={hist_ch})"
                    )
        else:
            raise ValueError(
                f"SCAIL-2 expects hidden_states channels == {self._in_channels_val} or "
                f"{self._out_channels_val}, got {raw_c}"
            )

        if encoder_hidden_states.ndim != _RANK_3D or not encoder_hidden_states.is_floating_point():
            raise ValueError(
                f"SCAIL-2 encoder_hidden_states must be floating-point 3D [B, S, {self._text_dim_val}], "
                f"got {tuple(encoder_hidden_states.shape)}"
            )
        cb, txt_len, cdim = (int(d) for d in encoder_hidden_states.shape)
        if cb not in (1, batch) or not (1 <= txt_len <= self._max_text_seq) or cdim != self._text_dim_val:
            raise ValueError(
                f"SCAIL-2 encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} invalid "
                f"(expected B in {{1, {batch}}}, 1 <= S <= {self._max_text_seq}, D={self._text_dim_val})"
            )

        n_ref = 0
        if reference_latent is not None:
            if (
                not torch.is_tensor(reference_latent)
                or reference_latent.ndim != _RANK_5D
                or not reference_latent.is_floating_point()
            ):
                raise ValueError("SCAIL-2 reference_latent must be a floating-point 5D Tensor")
            rb, rc, rt, rh, rw = (int(d) for d in reference_latent.shape)
            if (
                rb not in (1, batch)
                or rc != self._in_channels_val
                or rt < 1
                or (rh, rw) != (lat_h, lat_w)
            ):
                raise ValueError(
                    f"SCAIL-2 reference_latent shape {tuple(reference_latent.shape)} invalid "
                    f"(expected [1|{batch}, {self._in_channels_val}, N_ref>=1, {lat_h}, {lat_w}])"
                )
            n_ref = rt

        eff_ref_mask = ref_mask_latents if ref_mask_latents is not None else ref_mask_28ch
        if eff_ref_mask is not None:
            if (
                not torch.is_tensor(eff_ref_mask)
                or eff_ref_mask.ndim != _RANK_5D
                or not eff_ref_mask.is_floating_point()
            ):
                raise ValueError("SCAIL-2 ref_mask_latents must be a floating-point 5D Tensor")
            mb, mc, mt, mh, mw = (int(d) for d in eff_ref_mask.shape)
            if (
                mb not in (1, batch)
                or mc != self._mask_channels_val
                or mt != (n_ref + lat_t)
                or (mh, mw) != (lat_h, lat_w)
            ):
                raise ValueError(
                    f"SCAIL-2 ref_mask_latents shape {tuple(eff_ref_mask.shape)} invalid "
                    f"(expected [1|{batch}, {self._mask_channels_val}, {n_ref + lat_t}, {lat_h}, {lat_w}])"
                )

        # Strip driving_mask when pose_latents is absent (supports pose_start/pose_end windowing).
        eff_sam = sam_latents if sam_latents is not None else driving_mask_28ch
        t_pose = 0
        h_pose = 0
        w_pose = 0
        if pose_latents is None:
            eff_sam = None
        else:
            if (
                not torch.is_tensor(pose_latents)
                or pose_latents.ndim != _RANK_5D
                or not pose_latents.is_floating_point()
            ):
                raise ValueError("SCAIL-2 pose_latents must be a floating-point 5D Tensor")
            pb, pc, pt, ph, pw = (int(d) for d in pose_latents.shape)
            if pb not in (1, batch) or pc != self._in_channels_val or pt < 1 or ph < 1 or pw < 1:
                raise ValueError(
                    f"SCAIL-2 pose_latents shape {tuple(pose_latents.shape)} invalid "
                    f"(expected [1|{batch}, {self._in_channels_val}, T>=1, H>=1, W>=1])"
                )
            t_pose, h_pose, w_pose = pt, ph, pw
            if eff_sam is not None:
                if (
                    not torch.is_tensor(eff_sam)
                    or eff_sam.ndim != _RANK_5D
                    or not eff_sam.is_floating_point()
                ):
                    raise ValueError("SCAIL-2 driving_mask must be a floating-point 5D Tensor")
                db, dc, dt, dh, dw = (int(d) for d in eff_sam.shape)
                if (
                    db not in (1, batch)
                    or dc != self._mask_channels_val
                    or (dt, dh, dw) != (t_pose, h_pose, w_pose)
                ):
                    raise ValueError(
                        f"SCAIL-2 driving_mask shape {tuple(eff_sam.shape)} invalid "
                        f"(expected [1|{batch}, {self._mask_channels_val}, {t_pose}, {h_pose}, {w_pose}])"
                    )

        eff_clip = _extract_clip_vision_tensor(
            clip_fea=clip_fea,
            clip_vision_output=clip_vision_output,
        )
        if eff_clip is not None:
            if eff_clip.ndim != _RANK_3D or not eff_clip.is_floating_point():
                raise ValueError(
                    f"SCAIL-2 clip_fea must be a floating-point 3D Tensor [B, S, {self._clip_dim_val}], "
                    f"got {tuple(eff_clip.shape)}"
                )
            kb, kseq, kdim = (int(d) for d in eff_clip.shape)
            if kb not in (1, batch) or not (1 <= kseq <= self._max_clip_seq) or kdim != self._clip_dim_val:
                raise ValueError(
                    f"SCAIL-2 clip_fea shape {tuple(eff_clip.shape)} invalid "
                    f"(expected B in {{1, {batch}}}, 1 <= S <= {self._max_clip_seq}, D={self._clip_dim_val})"
                )

        _, patch_h, patch_w = self._patch_size_val
        s_vid = lat_t * ((lat_h + patch_h - 1) // patch_h) * ((lat_w + patch_w - 1) // patch_w)
        s_ref = n_ref * ((lat_h + patch_h - 1) // patch_h) * ((lat_w + patch_w - 1) // patch_w)
        s_pose = (
            t_pose * ((h_pose + patch_h - 1) // patch_h) * ((w_pose + patch_w - 1) // patch_w)
            if t_pose > 0
            else 0
        )
        if s_ref + s_vid + s_pose > _INT32_MAX:
            raise ValueError(
                f"SCAIL-2 total token count ({s_ref + s_vid + s_pose}) exceeds INT32_MAX"
            )

        return {
            "batch": batch,
            "raw_c": raw_c,
            "hist_ch": hist_ch,
            "lat_t": lat_t,
            "lat_h": lat_h,
            "lat_w": lat_w,
            "txt_len": txt_len,
            "cb": cb,
            "eff_ref_mask": eff_ref_mask,
            "eff_sam": eff_sam,
            "eff_clip": eff_clip,
            "ref_mask_flag": ref_mask_flag,
        }

    def _assemble_x_in(
        self,
        hidden_states: torch.Tensor,
        history_mask: torch.Tensor | None,
        *,
        raw_c: int,
        hist_ch: int,
        act_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        x_base = hidden_states if hidden_states.dtype == act_dtype else hidden_states.to(dtype=act_dtype)
        if raw_c == self._in_channels_val:
            return x_base
        b, _, lt, lh, lw = (int(d) for d in x_base.shape)
        if history_mask is None:
            hmask = torch.zeros((b, hist_ch, lt, lh, lw), dtype=act_dtype, device=device)
        else:
            hmask = history_mask.to(device=device, dtype=act_dtype)
            if int(hmask.shape[0]) == 1 and b > 1:
                hmask = hmask.expand(b, -1, -1, -1, -1)
        return torch.cat([x_base, hmask], dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        history_mask: torch.Tensor | None = None,
        clip_fea: torch.Tensor | None = None,
        clip_vision_output: Any = None,
        reference_latent: torch.Tensor | None = None,
        pose_latents: torch.Tensor | None = None,
        ref_mask_latents: torch.Tensor | None = None,
        sam_latents: torch.Tensor | None = None,
        driving_mask_28ch: torch.Tensor | None = None,
        ref_mask_28ch: torch.Tensor | None = None,
        ref_mask_flag: bool = True,
        rope_options: Mapping[str, float] | None = None,
        timestep_is_normalized: bool | None = None,
        return_dict: bool = True,
        **extra_kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        """Run one SCAIL-2 video denoising step (Animation or Replacement mode)."""
        if timestep_is_normalized is not None and not isinstance(timestep_is_normalized, bool):
            raise ValueError(
                f"SCAIL-2 timestep_is_normalized must be bool or None, got {timestep_is_normalized!r}"
            )
        raw_attn_mask = extra_kwargs.pop("attention_mask", None)
        if raw_attn_mask is None:
            raw_attn_mask = extra_kwargs.pop("encoder_attention_mask", None)
        else:
            extra_kwargs.pop("encoder_attention_mask", None)
        if raw_attn_mask is not None:
            raise ValueError("SCAIL-2 does not support attention_mask / encoder_attention_mask")
        for k in _DISALLOWED_KWARGS:
            val = extra_kwargs.pop(k, None)
            if val is not None and (not isinstance(val, list | tuple) or len(val) > 0):
                raise ValueError(f"SCAIL-2 does not support '{k}'")
        if extra_kwargs:
            raise ValueError(f"SCAIL-2 unsupported forward kwargs: {sorted(extra_kwargs)}")

        self._check_engine_supports_scail2()
        prep = self._validate_and_prepare_inputs(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            history_mask=history_mask,
            clip_fea=clip_fea,
            clip_vision_output=clip_vision_output,
            reference_latent=reference_latent,
            pose_latents=pose_latents,
            ref_mask_latents=ref_mask_latents,
            sam_latents=sam_latents,
            driving_mask_28ch=driving_mask_28ch,
            ref_mask_28ch=ref_mask_28ch,
            ref_mask_flag=ref_mask_flag,
        )
        batch = prep["batch"]
        lat_t, lat_h, lat_w = prep["lat_t"], prep["lat_h"], prep["lat_w"]
        cb = prep["cb"]

        eff_rope = self._effective_rope_options(rope_options)
        sigmas = self._extract_batch_sigmas(
            timestep,
            batch,
            timestep_is_normalized=timestep_is_normalized,
        )

        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_dtype
        x_in = self._assemble_x_in(
            hidden_states,
            history_mask,
            raw_c=prep["raw_c"],
            hist_ch=prep["hist_ch"],
            act_dtype=act_dtype,
            device=dev,
        )
        assert encoder_hidden_states is not None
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
            else (lat_t - 1) * self._temporal_scale() + 1
        )
        cond_qf_dtype = _torch_dtype_to_qf(ctx_in.dtype)
        rope_key = tuple(sorted(eff_rope.items())) if eff_rope else ()
        # Keep pose/mask presence OUT of geometry_key so mid-run pose_start/pose_end toggles
        # trigger options_only_rotate (preserving step_index and CFG context bindings).
        geom_key = (
            self._in_channels_val,
            self._out_channels_val,
            lat_t,
            lat_h,
            lat_w,
            rope_key,
            cond_qf_dtype,
        )
        stream_ptr = self._producer_stream_ptr(x_in)
        out5d = torch.empty((batch, self._out_channels_val, lat_t, lat_h, lat_w), dtype=act_dtype, device=dev)

        def _make_opts(
            *,
            item_batch: int,
            single_cond_group: bool,
            conds: list[dict[str, Any]],
        ) -> dict[str, Any]:
            opts = self._build_base_session_options(
                has_refs=False,
                batch=item_batch,
                single_cond_group=single_cond_group,
            )
            opts["num_frames"] = int(num_frames)
            opts["ref_mask_flag"] = bool(prep["ref_mask_flag"])
            if eff_rope:
                opts["rope_options"] = dict(eff_rope)
            if conds:
                opts["av_conds"] = conds
            return opts

        next_cond_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        if self._can_attempt_cfg_parallel_b2(
            batch=batch,
            sigmas=sigmas,
            sigma_eps=_SIGMA_UPJUMP_TOL,
        ):
            conds_b2, keepalive_b2 = self._build_av_conds(
                ref_latent=reference_latent,
                ref_mask=prep["eff_ref_mask"],
                pose_latent=pose_latents,
                driving_mask=prep["eff_sam"],
                clip_fea=prep["eff_clip"],
                batch=batch,
                device=dev,
                act_dtype=act_dtype,
                require_shared_across_b2=True,
                cache_sink=next_cond_cache,
            )
            c0_slice, c1_slice = self._slice_b2_cfg_contexts(ctx_in)
            sig0 = float(sigmas[0])
            idx1 = 1 if cb > 1 else 0
            fp0 = (self._context_fingerprint(encoder_hidden_states, 0), int(c0_slice.shape[1]))
            fp1 = (self._context_fingerprint(encoder_hidden_states, idx1), int(c1_slice.shape[1]))
            opts_b2 = _make_opts(item_batch=batch, single_cond_group=False, conds=conds_b2)
            sample_geom_key = geom_key + (batch,)

            def _exec_scail2_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                self._run_step(
                    latent_in=x_in.contiguous(),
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
                opts=opts_b2,
                geometry_key=sample_geom_key,
                width=pixel_w,
                height=pixel_h,
                producer_stream=stream_ptr,
                prepare_and_run=_exec_scail2_b2,
            )
            if b2_handled:
                self._scail2_cond_keepalive = keepalive_b2
                self._scail2_cond_device_cache = next_cond_cache
                sample = out5d.to(dtype=orig_dtype)
                return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)

        call_cond_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        for i in range(batch):
            with self._step_error_cleanup():
                sig_i = sigmas[i]
                xi = x_in[i : i + 1].contiguous()
                oi = self._ensure_scratch(
                    "scail2_out", (1, self._out_channels_val, lat_t, lat_h, lat_w), act_dtype, dev
                )
                src_ctx_idx = i if cb > 1 else 0
                ci = ctx_in[src_ctx_idx : src_ctx_idx + 1].contiguous()
                conds_i, keepalive_i = self._build_av_conds(
                    ref_latent=reference_latent,
                    ref_mask=prep["eff_ref_mask"],
                    pose_latent=pose_latents,
                    driving_mask=prep["eff_sam"],
                    clip_fea=prep["eff_clip"],
                    batch=batch,
                    device=dev,
                    act_dtype=act_dtype,
                    require_shared_across_b2=False,
                    batch_index=i,
                    cache_sink=next_cond_cache,
                    call_cache=call_cond_cache,
                )
                opts_i = _make_opts(
                    item_batch=1,
                    single_cond_group=(batch == 1),
                    conds=conds_i,
                )
                step_idx, total_steps, ctx_key = self._ensure_session_step(
                    width=pixel_w,
                    height=pixel_h,
                    sigma=sig_i,
                    max_context_dims=self._max_context_dims_for(ci),
                    cond_dtype=cond_qf_dtype,
                    options=opts_i,
                    geometry_key=geom_key,
                    ctx_identity_factory=lambda idx=src_ctx_idx: self._context_fingerprint(
                        encoder_hidden_states, idx
                    ),
                    producer_stream=stream_ptr,
                    preserve_ctx_state_on_options_rotate=True,
                )
                self._scail2_cond_keepalive = keepalive_i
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

        self._scail2_cond_device_cache = next_cond_cache
        sample = out5d.to(dtype=orig_dtype)
        if return_dict:
            return Transformer2DModelOutput(sample=sample)
        return (sample,)


__all__ = [
    "SCAIL2_ROPE_OPTION_SUBKEYS",
    "QuantFuncScail2Transformer3DModel",
    "load_scail2_preset_doc",
    "validate_scail2_checkpoint",
    "validate_scail2_rope_options",
]
