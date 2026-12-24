"""Drop-in MiniMax-H3-Image transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from quantfunc.core import registry as _core_registry
from quantfunc.core.checkpoint import sniff_safetensors_header
from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.cond_select_providers import compute_condition_masks_parallel
from quantfunc.core.registry import register_model
from quantfunc.models.base import (
    _CFG_B2_BATCH,
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _build_vlm_text_keep_plan,
    _normalize_single_visual_keep_mask,
    _parse_to_args,
    _torch_dtype_to_qf,
    _validate_text_keep_plan_wire,
)
from quantfunc.models.minimax_h3 import _derive_text_vision_row_ranges
from quantfunc.native import handle as _native_handle

_RANK_3D = 3
_RANK_4D = 4
_RANK_5D = 5
_MIN_PDD_STEPS = 1
_MAX_PDD_STEPS = 64
_HEADER_WEIGHT_RANK = 2
_MAX_EXPLICIT_COND_CACHE = 8

_VIDEO_OUT_HEADER_KEYS: tuple[str, ...] = (
    "final_layer.video_out.weight",
    "model.diffusion_model.final_layer.video_out.weight",
)
_VIDEO_PATCH_PROJ_HEADER_KEYS: tuple[str, ...] = (
    "video_patch_proj.weight",
    "model.diffusion_model.video_patch_proj.weight",
)
_FORBIDDEN_KWARG_NAMES: tuple[str, ...] = (
    "audio_scale",
    "av_sigma_shift_video",
    "av_sigma_shift_audio",
    "av_conditions",
)


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    """Return the first key whose value is explicitly not None (preserves explicit 0)."""
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return None


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"MiniMax-H3-Image config {name} must be a positive integer, got {val!r}")
    return int(val)


def _to_finite_float32(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"MiniMax-H3-Image {name} must be a finite real number, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"MiniMax-H3-Image {name} overflows float range: {val!r}") from exc
    if not math.isfinite(fval) or abs(fval) > _native_handle.FLOAT32_MAX:
        raise ValueError(f"MiniMax-H3-Image {name} must be finite within float32 range, got {val!r}")
    return float(struct.unpack("<f", struct.pack("<f", fval))[0])


def _validate_pdd_grid(
    pdd_steps: Any,
    pdd_sigmas: Any,
    *,
    source: str,
) -> tuple[int, tuple[float, ...]]:
    if isinstance(pdd_steps, bool) or not isinstance(pdd_steps, int):
        raise ValueError(
            f"MiniMax-H3-Image {source} pdd_steps must be an int in [{_MIN_PDD_STEPS}, {_MAX_PDD_STEPS}], "
            f"got {pdd_steps!r}"
        )
    if pdd_steps < _MIN_PDD_STEPS or pdd_steps > _MAX_PDD_STEPS:
        raise ValueError(
            f"MiniMax-H3-Image {source} pdd_steps={pdd_steps} out of range [{_MIN_PDD_STEPS}, {_MAX_PDD_STEPS}]"
        )

    if pdd_steps == _MIN_PDD_STEPS and (pdd_sigmas is None or (isinstance(pdd_sigmas, Sequence) and not isinstance(pdd_sigmas, str | bytes) and len(pdd_sigmas) == 0)):
        return int(pdd_steps), ()

    if (
        pdd_sigmas is None
        or isinstance(pdd_sigmas, str | bytes | bytearray)
        or not isinstance(pdd_sigmas, Sequence)
    ):
        raise ValueError(
            f"MiniMax-H3-Image {source} pdd_sigmas must be a sequence of length {pdd_steps + 1}"
        )
    if len(pdd_sigmas) != pdd_steps + 1:
        raise ValueError(
            f"MiniMax-H3-Image {source} pdd_sigmas length {len(pdd_sigmas)} != pdd_steps + 1 ({pdd_steps + 1})"
        )

    parsed: list[float] = []
    for idx, raw in enumerate(pdd_sigmas):
        val = _to_finite_float32(raw, f"{source} pdd_sigmas[{idx}]")
        if val < 0.0 or val > 1.0:
            raise ValueError(
                f"MiniMax-H3-Image {source} pdd_sigmas[{idx}]={val!r} must lie in [0.0, 1.0]"
            )
        parsed.append(val)

    for idx in range(len(parsed) - 1):
        if not (parsed[idx] > parsed[idx + 1]):
            raise ValueError(
                f"MiniMax-H3-Image {source} pdd_sigmas must be strictly decreasing "
                f"(index {idx}: {parsed[idx]} <= {parsed[idx + 1]})"
            )
    return int(pdd_steps), tuple(parsed)


def _validate_sample_sigmas(raw_sigmas: Any) -> list[float]:
    if raw_sigmas is None or isinstance(raw_sigmas, str | bytes | bytearray):
        raise ValueError(
            f"MiniMax-H3-Image sample_sigmas must be a numeric sequence/tensor, got {type(raw_sigmas).__name__}"
        )
    if torch.is_tensor(raw_sigmas):
        if raw_sigmas.dtype == torch.bool:
            raise ValueError("MiniMax-H3-Image sample_sigmas tensor must not have bool dtype")
        if raw_sigmas.ndim != 1:
            raise ValueError(f"MiniMax-H3-Image sample_sigmas tensor must be 1D, got {raw_sigmas.ndim}D")
        items = raw_sigmas.detach().cpu().tolist()
    elif isinstance(raw_sigmas, Sequence):
        items = list(raw_sigmas)
    else:
        raise ValueError(
            f"MiniMax-H3-Image sample_sigmas must be a sequence or 1D tensor, got {type(raw_sigmas).__name__}"
        )

    min_len = _native_handle.MIN_SAMPLE_SIGMAS_LEN
    max_len = _native_handle.MAX_SAMPLE_SIGMAS_LEN
    if len(items) < min_len or len(items) > max_len:
        raise ValueError(
            f"MiniMax-H3-Image sample_sigmas length {len(items)} out of range [{min_len}, {max_len}]"
        )

    f32_vals: list[float] = []
    for idx, raw in enumerate(items):
        val = _to_finite_float32(raw, f"sample_sigmas[{idx}]")
        if val < 0.0:
            raise ValueError(f"MiniMax-H3-Image sample_sigmas[{idx}]={val!r} must be >= 0.0")
        f32_vals.append(0.0 if val == 0.0 else val)

    for idx in range(len(f32_vals) - 1):
        if f32_vals[idx] < f32_vals[idx + 1]:
            raise ValueError(
                f"MiniMax-H3-Image sample_sigmas must be non-increasing in float32 "
                f"(index {idx}: {f32_vals[idx]} < {f32_vals[idx + 1]})"
            )
    return f32_vals


def _parse_strict_metadata_config(raw_cfg: Any, *, weights_path: str) -> dict[str, Any]:
    if not isinstance(raw_cfg, str):
        raise ValueError(f"MiniMax-H3-Image __metadata__['config'] must be a JSON string in {weights_path!r}")
    if len(raw_cfg.encode("utf-8")) > _core_registry._MAX_META_CONFIG_BYTES:
        raise ValueError(
            f"MiniMax-H3-Image __metadata__['config'] exceeds {_core_registry._MAX_META_CONFIG_BYTES} bytes "
            f"in {weights_path!r}"
        )
    try:
        parsed = json.loads(raw_cfg, parse_constant=_core_registry._reject_meta_json_constant)
        if not isinstance(parsed, dict):
            raise ValueError(
                f"MiniMax-H3-Image __metadata__['config'] must decode to a JSON object in {weights_path!r}"
            )
        _core_registry._check_meta_config_depth(parsed, max_depth=_core_registry._MAX_META_CONFIG_DEPTH)
    except RecursionError as exc:
        raise ValueError(
            f"MiniMax-H3-Image __metadata__['config'] exceeds nesting depth {_core_registry._MAX_META_CONFIG_DEPTH} "
            f"in {weights_path!r}"
        ) from exc
    except ValueError as exc:
        raise ValueError(
            f"MiniMax-H3-Image invalid __metadata__['config'] in {weights_path!r}: {exc}"
        ) from exc
    return parsed


def _find_header_shape(
    hdr: Mapping[str, Any],
    keys: Sequence[str],
    expected_ndim: int,
    *,
    weights_path: str,
) -> tuple[int, ...] | None:
    for key in keys:
        if key in hdr:
            entry = hdr[key]
            if not isinstance(entry, Mapping):
                raise ValueError(f"MiniMax-H3-Image header entry {key!r} must be a mapping in {weights_path!r}")
            raw_shape = entry.get("shape")
            if not isinstance(raw_shape, Sequence) or isinstance(raw_shape, str | bytes) or len(raw_shape) != expected_ndim:
                raise ValueError(
                    f"MiniMax-H3-Image header tensor {key!r} shape must have rank {expected_ndim}, got {raw_shape!r}"
                )
            dims: list[int] = []
            for d in raw_shape:
                if isinstance(d, bool) or not isinstance(d, int) or d < 0:
                    raise ValueError(f"MiniMax-H3-Image header tensor {key!r} invalid shape dim {d!r}")
                dims.append(int(d))
            return tuple(dims)
    return None


def _ref_cache_identity(t: torch.Tensor) -> tuple[Any, ...]:
    ver = -1 if t.is_inference() else int(getattr(t, "_version", 0))
    return (
        id(t),
        int(t.data_ptr()),
        ver,
        tuple(int(d) for d in t.shape),
        tuple(int(s) for s in t.stride()),
        str(t.dtype),
        str(t.device),
    )


@register_model(
    arch="minimax_h3_image",
    pipeline_classes=("MiniMaxH3ImagePipeline",),
    transformer_classes=("MiniMaxH3ImageTransformer2DModel", "MiniMaxH3ImageTransformer3DModel"),
    engine_arch="minimax_h3_image",
    supports_vae_path=True,
    supports_refs_speedup=True,
)
class QuantFuncMiniMaxH3ImageTransformer2DModel(QuantFuncBaseTransformer):
    """Drop-in MiniMax-H3-Image PDD 2D/5D transformer backed by the QuantFunc PC Engine."""

    model_arch: str = "minimax_h3_image"
    _supports_condition_select: bool = True
    _supports_stage_split_odd_world: bool = True
    _ENGINE_HAS_DEFAULT_REFINE: bool = False

    def __init__(
        self,
        *,
        data_direction: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._data_direction: bool = bool(data_direction)
        self._active_sample_sigmas: list[float] | None = None
        self._active_image_refs: list[dict[str, Any]] = []
        self._active_text_token_tags: Any = None
        self._active_text_keep_plan: dict[str, Any] | None = None
        self._active_cond_select_schedule: dict[str, Any] | None = None
        self._image_cond_version: int = 0
        self._image_cond_device_cache: dict[
            tuple[Any, ...], tuple[list[dict[str, Any]], list[torch.Tensor]]
        ] = {}
        self._bound_sample_sigmas: tuple[float, ...] | None = None
        self._bound_cond_sig: Any = None

        _ = self._video_in_channels()
        _ = self._text_dim()
        _ = self._patch_sizes()
        self._pdd_steps, self._pdd_sigmas = self._resolve_and_validate_pdd_config()

    # ── Dynamic geometry & PDD configuration ────────────────────────────────

    def _video_in_channels(self) -> int:
        val = _first_present(self.config, "in_channels", "latents_dim")
        return _require_pos_int(val, "in_channels/latents_dim")

    def _text_dim(self) -> int:
        val = _first_present(self.config, "text_dim", "text_embed_dim")
        return _require_pos_int(val, "text_dim/text_embed_dim")

    def _patch_sizes(self) -> tuple[int, int, int]:
        raw = self.config.get("patch_size")
        if not isinstance(raw, list | tuple) or len(raw) != _RANK_3D:
            raise ValueError(f"MiniMax-H3-Image config patch_size must be [pt, ph, pw], got {raw!r}")
        pt = _require_pos_int(raw[0], "patch_size[0]")
        ph = _require_pos_int(raw[1], "patch_size[1]")
        pw = _require_pos_int(raw[2], "patch_size[2]")
        if pt != _MIN_PDD_STEPS:
            raise ValueError(f"MiniMax-H3-Image patch_size[0] must be 1 for image mode, got {pt}")
        return pt, ph, pw

    def _resolve_and_validate_pdd_config(self) -> tuple[int, tuple[float, ...]]:
        has_cfg_steps = "pdd_steps" in self.config and self.config.get("pdd_steps") is not None
        has_cfg_sigmas = "pdd_sigmas" in self.config and self.config.get("pdd_sigmas") is not None
        if has_cfg_steps or has_cfg_sigmas:
            base_steps: Any = self.config.get("pdd_steps")
            base_sigmas: Any = self.config.get("pdd_sigmas") if has_cfg_sigmas else ()
        else:
            base_steps = _MIN_PDD_STEPS
            base_sigmas = ()

        eff_steps: Any = base_steps
        eff_sigmas: Any = base_sigmas
        eff_source = "config"
        hdr: dict[str, Any] | None = None

        wpath = self._weights_path
        if wpath and os.path.isfile(wpath) and wpath.lower().endswith(".safetensors"):
            hdr = sniff_safetensors_header(wpath)
            meta = hdr.get("__metadata__")
            if isinstance(meta, Mapping):
                raw_cfg = meta.get("config")
                if raw_cfg is not None and (not isinstance(raw_cfg, str) or raw_cfg.strip()):
                    meta_doc = _parse_strict_metadata_config(raw_cfg, weights_path=wpath)
                    xfm_raw = meta_doc.get("transformer")
                    if "transformer" in meta_doc and xfm_raw is not None:
                        if not isinstance(xfm_raw, Mapping):
                            raise ValueError(
                                f"MiniMax-H3-Image __metadata__['config']['transformer'] must be an object in {wpath!r}"
                            )
                        m_has_steps = "pdd_steps" in xfm_raw and xfm_raw["pdd_steps"] is not None
                        m_has_sigmas = "pdd_sigmas" in xfm_raw and xfm_raw["pdd_sigmas"] is not None
                        if m_has_steps or m_has_sigmas:
                            eff_steps = xfm_raw["pdd_steps"] if m_has_steps else base_steps
                            if m_has_sigmas:
                                eff_sigmas = xfm_raw["pdd_sigmas"]
                            elif (
                                m_has_steps
                                and not isinstance(xfm_raw["pdd_steps"], bool)
                                and xfm_raw["pdd_steps"] == _MIN_PDD_STEPS
                            ):
                                eff_sigmas = ()
                            else:
                                eff_sigmas = base_sigmas
                            eff_source = f"{os.path.basename(wpath)} metadata.transformer"

        pdd_steps, pdd_sigmas = _validate_pdd_grid(eff_steps, eff_sigmas, source=eff_source)

        if hdr is not None:
            vo_shape = _find_header_shape(
                hdr, _VIDEO_OUT_HEADER_KEYS, _HEADER_WEIGHT_RANK, weights_path=wpath or ""
            )
            vp_shape = _find_header_shape(
                hdr, _VIDEO_PATCH_PROJ_HEADER_KEYS, _HEADER_WEIGHT_RANK, weights_path=wpath or ""
            )
            if vo_shape is not None and vp_shape is not None and vp_shape[1] > 0:
                want_rows = pdd_steps * vp_shape[1]
                if vo_shape[0] != want_rows:
                    raise ValueError(
                        f"MiniMax-H3-Image header final_layer.video_out.weight rows={vo_shape[0]} "
                        f"!= pdd_steps({pdd_steps}) * video_patch_proj.shape[1]({vp_shape[1]})"
                    )

        return pdd_steps, pdd_sigmas

    @property
    def pdd_steps(self) -> int:
        """Number of PDD prediction heads configured on this checkpoint."""
        return self._pdd_steps

    @property
    def pdd_sigmas(self) -> tuple[float, ...]:
        """Normalized PDD anchor grid in [0.0, 1.0] (empty tuple when pdd_steps == 1)."""
        return self._pdd_sigmas

    @property
    def data_direction(self) -> bool:
        """Whether timesteps and velocities use inverted data-direction coordinates."""
        return self._data_direction

    @data_direction.setter
    def data_direction(self, value: bool) -> None:
        self._data_direction = bool(value)

    # ── Sample sigmas & image conditioning state ────────────────────────────

    def set_sample_sigmas(self, sigmas: Sequence[float] | torch.Tensor | None) -> list[float] | None:
        """Bind request-wide ``sample_sigmas`` for PDD head blending."""
        if sigmas is None:
            self._active_sample_sigmas = None
            return None
        validated = _validate_sample_sigmas(sigmas)
        self._active_sample_sigmas = validated
        return list(validated)

    def _validate_image_refs(
        self,
        refs: Sequence[Mapping[str, Any]] | None,
        *,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[Sequence[bool] | None], dict[str, Any] | None]:
        if refs is None:
            return [], [], None
        if isinstance(refs, str | bytes | bytearray) or not isinstance(refs, Sequence):
            raise ValueError(
                f"MiniMax-H3-Image image_refs must be a sequence of mappings, got {type(refs).__name__}"
            )
        in_ch = self._video_in_channels()
        _, ph, pw = self._patch_sizes()

        eff_cfg, is_auto = self._resolve_effective_condition_select(condition_select)

        eff_plan = condition_keep_plan if condition_keep_plan is not None else self._active_condition_keep_plan
        plan_by_idx = {e.cond_index: e for e in eff_plan.entries} if eff_plan is not None else {}

        validated: list[dict[str, Any]] = []
        pixel_tasks: list[dict[str, Any]] = []
        pixel_indices: list[int] = []
        vlm_masks: list[Sequence[bool] | None] = []

        for idx, entry in enumerate(refs):
            if not isinstance(entry, Mapping):
                raise ValueError(f"MiniMax-H3-Image image_refs[{idx}] must be a mapping")
            kind = entry.get("kind")
            if kind != "image":
                raise ValueError(
                    f"MiniMax-H3-Image image_refs[{idx}] only permits kind='image', got {kind!r}"
                )
            if entry.get("audio_latent") is not None:
                raise ValueError(f"MiniMax-H3-Image image_refs[{idx}] forbids audio_latent")
            lat = entry.get("latent")
            if not torch.is_tensor(lat) or lat.ndim not in (_RANK_4D, _RANK_5D):
                raise ValueError(
                    f"MiniMax-H3-Image image_refs[{idx}]['latent'] must be a 4D or 5D tensor"
                )
            if not lat.is_floating_point():
                raise ValueError(
                    f"MiniMax-H3-Image image_refs[{idx}]['latent'] must have floating-point dtype, got {lat.dtype}"
                )
            if not bool(torch.isfinite(lat).all().item()):
                raise ValueError(f"MiniMax-H3-Image image_refs[{idx}]['latent'] contains NaN or Inf")
            if int(lat.shape[0]) != 1 or int(lat.shape[1]) != in_ch:
                raise ValueError(
                    f"MiniMax-H3-Image image_refs[{idx}] latent shape {tuple(lat.shape)} must have B=1, C={in_ch}"
                )
            if lat.ndim == _RANK_5D:
                if int(lat.shape[2]) != 1:
                    raise ValueError(
                        f"MiniMax-H3-Image image_refs[{idx}] 5D latent must have T=1, got T={int(lat.shape[2])}"
                    )
                lat_5d = lat
            else:
                lat_5d = lat.unsqueeze(2)
            rh, rw = int(lat_5d.shape[-2]), int(lat_5d.shape[-1])
            if rh <= 0 or rw <= 0 or (rh % ph) != 0 or (rw % pw) != 0:
                raise ValueError(
                    f"MiniMax-H3-Image image_refs[{idx}] spatial dims ({rh}, {rw}) must be positive multiples of patch ({ph}, {pw})"
                )

            orig_grid = (1, rh // ph, rw // pw)
            rec: dict[str, Any] = {"kind": "image", "latent": lat_5d}
            km_b64 = _normalize_single_visual_keep_mask(entry, orig_grid)
            vlm_m: Sequence[bool] | None = None
            if idx in plan_by_idx:
                ent = plan_by_idx[idx]
                orig_tok = orig_grid[1] * orig_grid[2]
                if ent.orig_tokens != orig_tok:
                    raise ValueError(
                        f"MiniMax-H3-Image condition_keep_plan entry {idx} orig_tokens ({ent.orig_tokens}) != {orig_tok}"
                    )
                if km_b64 is None:
                    km_b64 = ent.keep_mask_b64
                vlm_m = ent.vlm_keep_mask
            if km_b64 is not None:
                rec["keep_mask_b64"] = km_b64
                vlm_masks.append(vlm_m)
            elif eff_cfg is not None and eff_cfg.enabled:
                has_px = "pixels" in entry and entry["pixels"] is not None
                is_custom = eff_cfg.provider == "custom_mask" and eff_cfg.custom_masks is not None
                if has_px or is_custom:
                    task: dict[str, Any] = {
                        "cond_index": idx,
                        "orig_grid": orig_grid,
                        "is_video": False,
                    }
                    if has_px:
                        task["pixels"] = entry["pixels"]
                    pixel_tasks.append(task)
                    pixel_indices.append(len(validated))
                vlm_masks.append(None)
            else:
                vlm_masks.append(None)
            validated.append(rec)

        if pixel_tasks and eff_cfg is not None and eff_cfg.enabled:
            computed = compute_condition_masks_parallel(pixel_tasks, config=eff_cfg)
            guarded = self._apply_auto_bind_plan_guards(computed, is_auto=is_auto)
            if guarded is not None:
                for pos, ent in zip(pixel_indices, guarded.entries, strict=True):
                    validated[pos]["keep_mask_b64"] = ent.keep_mask_b64
                    if is_auto:
                        validated[pos]["_auto_keep_mask"] = True
                    vlm_masks[pos] = ent.vlm_keep_mask

        eff_sched: dict[str, Any] | None = None
        if any("keep_mask_b64" in r for r in validated):
            if eff_plan is not None:
                eff_sched = eff_plan.schedule.to_wire_dict()
            elif is_auto:
                eff_sched = None
            elif eff_cfg is not None and eff_cfg.enabled:
                eff_sched = eff_cfg.resolved_schedule.to_wire_dict()
            else:
                eff_sched = {"mode": "static", "dense_tail_steps": 0}
        return validated, vlm_masks, eff_sched

    def set_image_conditions(
        self,
        refs: Sequence[Mapping[str, Any]] | None = None,
        text_token_tags: Any = None,
        *,
        text_keep_plan: Mapping[str, Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    ) -> None:
        """Bind clean image reference latents, optional ``text_token_tags``, and condition selection plans."""
        eff_cfg, is_auto = self._resolve_effective_condition_select(condition_select)

        validated_refs, vlm_masks, eff_sched = self._validate_image_refs(
            refs,
            condition_keep_plan=condition_keep_plan,
            condition_select=condition_select,
        )
        vision_ranges = _derive_text_vision_row_ranges(text_token_tags)

        eff_plan = condition_keep_plan if condition_keep_plan is not None else self._active_condition_keep_plan
        eff_tkp: dict[str, Any] | None = None
        vlm_explicitly_disabled = eff_cfg is not None and (not eff_cfg.enabled or not eff_cfg.select_vlm_vision)
        if text_keep_plan is not None:
            eff_tkp = _validate_text_keep_plan_wire(text_keep_plan)
        elif eff_plan is not None and eff_plan.text_keep_plan_wire_dict() is not None:
            eff_tkp = eff_plan.text_keep_plan_wire_dict()
        elif not vlm_explicitly_disabled and any(m is not None for m in vlm_masks):
            eff_tkp = _build_vlm_text_keep_plan(text_token_tags, vision_ranges, vlm_masks)

        if eff_sched is None and eff_tkp is not None:
            if eff_plan is not None:
                eff_sched = eff_plan.schedule.to_wire_dict()
            elif is_auto:
                eff_sched = None
            elif eff_cfg is not None and eff_cfg.enabled:
                eff_sched = eff_cfg.resolved_schedule.to_wire_dict()
            else:
                eff_sched = {"mode": "static", "dense_tail_steps": 0}

        self._active_image_refs = validated_refs
        self._active_text_token_tags = text_token_tags
        self._active_text_keep_plan = eff_tkp
        self._active_cond_select_schedule = eff_sched
        self._image_cond_version += 1
        self._image_cond_device_cache.clear()

    def clear_image_conditions(self) -> None:
        """Clear bound image reference latents and vision token ranges."""
        self._active_image_refs = []
        self._active_text_token_tags = None
        self._active_text_keep_plan = None
        self._active_cond_select_schedule = None
        self._image_cond_version += 1
        self._image_cond_device_cache.clear()

    def reset_request_state(self) -> None:
        """Clear transient session, schedule, ``sample_sigmas``, and image condition state."""
        super().reset_request_state()
        self._active_sample_sigmas = None
        self.clear_image_conditions()
        self._bound_sample_sigmas = None
        self._bound_cond_sig = None

    def _end_session_if_open(self, *, preserve_cursor: bool = False) -> tuple[bool, bool]:
        for k in [k for k in self._image_cond_device_cache if len(k) >= 2 and k[1] == "explicit"]:
            self._image_cond_device_cache.pop(k, None)
        return super()._end_session_if_open(preserve_cursor=preserve_cursor)

    def close(self) -> None:
        super().close()

    def _clear_subclass_vram_caches(self) -> None:
        self._image_cond_device_cache.clear()

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
        nonblocking: bool = False,
    ) -> int:
        return super().unload_vram(bytes_requested, mode=mode, nonblocking=nonblocking)

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncMiniMaxH3ImageTransformer2DModel:
        target_dev, _ = _parse_to_args(*args, **kwargs)
        if target_dev is not None and (
            target_dev.type in ("cpu", "meta")
            or (
                target_dev.type == "cuda"
                and (int(target_dev.index) if target_dev.index is not None else 0) != self._device_id
            )
        ):
            self._image_cond_device_cache.clear()
        super().to(*args, **kwargs)
        return self

    def _resolve_sample_sigmas(self, step_sigmas: Any) -> list[float] | None:
        explicit_sess = getattr(self._session_tracker, "_explicit_session", None)
        explicit_sigmas = getattr(explicit_sess, "sigmas", None) if explicit_sess is not None else None
        if explicit_sigmas is None and explicit_sess is not None:
            explicit_opts = getattr(explicit_sess, "options", None)
            if isinstance(explicit_opts, Mapping):
                explicit_sigmas = explicit_opts.get("sample_sigmas")
        candidates = (
            step_sigmas,
            self._active_sample_sigmas,
            self._staged_schedule.sigmas if self._staged_schedule is not None else None,
            self._sol_sigmas,
            explicit_sigmas,
        )
        for cand in candidates:
            if cand is not None:
                return _validate_sample_sigmas(cand)
        if self._pdd_steps > _MIN_PDD_STEPS:
            raise ValueError(
                f"MiniMax-H3-Image requires sample_sigmas when pdd_steps={self._pdd_steps} > 1 "
                "(pass sample_sigmas, call set_sample_sigmas(), or run inside SamplingSession(sigmas=...))."
            )
        return None

    def _serialize_image_conditions(
        self,
        device: torch.device,
        refs: Sequence[Mapping[str, Any]],
        text_token_tags: Any,
        *,
        is_explicit: bool,
        include_auto_masks: bool = True,
    ) -> tuple[list[dict[str, Any]], list[list[int]]]:
        ranges = _derive_text_vision_row_ranges(text_token_tags)
        if not refs:
            return [], ranges

        has_auto_masks = any(bool(r.get("_auto_keep_mask", False)) for r in refs)
        inc_auto = bool(include_auto_masks) and has_auto_masks
        cache_key: tuple[Any, ...] = (
            (
                str(device),
                "explicit",
                inc_auto,
                tuple(
                    (
                        _ref_cache_identity(r["latent"]),
                        r.get("keep_mask_b64"),
                        bool(r.get("_auto_keep_mask", False)),
                    )
                    for r in refs
                ),
            )
            if is_explicit
            else (str(device), self._image_cond_version, inc_auto)
        )
        cached = self._image_cond_device_cache.get(cache_key)
        if cached is None:
            conds: list[dict[str, Any]] = []
            keepalive: list[torch.Tensor] = []
            for entry in refs:
                src_lat = entry["latent"]
                lat = src_lat.to(device=device).contiguous()
                keepalive.append(src_lat)
                keepalive.append(lat)
                rec: dict[str, Any] = {
                    "kind": "image",
                    "latent_ptr": hex(lat.data_ptr()),
                    "latent_dims": [int(d) for d in lat.shape],
                    "latent_dtype": int(_torch_dtype_to_qf(lat.dtype)),
                }
                if "keep_mask_b64" in entry and (inc_auto or not entry.get("_auto_keep_mask")):
                    rec["keep_mask_b64"] = entry["keep_mask_b64"]
                conds.append(rec)
            if is_explicit:
                explicit_keys = [k for k in self._image_cond_device_cache if len(k) >= 2 and k[1] == "explicit"]
                while len(explicit_keys) >= _MAX_EXPLICIT_COND_CACHE:
                    self._image_cond_device_cache.pop(explicit_keys.pop(0), None)
            self._image_cond_device_cache[cache_key] = (conds, keepalive)
            cached_conds = conds
        else:
            cached_conds = cached[0]

        return [dict(rec) for rec in cached_conds], ranges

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
    ) -> Any:
        """Create an explicit Tier-3 SamplingSession, enforcing H3-Image ``sample_sigmas`` & image refs."""
        eff_batch = int(batch)
        if eff_batch != 1 and not (eff_batch == _CFG_B2_BATCH and self.supports_cfg_parallel()):
            raise ValueError(f"MiniMax-H3-Image sampling_session only supports batch=1, got {batch}")

        merged_opts = dict(options) if options is not None else {}
        if "sample_sigmas" in merged_opts:
            validated_sigmas: list[float] | None = _validate_sample_sigmas(merged_opts["sample_sigmas"])
            merged_opts["sample_sigmas"] = validated_sigmas
        else:
            validated_sigmas = self._resolve_sample_sigmas(sigmas)
            if validated_sigmas is not None:
                merged_opts["sample_sigmas"] = validated_sigmas

        sess_cfg, sess_is_auto = self._resolve_effective_condition_select()
        include_auto_masks = bool(sess_cfg is not None and sess_cfg.enabled and sess_is_auto)
        if "av_conds" not in merged_opts and self._active_image_refs:
            conds, ranges = self._serialize_image_conditions(
                self.device,
                self._active_image_refs,
                self._active_text_token_tags,
                is_explicit=False,
                include_auto_masks=include_auto_masks,
            )
            if conds:
                merged_opts["av_conds"] = conds
            if ranges and "text_vision_row_ranges" not in merged_opts:
                merged_opts["text_vision_row_ranges"] = ranges
        elif "text_vision_row_ranges" not in merged_opts and self._active_text_token_tags is not None:
            ranges = _derive_text_vision_row_ranges(self._active_text_token_tags)
            if ranges:
                merged_opts["text_vision_row_ranges"] = ranges

        if "text_keep_plan" not in merged_opts and self._active_text_keep_plan is not None:
            merged_opts["text_keep_plan"] = dict(self._active_text_keep_plan)
        has_wire_select = (
            any("keep_mask_b64" in c for c in merged_opts.get("av_conds", ()))
            or "text_keep_plan" in merged_opts
        )
        if "cond_select_schedule" not in merged_opts and has_wire_select:
            if self._active_cond_select_schedule is not None:
                merged_opts["cond_select_schedule"] = dict(self._active_cond_select_schedule)
            else:
                merged_opts["cond_select_schedule"] = self._active_cond_select_schedule_wire() or {
                    "mode": "static",
                    "dense_tail_steps": 0,
                }

        self._bound_sample_sigmas = tuple(validated_sigmas) if validated_sigmas is not None else None
        if (
            "av_conds" in merged_opts
            or "text_vision_row_ranges" in merged_opts
            or "text_keep_plan" in merged_opts
            or "cond_select_schedule" in merged_opts
        ):
            tkp_w = merged_opts.get("text_keep_plan")
            cps_w = merged_opts.get("cond_select_schedule")
            self._bound_cond_sig = (
                tuple((c.get("latent_ptr"), c.get("keep_mask_b64")) for c in merged_opts.get("av_conds", ())),
                tuple(tuple(r) for r in merged_opts.get("text_vision_row_ranges", ())),
                (
                    (tkp_w["orig_len"], tkp_w["keep_mask_b64"], bool(tkp_w.get("already_compacted", False)))
                    if isinstance(tkp_w, Mapping)
                    else None
                ),
                (cps_w["mode"], int(cps_w.get("dense_tail_steps", 0))) if isinstance(cps_w, Mapping) else None,
            )
        else:
            self._bound_cond_sig = None

        return super().sampling_session(
            width=width,
            height=height,
            num_steps=num_steps,
            max_context_dims=max_context_dims,
            cond_dtype=cond_dtype,
            options=merged_opts,
            sigmas=validated_sigmas if validated_sigmas is not None else sigmas,
            do_cfg=do_cfg,
            has_refs=bool(has_refs or self._active_image_refs),
            batch=1,
        )

    def _extract_scalar_timestep(self, timestep: Any) -> float:
        if timestep is None or isinstance(timestep, bool):
            raise ValueError(f"MiniMax-H3-Image timestep must be a non-bool scalar/tensor, got {timestep!r}")
        if torch.is_tensor(timestep):
            if timestep.dtype == torch.bool:
                raise ValueError("MiniMax-H3-Image timestep tensor must not have bool dtype")
            flat = timestep.detach().float().reshape(-1)
            if flat.numel() == 0:
                raise ValueError("MiniMax-H3-Image timestep tensor must be non-empty")
            vals = flat.cpu().tolist()
            if len(vals) > 1:
                first = float(vals[0])
                if not all(math.isfinite(float(v)) and float(v) == first for v in vals):
                    raise ValueError(
                        f"MiniMax-H3-Image expects scalar or uniform 1-element timestep, got {vals!r}"
                    )
            return self._normalize_scalar_sigma(float(vals[0]))
        if isinstance(timestep, int | float):
            return self._normalize_scalar_sigma(float(timestep))
        raise ValueError(f"MiniMax-H3-Image unsupported timestep type {type(timestep).__name__}")

    # ── Forward pass ────────────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        *,
        sample_sigmas: Sequence[float] | torch.Tensor | None = None,
        image_refs: Sequence[Mapping[str, Any]] | None = None,
        text_token_tags: Any = None,
        text_keep_plan: Mapping[str, Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        data_direction: bool | None = None,
        audio_hidden_states: Any = None,
        audio_dims: Any = None,
        audio_cond_noise_aug: Any = None,
        audio_reference_active: Any = None,
        keyframes: Any = None,
        denoise_mask: Any = None,
        inpaint_mask: Any = None,
        mask: Any = None,
        control: Any = None,
        controlnet_block_samples: Any = None,
        c_concat: Any = None,
        cross_attention_kwargs: Mapping[str, Any] | None = None,
        joint_attention_kwargs: Mapping[str, Any] | None = None,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor, ...]:
        """Run one MiniMax-H3-Image denoising step via ``qf_xfm_step``."""
        del cross_attention_kwargs, joint_attention_kwargs

        rejected = (
            ("audio_hidden_states", audio_hidden_states),
            ("audio_dims", audio_dims),
            ("audio_cond_noise_aug", audio_cond_noise_aug),
            ("audio_reference_active", audio_reference_active),
            ("keyframes", keyframes),
            ("denoise_mask", denoise_mask),
            ("inpaint_mask", inpaint_mask),
            ("mask", mask),
            ("control", control),
            ("controlnet_block_samples", controlnet_block_samples),
            ("c_concat", c_concat),
        )
        for name, val in rejected:
            if val is not None:
                raise ValueError(f"MiniMax-H3-Image does not support {name!r}")
        for name in _FORBIDDEN_KWARG_NAMES:
            if kwargs.pop(name, None) is not None:
                raise ValueError(f"MiniMax-H3-Image does not support {name!r}")
        if kwargs:
            raise ValueError(f"MiniMax-H3-Image unsupported forward kwargs: {sorted(kwargs)}")

        if hidden_states is None or not torch.is_tensor(hidden_states):
            raise ValueError(
                f"MiniMax-H3-Image hidden_states must be a torch.Tensor, got {type(hidden_states).__name__}"
            )
        if hidden_states.ndim not in (_RANK_4D, _RANK_5D):
            raise ValueError(
                f"MiniMax-H3-Image hidden_states must be 4D [1, C, H, W] or 5D [1, C, 1, H, W], "
                f"got {hidden_states.ndim}D"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(
                f"MiniMax-H3-Image hidden_states must have floating-point dtype, got {hidden_states.dtype}"
            )
        if encoder_hidden_states is None or not torch.is_tensor(encoder_hidden_states):
            raise ValueError("MiniMax-H3-Image requires 3D encoder_hidden_states tensor")
        if timestep is None:
            raise ValueError("MiniMax-H3-Image requires timestep")

        in_ch = self._video_in_channels()
        text_dim = self._text_dim()
        _, ph, pw = self._patch_sizes()
        spatial_scale = self._spatial_scale()

        batch = int(hidden_states.shape[0])
        if batch != 1 and not (batch == _CFG_B2_BATCH and self.supports_cfg_parallel()):
            raise ValueError(
                f"MiniMax-H3-Image only supports batch size 1, got batch={batch}"
            )
        if int(hidden_states.shape[1]) != in_ch:
            raise ValueError(
                f"MiniMax-H3-Image hidden_states channels={int(hidden_states.shape[1])} "
                f"must match config in_channels={in_ch}"
            )

        was_4d = hidden_states.ndim == _RANK_4D
        if was_4d:
            x_5d = hidden_states.unsqueeze(2)
        else:
            if int(hidden_states.shape[2]) != 1:
                raise ValueError(
                    f"MiniMax-H3-Image 5D hidden_states must have T=1, got T={int(hidden_states.shape[2])}"
                )
            x_5d = hidden_states

        orig_h, orig_w = int(x_5d.shape[-2]), int(x_5d.shape[-1])
        if orig_h <= 0 or orig_w <= 0:
            raise ValueError(f"MiniMax-H3-Image latent spatial dims must be positive, got {(orig_h, orig_w)}")

        allowed_cb = (1, batch) if batch > 1 else (1,)
        if (
            encoder_hidden_states.ndim != _RANK_3D
            or int(encoder_hidden_states.shape[0]) not in allowed_cb
            or int(encoder_hidden_states.shape[1]) <= 0
            or int(encoder_hidden_states.shape[2]) != text_dim
        ):
            raise ValueError(
                f"MiniMax-H3-Image encoder_hidden_states shape {tuple(encoder_hidden_states.shape)} "
                f"must be [{allowed_cb}, S>=1, {text_dim}]"
            )

        eff_data_dir = self._data_direction if data_direction is None else bool(data_direction)
        if batch == 1:
            t_vals = [self._extract_scalar_timestep(timestep)]
        else:
            t_vals = self._extract_batch_sigmas(timestep, batch)
        engine_sigmas: list[float] = []
        for t_val in t_vals:
            eng_sig = (1.0 - t_val) if eff_data_dir else t_val
            if not math.isfinite(eng_sig) or eng_sig < 0.0:
                raise ValueError(
                    f"MiniMax-H3-Image derived sigma={eng_sig!r} from t={t_val!r} "
                    f"(data_direction={eff_data_dir}) is invalid"
                )
            engine_sigmas.append(eng_sig)

        eff_sample_sigmas = self._resolve_sample_sigmas(sample_sigmas)
        fwd_cfg, fwd_is_auto = self._resolve_effective_condition_select(condition_select)
        include_auto_masks = bool(fwd_cfg is not None and fwd_cfg.enabled and fwd_is_auto)
        if image_refs is not None:
            eff_refs, step_vlm_masks, eff_cps = self._validate_image_refs(
                image_refs,
                condition_keep_plan=condition_keep_plan,
                condition_select=condition_select,
            )
        else:
            eff_refs = self._active_image_refs
            step_vlm_masks = []
            eff_cps = self._active_cond_select_schedule
        eff_tags = text_token_tags if text_token_tags is not None else self._active_text_token_tags

        dev = x_5d.device
        orig_dtype = hidden_states.dtype
        act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_dtype

        cond_list, vision_ranges = self._serialize_image_conditions(
            dev,
            eff_refs,
            eff_tags,
            is_explicit=(image_refs is not None),
            include_auto_masks=include_auto_masks,
        )
        eff_plan = condition_keep_plan if condition_keep_plan is not None else self._active_condition_keep_plan
        step_vlm_explicitly_disabled = (
            fwd_cfg is not None and (not fwd_cfg.enabled or not fwd_cfg.select_vlm_vision)
        )
        if text_keep_plan is not None:
            eff_tkp: dict[str, Any] | None = _validate_text_keep_plan_wire(text_keep_plan)
        elif eff_plan is not None and eff_plan.text_keep_plan_wire_dict() is not None:
            eff_tkp = eff_plan.text_keep_plan_wire_dict()
        elif image_refs is not None and not step_vlm_explicitly_disabled and any(m is not None for m in step_vlm_masks):
            eff_tkp = _build_vlm_text_keep_plan(eff_tags, vision_ranges, step_vlm_masks)
        else:
            eff_tkp = self._active_text_keep_plan

        has_wire_select = any("keep_mask_b64" in c for c in cond_list) or eff_tkp is not None
        if has_wire_select:
            if condition_select is not None and fwd_cfg is not None and fwd_cfg.enabled:
                eff_cps = self._active_cond_select_schedule_wire(eff_plan, condition_select=condition_select)
            elif eff_cps is None:
                eff_cps = self._active_cond_select_schedule_wire(eff_plan, condition_select=condition_select) or {
                    "mode": "static",
                    "dense_tail_steps": 0,
                }
        else:
            eff_cps = None

        cond_sig = (
            tuple((c.get("latent_ptr"), c.get("keep_mask_b64")) for c in cond_list),
            tuple(tuple(r) for r in vision_ranges),
            (
                (eff_tkp["orig_len"], eff_tkp["keep_mask_b64"], bool(eff_tkp.get("already_compacted", False)))
                if eff_tkp is not None
                else None
            ),
            (eff_cps["mode"], int(eff_cps.get("dense_tail_steps", 0))) if eff_cps is not None else None,
        )
        sigmas_tuple = tuple(eff_sample_sigmas) if eff_sample_sigmas is not None else None

        explicit_session_open = (
            self._session_is_open() and getattr(self._session_tracker, "_explicit_session", None) is not None
        )
        if explicit_session_open:
            if sigmas_tuple is not None and self._bound_sample_sigmas != sigmas_tuple:
                raise ValueError(
                    "MiniMax-H3-Image sample_sigmas changed inside an active explicit SamplingSession"
                )
            has_any_cond = bool(cond_list or vision_ranges or eff_tkp is not None or eff_cps is not None)
            if self._bound_cond_sig != (cond_sig if has_any_cond else None):
                raise ValueError(
                    "MiniMax-H3-Image image_refs / text_vision_row_ranges changed inside an active explicit SamplingSession"
                )

        pad_h = (ph - (orig_h % ph)) % ph
        pad_w = (pw - (orig_w % pw)) % pw
        x_pad = F.pad(x_5d, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x_5d
        pad_lat_h, pad_lat_w = int(x_pad.shape[-2]), int(x_pad.shape[-1])
        pixel_h = pad_lat_h * spatial_scale
        pixel_w = pad_lat_w * spatial_scale

        x_in = (x_pad if x_pad.dtype == act_dtype else x_pad.to(dtype=act_dtype)).contiguous()
        ctx_in = (
            encoder_hidden_states
            if (encoder_hidden_states.dtype == act_dtype and encoder_hidden_states.device == dev)
            else encoder_hidden_states.to(device=dev, dtype=act_dtype)
        ).contiguous()
        vo = torch.empty_like(x_in)

        geom_key = (
            pad_lat_h,
            pad_lat_w,
            cond_sig,
            sigmas_tuple,
        )
        stream_ptr = self._producer_stream_ptr(x_in)

        def _after_begin() -> None:
            self._bound_sample_sigmas = sigmas_tuple
            has_any_cond = bool(cond_list or vision_ranges or eff_tkp is not None or eff_cps is not None)
            self._bound_cond_sig = cond_sig if has_any_cond else None

        b2_dispatched = False
        if self._can_attempt_cfg_parallel_b2(batch=batch, sigmas=engine_sigmas):
            sig0 = engine_sigmas[0]
            c0, c1 = self._slice_b2_cfg_contexts(ctx_in)
            idx1 = 1 if int(encoder_hidden_states.shape[0]) > 1 else 0
            fp0 = self._context_fingerprint(encoder_hidden_states, 0)
            fp1 = self._context_fingerprint(encoder_hidden_states, idx1)
            opts_b2 = self._build_base_session_options(
                has_refs=bool(cond_list),
                batch=batch,
                single_cond_group=False,
                sigmas=eff_sample_sigmas,
            )
            if eff_sample_sigmas is not None:
                opts_b2["sample_sigmas"] = list(eff_sample_sigmas)
            if cond_list:
                opts_b2["av_conds"] = cond_list
            if vision_ranges:
                opts_b2["text_vision_row_ranges"] = [list(r) for r in vision_ranges]
            if eff_tkp is not None:
                opts_b2["text_keep_plan"] = dict(eff_tkp)
            if eff_cps is not None:
                opts_b2["cond_select_schedule"] = dict(eff_cps)

            def _exec_h3img_b2(step_idx: int, total_steps: int, ctx_key: int, packed_ctx: torch.Tensor) -> None:
                self._run_step(
                    latent_in=x_in,
                    velocity_out=vo,
                    sigma=sig0,
                    step_index=step_idx,
                    total_steps=total_steps,
                    context=packed_ctx,
                    cfg_context_key=ctx_key,
                    producer_stream=stream_ptr,
                )

            b2_dispatched = self._run_cfg_parallel_b2(
                c0=c0,
                c1=c1,
                sig0_id=fp0,
                sig1_id=fp1,
                sigma=sig0,
                opts=opts_b2,
                geometry_key=geom_key,
                width=pixel_w,
                height=pixel_h,
                producer_stream=stream_ptr,
                prepare_and_run=_exec_h3img_b2,
                after_begin=_after_begin,
            )

        if not b2_dispatched:
            cb_h3img = int(ctx_in.shape[0])
            for i in range(batch):
                xi = x_in[i : i + 1].contiguous()
                oi = self._ensure_scratch("h3_img_out_padded", tuple(xi.shape), xi.dtype, dev)
                src_idx = i if cb_h3img > 1 else 0
                ci = ctx_in[src_idx : src_idx + 1].contiguous()
                sig_i = engine_sigmas[i]
                opts = self._build_base_session_options(
                    has_refs=bool(cond_list),
                    batch=batch,
                    single_cond_group=(batch == 1),
                    sigmas=eff_sample_sigmas,
                )
                if eff_sample_sigmas is not None:
                    opts["sample_sigmas"] = list(eff_sample_sigmas)
                if cond_list:
                    opts["av_conds"] = cond_list
                if vision_ranges:
                    opts["text_vision_row_ranges"] = [list(r) for r in vision_ranges]
                if eff_tkp is not None:
                    opts["text_keep_plan"] = dict(eff_tkp)
                if eff_cps is not None:
                    opts["cond_select_schedule"] = dict(eff_cps)
                with self._step_error_cleanup():
                    step_idx, total_steps, ctx_key = self._ensure_session_step(
                        width=pixel_w,
                        height=pixel_h,
                        sigma=sig_i,
                        max_context_dims=self._max_context_dims_for(ci),
                        cond_dtype=_torch_dtype_to_qf(ci.dtype),
                        options=opts,
                        geometry_key=geom_key,
                        ctx_identity_factory=lambda idx=src_idx: self._context_fingerprint(encoder_hidden_states, idx),
                        producer_stream=stream_ptr,
                        after_begin=_after_begin,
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
                vo[i : i + 1] = oi

        out_5d = _crop_spatial_padding(vo, orig_h, orig_w)
        out_5d = _apply_velocity_direction(out_5d, data_direction=eff_data_dir)

        out = (out_5d.squeeze(2) if was_4d else out_5d).to(dtype=orig_dtype)
        if return_dict:
            return Transformer2DModelOutput(sample=out)
        return (out,)


def _crop_spatial_padding(vo: torch.Tensor, orig_h: int, orig_w: int) -> torch.Tensor:
    """Crop padded engine velocity output back to unpadded spatial dimensions."""
    return vo[:, :, :, :orig_h, :orig_w]


def _apply_velocity_direction(vel: torch.Tensor, *, data_direction: bool) -> torch.Tensor:
    """Invert predicted velocity sign only when ``data_direction=True``."""
    return -vel if data_direction else vel


__all__ = ["QuantFuncMiniMaxH3ImageTransformer2DModel"]
