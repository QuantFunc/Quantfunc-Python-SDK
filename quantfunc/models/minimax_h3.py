"""Drop-in MiniMax-H3 joint audio-video 3D transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import copy
import ctypes
import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from quantfunc.core.cond_select import (
    MAX_COND_KEEP_TOKENS,
    AudioSelectConfig,
    ConditionKeepPlan,
    ConditionSelectConfig,
)
from quantfunc.core.cond_select_providers import (
    CustomAudioMaskProvider,
    compute_audio_condition_masks_parallel,
    compute_condition_masks_parallel,
)
from quantfunc.core.registry import register_model
from quantfunc.models.base import (
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _build_vlm_text_keep_plan,
    _normalize_single_visual_keep_mask,
    _parse_to_args,
    _torch_dtype_to_qf,
    _validate_text_keep_plan_wire,
)
from quantfunc.native.errors import UnsupportedError
from quantfunc.native.handle import MIN_ENGINE_VERSION_FOR_V027_FEATURES
from quantfunc.native.loader import resolve_effective_engine_version

logger = logging.getLogger(__name__)

_RANK_1D = 1
_RANK_3D = 3
_RANK_4D = 4
_RANK_5D = 5
_VALID_REF_KINDS = frozenset({"image", "audio", "video", "video_audio"})
_MAX_AV_COND_EXPLICIT_CACHE = 8


def _derive_text_vision_row_ranges(text_token_tags: Any) -> list[list[int]]:
    """Derive contiguous [start, length] runs where token_tags == 0."""
    if text_token_tags is None:
        return []
    if torch.is_tensor(text_token_tags):
        tags = text_token_tags.detach().reshape(-1).tolist()
    else:
        tags = list(text_token_tags)
    ranges: list[list[int]] = []
    start: int | None = None
    for idx, val in enumerate(tags):
        if int(val) == 0 and start is None:
            start = idx
        elif int(val) != 0 and start is not None:
            ranges.append([start, idx - start])
            start = None
    if start is not None:
        ranges.append([start, len(tags) - start])
    return ranges


def _index_at(seq: Any, idx: int) -> int:
    if torch.is_tensor(seq):
        return int(seq.detach().reshape(-1)[idx].item())
    return int(seq[idx])


def _seq_len(seq: Any) -> int:
    if torch.is_tensor(seq):
        return int(seq.numel())
    return len(seq)


def _validate_audio_cond_noise_aug(val: Any) -> float:
    """Validate audio_cond_noise_aug as a finite scalar float in [0.0, 1.0]."""
    if isinstance(val, bool):
        raise ValueError(
            f"MiniMax-H3 audio_cond_noise_aug must be a finite scalar in [0.0, 1.0], got bool {val!r}"
        )
    if torch.is_tensor(val):
        if val.dtype == torch.bool or val.ndim != 0 or val.numel() != 1:
            raise ValueError(
                f"MiniMax-H3 audio_cond_noise_aug tensor must be a 0-D non-bool scalar, "
                f"got dtype={val.dtype} shape={tuple(val.shape)}"
            )
        try:
            fval = float(val.item())
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"MiniMax-H3 audio_cond_noise_aug tensor unreadable: {exc}") from exc
    elif isinstance(val, int | float):
        try:
            fval = float(val)
        except OverflowError as exc:
            raise ValueError(f"MiniMax-H3 audio_cond_noise_aug out of float range: {val!r}") from exc
    else:
        raise ValueError(
            f"MiniMax-H3 audio_cond_noise_aug must be a finite scalar in [0.0, 1.0], got {type(val).__name__}"
        )
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(
            f"MiniMax-H3 audio_cond_noise_aug must be finite and in [0.0, 1.0], got {fval!r}"
        )
    return fval


def _av_condition_sigs(
    cond: Mapping[str, Any] | None,
) -> tuple[tuple[Any, Any], tuple[Any, Any], bool]:
    """Return (visual_subsequence_sig, full_av_sig, has_audio_refs) in a single pass."""
    pl = cond or {}
    kf_sig = tuple(
        (
            0 if int(e.get("frame_index", 0)) == 0 else -1,
            tuple(int(d) for d in e["latent"].shape),
            e["latent"].dtype,
            e.get("keep_mask_b64"),
        )
        for e in (pl.get("keyframes") or ())
        if e.get("latent") is not None
    )
    vis_refs: list[tuple[Any, Any, Any]] = []
    full_refs: list[tuple[Any, Any, Any, Any, Any]] = []
    has_aud = False
    for r in (pl.get("refs") or ()):
        kind = r.get("kind")
        lat = r.get("latent")
        alat = r.get("audio_latent")
        km = r.get("keep_mask_b64")
        akm = r.get("audio_keep_mask_b64")
        lat_sig = (tuple(int(d) for d in lat.shape), lat.dtype) if lat is not None else None
        alat_sig = (tuple(int(d) for d in alat.shape), alat.dtype) if alat is not None else None
        full_refs.append((kind, lat_sig, alat_sig, km, akm))
        if kind in ("audio", "video_audio"):
            has_aud = True
        if kind != "audio":
            vis_refs.append(("video" if kind == "video_audio" else kind, lat_sig, km))
    return (kf_sig, tuple(vis_refs)), (kf_sig, tuple(full_refs)), has_aud


def _normalize_audio_ref_active_flags(val: Any, batch: int) -> list[bool] | None:
    if val is None:
        return None

    def _one(item: Any) -> bool:
        if isinstance(item, bool):
            return item
        if isinstance(item, int) and item in (0, 1):
            return bool(item)
        raise ValueError(
            f"MiniMax-H3 audio_reference_active must be bool or 0/1 int, got {item!r}"
        )

    if isinstance(val, Sequence) and not isinstance(val, str | bytes | bytearray):
        if len(val) != batch:
            raise ValueError(
                f"MiniMax-H3 audio_reference_active sequence length ({len(val)}) must match batch ({batch})"
            )
        return [_one(v) for v in val]
    return [_one(val)] * batch


def _tensor_cache_identity(t: torch.Tensor) -> tuple[Any, ...]:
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


def _spec_source_cache_key(spec: Mapping[str, Any]) -> tuple[Any, ...]:
    kf_key = tuple(
        (
            int(e["frame_index"]),
            _tensor_cache_identity(e["latent"]),
            e.get("keep_mask_b64"),
            bool(e.get("_auto_keep_mask", False)),
        )
        for e in spec.get("keyframes", ())
    )
    ref_key = tuple(
        (
            e["kind"],
            _tensor_cache_identity(e["latent"]) if "latent" in e else None,
            _tensor_cache_identity(e["audio_latent"]) if "audio_latent" in e else None,
            e.get("keep_mask_b64"),
            bool(e.get("_auto_keep_mask", False)),
            e.get("audio_keep_mask_b64"),
            bool(e.get("_auto_audio_keep_mask", False)),
        )
        for e in spec.get("refs", ())
    )
    return (kf_key, ref_key)


def _spec_auto_mask_flags(
    spec: Mapping[str, Any] | None,
) -> tuple[tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]]:
    if not spec:
        return (), (), ()
    return (
        tuple(bool(e.get("_auto_keep_mask", False)) for e in spec.get("keyframes", ())),
        tuple(bool(e.get("_auto_keep_mask", False)) for e in spec.get("refs", ()) if e.get("kind") != "audio"),
        tuple(
            bool(e.get("_auto_audio_keep_mask", False))
            for e in spec.get("refs", ())
            if e.get("kind") in ("audio", "video_audio")
        ),
    )


def _extract_audio_waveform_and_sr(entry: Mapping[str, Any]) -> tuple[Any, Any]:
    wf = entry.get("audio_waveform")
    if wf is None:
        wf = entry.get("waveform")
    sr = entry.get("audio_sample_rate")
    if sr is None:
        sr = entry.get("sample_rate")
    aud_obj = entry.get("audio")
    if isinstance(aud_obj, Mapping):
        if wf is None:
            wf = aud_obj.get("waveform")
        if sr is None:
            sr = aud_obj.get("sample_rate")
    return wf, sr


def _resolve_audio_keep_masks_map(
    audio_keep_masks: Mapping[int, Any] | Sequence[Any] | None,
    refs_list: Sequence[Mapping[str, Any]],
    kf_count: int,
) -> dict[int, Any]:
    """Align ``audio_keep_masks`` strictly onto ref indices (fail-closed on any ambiguity or non-audio slot)."""
    if audio_keep_masks is None:
        return {}
    n_refs = len(refs_list)
    audio_positions = [
        i
        for i, r in enumerate(refs_list)
        if isinstance(r, Mapping) and r.get("kind") in ("audio", "video_audio")
    ]
    audio_pos_set = set(audio_positions)

    if isinstance(audio_keep_masks, Mapping):
        if not audio_keep_masks:
            return {}
        keys: list[int] = []
        for k in audio_keep_masks:
            if isinstance(k, bool) or not isinstance(k, int):
                raise ValueError(
                    f"MiniMax-H3 audio_keep_masks mapping keys must be int, got {k!r}"
                )
            keys.append(int(k))
        if all(0 <= k < n_refs for k in keys):
            offset = 0
        elif kf_count > 0 and all(kf_count <= k < kf_count + n_refs for k in keys) and any(k >= n_refs for k in keys):
            offset = kf_count
        else:
            raise ValueError(
                f"MiniMax-H3 audio_keep_masks keys {sorted(keys)} out of bounds for "
                f"{n_refs} refs (keyframes={kf_count})"
            )
        resolved: dict[int, Any] = {}
        for k, val in audio_keep_masks.items():
            ref_idx = int(k) - offset
            if val is None:
                continue
            if ref_idx not in audio_pos_set:
                kind = refs_list[ref_idx].get("kind") if isinstance(refs_list[ref_idx], Mapping) else None
                raise ValueError(
                    f"MiniMax-H3 audio_keep_masks[{k}] cannot target non-audio ref (kind={kind!r})"
                )
            resolved[ref_idx] = val
        return resolved

    if isinstance(audio_keep_masks, Sequence) and not isinstance(audio_keep_masks, str | bytes | bytearray):
        len_seq = len(audio_keep_masks)
        n_aud = len(audio_positions)
        if len_seq == 0:
            if n_refs == 0 or n_aud == 0:
                return {}
            raise ValueError(
                f"MiniMax-H3 audio_keep_masks sequence is empty but refs contain {n_aud} audio entries"
            )
        resolved = {}
        if len_seq == n_refs:
            for i, val in enumerate(audio_keep_masks):
                if val is None:
                    continue
                if i not in audio_pos_set:
                    kind = refs_list[i].get("kind") if isinstance(refs_list[i], Mapping) else None
                    raise ValueError(
                        f"MiniMax-H3 audio_keep_masks[{i}] must be None for non-audio ref (kind={kind!r})"
                    )
                resolved[i] = val
            return resolved
        if len_seq == n_aud and n_aud > 0:
            for slot_pos, ref_i in enumerate(audio_positions):
                val = audio_keep_masks[slot_pos]
                if val is not None:
                    resolved[ref_i] = val
            return resolved
        raise ValueError(
            f"MiniMax-H3 audio_keep_masks sequence length ({len_seq}) must match len(refs) ({n_refs}) "
            f"or audio ref count ({n_aud})"
        )

    raise ValueError(
        f"MiniMax-H3 audio_keep_masks must be a Mapping, Sequence, or None, got {type(audio_keep_masks).__name__}"
    )


def _normalize_single_audio_keep_mask(
    entry: Mapping[str, Any],
    extra_mask: Any,
    *,
    orig_frames: int,
    cond_index: int,
    aud_cfg: AudioSelectConfig | None,
    stereo: int,
) -> str | None:
    """Validate and canonicalize explicit audio keep mask inputs for a 4D audio ref."""
    raw_b64 = entry.get("audio_keep_mask_b64")
    raw_mask = entry.get("audio_keep_mask")
    sources = [m for m in (raw_b64, raw_mask, extra_mask) if m is not None]
    if not sources:
        return None
    max_audio_t = MAX_COND_KEEP_TOKENS // max(1, stereo)
    if orig_frames > max_audio_t:
        raise ValueError(
            f"MiniMax-H3 audio_latent Ta={orig_frames} exceeds maximum {max_audio_t} for audio_keep_mask"
        )
    provider = CustomAudioMaskProvider()
    eff_aud_cfg = aud_cfg if aud_cfg is not None else AudioSelectConfig()
    packed_vals = [
        provider.compute_entry(
            src,
            cond_index=cond_index,
            orig_frames=orig_frames,
            config=eff_aud_cfg,
        ).audio_keep_mask_b64
        for src in sources
    ]
    first = packed_vals[0]
    if any(p != first for p in packed_vals[1:]):
        raise ValueError(
            f"MiniMax-H3 conflicting audio keep mask specifications on condition index {cond_index}"
        )
    return first


@register_model(
    arch="minimax_h3",
    pipeline_classes=("MiniMaxH3ModularPipeline", "MiniMaxH3Pipeline"),
    transformer_classes=("MiniMaxH3Transformer3DModel",),
    engine_arch="minimax_h3",
    supports_vae_path=True,
    supports_refs_speedup=True,
)
class QuantFuncMiniMaxH3Transformer3DModel(QuantFuncBaseTransformer):
    """Drop-in MiniMax-H3 joint AV transformer with packed-row stripping, sign inversion, and av_conds."""

    model_arch: str = "minimax_h3"
    _supports_condition_select: bool = True
    _supports_stage_split_odd_world: bool = True
    _refs_speedup_adaptive_schedule: bool = True
    _ENGINE_HAS_DEFAULT_REFINE: bool = True

    def __init__(
        self,
        *,
        data_direction: bool = True,
        av_sigma_shift_video: float | None = None,
        av_sigma_shift_audio: float | None = None,
        audio_enhance: bool = False,
        audio_cond_noise_aug: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._data_direction: bool = bool(data_direction)
        self._av_sigma_shift_video: float | None = (
            float(av_sigma_shift_video) if av_sigma_shift_video is not None else None
        )
        self._av_sigma_shift_audio: float | None = (
            float(av_sigma_shift_audio) if av_sigma_shift_audio is not None else None
        )
        self._audio_enhance: bool = False
        self._audio_enhance_warned: bool = False
        self._audio_cond_select_downgrade_warned: bool = False
        self._audio_cond_noise_aug: float = _validate_audio_cond_noise_aug(audio_cond_noise_aug)
        self._av_conditions: dict[str, Any] | None = None
        self._av_cond_branches: list[dict[str, Any] | None] | None = None
        self._av_branch_has_audio: list[bool] = []
        self._av_seen_audio_split: bool = False
        self._av_cond_version: int = 0
        self._av_cond_device_cache: dict[
            tuple[Any, ...], tuple[list[dict[str, Any]], list[torch.Tensor]]
        ] = {}
        self._session_audio_ref_gating: bool = False
        self._bound_av_session_ref: Any = None
        self._bound_av_template: dict[str, Any] | None = None
        self._bound_av_has_audio: bool = False
        self._bound_av_visual_sig: Any = None
        self._bound_av_full_sig: Any = None
        self._bound_audio_cond_noise_aug: float = 1.0
        self._regen_session_options: dict[str, Any] | None = None
        self._regen_tile_salt: int | None = None

        if audio_enhance:
            self.set_audio_enhance(True)

    # ── Dynamic geometry helpers (zero hardcoded constants) ─────────────────

    def _video_in_channels(self) -> int:
        val = self.config.get("in_channels")
        if val is None:
            val = self.config.get("latents_dim")
        if val is None or int(val) <= 0:
            raise ValueError(f"MiniMax-H3 config missing positive in_channels/latents_dim: {val!r}")
        return int(val)

    def _audio_in_channels(self) -> int:
        val = self.config.get("audio_in_channels")
        if val is None:
            val = self.config.get("audio_latents_dim")
        if val is None and self._preset is not None:
            val = getattr(self._preset, "audio_latent_channels", None)
        if val is None or int(val) <= 0:
            raise ValueError(
                f"MiniMax-H3 config/preset missing positive audio_in_channels/audio_latents_dim: {val!r}"
            )
        return int(val)

    def _audio_stereo_channels(self) -> int:
        val = self.config.get("audio_channels")
        if val is None and self._preset is not None:
            val = getattr(self._preset, "audio_stereo_channels", None)
            if val is None:
                val = getattr(self._preset, "audio_mel_bins", None)
        if val is None or int(val) <= 0:
            raise ValueError(
                f"MiniMax-H3 config/preset missing positive audio_channels/audio_stereo_channels: {val!r}"
            )
        return int(val)

    def _patch_sizes(self) -> tuple[int, int, int]:
        raw = self.config.get("patch_size")
        if not isinstance(raw, list | tuple) or len(raw) != _RANK_3D:
            raise ValueError(f"MiniMax-H3 config patch_size must be [pt, ph, pw], got {raw!r}")
        pt, ph, pw = (int(raw[0]), int(raw[1]), int(raw[2]))
        if pt <= 0 or ph <= 0 or pw <= 0:
            raise ValueError(f"MiniMax-H3 config patch_size dims must be positive, got {(pt, ph, pw)}")
        return pt, ph, pw

    def _text_dim(self) -> int:
        val = self.config.get("text_dim")
        if val is None or int(val) <= 0:
            raise ValueError(f"MiniMax-H3 config missing positive text_dim: {val!r}")
        return int(val)

    def _default_fps(self) -> float:
        fps = getattr(self._preset, "default_fps", None) if self._preset is not None else None
        if fps is None:
            fps = self.config.get("default_fps")
        if fps is None or float(fps) <= 0.0:
            raise ValueError(f"MiniMax-H3 preset/config missing positive default_fps: {fps!r}")
        return float(fps)

    def _frame_grid(self) -> dict[str, int]:
        fg = getattr(self._preset, "frame_grid", None) if self._preset is not None else None
        if fg is None:
            fg = self.config.get("frame_grid")
        if not isinstance(fg, Mapping):
            raise ValueError(f"MiniMax-H3 preset/config missing frame_grid mapping: {fg!r}")
        required = ("base_frames", "frame_stride", "base_latent_t", "latent_t_stride")
        parsed: dict[str, int] = {}
        for k in required:
            v = fg.get(k)
            if v is None or isinstance(v, bool) or int(v) <= 0:
                raise ValueError(f"MiniMax-H3 frame_grid missing positive '{k}': {fg!r}")
            parsed[k] = int(v)
        return parsed

    def _frames_from_latent_t(self, latent_t: int) -> int:
        fg = self._frame_grid()
        base_f = fg["base_frames"]
        stride_f = fg["frame_stride"]
        base_t = fg["base_latent_t"]
        stride_t = fg["latent_t_stride"]
        if latent_t < base_t or (latent_t - base_t) % stride_t != 0:
            raise ValueError(
                f"MiniMax-H3 latent_t={latent_t} does not lie on frame_grid "
                f"(base_latent_t={base_t}, latent_t_stride={stride_t})"
            )
        steps = (latent_t - base_t) // stride_t
        return base_f + steps * stride_f

    def _latent_t_from_frames(self, num_frames: int) -> int:
        fg = self._frame_grid()
        base_f = fg["base_frames"]
        stride_f = fg["frame_stride"]
        base_t = fg["base_latent_t"]
        stride_t = fg["latent_t_stride"]
        if num_frames < base_f or (num_frames - base_f) % stride_f != 0:
            raise ValueError(
                f"MiniMax-H3 num_frames={num_frames} does not lie on frame_grid "
                f"(base_frames={base_f}, frame_stride={stride_f})"
            )
        steps = (num_frames - base_f) // stride_f
        return base_t + steps * stride_t

    def _resolve_sigma_shifts(
        self,
        video_shift_arg: float | None,
        audio_shift_arg: float | None,
    ) -> tuple[float, float]:
        sv = video_shift_arg
        if sv is None:
            sv = self._av_sigma_shift_video
        if sv is None and self._preset is not None:
            sv = getattr(self._preset, "default_video_sigma_shift", None)
        if sv is None:
            sv = self.config.get("default_video_sigma_shift")

        sa = audio_shift_arg
        if sa is None:
            sa = self._av_sigma_shift_audio
        if sa is None and self._preset is not None:
            sa = getattr(self._preset, "default_audio_sigma_shift", None)
        if sa is None:
            sa = self.config.get("default_audio_sigma_shift")

        if sv is None or sa is None:
            raise ValueError(
                f"MiniMax-H3 requires positive av_sigma_shift_video and av_sigma_shift_audio "
                f"(got video={sv!r}, audio={sa!r})"
            )
        if isinstance(sv, bool) or isinstance(sa, bool):
            raise ValueError("MiniMax-H3 av_sigma_shift values must be positive floats, not bool")
        fsv, fsa = float(sv), float(sa)
        if not math.isfinite(fsv) or fsv <= 0.0 or not math.isfinite(fsa) or fsa <= 0.0:
            raise ValueError(
                f"MiniMax-H3 av_sigma_shift_video ({sv!r}) and av_sigma_shift_audio ({sa!r}) "
                f"must both be finite and > 0"
            )
        return fsv, fsa

    # ── Deprecated audio_enhance & clean AV conditions API ──────────────────

    @property
    def audio_enhance(self) -> bool:
        return self._audio_enhance

    @audio_enhance.setter
    def audio_enhance(self, enabled: bool) -> None:
        self.set_audio_enhance(enabled)

    def set_audio_enhance(self, enabled: bool) -> None:
        """Deprecated compatibility switch: warns once when True and NEVER enters options_json."""
        self._audio_enhance = bool(enabled)
        if self._audio_enhance and not self._audio_enhance_warned:
            self._audio_enhance_warned = True
            msg = (
                "MiniMax-H3 audio_enhance is deprecated and ignored by the QuantFunc engine; "
                "it is never forwarded in session options_json."
            )
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            logger.warning(msg)

    def _engine_supports_track6_av(self) -> bool:
        lib = getattr(self._handle, "lib", None) or self._lib
        return callable(getattr(lib, "qf_set_host_oom_reclaim_cb", None))

    def _engine_supports_audio_cond_select(self) -> bool:
        lib = getattr(self._handle, "lib", None) or self._lib
        if lib is None:
            return False
        eff_ver = resolve_effective_engine_version(lib)
        return eff_ver is not None and eff_ver >= MIN_ENGINE_VERSION_FOR_V027_FEATURES

    def _warn_audio_cond_select_downgrade_once(self) -> None:
        if not self._audio_cond_select_downgrade_warned:
            self._audio_cond_select_downgrade_warned = True
            msg = (
                "MiniMax-H3 refs_speedup=True: skipping automatic audio reference pruning because "
                "the loaded QuantFunc PC Engine is older than v0.0.27 (visual refs_speedup remains active)."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
            logger.warning(msg)

    @property
    def audio_cond_noise_aug(self) -> float:
        return self._audio_cond_noise_aug

    @audio_cond_noise_aug.setter
    def audio_cond_noise_aug(self, value: float | torch.Tensor) -> None:
        self.set_audio_cond_noise_aug(value)

    def set_audio_cond_noise_aug(self, value: float | torch.Tensor) -> None:
        """Set reference-audio noise augmentation blending weight in [0.0, 1.0]."""
        self._audio_cond_noise_aug = _validate_audio_cond_noise_aug(value)

    def _temporal_grid_spec(self) -> tuple[int, int | None] | None:
        try:
            fg = self._frame_grid()
            t_scale = self._temporal_scale()
            return (int(t_scale), int(fg["frame_stride"]))
        except Exception:  # noqa: BLE001
            return None

    def _validate_av_condition_spec(
        self,
        keyframes: Sequence[Mapping[str, Any]] | None = None,
        refs: Sequence[Mapping[str, Any]] | None = None,
        text_token_tags: Any = None,
        *,
        text_keep_plan: Mapping[str, Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        audio_keep_masks: Mapping[int, Any] | Sequence[Any] | None = None,
    ) -> dict[str, Any] | None:
        in_ch = self._video_in_channels()
        aud_ch = self._audio_in_channels()
        stereo = self._audio_stereo_channels()
        pt, ph, pw = self._patch_sizes()

        eff_cfg, is_auto = self._resolve_effective_condition_select(condition_select)
        eff_aud_cfg = eff_cfg.audio if (eff_cfg is not None and isinstance(eff_cfg.audio, AudioSelectConfig)) else None

        eff_plan = condition_keep_plan if condition_keep_plan is not None else self._active_condition_keep_plan
        plan_by_idx = {e.cond_index: e for e in eff_plan.entries} if eff_plan is not None else {}
        audio_plan_by_idx = {e.cond_index: e for e in eff_plan.audio_entries} if eff_plan is not None else {}

        kf_list = list(keyframes) if keyframes is not None else []
        refs_list = list(refs) if refs is not None else []
        explicit_audio_masks = _resolve_audio_keep_masks_map(audio_keep_masks, refs_list, len(kf_list))

        total_cond_count = len(kf_list) + len(refs_list)
        for a_idx in audio_plan_by_idx:
            if a_idx >= total_cond_count:
                raise ValueError(
                    f"MiniMax-H3 condition_keep_plan audio entry {a_idx} out of bounds for {total_cond_count} conditions"
                )

        pixel_tasks: list[dict[str, Any]] = []
        pixel_targets: list[tuple[str, int, int]] = []
        audio_tasks: list[dict[str, Any]] = []
        audio_targets: list[int] = []
        vlm_masks: list[Sequence[bool] | None] = []
        temporal_grid = self._temporal_grid_spec()

        validated_kf: list[dict[str, Any]] = []
        flat_idx = 0
        if keyframes is not None:
            for idx, entry in enumerate(kf_list):
                if not isinstance(entry, Mapping):
                    raise ValueError(f"MiniMax-H3 keyframes[{idx}] must be a mapping")
                if (
                    ("audio_keep_mask_b64" in entry and entry["audio_keep_mask_b64"] is not None)
                    or ("audio_keep_mask" in entry and entry["audio_keep_mask"] is not None)
                    or flat_idx in audio_plan_by_idx
                ):
                    raise ValueError(
                        f"MiniMax-H3 keyframes[{idx}] cannot specify audio_keep_mask"
                    )
                lat = entry.get("latent")
                if not torch.is_tensor(lat) or lat.ndim not in (_RANK_4D, _RANK_5D):
                    raise ValueError(
                        f"MiniMax-H3 keyframes[{idx}]['latent'] must be a clean 4D or 5D tensor"
                    )
                if not bool(torch.isfinite(lat).all().item()):
                    raise ValueError(f"MiniMax-H3 keyframes[{idx}]['latent'] must be finite")
                if int(lat.shape[0]) != 1 or int(lat.shape[1]) != in_ch:
                    raise ValueError(
                        f"MiniMax-H3 keyframes[{idx}] latent shape {tuple(lat.shape)} must have B=1, C={in_ch}"
                    )
                if int(lat.shape[-2]) % ph != 0 or int(lat.shape[-1]) % pw != 0:
                    raise ValueError(
                        f"MiniMax-H3 keyframes[{idx}] spatial dims must be divisible by patch ({ph}, {pw})"
                    )
                raw_fidx = entry.get("frame_index", entry.get("resolved_frame_index", 0))
                if isinstance(raw_fidx, bool) or not isinstance(raw_fidx, int):
                    raise ValueError(f"MiniMax-H3 keyframes[{idx}] frame_index must be int, got {raw_fidx!r}")
                lat_t = int(lat.shape[2]) if lat.ndim == _RANK_5D else 1
                if lat_t % pt != 0:
                    raise ValueError(
                        f"MiniMax-H3 keyframes[{idx}] temporal dim {lat_t} must be divisible by patch_size[0]={pt}"
                    )
                orig_grid = (lat_t // pt, int(lat.shape[-2]) // ph, int(lat.shape[-1]) // pw)
                km_b64 = _normalize_single_visual_keep_mask(entry, orig_grid)
                vlm_m: Sequence[bool] | None = None
                if flat_idx in plan_by_idx:
                    ent = plan_by_idx[flat_idx]
                    orig_tok = orig_grid[0] * orig_grid[1] * orig_grid[2]
                    if ent.orig_tokens != orig_tok:
                        raise ValueError(
                            f"MiniMax-H3 condition_keep_plan entry {flat_idx} orig_tokens ({ent.orig_tokens}) != {orig_tok}"
                        )
                    if km_b64 is None:
                        km_b64 = ent.keep_mask_b64
                    vlm_m = ent.vlm_keep_mask
                vis_slot = len(vlm_masks)
                rec_kf: dict[str, Any] = {"latent": lat, "frame_index": 0 if raw_fidx == 0 else -1}
                if km_b64 is not None:
                    rec_kf["keep_mask_b64"] = km_b64
                    vlm_masks.append(vlm_m)
                elif (
                    eff_cfg is not None
                    and eff_cfg.enabled
                    and ("pixels" in entry and entry["pixels"] is not None)
                ):
                    pixel_tasks.append(
                        {
                            "cond_index": flat_idx,
                            "orig_grid": orig_grid,
                            "pixels": entry["pixels"],
                            "is_video": False,
                        }
                    )
                    pixel_targets.append(("kf", len(validated_kf), vis_slot))
                    vlm_masks.append(None)
                else:
                    vlm_masks.append(None)
                validated_kf.append(rec_kf)
                flat_idx += 1

        validated_refs: list[dict[str, Any]] = []
        audio_slot_counter = 0
        if refs is not None:
            for idx, entry in enumerate(refs_list):
                if not isinstance(entry, Mapping):
                    raise ValueError(f"MiniMax-H3 refs[{idx}] must be a mapping")
                kind = entry.get("kind")
                if kind not in _VALID_REF_KINDS:
                    raise ValueError(
                        f"MiniMax-H3 refs[{idx}] kind must be one of {sorted(_VALID_REF_KINDS)}, got {kind!r}"
                    )
                if kind == "audio":
                    if (
                        ("keep_mask_b64" in entry and entry["keep_mask_b64"] is not None)
                        or ("keep_mask" in entry and entry["keep_mask"] is not None)
                        or flat_idx in plan_by_idx
                    ):
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] with kind='audio' cannot specify visual keep_mask_b64 "
                            "(use audio_keep_mask_b64 for audio)"
                        )
                if kind not in ("audio", "video_audio"):
                    if (
                        ("audio_keep_mask_b64" in entry and entry["audio_keep_mask_b64"] is not None)
                        or ("audio_keep_mask" in entry and entry["audio_keep_mask"] is not None)
                        or flat_idx in audio_plan_by_idx
                    ):
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] with kind={kind!r} cannot specify audio_keep_mask"
                        )
                item: dict[str, Any] = {"kind": str(kind)}
                if kind in ("image", "video", "video_audio"):
                    lat = entry.get("latent")
                    if not torch.is_tensor(lat) or lat.ndim not in (_RANK_4D, _RANK_5D):
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] ({kind}) requires a clean 4D or 5D 'latent' tensor"
                        )
                    if not bool(torch.isfinite(lat).all().item()):
                        raise ValueError(f"MiniMax-H3 refs[{idx}] latent must be finite")
                    if int(lat.shape[0]) != 1 or int(lat.shape[1]) != in_ch:
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] latent shape {tuple(lat.shape)} must have B=1, C={in_ch}"
                        )
                    if kind == "image" and lat.ndim == _RANK_5D and int(lat.shape[2]) != 1:
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] image latent must have T=1, got T={int(lat.shape[2])}"
                        )
                    if int(lat.shape[-2]) <= 0 or int(lat.shape[-1]) <= 0:
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] spatial dims must be positive, got {tuple(lat.shape[-2:])}"
                        )
                    lat_t = int(lat.shape[2]) if lat.ndim == _RANK_5D else 1
                    if lat_t % pt != 0:
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] temporal dim {lat_t} must be divisible by patch_size[0]={pt}"
                        )
                    item["latent"] = lat
                    orig_grid = (
                        lat_t // pt,
                        (int(lat.shape[-2]) + ph - 1) // ph,
                        (int(lat.shape[-1]) + pw - 1) // pw,
                    )
                    km_b64 = _normalize_single_visual_keep_mask(entry, orig_grid)
                    vlm_m_ref: Sequence[bool] | None = None
                    if flat_idx in plan_by_idx:
                        ent = plan_by_idx[flat_idx]
                        orig_tok = orig_grid[0] * orig_grid[1] * orig_grid[2]
                        if ent.orig_tokens != orig_tok:
                            raise ValueError(
                                f"MiniMax-H3 condition_keep_plan entry {flat_idx} orig_tokens ({ent.orig_tokens}) != {orig_tok}"
                            )
                        if km_b64 is None:
                            km_b64 = ent.keep_mask_b64
                        vlm_m_ref = ent.vlm_keep_mask
                    vis_slot = len(vlm_masks)
                    if km_b64 is not None:
                        item["keep_mask_b64"] = km_b64
                        vlm_masks.append(vlm_m_ref)
                    elif eff_cfg is not None and eff_cfg.enabled:
                        has_px = "pixels" in entry and entry["pixels"] is not None
                        is_custom = eff_cfg.provider == "custom_mask" and eff_cfg.custom_masks is not None
                        if has_px or is_custom:
                            is_vid = kind in ("video", "video_audio")
                            task: dict[str, Any] = {
                                "cond_index": flat_idx,
                                "orig_grid": orig_grid,
                                "is_video": is_vid,
                            }
                            if has_px:
                                task["pixels"] = entry["pixels"]
                            if is_vid and temporal_grid is not None:
                                task["temporal_grid"] = temporal_grid
                            pixel_tasks.append(task)
                            pixel_targets.append(("ref", len(validated_refs), vis_slot))
                        vlm_masks.append(None)
                    else:
                        vlm_masks.append(None)
                if kind in ("audio", "video_audio"):
                    alat = entry.get("audio_latent")
                    if not torch.is_tensor(alat) or alat.ndim not in (_RANK_3D, _RANK_4D):
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] ({kind}) requires a clean 3D or 4D 'audio_latent' tensor"
                        )
                    if not bool(torch.isfinite(alat).all().item()):
                        raise ValueError(f"MiniMax-H3 refs[{idx}] audio_latent must be finite")
                    if alat.ndim == _RANK_4D:
                        if (
                            int(alat.shape[0]) != 1
                            or int(alat.shape[1]) != aud_ch
                            or int(alat.shape[2]) != stereo
                            or int(alat.shape[3]) <= 0
                        ):
                            raise ValueError(
                                f"MiniMax-H3 refs[{idx}] 4D audio_latent must be [1, {aud_ch}, {stereo}, Ta>0], "
                                f"got {tuple(alat.shape)}"
                            )
                    elif int(alat.shape[0]) != 1 or int(alat.shape[2]) != aud_ch or int(alat.shape[1]) <= 0:
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] 3D audio_latent must be [1, Na>0, {aud_ch}], "
                            f"got {tuple(alat.shape)}"
                        )
                    item["audio_latent"] = alat

                    cur_audio_slot = audio_slot_counter
                    audio_slot_counter += 1
                    extra_amask = explicit_audio_masks.get(idx)
                    has_explicit_amask = (
                        ("audio_keep_mask_b64" in entry and entry["audio_keep_mask_b64"] is not None)
                        or ("audio_keep_mask" in entry and entry["audio_keep_mask"] is not None)
                        or extra_amask is not None
                        or flat_idx in audio_plan_by_idx
                    )
                    if has_explicit_amask and alat.ndim != _RANK_4D:
                        raise ValueError(
                            f"MiniMax-H3 refs[{idx}] audio_keep_mask requires 4D audio_latent "
                            f"[1, {aud_ch}, {stereo}, Ta], got {alat.ndim}D"
                        )
                    if alat.ndim == _RANK_4D:
                        ta = int(alat.shape[3])
                        akm_b64 = _normalize_single_audio_keep_mask(
                            entry,
                            extra_amask,
                            orig_frames=ta,
                            cond_index=flat_idx,
                            aud_cfg=eff_aud_cfg,
                            stereo=stereo,
                        )
                        if flat_idx in audio_plan_by_idx:
                            aent = audio_plan_by_idx[flat_idx]
                            if aent.orig_frames != ta:
                                raise ValueError(
                                    f"MiniMax-H3 condition_keep_plan audio entry {flat_idx} "
                                    f"orig_frames ({aent.orig_frames}) != {ta}"
                                )
                            if akm_b64 is None:
                                akm_b64 = aent.audio_keep_mask_b64
                            elif akm_b64 != aent.audio_keep_mask_b64:
                                raise ValueError(
                                    f"MiniMax-H3 conflicting explicit audio_keep_mask and condition_keep_plan at index {flat_idx}"
                                )
                        if akm_b64 is not None:
                            item["audio_keep_mask_b64"] = akm_b64
                        elif (
                            eff_cfg is not None
                            and eff_cfg.enabled
                            and eff_aud_cfg is not None
                            and eff_aud_cfg.enabled
                        ):
                            wf, sr = _extract_audio_waveform_and_sr(entry)
                            has_wf = wf is not None and sr is not None
                            is_custom_aud = (
                                eff_cfg.provider == "custom_mask" and eff_aud_cfg.custom_masks is not None
                            )
                            if has_wf or is_custom_aud:
                                a_task: dict[str, Any] = {
                                    "cond_index": flat_idx,
                                    "orig_frames": ta,
                                    "audio_slot": cur_audio_slot,
                                }
                                if has_wf:
                                    a_task["waveform"] = wf
                                    a_task["sample_rate"] = sr
                                audio_tasks.append(a_task)
                                audio_targets.append(len(validated_refs))
                validated_refs.append(item)
                flat_idx += 1

        if pixel_tasks and eff_cfg is not None and eff_cfg.enabled:
            computed_plan = compute_condition_masks_parallel(pixel_tasks, config=eff_cfg)
            guarded_plan = self._apply_auto_bind_plan_guards(computed_plan, is_auto=is_auto)
            if guarded_plan is not None:
                for (kind_tag, pos, vis_slot), ent in zip(pixel_targets, guarded_plan.entries, strict=True):
                    target_rec = validated_kf[pos] if kind_tag == "kf" else validated_refs[pos]
                    target_rec["keep_mask_b64"] = ent.keep_mask_b64
                    if is_auto:
                        target_rec["_auto_keep_mask"] = True
                    vlm_masks[vis_slot] = ent.vlm_keep_mask

        if (
            audio_tasks
            and eff_cfg is not None
            and eff_cfg.enabled
            and eff_aud_cfg is not None
            and eff_aud_cfg.enabled
        ):
            if is_auto and not self._engine_supports_audio_cond_select():
                self._warn_audio_cond_select_downgrade_once()
            else:
                computed_audio = compute_audio_condition_masks_parallel(audio_tasks, config=eff_cfg)
                for pos, aent in zip(audio_targets, computed_audio, strict=True):
                    target_rec = validated_refs[pos]
                    target_rec["audio_keep_mask_b64"] = aent.audio_keep_mask_b64
                    if is_auto:
                        target_rec["_auto_audio_keep_mask"] = True

        vision_ranges = _derive_text_vision_row_ranges(text_token_tags)

        eff_tkp: dict[str, Any] | None = None
        vlm_explicitly_disabled = eff_cfg is not None and (not eff_cfg.enabled or not eff_cfg.select_vlm_vision)
        if text_keep_plan is not None:
            eff_tkp = _validate_text_keep_plan_wire(text_keep_plan)
        elif eff_plan is not None and eff_plan.text_keep_plan_wire_dict() is not None:
            eff_tkp = eff_plan.text_keep_plan_wire_dict()
        elif not vlm_explicitly_disabled and any(m is not None for m in vlm_masks):
            eff_tkp = _build_vlm_text_keep_plan(text_token_tags, vision_ranges, vlm_masks)

        has_any_mask = (
            any("keep_mask_b64" in e for e in validated_kf)
            or any("keep_mask_b64" in e or "audio_keep_mask_b64" in e for e in validated_refs)
            or eff_tkp is not None
        )
        eff_schedule: dict[str, Any] | None = None
        if has_any_mask:
            if eff_plan is not None:
                eff_schedule = eff_plan.schedule.to_wire_dict()
            elif is_auto:
                eff_schedule = None
            elif eff_cfg is not None and eff_cfg.enabled:
                eff_schedule = eff_cfg.resolved_schedule.to_wire_dict()
            else:
                eff_schedule = {"mode": "static", "dense_tail_steps": 0}

        if not validated_kf and not validated_refs and not vision_ranges and eff_tkp is None:
            return None
        spec_out: dict[str, Any] = {
            "keyframes": validated_kf,
            "refs": validated_refs,
            "text_vision_row_ranges": vision_ranges,
        }
        if eff_tkp is not None:
            spec_out["text_keep_plan"] = eff_tkp
        if eff_schedule is not None:
            spec_out["cond_select_schedule"] = eff_schedule
        return spec_out

    def _validate_av_condition_mapping(
        self,
        raw: Mapping[str, Any] | None,
        *,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, float | None]:
        if raw is None:
            return None, None
        if not isinstance(raw, Mapping):
            raise ValueError(f"MiniMax-H3 av_conditions entry must be a mapping or None, got {type(raw).__name__}")
        raw_aug = raw.get("audio_cond_noise_aug")
        aug = _validate_audio_cond_noise_aug(raw_aug) if raw_aug is not None else None
        eff_cs = condition_select if condition_select is not None else raw.get("condition_select")
        spec = self._validate_av_condition_spec(
            keyframes=raw.get("keyframes"),
            refs=raw.get("refs"),
            text_token_tags=raw.get("text_token_tags"),
            text_keep_plan=raw.get("text_keep_plan"),
            condition_keep_plan=raw.get("condition_keep_plan"),
            condition_select=eff_cs,
            audio_keep_masks=raw.get("audio_keep_masks"),
        )
        return spec, aug

    def _freeze_av_branch_specs(
        self,
        branches: Sequence[Mapping[str, Any] | None],
        *,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any] | None], list[bool], bool, float | None]:
        if not branches:
            raise ValueError("MiniMax-H3 av_conditions branch list must be non-empty")
        validated_specs: list[dict[str, Any] | None] = []
        branch_augs: list[float | None] = []
        branch_has_aud: list[bool] = []
        frozen_template: dict[str, Any] | None = None
        prev_vis_sig: Any = None
        frozen_has_aud = False
        frozen_full_sig: Any = None
        seen_audio_split = False

        for entry in branches:
            spec, aug = self._validate_av_condition_mapping(entry, condition_select=condition_select)
            validated_specs.append(spec)
            branch_augs.append(aug)
            vis_sig, full_sig, has_aud = _av_condition_sigs(spec)
            branch_has_aud.append(has_aud)
            if prev_vis_sig is None:
                frozen_template = spec
                frozen_has_aud = has_aud
                prev_vis_sig = vis_sig
                frozen_full_sig = full_sig
            else:
                if vis_sig != prev_vis_sig:
                    raise ValueError(
                        "MiniMax-H3 cond branches carry mismatched visual av_conds - "
                        "av_conds bind session-wide."
                    )
                if has_aud:
                    if not frozen_has_aud:
                        frozen_template = spec
                        frozen_has_aud = True
                        frozen_full_sig = full_sig
                        seen_audio_split = True
                    elif full_sig != frozen_full_sig:
                        raise ValueError(
                            "MiniMax-H3 cond branches carry mismatched audio av_conds - "
                            "av_conds bind session-wide."
                        )
                elif frozen_has_aud:
                    seen_audio_split = True

        non_none_augs = [a for a in branch_augs if a is not None]
        if non_none_augs and any(a != non_none_augs[0] for a in non_none_augs[1:]):
            raise ValueError(
                f"MiniMax-H3 audio_cond_noise_aug differs across cond branches "
                f"({non_none_augs[0]!r} vs {non_none_augs[1:]!r}) - audio_cond_noise_aug binds session-wide."
            )
        branch_aug = non_none_augs[0] if non_none_augs else None
        return frozen_template, validated_specs, branch_has_aud, seen_audio_split, branch_aug

    def set_av_conditions(
        self,
        keyframes: Sequence[Mapping[str, Any]] | None = None,
        refs: Sequence[Mapping[str, Any]] | None = None,
        text_token_tags: Any = None,
        *,
        audio_cond_noise_aug: float | torch.Tensor | None = None,
        text_keep_plan: Mapping[str, Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        audio_keep_masks: Mapping[int, Any] | Sequence[Any] | None = None,
    ) -> None:
        """Bind clean (un-noised) visual/audio conditions and optional condition selection plans."""
        if audio_cond_noise_aug is not None:
            self._audio_cond_noise_aug = _validate_audio_cond_noise_aug(audio_cond_noise_aug)
        spec = self._validate_av_condition_spec(
            keyframes=keyframes,
            refs=refs,
            text_token_tags=text_token_tags,
            text_keep_plan=text_keep_plan,
            condition_keep_plan=condition_keep_plan,
            condition_select=condition_select,
            audio_keep_masks=audio_keep_masks,
        )
        self._av_cond_version += 1
        self._av_cond_device_cache.clear()
        self._av_cond_branches = None
        self._av_branch_has_audio = []
        self._av_seen_audio_split = False
        self._av_conditions = spec

    def set_av_condition_branches(
        self,
        branches: Sequence[Mapping[str, Any] | None],
    ) -> None:
        """Bind per-CFG-branch AV condition mappings, freezing canonical audio superset template."""
        frozen_template, validated_specs, branch_has_aud, seen_audio_split, branch_aug = (
            self._freeze_av_branch_specs(branches)
        )
        if branch_aug is not None:
            self._audio_cond_noise_aug = branch_aug
        self._av_cond_version += 1
        self._av_cond_device_cache.clear()
        self._av_conditions = frozen_template
        self._av_cond_branches = validated_specs
        self._av_branch_has_audio = branch_has_aud
        self._av_seen_audio_split = seen_audio_split

    def clear_av_conditions(self) -> None:
        """Remove bound AV conditions and reset audio_cond_noise_aug for subsequent sessions."""
        self._av_conditions = None
        self._av_cond_branches = None
        self._av_branch_has_audio = []
        self._av_seen_audio_split = False
        self._audio_cond_noise_aug = 1.0
        self._av_cond_version += 1
        self._av_cond_device_cache.clear()

    def create_rank_pinned_view(self, rank: int) -> QuantFuncMiniMaxH3Transformer3DModel:
        """Create a lightweight thread-local view pinned to ``rank`` sharing native weights."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ValueError(f"rank must be a non-negative integer, got {rank!r}")
        par = self.parallel_config
        if par is not None and par.devices:
            if rank >= len(par.devices):
                raise ValueError(f"rank {rank} out of range for parallel devices {par.devices}")
            eff_dev_id = int(par.devices[rank])
        else:
            if rank != 0:
                raise ValueError(f"Single-GPU handle only supports rank 0, got rank={rank}")
            eff_dev_id = int(self._device_id)
        if self._handle is None:
            raise RuntimeError("Cannot create rank-pinned view on a closed MiniMax-H3 transformer")

        from quantfunc.core.session import AutoSessionTracker, _make_weak_method_callback  # noqa: PLC0415

        view = object.__new__(type(self))
        torch.nn.Module.__init__(view)
        skip_keys = {
            "_parameters",
            "_buffers",
            "_modules",
            "_backward_hooks",
            "_backward_pre_hooks",
            "_forward_hooks",
            "_forward_hooks_with_kwargs",
            "_forward_hooks_always_called",
            "_forward_pre_hooks",
            "_forward_pre_hooks_with_kwargs",
            "_state_dict_hooks",
            "_state_dict_pre_hooks",
            "_load_state_dict_pre_hooks",
            "_load_state_dict_post_hooks",
            "_non_persistent_buffers_set",
            "_is_full_backward_hook",
            "training",
            "_instance_lock",
            "_session_cond",
            "_active_session_owner_tid",
            "_in_session_op_depth",
        }
        for k, v in self.__dict__.items():
            if k not in skip_keys:
                setattr(view, k, v)
        view._init_instance_locking()
        view.training = self.training
        eff_dtype = self._qf_device_anchor.dtype if hasattr(self, "_qf_device_anchor") else torch.bfloat16
        parent_anchor_dev = (
            self._qf_device_anchor.device if hasattr(self, "_qf_device_anchor") else torch.device("cpu")
        )
        target_cuda = torch.device(f"cuda:{eff_dev_id}")
        if (
            parent_anchor_dev.type == "cuda"
            and torch.cuda.is_available()
            and 0 <= eff_dev_id < torch.cuda.device_count()
        ):
            anchor_dev = target_cuda
        else:
            anchor_dev = parent_anchor_dev
        view._qf_device_anchor = torch.nn.Parameter(
            torch.empty(0, dtype=eff_dtype, device=anchor_dev),
            requires_grad=False,
        )
        view._cuda_target_device = target_cuda
        view._device_id = eff_dev_id
        view._parallel_rank_pin = int(rank)
        view._handle = self._handle.fork_rank_view(rank, device_id=eff_dev_id)
        view._session_ctx_keepalive = {}
        view._active_cfg_context_pairs = {}
        view._active_cfg_biases = {}
        view._session_tracker = AutoSessionTracker(
            view._handle,
            default_steps=view._default_steps,
            on_session_reset=_make_weak_method_callback(view._clear_session_bind_caches),
        )
        view._scratch = {}
        view._step_ref_select_cache = None
        view._closed = False
        view._av_conditions = None
        view._av_cond_branches = None
        view._av_branch_has_audio = []
        view._av_seen_audio_split = False
        view._av_cond_version = 0
        view._av_cond_device_cache = {}
        view._bound_av_session_ref = None
        view._bound_av_template = None
        view._bound_av_has_audio = False
        view._bound_av_visual_sig = None
        view._bound_av_full_sig = None
        view._bound_audio_cond_noise_aug = float(self._audio_cond_noise_aug)
        raw_regen_opts = getattr(self, "_regen_session_options", None)
        view._regen_session_options = (
            copy.deepcopy(raw_regen_opts) if raw_regen_opts is not None else None
        )
        view._regen_tile_salt = getattr(self, "_regen_tile_salt", None)
        return view

    def _set_regen_session_options(self, options: Mapping[str, Any] | None) -> None:
        """Bind internal Open-H3-Regenerate session options merged into step session options."""
        self._regen_session_options = copy.deepcopy(dict(options)) if options is not None else None

    def _set_regen_tile_salt(self, tile_idx: int | None) -> None:
        """Bind optional per-tile salt mixed into cfg_context_key identity for MultiDiffusion isolation."""
        self._regen_tile_salt = None if tile_idx is None else int(tile_idx)

    def _salted_ctx_fp(self, encoder_input: Any, idx: int) -> Any:
        fp = self._context_fingerprint(encoder_input, idx)
        tile_salt = getattr(self, "_regen_tile_salt", None)
        return (fp, tile_salt) if tile_salt is not None else fp

    def _validate_text_context(self, encoder_hidden_states: Any, batch: int) -> torch.Tensor:
        text_dim = self._text_dim()
        if (
            not torch.is_tensor(encoder_hidden_states)
            or encoder_hidden_states.ndim != _RANK_3D
            or int(encoder_hidden_states.shape[0]) != batch
            or int(encoder_hidden_states.shape[1]) <= 0
            or int(encoder_hidden_states.shape[2]) != text_dim
        ):
            raise ValueError(
                f"MiniMax-H3 encoder_hidden_states shape {tuple(getattr(encoder_hidden_states, 'shape', ()))}"
                f" must be [{batch}, S_txt>0, {text_dim}]"
            )
        return encoder_hidden_states

    def _make_after_h3_session_begin(
        self,
        *,
        supports_track6: bool,
        template_cond: dict[str, Any] | None,
        tmpl_has_aud: bool,
        tmpl_vis_sig: Any,
        tmpl_full_sig: Any,
        eff_aug: float,
    ) -> Any:
        def _after_begin() -> None:
            self._session_audio_ref_gating = bool(supports_track6)
            self._bound_av_session_ref = getattr(self._handle, "current_session", None)
            self._bound_av_template = template_cond
            self._bound_av_has_audio = tmpl_has_aud
            self._bound_av_visual_sig = tmpl_vis_sig
            self._bound_av_full_sig = tmpl_full_sig
            self._bound_audio_cond_noise_aug = eff_aug

        return _after_begin

    def _build_h3_session_opts(
        self,
        *,
        item_batch: int,
        single_cond_group: bool,
        eff_frames: int,
        eff_fps: float,
        shift_v: float,
        shift_a: float,
        has_audio: bool,
        aud_ch: int,
        stereo: int,
        audio_t: int,
        supports_track6: bool,
        eff_aug: float,
        cond_list: list[dict[str, Any]],
        vision_ranges: list[list[int]],
        spec_tkp: Mapping[str, Any] | None,
        spec_cps: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        opts = self._build_base_session_options(
            has_refs=False,
            batch=item_batch,
            single_cond_group=single_cond_group,
        )
        opts["num_frames"] = int(eff_frames)
        opts["fps"] = float(eff_fps)
        opts["av_sigma_shift_video"] = float(shift_v)
        opts["av_sigma_shift_audio"] = float(shift_a)
        if has_audio:
            opts["audio_dims"] = [int(item_batch), int(aud_ch), int(stereo), int(audio_t)]
        if supports_track6:
            opts["audio_ref_step_gating"] = True
        if eff_aug != 1.0:
            opts["audio_cond_noise_aug"] = eff_aug
        if cond_list:
            opts["av_conds"] = [dict(rec) for rec in cond_list]
        if vision_ranges:
            opts["text_vision_row_ranges"] = [list(r) for r in vision_ranges]
        if spec_tkp is not None:
            opts["text_keep_plan"] = dict(spec_tkp)
        if spec_cps is not None:
            opts["cond_select_schedule"] = dict(spec_cps)
        raw_regen_opts = getattr(self, "_regen_session_options", None)
        if raw_regen_opts:
            for rk, rv in raw_regen_opts.items():
                opts[rk] = copy.deepcopy(rv)
        return opts

    def _resolve_h3_cond_and_geom(
        self,
        *,
        dev: torch.device,
        t_lat: int,
        lat_h: int,
        lat_w: int,
        audio_t: int,
        shift_v: float,
        shift_a: float,
        eff_fps: float,
        eff_aug: float,
        template_cond: dict[str, Any] | None,
        spec_is_bound: bool,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], list[list[int]], Mapping[str, Any] | None, Mapping[str, Any] | None, tuple[Any, ...]]:
        fwd_cfg, fwd_is_auto = self._resolve_effective_condition_select(condition_select)
        include_auto_masks = bool(fwd_cfg is not None and fwd_cfg.enabled and fwd_is_auto)
        include_auto_audio_masks = include_auto_masks and self._engine_supports_audio_cond_select()
        if include_auto_masks and not include_auto_audio_masks:
            chk_spec = self._av_conditions if spec_is_bound else template_cond
            if chk_spec and any(bool(e.get("_auto_audio_keep_mask", False)) for e in chk_spec.get("refs", ())):
                self._warn_audio_cond_select_downgrade_once()
        if spec_is_bound:
            cond_list, vision_ranges = self._serialize_av_conditions(
                dev,
                include_auto_masks=include_auto_masks,
                include_auto_audio_masks=include_auto_audio_masks,
            )
            eff_spec_meta = self._av_conditions or {}
        else:
            cond_list, vision_ranges = self._serialize_av_conditions(
                dev,
                template_cond,
                include_auto_masks=include_auto_masks,
                include_auto_audio_masks=include_auto_audio_masks,
            )
            eff_spec_meta = template_cond or {}
        spec_tkp = eff_spec_meta.get("text_keep_plan")
        spec_cps = eff_spec_meta.get("cond_select_schedule")
        if spec_tkp is None and self._active_condition_keep_plan is not None:
            spec_tkp = self._active_condition_keep_plan.text_keep_plan_wire_dict()
        has_wire_select = (
            any("keep_mask_b64" in c or "audio_keep_mask_b64" in c for c in cond_list)
            or spec_tkp is not None
        )
        if has_wire_select:
            if condition_select is not None and fwd_cfg is not None and fwd_cfg.enabled:
                spec_cps = self._active_cond_select_schedule_wire(condition_select=condition_select)
            elif spec_cps is None:
                spec_cps = self._active_cond_select_schedule_wire(condition_select=condition_select) or {
                    "mode": "static",
                    "dense_tail_steps": 0,
                }
        else:
            spec_cps = None
        cond_sig = (
            tuple(
                (
                    c.get("kind"),
                    c.get("frame_index"),
                    c.get("latent_ptr"),
                    c.get("audio_latent_ptr"),
                    c.get("keep_mask_b64"),
                    c.get("audio_keep_mask_b64"),
                )
                for c in cond_list
            ),
            tuple(tuple(r) for r in vision_ranges),
            (
                (spec_tkp["orig_len"], spec_tkp["keep_mask_b64"], bool(spec_tkp.get("already_compacted", False)))
                if spec_tkp is not None
                else None
            ),
            (spec_cps["mode"], int(spec_cps.get("dense_tail_steps", 0))) if spec_cps is not None else None,
        )
        geom_key = (
            t_lat,
            lat_h,
            lat_w,
            audio_t,
            shift_v,
            shift_a,
            eff_fps,
            bool(template_cond),
            cond_sig,
            eff_aug,
        )
        return cond_list, vision_ranges, spec_tkp, spec_cps, geom_key

    def _is_h3_cfg_parallel_eligible(
        self,
        *,
        batch: int,
        audio_split_detected: bool,
        per_batch_has_audio: Sequence[bool],
        engine_sigmas: Sequence[float],
    ) -> bool:
        if (
            batch != 2
            or not self.supports_cfg_parallel()
            or self._parallel_rank_pin is not None
            or audio_split_detected
            or per_batch_has_audio[0] != per_batch_has_audio[1]
            or engine_sigmas[0] != engine_sigmas[1]
        ):
            return False
        if self._av_cond_branches is not None and len(self._av_cond_branches) == batch:
            if _av_condition_sigs(self._av_cond_branches[0]) != _av_condition_sigs(self._av_cond_branches[1]):
                return False
        return True

    @staticmethod
    def _has_symmetric_h3_legacy_context(
        ctx_in: torch.Tensor,
        raw_attn_mask: Any,
        batch: int,
    ) -> bool:
        if isinstance(raw_attn_mask, torch.Tensor) and raw_attn_mask.ndim >= 2 and int(raw_attn_mask.shape[0]) == batch:
            if not torch.equal(raw_attn_mask[0].ne(0), raw_attn_mask[1].ne(0)):
                return False
        elif ctx_in.device.type == "cpu":
            active0 = int(ctx_in[0].ne(0).any(dim=-1).sum().item())
            active1 = int(ctx_in[1].ne(0).any(dim=-1).sum().item())
            if active0 != active1:
                return False
        return True

    def _begin_regen_session(
        self,
        *,
        tile_latent: torch.Tensor,
        audio_latent: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        sigma0: float,
        num_frames: int | None = None,
        fps: float | None = None,
        av_sigma_shift_video: float | None = None,
        av_sigma_shift_audio: float | None = None,
        attention_mask: Any = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    ) -> None:
        """Pre-open one exact H3 session so callers can apply per-tile set_roi after session_begin."""
        if self._handle is None:
            raise RuntimeError("Cannot begin MiniMax-H3 session on a closed transformer")
        batch = int(tile_latent.shape[0])
        self._validate_text_context(encoder_hidden_states, batch)
        shift_v, shift_a = self._resolve_sigma_shifts(av_sigma_shift_video, av_sigma_shift_audio)
        dev = self._resolve_forward_device(tile_latent)
        vid_gen, _, _, t_lat, lat_h, lat_w, eff_frames, spatial_scale = self._resolve_video_geometry(
            tile_latent,
            cond_prefix_len=None,
            num_frames=num_frames,
            height=None,
            width=None,
            timestep_indices=None,
            video_indices=None,
        )
        aud_gen, _, _, audio_t = self._resolve_audio_geometry(
            audio_latent,
            batch=batch,
            audio_cond_prefix_len=None,
            audio_indices=None,
            timestep_indices=None,
        )
        eff_fps = self._default_fps() if fps is None else float(fps)
        act_dtype = (
            self.dtype
            if self.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else tile_latent.dtype
        )
        vid_in = (
            vid_gen
            if (vid_gen.dtype == act_dtype and vid_gen.device == dev)
            else vid_gen.to(device=dev, dtype=act_dtype)
        )
        ctx_in = (
            encoder_hidden_states
            if (encoder_hidden_states.dtype == act_dtype and encoder_hidden_states.device == dev)
            else encoder_hidden_states.to(device=dev, dtype=act_dtype)
        )
        supports_track6 = self._engine_supports_track6_av()
        eff_aug = float(self._audio_cond_noise_aug)
        if eff_aug != 1.0 and not supports_track6:
            raise UnsupportedError(
                f"MiniMax-H3 audio_cond_noise_aug={eff_aug!r} (!= 1.0) is not supported by this "
                "engine version; update QuantFunc PC Engine."
            )
        template_cond = self._av_conditions
        tmpl_vis_sig, tmpl_full_sig, tmpl_has_aud = _av_condition_sigs(template_cond)
        cond_list, vision_ranges, spec_tkp, spec_cps, geom_key = self._resolve_h3_cond_and_geom(
            dev=dev,
            t_lat=t_lat,
            lat_h=lat_h,
            lat_w=lat_w,
            audio_t=audio_t,
            shift_v=shift_v,
            shift_a=shift_a,
            eff_fps=eff_fps,
            eff_aug=eff_aug,
            template_cond=template_cond,
            spec_is_bound=True,
            condition_select=condition_select,
        )
        after_begin = self._make_after_h3_session_begin(
            supports_track6=supports_track6,
            template_cond=template_cond,
            tmpl_has_aud=tmpl_has_aud,
            tmpl_vis_sig=tmpl_vis_sig,
            tmpl_full_sig=tmpl_full_sig,
            eff_aug=eff_aug,
        )
        per_batch_has_audio = (
            list(self._av_branch_has_audio)
            if (self._av_cond_branches is not None and len(self._av_branch_has_audio) == batch)
            else [tmpl_has_aud] * batch
        )
        pixel_w = lat_w * spatial_scale
        pixel_h = lat_h * spatial_scale
        cond_qf_dtype = _torch_dtype_to_qf(ctx_in.dtype)
        stream_ptr = self._producer_stream_ptr(vid_in)

        def _opts(item_batch: int, single_cond_group: bool) -> dict[str, Any]:
            return self._build_h3_session_opts(
                item_batch=item_batch,
                single_cond_group=single_cond_group,
                eff_frames=eff_frames,
                eff_fps=eff_fps,
                shift_v=shift_v,
                shift_a=shift_a,
                has_audio=(aud_gen is not None),
                aud_ch=self._audio_in_channels(),
                stereo=self._audio_stereo_channels(),
                audio_t=audio_t,
                supports_track6=supports_track6,
                eff_aug=eff_aug,
                cond_list=cond_list,
                vision_ranges=vision_ranges,
                spec_tkp=spec_tkp,
                spec_cps=spec_cps,
            )

        if self._is_h3_cfg_parallel_eligible(
            batch=batch,
            audio_split_detected=bool(self._av_seen_audio_split),
            per_batch_has_audio=per_batch_has_audio,
            engine_sigmas=[float(sigma0)] * batch,
        ):
            idx1 = 1 if int(encoder_hidden_states.shape[0]) > 1 else 0
            mask_t = attention_mask if isinstance(attention_mask, torch.Tensor) else None
            if self._engine_supports_cfg_context_pairs():
                c0_slice, c1_slice = self._slice_b2_cfg_contexts(ctx_in, attention_mask=attention_mask)
                opts = _opts(2, False)
                # Do NOT mix _regen_tile_salt on b2_cfg: engine already isolates eff_ctx_key per step_roi.
                fp0 = (self._context_fingerprint((encoder_hidden_states, mask_t), 0), int(c0_slice.shape[1]))
                fp1 = (self._context_fingerprint((encoder_hidden_states, mask_t), idx1), int(c1_slice.shape[1]))
                pack_res = self._pack_cfg_parallel_b2(
                    c0=c0_slice,
                    c1=c1_slice,
                    sig0_id=fp0,
                    sig1_id=fp1,
                    sigma=float(sigma0),
                    opts=opts,
                    geometry_key=geom_key,
                )
                if pack_res is not None:
                    packed_ctx, max_ctx_dims, pair_sig, after_b2_sync = pack_res

                    def _combined_after() -> None:
                        after_b2_sync()
                        after_begin()

                    self._ensure_session_step(
                        width=pixel_w,
                        height=pixel_h,
                        sigma=float(sigma0),
                        max_context_dims=max_ctx_dims,
                        cond_dtype=_torch_dtype_to_qf(packed_ctx.dtype),
                        options=opts,
                        geometry_key=geom_key,
                        ctx_identity_factory=lambda: pair_sig,
                        producer_stream=stream_ptr,
                        preserve_ctx_state_on_options_rotate=True,
                        after_begin=_combined_after,
                    )
                    return
            elif self._has_symmetric_h3_legacy_context(ctx_in, attention_mask, batch):
                legacy_seq = int(ctx_in.shape[1])
                self._ensure_session_step(
                    width=pixel_w,
                    height=pixel_h,
                    sigma=float(sigma0),
                    max_context_dims=self._max_context_dims_for(ctx_in.contiguous()),
                    cond_dtype=cond_qf_dtype,
                    options=_opts(2, False),
                    geometry_key=geom_key,
                    ctx_identity_factory=lambda: (
                        "b2_cfg",
                        self._context_fingerprint((encoder_hidden_states, mask_t), 0),
                        self._context_fingerprint((encoder_hidden_states, mask_t), idx1),
                        legacy_seq,
                        legacy_seq,
                    ),
                    producer_stream=stream_ptr,
                    after_begin=after_begin,
                )
                return

        self._ensure_session_step(
            width=pixel_w,
            height=pixel_h,
            sigma=float(sigma0),
            max_context_dims=self._max_context_dims_for(ctx_in[:1].contiguous()),
            cond_dtype=cond_qf_dtype,
            options=_opts(1, batch == 1),
            geometry_key=geom_key,
            ctx_identity_factory=lambda: self._salted_ctx_fp(encoder_hidden_states, 0),
            producer_stream=stream_ptr,
            after_begin=after_begin,
        )

    def reset_request_state(self) -> None:
        """Clear per-request session, schedule, and bound AV conditions / GPU keepalive cache."""
        super().reset_request_state()
        self._regen_session_options = None
        self._regen_tile_salt = None
        self.clear_av_conditions()

    def _end_session_if_open(self, *, preserve_cursor: bool = False) -> tuple[bool, bool]:
        for k in [k for k in self._av_cond_device_cache if len(k) >= 2 and k[1] == "explicit"]:
            self._av_cond_device_cache.pop(k, None)
        return super()._end_session_if_open(preserve_cursor=preserve_cursor)

    def close(self) -> None:
        """Close any active session, clear cached condition tensors, and destroy the engine handle."""
        super().close()

    def _clear_subclass_vram_caches(self) -> None:
        self._av_cond_device_cache.clear()

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
        nonblocking: bool = False,
    ) -> int:
        """Release cached device condition tensors and unload engine GPU memory."""
        return super().unload_vram(bytes_requested, mode=mode, nonblocking=nonblocking)

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncMiniMaxH3Transformer3DModel:
        """Move/cast transformer and release device-cached AV conditions on CPU/meta or cross-GPU migration."""
        target_dev, _ = _parse_to_args(*args, **kwargs)
        if target_dev is not None and (
            target_dev.type in ("cpu", "meta")
            or (
                target_dev.type == "cuda"
                and (int(target_dev.index) if target_dev.index is not None else 0) != self._device_id
            )
        ):
            self._av_cond_device_cache.clear()
        super().to(*args, **kwargs)
        return self

    def _has_bound_av_conds(self) -> bool:
        if not self._av_conditions:
            return False
        return bool(self._av_conditions.get("keyframes") or self._av_conditions.get("refs"))

    def _serialize_av_conditions(
        self,
        device: torch.device,
        spec: Mapping[str, Any] | None = ...,  # type: ignore[assignment]
        *,
        include_auto_masks: bool = True,
        include_auto_audio_masks: bool | None = None,
    ) -> tuple[list[dict[str, Any]], list[list[int]]]:
        eff_spec = self._av_conditions if spec is ... else spec
        if not eff_spec:
            return [], []

        is_explicit = spec is not ...
        has_auto_masks = any(
            bool(e.get("_auto_keep_mask", False)) for e in (*eff_spec.get("keyframes", ()), *eff_spec.get("refs", ()))
        )
        has_auto_audio_masks = any(
            bool(e.get("_auto_audio_keep_mask", False)) for e in eff_spec.get("refs", ())
        )
        inc_auto = bool(include_auto_masks) and has_auto_masks
        eff_inc_aud = include_auto_masks if include_auto_audio_masks is None else include_auto_audio_masks
        inc_auto_aud = bool(eff_inc_aud) and has_auto_audio_masks
        cache_key: tuple[Any, ...] = (
            (str(device), "explicit", inc_auto, inc_auto_aud, _spec_source_cache_key(eff_spec))
            if is_explicit
            else (str(device), self._av_cond_version, inc_auto, inc_auto_aud)
        )
        cached = self._av_cond_device_cache.get(cache_key)
        if cached is None:
            conds: list[dict[str, Any]] = []
            keepalive: list[torch.Tensor] = []
            for entry in eff_spec.get("keyframes", ()):
                src_lat = entry["latent"]
                lat = src_lat.to(device=device).contiguous()
                keepalive.append(src_lat)
                keepalive.append(lat)
                kf_rec: dict[str, Any] = {
                    "kind": "keyframe",
                    "frame_index": int(entry["frame_index"]),
                    "latent_ptr": hex(lat.data_ptr()),
                    "latent_dims": [int(d) for d in lat.shape],
                    "latent_dtype": int(_torch_dtype_to_qf(lat.dtype)),
                }
                if "keep_mask_b64" in entry and (inc_auto or not entry.get("_auto_keep_mask")):
                    kf_rec["keep_mask_b64"] = entry["keep_mask_b64"]
                conds.append(kf_rec)

            for entry in eff_spec.get("refs", ()):
                rec: dict[str, Any] = {"kind": entry["kind"]}
                if "latent" in entry:
                    src_lat = entry["latent"]
                    lat = src_lat.to(device=device).contiguous()
                    keepalive.append(src_lat)
                    keepalive.append(lat)
                    rec["latent_ptr"] = hex(lat.data_ptr())
                    rec["latent_dims"] = [int(d) for d in lat.shape]
                    rec["latent_dtype"] = int(_torch_dtype_to_qf(lat.dtype))
                if (
                    "keep_mask_b64" in entry
                    and entry["kind"] != "audio"
                    and (inc_auto or not entry.get("_auto_keep_mask"))
                ):
                    rec["keep_mask_b64"] = entry["keep_mask_b64"]
                if "audio_latent" in entry:
                    src_alat = entry["audio_latent"]
                    alat = src_alat.to(device=device).contiguous()
                    keepalive.append(src_alat)
                    keepalive.append(alat)
                    rec["audio_latent_ptr"] = hex(alat.data_ptr())
                    rec["audio_latent_dims"] = [int(d) for d in alat.shape]
                    rec["audio_latent_dtype"] = int(_torch_dtype_to_qf(alat.dtype))
                if (
                    "audio_keep_mask_b64" in entry
                    and entry["kind"] in ("audio", "video_audio")
                    and (inc_auto_aud or not entry.get("_auto_audio_keep_mask"))
                ):
                    rec["audio_keep_mask_b64"] = entry["audio_keep_mask_b64"]
                conds.append(rec)

            if is_explicit:
                explicit_keys = [k for k in self._av_cond_device_cache if len(k) >= 2 and k[1] == "explicit"]
                while len(explicit_keys) >= _MAX_AV_COND_EXPLICIT_CACHE:
                    self._av_cond_device_cache.pop(explicit_keys.pop(0), None)
            self._av_cond_device_cache[cache_key] = (conds, keepalive)
            cached_conds = conds
        else:
            cached_conds = cached[0]

        conds_out = [dict(rec) for rec in cached_conds]
        ranges = [list(r) for r in eff_spec.get("text_vision_row_ranges", ())]
        return conds_out, ranges

    # ── Timestep & packed-sequence decoding ─────────────────────────────────

    def _extract_t_video(
        self,
        timestep: Any,
        *,
        timestep_indices: Any,
        video_indices: Any,
        batch: int,
    ) -> list[float]:
        if torch.is_tensor(timestep):
            flat = timestep.detach().float().reshape(-1)
            if flat.numel() == 0:
                raise ValueError("MiniMax-H3 timestep tensor must be non-empty")
            if flat.numel() > 1 and timestep_indices is not None and video_indices is not None:
                if _seq_len(video_indices) == 0:
                    raise ValueError("MiniMax-H3 video_indices must be non-empty")
                last_vid_row = _index_at(video_indices, -1)
                t_slot = _index_at(timestep_indices, last_vid_row)
                if t_slot < 0 or t_slot >= flat.numel():
                    raise ValueError(
                        f"MiniMax-H3 timestep_indices[{last_vid_row}]={t_slot} out of bounds for "
                        f"timestep length {flat.numel()}"
                    )
                t_val = self._normalize_scalar_sigma(float(flat[t_slot].item()))
                return [t_val] * batch
            return self._extract_batch_sigmas(flat, batch)
        return self._extract_batch_sigmas(timestep, batch)

    def _known_cond_prefix_len(
        self,
        total_rows: int,
        explicit_prefix: int | None,
        *,
        modality_indices: Any,
        timestep_indices: Any,
    ) -> int:
        if explicit_prefix is not None:
            if isinstance(explicit_prefix, bool) or not isinstance(explicit_prefix, int):
                raise ValueError(f"MiniMax-H3 cond_prefix_len must be int, got {explicit_prefix!r}")
            if explicit_prefix < 0 or explicit_prefix >= total_rows:
                raise ValueError(
                    f"MiniMax-H3 cond_prefix_len={explicit_prefix} out of range [0, {total_rows})"
                )
            return explicit_prefix

        if modality_indices is not None and timestep_indices is not None and _seq_len(modality_indices) == total_rows:
            gen_row = _index_at(modality_indices, -1)
            gen_slot = _index_at(timestep_indices, gen_row)
            prefix = 0
            for idx in range(total_rows):
                row_idx = _index_at(modality_indices, idx)
                if _index_at(timestep_indices, row_idx) != gen_slot:
                    prefix += 1
                else:
                    break
            if 0 < prefix < total_rows:
                return prefix

        return 0

    def _infer_cond_prefix_len(
        self,
        total_rows: int,
        explicit_prefix: int | None,
        *,
        modality_indices: Any,
        timestep_indices: Any,
        expected_gen_rows: int | None,
    ) -> int:
        prefix = self._known_cond_prefix_len(
            total_rows,
            explicit_prefix,
            modality_indices=modality_indices,
            timestep_indices=timestep_indices,
        )
        if explicit_prefix is not None or prefix > 0:
            return prefix

        if expected_gen_rows is not None and total_rows != expected_gen_rows:
            if total_rows > expected_gen_rows > 0 and self._has_bound_av_conds():
                return total_rows - expected_gen_rows
            raise ValueError(
                f"MiniMax-H3 3D hidden_states row count ({total_rows}) != expected generation rows "
                f"({expected_gen_rows}); pass explicit cond_prefix_len or bind av_conds via set_av_conditions()"
            )

        return 0

    def _resolve_video_geometry(
        self,
        hidden_states: torch.Tensor,
        *,
        cond_prefix_len: int | None,
        num_frames: int | None,
        height: int | None,
        width: int | None,
        timestep_indices: Any,
        video_indices: Any,
    ) -> tuple[torch.Tensor, bool, int, int, int, int, int, int]:
        """Return (vid_gen, was_5d, vid_prefix_len, t_lat, lat_h, lat_w, num_frames, pixel_h/w tuple -> packed)."""
        in_ch = self._video_in_channels()
        pt, ph, pw = self._patch_sizes()
        patch_dim = in_ch * pt * ph * pw
        spatial_scale = self._spatial_scale()

        if hidden_states.ndim == _RANK_5D:
            _, ch, t_lat, lat_h, lat_w = (int(d) for d in hidden_states.shape)
            if ch != in_ch:
                raise ValueError(
                    f"MiniMax-H3 5D hidden_states channels={ch} must match config in_channels={in_ch}"
                )
            if t_lat % pt != 0 or lat_h % ph != 0 or lat_w % pw != 0:
                raise ValueError(
                    f"MiniMax-H3 5D latent dims ({t_lat}, {lat_h}, {lat_w}) "
                    f"must be divisible by patch_size ({pt}, {ph}, {pw})"
                )
            derived_frames = self._frames_from_latent_t(t_lat)
            if num_frames is not None and int(num_frames) != derived_frames:
                _ = self._latent_t_from_frames(int(num_frames))
                raise ValueError(
                    f"MiniMax-H3 num_frames={num_frames} mismatches 5D latent T={t_lat} "
                    f"(expected {derived_frames} on frame_grid)"
                )
            return hidden_states.contiguous(), True, 0, t_lat, lat_h, lat_w, derived_frames, spatial_scale

        if hidden_states.ndim == _RANK_3D:
            _, total_rows, ch = (int(d) for d in hidden_states.shape)
            if ch != patch_dim:
                raise ValueError(
                    f"MiniMax-H3 3D hidden_states last dim={ch} must match video_patch_dim={patch_dim}"
                )
            if num_frames is None or height is None or width is None:
                raise ValueError(
                    "MiniMax-H3 3D hidden_states requires num_frames, height, and width"
                )
            eff_frames = int(num_frames)
            t_lat = self._latent_t_from_frames(eff_frames)
            if t_lat % pt != 0:
                raise ValueError(
                    f"MiniMax-H3 latent T={t_lat} must be divisible by patch_size[0]={pt}"
                )
            h_val, w_val = int(height), int(width)
            if h_val <= 0 or w_val <= 0:
                raise ValueError(
                    f"MiniMax-H3 height and width must be positive, got ({h_val}, {w_val})"
                )

            known_prefix = self._known_cond_prefix_len(
                total_rows,
                cond_prefix_len,
                modality_indices=video_indices,
                timestep_indices=timestep_indices,
            )
            target_gen = total_rows - known_prefix
            t_patches = t_lat // pt

            latent_valid = (h_val % ph == 0) and (w_val % pw == 0)
            latent_gen = t_patches * (h_val // ph) * (w_val // pw) if latent_valid else -1

            pixel_divisible = (
                h_val >= spatial_scale
                and w_val >= spatial_scale
                and h_val % spatial_scale == 0
                and w_val % spatial_scale == 0
            )
            pix_lat_h = (h_val // spatial_scale) if pixel_divisible else -1
            pix_lat_w = (w_val // spatial_scale) if pixel_divisible else -1
            pixel_valid = pixel_divisible and (pix_lat_h % ph == 0) and (pix_lat_w % pw == 0)
            pixel_gen = t_patches * (pix_lat_h // ph) * (pix_lat_w // pw) if pixel_valid else -1

            if latent_valid and latent_gen == target_gen:
                lat_h, lat_w = h_val, w_val
            elif pixel_valid and pixel_gen == target_gen:
                lat_h, lat_w = pix_lat_h, pix_lat_w
            elif pixel_divisible and (not latent_valid or latent_gen > total_rows):
                lat_h, lat_w = pix_lat_h, pix_lat_w
            elif latent_valid:
                lat_h, lat_w = h_val, w_val
            else:
                lat_h = h_val // spatial_scale if (h_val >= spatial_scale and h_val % spatial_scale == 0) else h_val
                lat_w = w_val // spatial_scale if (w_val >= spatial_scale and w_val % spatial_scale == 0) else w_val

            if lat_h % ph != 0 or lat_w % pw != 0:
                raise ValueError(
                    f"MiniMax-H3 latent spatial dims ({lat_h}, {lat_w}) must be divisible by ({ph}, {pw})"
                )
            expected_gen = t_patches * (lat_h // ph) * (lat_w // pw)

            prefix_len = self._infer_cond_prefix_len(
                total_rows,
                cond_prefix_len,
                modality_indices=video_indices,
                timestep_indices=timestep_indices,
                expected_gen_rows=expected_gen,
            )
            gen_rows = total_rows - prefix_len
            if gen_rows != expected_gen:
                raise ValueError(
                    f"MiniMax-H3 stripped generation rows ({gen_rows}) != expected {expected_gen} "
                    f"for T={t_lat}, lat_h={lat_h}, lat_w={lat_w}"
                )
            vid_gen = hidden_states[:, prefix_len:, :].contiguous()
            return vid_gen, False, prefix_len, t_lat, lat_h, lat_w, eff_frames, spatial_scale

        raise ValueError(f"MiniMax-H3 hidden_states must be 3D or 5D, got {hidden_states.ndim}D")

    def _resolve_audio_geometry(
        self,
        audio_hidden_states: torch.Tensor | None,
        *,
        batch: int,
        audio_cond_prefix_len: int | None,
        audio_indices: Any,
        timestep_indices: Any,
    ) -> tuple[torch.Tensor | None, bool, int, int]:
        """Return (aud_gen, was_4d, aud_prefix_len, audio_t)."""
        if audio_hidden_states is None:
            return None, False, 0, 0
        aud_ch = self._audio_in_channels()
        stereo = self._audio_stereo_channels()

        if audio_hidden_states.ndim == _RANK_4D:
            ab, ca, ka, ta = (int(d) for d in audio_hidden_states.shape)
            if ab != batch or ca != aud_ch or ka != stereo or ta <= 0:
                raise ValueError(
                    f"MiniMax-H3 4D audio_hidden_states must be [{batch}, {aud_ch}, {stereo}, Ta>0], "
                    f"got {tuple(audio_hidden_states.shape)}"
                )
            return audio_hidden_states.contiguous(), True, 0, ta

        if audio_hidden_states.ndim == _RANK_3D:
            ab, total_rows, ca = (int(d) for d in audio_hidden_states.shape)
            if ab != batch or ca != aud_ch or total_rows <= 0:
                raise ValueError(
                    f"MiniMax-H3 3D audio_hidden_states must be [{batch}, N_aud>0, {aud_ch}], "
                    f"got {tuple(audio_hidden_states.shape)}"
                )
            prefix_len = self._infer_cond_prefix_len(
                total_rows,
                audio_cond_prefix_len,
                modality_indices=audio_indices,
                timestep_indices=timestep_indices,
                expected_gen_rows=None,
            )
            gen_rows = total_rows - prefix_len
            if gen_rows <= 0 or gen_rows % stereo != 0:
                raise ValueError(
                    f"MiniMax-H3 3D audio generation rows ({gen_rows}) must be positive and divisible by stereo={stereo}"
                )
            aud_gen = audio_hidden_states[:, prefix_len:, :].contiguous()
            return aud_gen, False, prefix_len, gen_rows // stereo

        raise ValueError(
            f"MiniMax-H3 audio_hidden_states must be 3D or 4D, got {audio_hidden_states.ndim}D"
        )

    def _resolve_forward_device(self, hidden_states: torch.Tensor) -> torch.device:
        """Resolve native execution device without downgrading CUDA handles on CPU inputs."""
        orig_dev = hidden_states.device
        anchor_dev = (
            self._qf_device_anchor.device
            if hasattr(self, "_qf_device_anchor")
            else torch.device("cpu")
        )
        if orig_dev.type not in ("cpu", "meta"):
            if anchor_dev.type == "cuda" and anchor_dev != orig_dev:
                return anchor_dev
            return orig_dev

        if bool(torch.cuda.is_available()):
            if anchor_dev.type == "cuda":
                return anchor_dev
            handle = getattr(self, "_handle", None)
            native_lib = getattr(self, "_lib", None)
            if native_lib is None and handle is not None:
                native_lib = getattr(handle, "lib", None)
            if isinstance(native_lib, ctypes.CDLL) or bool(
                getattr(native_lib, "_qf_requires_device_ptrs", False)
            ):
                raw_dev_id = getattr(self, "_device_id", None)
                if raw_dev_id is None and handle is not None:
                    raw_dev_id = getattr(handle, "device_id", None)
                dev_id = int(raw_dev_id) if raw_dev_id is not None and int(raw_dev_id) >= 0 else 0
                return torch.device(f"cuda:{dev_id}")
            mod_dev = self.device
            if (
                isinstance(mod_dev, torch.device)
                and mod_dev.type not in ("cpu", "meta")
                and getattr(self, "_parallel_rank_pin", None) is None
            ):
                return mod_dev

        return orig_dev

    # ── Forward pass ────────────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        timestep_indices: Any = None,
        video_indices: Any = None,
        audio_indices: Any = None,
        cond_prefix_len: int | None = None,
        audio_cond_prefix_len: int | None = None,
        num_frames: int | None = None,
        height: int | None = None,
        width: int | None = None,
        fps: float | None = None,
        data_direction: bool | None = None,
        av_sigma_shift_video: float | None = None,
        av_sigma_shift_audio: float | None = None,
        audio_scale: float = 1.0,
        av_conditions: Mapping[str, Any] | Sequence[Mapping[str, Any] | None] | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        audio_reference_active: bool | int | Sequence[bool | int] | None = None,
        audio_cond_noise_aug: float | torch.Tensor | None = None,
        denoise_mask: Any = None,
        inpaint_mask: Any = None,
        mask: Any = None,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor, ...]:
        """Run one MiniMax-H3 AV denoising step via qf_xfm_step_av."""
        if denoise_mask is not None or inpaint_mask is not None or mask is not None:
            raise ValueError(
                "MiniMax-H3 does not support denoise_mask / masked inpainting; remove the mask input"
            )
        if kwargs.get("controlnet_block_samples") is not None or kwargs.get("control") is not None:
            raise ValueError("MiniMax-H3 does not support ControlNet conditioning")
        if encoder_hidden_states is None:
            raise ValueError("MiniMax-H3 requires encoder_hidden_states")
        if timestep is None:
            raise ValueError("MiniMax-H3 forward requires timestep")

        if isinstance(audio_scale, bool) or not isinstance(audio_scale, int | float):
            raise ValueError(f"MiniMax-H3 audio_scale must be a positive finite float, got {audio_scale!r}")
        eff_audio_scale = float(audio_scale)
        if not math.isfinite(eff_audio_scale) or eff_audio_scale <= 0.0:
            raise ValueError(f"MiniMax-H3 audio_scale must be finite and > 0, got {audio_scale!r}")

        explicit_aug = (
            _validate_audio_cond_noise_aug(audio_cond_noise_aug)
            if audio_cond_noise_aug is not None
            else None
        )

        shift_v, shift_a = self._resolve_sigma_shifts(av_sigma_shift_video, av_sigma_shift_audio)
        eff_data_dir = self._data_direction if data_direction is None else bool(data_direction)

        orig_vid_dtype = hidden_states.dtype
        orig_vid_dev = hidden_states.device
        orig_aud_dtype = audio_hidden_states.dtype if audio_hidden_states is not None else orig_vid_dtype
        orig_aud_dev = audio_hidden_states.device if audio_hidden_states is not None else orig_vid_dev
        dev = self._resolve_forward_device(hidden_states)
        batch = int(hidden_states.shape[0])
        explicit_ref_flags = _normalize_audio_ref_active_flags(audio_reference_active, batch)

        session_open = (
            self._session_is_open()
            and getattr(self._handle, "current_session", None) is self._bound_av_session_ref
        )
        branch_aug: float | None = None
        spec_is_bound = False
        template_cond: dict[str, Any] | None
        per_batch_has_audio: list[bool]
        audio_split_detected = False

        if av_conditions is not None:
            if isinstance(av_conditions, Sequence) and not isinstance(av_conditions, str | bytes | bytearray):
                if len(av_conditions) != batch:
                    raise ValueError(
                        f"MiniMax-H3 av_conditions branch count ({len(av_conditions)}) must match batch ({batch})"
                    )
                template_cond, _, per_batch_has_audio, audio_split_detected, branch_aug = (
                    self._freeze_av_branch_specs(av_conditions, condition_select=condition_select)
                )
            else:
                single_spec, branch_aug = self._validate_av_condition_mapping(
                    av_conditions, condition_select=condition_select
                )
                vis_sig, full_sig, has_aud = _av_condition_sigs(single_spec)
                if session_open:
                    if self._bound_av_visual_sig is not None and vis_sig != self._bound_av_visual_sig:
                        raise ValueError(
                            "MiniMax-H3 forward carries mismatched visual av_conds vs bound session - "
                            "av_conds bind session-wide."
                        )
                    if has_aud:
                        if not self._bound_av_has_audio or (
                            self._bound_av_full_sig is not None and full_sig != self._bound_av_full_sig
                        ):
                            raise ValueError(
                                "MiniMax-H3 forward carries mismatched audio av_conds vs bound session - "
                                "av_conds bind session-wide."
                            )
                    elif self._bound_av_has_audio:
                        audio_split_detected = True
                        if not self._session_audio_ref_gating:
                            raise UnsupportedError(
                                "MiniMax-H3 cond group omits audio refs while session bound audio refs "
                                "without audio_ref_step_gating; update QuantFunc PC Engine."
                            )
                    template_cond = self._bound_av_template
                    spec_is_bound = template_cond is self._av_conditions
                    per_batch_has_audio = [has_aud] * batch
                else:
                    bound_vis_sig, bound_full_sig, bound_has_aud = _av_condition_sigs(self._av_conditions)
                    single_auto_flags = _spec_auto_mask_flags(single_spec)
                    bound_auto_flags = _spec_auto_mask_flags(self._av_conditions)
                    auto_flags_match = (
                        single_auto_flags == bound_auto_flags
                        if has_aud == bound_has_aud
                        else single_auto_flags[:2] == bound_auto_flags[:2]
                    )
                    can_reuse_bound = (
                        self._av_conditions is not None
                        and vis_sig == bound_vis_sig
                        and condition_select is None
                        and auto_flags_match
                    )
                    if can_reuse_bound:
                        assert self._av_conditions is not None
                        if bound_has_aud and not has_aud:
                            template_cond = self._av_conditions
                            spec_is_bound = True
                            audio_split_detected = True
                        elif has_aud and not bound_has_aud:
                            template_cond = single_spec
                            audio_split_detected = True
                        elif has_aud and bound_has_aud and full_sig != bound_full_sig:
                            raise ValueError(
                                "MiniMax-H3 forward carries mismatched audio av_conds vs bound conditions."
                            )
                        else:
                            template_cond = self._av_conditions
                            spec_is_bound = True
                        audio_split_detected = audio_split_detected or self._av_seen_audio_split
                    else:
                        template_cond = single_spec
                    per_batch_has_audio = [has_aud] * batch
        else:
            spec_is_bound = True
            template_cond = self._av_conditions
            if self._av_cond_branches is not None and len(self._av_cond_branches) == batch:
                per_batch_has_audio = list(self._av_branch_has_audio)
                audio_split_detected = self._av_seen_audio_split
            else:
                _, _, has_bound_aud = _av_condition_sigs(template_cond)
                per_batch_has_audio = [has_bound_aud] * batch
                audio_split_detected = self._av_seen_audio_split

        tmpl_vis_sig, tmpl_full_sig, tmpl_has_aud = _av_condition_sigs(template_cond)
        if explicit_ref_flags is not None:
            if any(explicit_ref_flags) and not tmpl_has_aud:
                raise ValueError(
                    "MiniMax-H3 audio_reference_active=True requires bound audio or video_audio refs"
                )
            if tmpl_has_aud and not all(explicit_ref_flags):
                audio_split_detected = True
            per_batch_has_audio = explicit_ref_flags

        eff_aug = (
            explicit_aug
            if explicit_aug is not None
            else (branch_aug if branch_aug is not None else self._audio_cond_noise_aug)
        )
        if session_open:
            if eff_aug != self._bound_audio_cond_noise_aug:
                raise ValueError(
                    f"MiniMax-H3 audio_cond_noise_aug binds session-wide "
                    f"({self._bound_audio_cond_noise_aug!r} vs {eff_aug!r})."
                )
            if tmpl_has_aud and not self._bound_av_has_audio:
                raise ValueError(
                    "MiniMax-H3 audio refs cannot be enabled mid-session when session opened without audio refs."
                )

        supports_track6 = self._engine_supports_track6_av()
        if eff_aug != 1.0 and not supports_track6:
            raise UnsupportedError(
                f"MiniMax-H3 audio_cond_noise_aug={eff_aug!r} (!= 1.0) is not supported by this "
                "engine version; update QuantFunc PC Engine."
            )
        if audio_split_detected and not supports_track6:
            raise UnsupportedError(
                "MiniMax-H3 cond branches differ in audio references, which requires an updated "
                "QuantFunc PC Engine with audio_ref_step_gating - av_conds bind session-wide."
            )

        vid_gen, vid_was_5d, vid_prefix_len, t_lat, lat_h, lat_w, eff_frames, spatial_scale = (
            self._resolve_video_geometry(
                hidden_states,
                cond_prefix_len=cond_prefix_len,
                num_frames=num_frames,
                height=height,
                width=width,
                timestep_indices=timestep_indices,
                video_indices=video_indices,
            )
        )
        aud_gen, aud_was_4d, aud_prefix_len, audio_t = self._resolve_audio_geometry(
            audio_hidden_states,
            batch=batch,
            audio_cond_prefix_len=audio_cond_prefix_len,
            audio_indices=audio_indices,
            timestep_indices=timestep_indices,
        )

        ctx = self._validate_text_context(encoder_hidden_states, batch)

        t_videos = self._extract_t_video(
            timestep,
            timestep_indices=timestep_indices,
            video_indices=video_indices,
            batch=batch,
        )
        engine_sigmas: list[float] = []
        for tv in t_videos:
            sig = (1.0 - tv) if eff_data_dir else tv
            if not math.isfinite(sig) or sig < 0.0:
                raise ValueError(
                    f"MiniMax-H3 derived engine sigma={sig!r} from t_video={tv!r} "
                    f"(data_direction={eff_data_dir}) is invalid"
                )
            engine_sigmas.append(sig)

        eff_fps = self._default_fps() if fps is None else float(fps)
        if not math.isfinite(eff_fps) or eff_fps <= 0.0:
            raise ValueError(f"MiniMax-H3 fps must be finite and positive, got {eff_fps!r}")

        act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_vid_dtype
        vid_in = (
            vid_gen
            if (vid_gen.dtype == act_dtype and vid_gen.device == dev)
            else vid_gen.to(device=dev, dtype=act_dtype)
        )
        ctx_in = ctx if (ctx.dtype == act_dtype and ctx.device == dev) else ctx.to(device=dev, dtype=act_dtype)

        aud_ch = self._audio_in_channels()
        stereo = self._audio_stereo_channels()
        pixel_h = lat_h * spatial_scale
        pixel_w = lat_w * spatial_scale

        out_vid_gen = torch.empty_like(vid_in)
        out_aud_gen = (
            torch.empty(aud_gen.shape, dtype=torch.float32, device=dev) if aud_gen is not None else None
        )

        cond_list, vision_ranges, spec_tkp, spec_cps, geom_key = self._resolve_h3_cond_and_geom(
            dev=dev,
            t_lat=t_lat,
            lat_h=lat_h,
            lat_w=lat_w,
            audio_t=audio_t,
            shift_v=shift_v,
            shift_a=shift_a,
            eff_fps=eff_fps,
            eff_aug=eff_aug,
            template_cond=template_cond,
            spec_is_bound=spec_is_bound,
            condition_select=condition_select,
        )
        stream_ptr = self._producer_stream_ptr(vid_in)
        cond_qf_dtype = _torch_dtype_to_qf(ctx_in.dtype)

        _after_h3_session_begin = self._make_after_h3_session_begin(
            supports_track6=supports_track6,
            template_cond=template_cond,
            tmpl_has_aud=tmpl_has_aud,
            tmpl_vis_sig=tmpl_vis_sig,
            tmpl_full_sig=tmpl_full_sig,
            eff_aug=eff_aug,
        )

        raw_attn_mask = kwargs.get("attention_mask")
        if raw_attn_mask is None:
            raw_attn_mask = kwargs.get("encoder_attention_mask")

        def _is_cfg_parallel_base_eligible() -> bool:
            return self._is_h3_cfg_parallel_eligible(
                batch=batch,
                audio_split_detected=audio_split_detected,
                per_batch_has_audio=per_batch_has_audio,
                engine_sigmas=engine_sigmas,
            )

        def _has_symmetric_legacy_context() -> bool:
            return self._has_symmetric_h3_legacy_context(ctx_in, raw_attn_mask, batch)

        def _prepare_step_opts(item_batch: int, single_cond_group: bool) -> dict[str, Any]:
            return self._build_h3_session_opts(
                item_batch=item_batch,
                single_cond_group=single_cond_group,
                eff_frames=eff_frames,
                eff_fps=eff_fps,
                shift_v=shift_v,
                shift_a=shift_a,
                has_audio=(aud_gen is not None),
                aud_ch=aud_ch,
                stereo=stereo,
                audio_t=audio_t,
                supports_track6=supports_track6,
                eff_aug=eff_aug,
                cond_list=cond_list,
                vision_ranges=vision_ranges,
                spec_tkp=spec_tkp,
                spec_cps=spec_cps,
            )

        b2_dispatched = False
        if _is_cfg_parallel_base_eligible():
            idx1 = 1 if int(encoder_hidden_states.shape[0]) > 1 else 0
            mask_t = raw_attn_mask if isinstance(raw_attn_mask, torch.Tensor) else None
            supports_pairs = self._engine_supports_cfg_context_pairs()
            if supports_pairs:
                c0_slice, c1_slice = self._slice_b2_cfg_contexts(ctx_in, attention_mask=raw_attn_mask)
                seq0 = int(c0_slice.shape[1])
                seq1 = int(c1_slice.shape[1])
                sig_i = engine_sigmas[0]
                opts = _prepare_step_opts(2, False)
                # Do NOT mix _regen_tile_salt on b2_cfg: engine already isolates eff_ctx_key per step_roi.
                fp0 = (self._context_fingerprint((encoder_hidden_states, mask_t), 0), seq0)
                fp1 = (self._context_fingerprint((encoder_hidden_states, mask_t), idx1), seq1)

                def _exec_h3_b2(step_idx: int, total_steps: int, ctx_key: int, ci_b2: torch.Tensor) -> None:
                    vi = vid_in.contiguous()
                    vo = self._ensure_scratch("h3_vid_out", tuple(vi.shape), vi.dtype, dev)
                    if aud_gen is not None and out_aud_gen is not None:
                        ai = aud_gen.to(device=dev, dtype=torch.float32).contiguous()
                        ao = self._ensure_scratch("h3_aud_out", tuple(ai.shape), torch.float32, dev)
                        eff_ref_active = 1 if (self._session_audio_ref_gating and per_batch_has_audio[0]) else 0
                        self._run_step_av(
                            latent_in=vi,
                            velocity_out=vo,
                            audio_latent_in=ai,
                            audio_velocity_out=ao,
                            sigma=sig_i,
                            step_index=step_idx,
                            total_steps=total_steps,
                            context=ci_b2,
                            cfg_context_key=ctx_key,
                            audio_scale=eff_audio_scale,
                            audio_reference_active=eff_ref_active,
                            producer_stream=stream_ptr,
                        )
                        out_aud_gen.copy_(ao)
                    else:
                        self._run_step(
                            latent_in=vi,
                            velocity_out=vo,
                            sigma=sig_i,
                            step_index=step_idx,
                            total_steps=total_steps,
                            context=ci_b2,
                            cfg_context_key=ctx_key,
                            producer_stream=stream_ptr,
                        )
                    out_vid_gen.copy_(vo)

                b2_dispatched = self._run_cfg_parallel_b2(
                    c0=c0_slice,
                    c1=c1_slice,
                    sig0_id=fp0,
                    sig1_id=fp1,
                    sigma=sig_i,
                    opts=opts,
                    geometry_key=geom_key,
                    width=pixel_w,
                    height=pixel_h,
                    producer_stream=stream_ptr,
                    prepare_and_run=_exec_h3_b2,
                    use_ctx_identity_factory=True,
                    after_begin=_after_h3_session_begin,
                )
            elif _has_symmetric_legacy_context():
                b2_dispatched = True
                legacy_seq = int(ctx_in.shape[1])
                with self._step_error_cleanup():
                    vi = vid_in.contiguous()
                    vo = self._ensure_scratch("h3_vid_out", tuple(vi.shape), vi.dtype, dev)
                    ci = ctx_in.contiguous()
                    sig_i = engine_sigmas[0]
                    opts = _prepare_step_opts(2, False)
                    step_idx, total_steps, ctx_key = self._ensure_session_step(
                        width=pixel_w,
                        height=pixel_h,
                        sigma=sig_i,
                        max_context_dims=self._max_context_dims_for(ci),
                        cond_dtype=cond_qf_dtype,
                        options=opts,
                        geometry_key=geom_key,
                        ctx_identity_factory=lambda: (
                            "b2_cfg",
                            self._context_fingerprint((encoder_hidden_states, mask_t), 0),
                            self._context_fingerprint((encoder_hidden_states, mask_t), idx1),
                            legacy_seq,
                            legacy_seq,
                        ),
                        producer_stream=stream_ptr,
                        after_begin=_after_h3_session_begin,
                    )
                    if aud_gen is not None and out_aud_gen is not None:
                        ai = aud_gen.to(device=dev, dtype=torch.float32).contiguous()
                        ao = self._ensure_scratch("h3_aud_out", tuple(ai.shape), torch.float32, dev)
                        eff_ref_active = 1 if (self._session_audio_ref_gating and per_batch_has_audio[0]) else 0
                        self._run_step_av(
                            latent_in=vi,
                            velocity_out=vo,
                            audio_latent_in=ai,
                            audio_velocity_out=ao,
                            sigma=sig_i,
                            step_index=step_idx,
                            total_steps=total_steps,
                            context=ci,
                            cfg_context_key=ctx_key,
                            audio_scale=eff_audio_scale,
                            audio_reference_active=eff_ref_active,
                            producer_stream=stream_ptr,
                        )
                        out_aud_gen.copy_(ao)
                    else:
                        self._run_step(
                            latent_in=vi,
                            velocity_out=vo,
                            sigma=sig_i,
                            step_index=step_idx,
                            total_steps=total_steps,
                            context=ci,
                            cfg_context_key=ctx_key,
                            producer_stream=stream_ptr,
                        )
                out_vid_gen.copy_(vo)

        if not b2_dispatched:
            for i in range(batch):
                with self._step_error_cleanup():
                    vi = vid_in[i : i + 1].contiguous()
                    vo = self._ensure_scratch("h3_vid_out", tuple(vi.shape), vi.dtype, dev)
                    ci = ctx_in[i : i + 1].contiguous()
                    sig_i = engine_sigmas[i]
                    opts = _prepare_step_opts(1, batch == 1)

                    step_idx, total_steps, ctx_key = self._ensure_session_step(
                        width=pixel_w,
                        height=pixel_h,
                        sigma=sig_i,
                        max_context_dims=self._max_context_dims_for(ci),
                        cond_dtype=cond_qf_dtype,
                        options=opts,
                        geometry_key=geom_key,
                        ctx_identity_factory=lambda idx=i: self._salted_ctx_fp(encoder_hidden_states, idx),
                        producer_stream=stream_ptr,
                        after_begin=_after_h3_session_begin,
                    )

                    if aud_gen is not None and out_aud_gen is not None:
                        ai = aud_gen[i : i + 1].to(device=dev, dtype=torch.float32).contiguous()
                        ao = self._ensure_scratch("h3_aud_out", tuple(ai.shape), torch.float32, dev)
                        eff_ref_active = (
                            1 if (self._session_audio_ref_gating and per_batch_has_audio[i]) else 0
                        )
                        self._run_step_av(
                            latent_in=vi,
                            velocity_out=vo,
                            audio_latent_in=ai,
                            audio_velocity_out=ao,
                            sigma=sig_i,
                            step_index=step_idx,
                            total_steps=total_steps,
                            context=ci,
                            cfg_context_key=ctx_key,
                            audio_scale=eff_audio_scale,
                            audio_reference_active=eff_ref_active,
                            producer_stream=stream_ptr,
                        )
                        out_aud_gen[i : i + 1] = ao
                    else:
                        self._run_step(
                            latent_in=vi,
                            velocity_out=vo,
                            sigma=sig_i,
                            step_index=step_idx,
                            total_steps=total_steps,
                            context=ci,
                            cfg_context_key=ctx_key,
                            producer_stream=stream_ptr,
                        )
                out_vid_gen[i : i + 1] = vo

        if eff_data_dir:
            out_vid_gen = -out_vid_gen
            if out_aud_gen is not None:
                out_aud_gen = -out_aud_gen

        out_vid_orig = (
            out_vid_gen
            if (out_vid_gen.device == orig_vid_dev and out_vid_gen.dtype == orig_vid_dtype)
            else out_vid_gen.to(device=orig_vid_dev, dtype=orig_vid_dtype)
        )
        if not vid_was_5d and vid_prefix_len > 0:
            vid_pad = torch.zeros(
                (batch, vid_prefix_len, int(out_vid_orig.shape[2])),
                dtype=orig_vid_dtype,
                device=orig_vid_dev,
            )
            vid_out = torch.cat([vid_pad, out_vid_orig], dim=1)
        else:
            vid_out = out_vid_orig

        if out_aud_gen is not None:
            out_aud_orig = (
                out_aud_gen
                if (out_aud_gen.device == orig_aud_dev and out_aud_gen.dtype == orig_aud_dtype)
                else out_aud_gen.to(device=orig_aud_dev, dtype=orig_aud_dtype)
            )
            if not aud_was_4d and aud_prefix_len > 0:
                aud_pad = torch.zeros(
                    (batch, aud_prefix_len, int(out_aud_orig.shape[2])),
                    dtype=orig_aud_dtype,
                    device=orig_aud_dev,
                )
                aud_out = torch.cat([aud_pad, out_aud_orig], dim=1)
            else:
                aud_out = out_aud_orig
            return (vid_out, aud_out)

        if return_dict:
            return Transformer2DModelOutput(sample=vid_out)
        return (vid_out,)
