"""Drop-in LTX-2.5 joint audio-video 3D transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import logging
import math
import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from quantfunc.core.checkpoint import (
    PresetMetadata,
    is_sealed_quantfunc_stub,
    safetensors_header_has_key_markers,
    sniff_safetensors_header_with_slices,
)
from quantfunc.core.cond_select import (
    AudioSelectConfig,
    ConditionKeepPlan,
    ConditionSelectConfig,
)
from quantfunc.core.cond_select_providers import (
    CustomAudioMaskProvider,
    compute_audio_condition_masks_parallel,
)
from quantfunc.core.registry import register_model
from quantfunc.models.base import (
    _SCOPE_UNSET,
    QuantFuncBaseTransformer,
    Transformer2DModelOutput,
    _torch_dtype_to_qf,
)
from quantfunc.native.handle import (
    MAX_LTX25_AUDIO_ROWS,
    probe_checkpoint_capabilities,
)

logger = logging.getLogger(__name__)

_RANK_1D = 1
_RANK_2D = 2
_RANK_3D = 3
_RANK_4D = 4
_RANK_5D = 5
_FRAME_SCALE_VARIANCE_TOL = 1e-4
_FULL_DENOISE_EPS = 0.9999
_AUTO_AUDIO_MIN_DROP_FRAC = 0.05

_VIDEO_CONNECTOR_MARKERS = (
    "video_embeddings_connector.",
    "video_connector.",
)
_AUDIO_CONNECTOR_MARKERS = (
    "audio_embeddings_connector.",
    "audio_connector.",
)


_ALL_CONNECTOR_MARKERS = _VIDEO_CONNECTOR_MARKERS + _AUDIO_CONNECTOR_MARKERS


def _file_has_both_connectors(path: str | os.PathLike[str]) -> tuple[bool, bool, bool]:
    """Return (has_both, has_video, has_audio) via depth-1 safetensors header key scan (0 json.loads)."""
    try:
        found = safetensors_header_has_key_markers(
            path,
            _ALL_CONNECTOR_MARKERS,
            match="substring",
        )
    except Exception:
        return (False, False, False)
    has_vid = any(found[m] for m in _VIDEO_CONNECTOR_MARKERS)
    has_aud = any(found[m] for m in _AUDIO_CONNECTOR_MARKERS)
    return (has_vid and has_aud, has_vid, has_aud)


def _is_sealed_checkpoint_file(path: str | os.PathLike[str]) -> bool:
    """Check whether *path* is an anti-spoof verified Layer-1 sealed checkpoint."""
    try:
        hdr, _ = sniff_safetensors_header_with_slices(path, validate_offsets=True)
    except Exception:  # noqa: BLE001
        return False
    meta = hdr.get("__metadata__")
    meta_map = meta if isinstance(meta, Mapping) else {}
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    try:
        return is_sealed_quantfunc_stub(meta_map, tensors)
    except ValueError:
        return False


def _discover_connectors_path(
    weights_path: str | None,
    explicit_connectors_path: str | os.PathLike[str] | None = None,
    *,
    required: bool = False,
    lib: Any = None,
) -> str | None:
    """Locate LTX-2.5 dual-modality connectors (#95 -> plaintext scan -> sealed stub fallback -> sibling)."""
    if explicit_connectors_path is not None:
        exp_str = str(explicit_connectors_path)
        if not os.path.isfile(exp_str):
            raise FileNotFoundError(f"LTX-2.5 connectors_path does not exist: {exp_str}")
        exp_tier1_probed = False
        if lib is not None:
            caps = probe_checkpoint_capabilities(lib, exp_str, hint_arch="ltx25")
            if isinstance(caps, dict):
                exp_tier1_probed = True
                if (
                    bool(caps.get("has_embedded_connector"))
                    or (bool(caps.get("has_video_connector")) and bool(caps.get("has_audio_connector")))
                    or str(caps.get("component_kind", "")).lower() == "connector"
                ):
                    return str(Path(exp_str).resolve())
                raise ValueError(
                    f"LTX-2.5 connectors_path {exp_str!r} rejected by engine #95 capability probe "
                    f"(component_kind={caps.get('component_kind')!r}, "
                    f"has_embedded_connector={caps.get('has_embedded_connector')!r}, "
                    f"video={caps.get('has_video_connector')!r}, audio={caps.get('has_audio_connector')!r})"
                )
        if not exp_tier1_probed and _is_sealed_checkpoint_file(exp_str):
            return str(Path(exp_str).resolve())
        has_both, has_vid, has_aud = _file_has_both_connectors(exp_str)
        if not has_both:
            raise ValueError(
                f"LTX-2.5 connectors_path {exp_str!r} must contain BOTH video and audio connectors "
                f"(video={has_vid}, audio={has_aud})"
            )
        return str(Path(exp_str).resolve())

    if weights_path and os.path.isfile(weights_path):
        # Tier 1: live engine >= 0.0.30 #95 introspection (authoritative when returned!)
        weights_tier1_probed = False
        if lib is not None:
            caps = probe_checkpoint_capabilities(lib, weights_path, hint_arch="ltx25")
            if isinstance(caps, dict):
                weights_tier1_probed = True
                if bool(caps.get("has_embedded_connector")) or (
                    bool(caps.get("has_video_connector")) and bool(caps.get("has_audio_connector"))
                ):
                    return str(Path(weights_path).resolve())

        has_both, has_vid, has_aud = _file_has_both_connectors(weights_path)
        if not weights_tier1_probed and has_both:
            return str(Path(weights_path).resolve())

        parent = Path(weights_path).resolve().parent
        try:
            siblings = sorted(
                p
                for p in parent.iterdir()
                if p.is_file()
                and p.name.lower().endswith(".safetensors")
                and "connector" in p.name.lower()
                and str(p.resolve()) != str(Path(weights_path).resolve())
            )
        except OSError:
            siblings = []

        for sib in siblings:
            sib_tier1_probed = False
            if lib is not None:
                sib_caps = probe_checkpoint_capabilities(lib, sib, hint_arch="ltx25")
                if isinstance(sib_caps, dict):
                    sib_tier1_probed = True
                    if str(sib_caps.get("component_kind", "")).lower() in ("connector", "dit") and (
                        bool(sib_caps.get("has_embedded_connector"))
                        or (bool(sib_caps.get("has_video_connector")) and bool(sib_caps.get("has_audio_connector")))
                    ):
                        return str(sib.resolve())
                    continue
            sib_both, _, _ = _file_has_both_connectors(sib)
            if sib_both or (not sib_tier1_probed and _is_sealed_checkpoint_file(sib)):
                return str(sib.resolve())

        # Tier 2: anti-spoof Layer-1 sealed stub fallback ONLY when Tier-1 #95 was unavailable
        if not weights_tier1_probed and _is_sealed_checkpoint_file(weights_path):
            return str(Path(weights_path).resolve())

        if required:
            detail = (
                "packs video connector but NOT audio connector"
                if (has_vid and not has_aud)
                else "contains no dual-modality connectors"
            )
            raise RuntimeError(
                f"LTX-2.5 av_unprocessed_ctx=True requires connectors_path, but "
                f"{os.path.basename(weights_path)!r} {detail} and no qualifying "
                f"*connector*.safetensors sibling was found in {str(parent)!r}"
            )
    elif required:
        raise RuntimeError(
            "LTX-2.5 av_unprocessed_ctx=True requires connectors_path containing BOTH video and audio connectors"
        )
    return None


class _LTX25RopeStub(nn.Module):
    """Zero-weight RoPE attribute stub for upstream diffusers LTX-2.5 pipeline introspection."""

    def __init__(self, config: Mapping[str, Any], *, is_audio: bool = False) -> None:
        super().__init__()
        self.is_audio = bool(is_audio)
        self.theta = float(config.get("rope_theta", config.get("positional_embedding_theta", 0.0)) or 0.0)
        self.use_middle_indices_grid = bool(config.get("use_middle_indices_grid", True))
        self.scale_factors = tuple(config.get("vae_scale_factors", ()))

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (args, kwargs)
        raise RuntimeError(
            "QuantFunc LTX-2.5 computes 3D/1D RoPE internally inside the engine; "
            "do not call rope stub directly."
        )


def _normalize_stg_blocks(raw: Any) -> tuple[int, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str | bytes):
        raise ValueError(f"spatio_temporal_guidance_blocks must be a sequence of ints, got {raw!r}")
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(
                f"spatio_temporal_guidance_blocks elements must be non-negative ints, got {item!r}"
            )
        out.append(int(item))
    return tuple(sorted(set(out)))


def _normalize_ref_audio_payload(payload: Any) -> torch.Tensor | None:
    if payload is None:
        return None
    if isinstance(payload, Mapping):
        if set(payload.keys()) != {"tokens"}:
            raise ValueError("LTX-2.5 ref_audio dict payload must contain exactly {'tokens'}")
        return payload["tokens"]
    if torch.is_tensor(payload):
        return payload
    raise ValueError(f"LTX-2.5 ref_audio must be a Tensor or {{'tokens': Tensor}}, got {type(payload).__name__}")


def restore_frozen_audio(
    stage2_audio_latents: torch.Tensor,
    stage1_audio_latents: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Restore Stage-1 frozen audio latents where mask == 0, keeping Stage-2 where mask > 0."""
    if not (
        torch.is_tensor(stage2_audio_latents)
        and torch.is_tensor(stage1_audio_latents)
        and torch.is_tensor(mask)
    ):
        raise TypeError("restore_frozen_audio requires Tensor arguments for stage2, stage1, and mask")
    if tuple(stage2_audio_latents.shape) != tuple(stage1_audio_latents.shape):
        raise ValueError(
            f"restore_frozen_audio shape mismatch: stage2={tuple(stage2_audio_latents.shape)} "
            f"vs stage1={tuple(stage1_audio_latents.shape)}"
        )
    if not bool(torch.isfinite(mask).all().item()):
        raise ValueError("restore_frozen_audio mask must be finite")

    m = mask
    target_shape = tuple(int(d) for d in stage2_audio_latents.shape)
    if tuple(m.shape) != target_shape:
        if stage2_audio_latents.ndim == _RANK_4D:
            b, _, la, _ = target_shape
            if m.ndim == _RANK_1D and int(m.shape[0]) == la:
                m = m.reshape(1, 1, la, 1)
            elif m.ndim == _RANK_2D and tuple(int(d) for d in m.shape) == (b, la):
                m = m.reshape(b, 1, la, 1)
        elif stage2_audio_latents.ndim == _RANK_3D:
            b, la, _ = target_shape
            if m.ndim == _RANK_1D and int(m.shape[0]) == la:
                m = m.reshape(1, la, 1)
            elif m.ndim == _RANK_2D and tuple(int(d) for d in m.shape) == (b, la):
                m = m.reshape(b, la, 1)

    try:
        frozen = torch.broadcast_to(m == 0, target_shape)
    except RuntimeError as exc:
        raise ValueError(
            f"restore_frozen_audio mask shape {tuple(mask.shape)} is not broadcastable to {target_shape}"
        ) from exc

    if not bool(frozen.any().item()):
        return stage2_audio_latents
    clean = stage1_audio_latents.to(
        device=stage2_audio_latents.device,
        dtype=stage2_audio_latents.dtype,
    )
    return torch.where(frozen.to(device=stage2_audio_latents.device), clean, stage2_audio_latents)


def _validate_positive_sample_rate(sample_rate: Any, name: str = "sample_rate") -> float:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int | float):
        raise ValueError(f"LTX-2.5 {name} must be a positive finite number, got {sample_rate!r}")
    sr_f = float(sample_rate)
    if not math.isfinite(sr_f) or sr_f <= 0.0:
        raise ValueError(f"LTX-2.5 {name} must be a positive finite number, got {sample_rate!r}")
    return sr_f


def _count_strict_frozen_frames(
    scales: Sequence[float] | None,
    *,
    ppf: int,
    batch_index: int = 0,
) -> int:
    """Count strictly leading ``frame_t_scales[f] == 0.0`` frames for one batch item."""
    if scales is None or ppf <= 0:
        return 0
    n = len(scales)
    if n == ppf:
        item_scales = scales
    elif n >= (batch_index + 1) * ppf and (n % ppf) == 0:
        start = batch_index * ppf
        item_scales = scales[start : start + ppf]
    else:
        item_scales = scales[:ppf]
    cnt = 0
    for sc in item_scales:
        if float(sc) == 0.0:
            cnt += 1
        else:
            break
    return cnt


def _is_video_5d_or_multiframe(pixels_seq: Sequence[Any] | None) -> bool:
    if not pixels_seq:
        return False
    for item in pixels_seq:
        if item is None:
            continue
        ndim = getattr(item, "ndim", None)
        shape = getattr(item, "shape", None)
        if ndim == _RANK_5D:
            return True
        if ndim == _RANK_4D and shape is not None and int(shape[0]) > 1:
            return True
    return False


@register_model(
    arch="ltx25",
    pipeline_classes=("LTX2Pipeline", "LTX2ImageToVideoPipeline", "LTXPipeline"),
    transformer_classes=("AVTransformer3DModel", "LTX2VideoTransformer3DModel", "LTXVideoTransformer3DModel"),
    engine_arch="ltx25",
    supports_refs_speedup=True,
)
class QuantFuncLTX25Transformer3DModel(QuantFuncBaseTransformer):
    """Drop-in LTX-2.5 joint audio-video transformer with dual ctx, I2V scales, ref_audio, and STG guard."""

    model_arch: str = "ltx25"
    _supports_condition_select: bool = True
    _refs_speedup_adaptive_schedule: bool = True

    def __init__(
        self,
        *,
        connectors_path: str | os.PathLike[str] | None = None,
        av_unprocessed_ctx: bool = False,
        allow_stg_session_reset: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.rope = _LTX25RopeStub(self.config, is_audio=False)
        self.audio_rope = _LTX25RopeStub(self.config, is_audio=True)

        extra_conn = self._extra_create_config.get("connectors_path")
        self._connectors_path: str | None = (
            str(connectors_path)
            if connectors_path is not None
            else (str(extra_conn) if extra_conn is not None else None)
        )
        self._av_unprocessed_ctx: bool = bool(av_unprocessed_ctx)
        self.allow_stg_session_reset: bool = bool(allow_stg_session_reset)

        self._ref_audio_state: tuple[torch.Tensor, tuple[int, ...], torch.dtype, torch.Tensor, torch.Tensor] | None = (
            None
        )
        self._ref_audio_bound: bool = False
        self._ref_audio_waveform: Any = None
        self._ref_audio_sample_rate: float | None = None
        self._ref_audio_keep_mask: Any = None
        self._warned_missing_ref_audio_waveform: bool = False
        self._bound_stg_blocks: tuple[int, ...] = ()
        self._bound_disable_av_cross_attn: bool = False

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
        _ = (config, config_path, preset)
        explicit_conn = kwargs.get("connectors_path")
        av_unproc = bool(kwargs.get("av_unprocessed_ctx", False))
        require_conn = bool(kwargs.pop("require_connectors", False)) or av_unproc
        resolved_conn = _discover_connectors_path(
            weights_path,
            explicit_conn,
            required=require_conn,
            lib=kwargs.get("_native_lib") or kwargs.get("lib"),
        )
        extra: dict[str, Any] = {}
        if resolved_conn is not None:
            extra["connectors_path"] = resolved_conn
            kwargs["connectors_path"] = resolved_conn
        return extra

    def _effective_quality_ratio(
        self,
        has_refs: bool = False,
        batch: int = 1,
        single_cond_group: bool = True,
    ) -> float:
        """Disable lossy token pruning on LTX-2.5 distilled (parity with ComfyUI QFLTXModel)."""
        _ = (has_refs, batch, single_cond_group)
        return 1.0

    # ── Dynamic geometry helpers (zero hardcoded constants) ─────────────────

    def _video_channels(self) -> int:
        val = self.config.get("in_channels")
        if val is None or int(val) <= 0:
            raise ValueError(f"LTX-2.5 config missing positive in_channels: {val!r}")
        return int(val)

    def _audio_packed_channels(self) -> int:
        val = self.config.get("audio_in_channels")
        if val is None:
            val = self.config.get("audio_out_channels")
        if val is not None and int(val) > 0:
            return int(val)
        ch, mel = self._audio_unpacked_geometry()
        return ch * mel

    def _audio_unpacked_geometry(self) -> tuple[int, int]:
        ch = getattr(self._preset, "audio_latent_channels", None) if self._preset is not None else None
        mel = getattr(self._preset, "audio_mel_bins", None) if self._preset is not None else None
        if ch is None:
            ch = self.config.get("audio_latent_channels")
        if mel is None:
            mel = self.config.get("audio_mel_bins")
        if ch is None or mel is None or int(ch) <= 0 or int(mel) <= 0:
            raise ValueError(
                f"LTX-2.5 preset/config missing positive audio_latent_channels/audio_mel_bins: ({ch!r}, {mel!r})"
            )
        return int(ch), int(mel)

    def _context_dims(self) -> tuple[int, int]:
        vc = self.config.get("cross_attention_dim")
        ac = self.config.get("audio_cross_attention_dim")
        if vc is None or int(vc) <= 0 or ac is None or int(ac) <= 0:
            raise ValueError(
                f"LTX-2.5 config missing positive cross_attention_dim/audio_cross_attention_dim: ({vc!r}, {ac!r})"
            )
        return int(vc), int(ac)

    def _default_fps(self) -> float:
        fps = getattr(self._preset, "default_fps", None) if self._preset is not None else None
        if fps is None:
            fps = self.config.get("default_fps")
        if fps is None or float(fps) <= 0.0:
            raise ValueError(f"LTX-2.5 preset/config missing positive default_fps: {fps!r}")
        return float(fps)

    # ── Reference audio lifecycle ───────────────────────────────────────────

    def _validate_ref_audio_tensor(self, tokens: torch.Tensor) -> torch.Tensor:
        packed_ch = self._audio_packed_channels()
        aud_ch, mel_bins = self._audio_unpacked_geometry()
        if not torch.is_tensor(tokens):
            raise ValueError("LTX-2.5 ref_audio tokens must be a Tensor")
        if tokens.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"LTX-2.5 ref_audio needs float16/bfloat16/float32, got {tokens.dtype}")
        if not bool(torch.isfinite(tokens).all().item()):
            raise ValueError("LTX-2.5 ref_audio tokens must be finite")

        if tokens.ndim == _RANK_4D:
            if (
                int(tokens.shape[0]) != 1
                or int(tokens.shape[1]) != aud_ch
                or int(tokens.shape[2]) <= 0
                or int(tokens.shape[3]) != mel_bins
            ):
                raise ValueError(
                    f"LTX-2.5 4D ref_audio must be [1, {aud_ch}, La, {mel_bins}], got {tuple(tokens.shape)}"
                )
            return tokens.permute(0, 2, 1, 3).reshape(1, int(tokens.shape[2]), packed_ch).contiguous()

        if tokens.ndim == _RANK_3D:
            if int(tokens.shape[0]) != 1 or int(tokens.shape[1]) <= 0 or int(tokens.shape[2]) != packed_ch:
                raise ValueError(
                    f"LTX-2.5 3D ref_audio must be [1, La, {packed_ch}] with La > 0, got {tuple(tokens.shape)}"
                )
            return tokens

        raise ValueError(f"LTX-2.5 ref_audio must be 3D or 4D, got {tokens.ndim}D")

    def set_reference_audio(
        self,
        ref_audio: torch.Tensor | Mapping[str, Any] | None,
        *,
        waveform: Any = None,
        sample_rate: float | None = None,
        audio_keep_mask: Any = None,
    ) -> None:
        """Bind or clear reference audio tokens and optional waveform/mask (fail-closed if called mid-session)."""
        if self._session_is_open():
            raise RuntimeError(
                "LTX-2.5 ref_audio cannot be modified while a session is open; close the session first"
            )
        if self._handle.reference_audio_pending():
            raise RuntimeError("LTX-2.5 previous reference audio begin has pending copy completion")
        raw = _normalize_ref_audio_payload(ref_audio)
        if raw is None:
            self._handle.retain_reference_audio(None)
            self._ref_audio_state = None
            self._ref_audio_bound = False
            self._ref_audio_waveform = None
            self._ref_audio_sample_rate = None
            self._ref_audio_keep_mask = None
            return
        if waveform is not None:
            sr_val: float | None = _validate_positive_sample_rate(sample_rate, "sample_rate")
        elif sample_rate is not None:
            sr_val = _validate_positive_sample_rate(sample_rate, "sample_rate")
        else:
            sr_val = None
        validated = self._validate_ref_audio_tensor(raw)
        snap = validated.detach().to(device="cpu").clone()
        upload = snap.to(dtype=self.dtype).contiguous()
        if not bool(torch.isfinite(upload).all().item()):
            raise ValueError("LTX-2.5 normalized ref_audio overflowed target dtype")
        self._ref_audio_state = (raw, tuple(int(d) for d in validated.shape), validated.dtype, snap, upload)
        self._ref_audio_bound = False
        self._ref_audio_waveform = waveform
        self._ref_audio_sample_rate = sr_val
        self._ref_audio_keep_mask = audio_keep_mask

    def _reconcile_ref_audio_for_call(
        self,
        ref_audio_arg: Any,
        device: torch.device,
        opening: bool,
        *,
        require_preserved_sr: bool = False,
    ) -> bool:
        raw = _normalize_ref_audio_payload(ref_audio_arg)
        if raw is None:
            if self._ref_audio_state is None:
                return False
            if opening:
                # Re-upload bound ref audio onto active execution device.
                src, shape, dtype, snap, _ = self._ref_audio_state
                upload = snap.to(device=device, dtype=self.dtype).contiguous()
                self._ref_audio_state = (src, shape, dtype, snap, upload)
                self._ref_audio_bound = False
            return True

        validated = self._validate_ref_audio_tensor(raw)
        if not opening:
            state = self._ref_audio_state
            if state is None or not self._ref_audio_bound:
                raise RuntimeError("LTX-2.5 ref_audio binding requires starting a new session")
            src, shape, dtype, snap, _ = state
            if (
                raw is not src
                or tuple(int(d) for d in validated.shape) != shape
                or validated.dtype != dtype
                or not torch.equal(validated.detach().to(device="cpu"), snap)
            ):
                raise RuntimeError("LTX-2.5 ref_audio changed mid-session; start a new session")
            return True

        if self._handle.reference_audio_pending():
            raise RuntimeError("LTX-2.5 previous reference audio copy is still pending")
        snap = validated.detach().to(device="cpu").clone()
        upload = snap.to(device=device, dtype=self.dtype).contiguous()
        if not bool(torch.isfinite(upload).all().item()):
            raise ValueError("LTX-2.5 normalized ref_audio overflowed target dtype")
        prev_state = self._ref_audio_state
        same_bound = (
            prev_state is not None
            and raw is prev_state[0]
            and tuple(int(d) for d in validated.shape) == prev_state[1]
            and validated.dtype == prev_state[2]
            and torch.equal(snap, prev_state[3])
        )
        if require_preserved_sr and not same_bound:
            raise ValueError(
                "LTX-2.5 ref_audio_waveform requires a positive finite ref_audio_sample_rate"
            )
        self._ref_audio_state = (raw, tuple(int(d) for d in validated.shape), validated.dtype, snap, upload)
        self._ref_audio_bound = False
        if not same_bound:
            self._ref_audio_waveform = None
            self._ref_audio_sample_rate = None
            self._ref_audio_keep_mask = None
        return True

    def _end_session_if_open(self, *, preserve_cursor: bool = False) -> tuple[bool, bool]:
        was_open, ok = super()._end_session_if_open(preserve_cursor=preserve_cursor)
        pending = True
        hdl = getattr(self, "_handle", None)
        if hdl is not None:
            ref_fn = getattr(hdl, "reference_audio_pending", None)
            if callable(ref_fn):
                try:
                    pending = bool(ref_fn())
                except Exception:  # noqa: BLE001
                    pending = True
            else:
                pending = False
        if ok and not pending:
            self._ref_audio_bound = False
        self._bound_stg_blocks = ()
        self._bound_disable_av_cross_attn = False
        return was_open, ok

    def reset_request_state(self) -> None:
        """Clear per-request session, ref_audio (healing stuck pending borrows), STG, and cross-attn state."""
        super().reset_request_state()
        try:
            if not self._closed and self._handle is not None and self._handle.xfm is not None:
                if self._handle.reference_audio_pending():
                    self._handle.unload_sync()
                self.set_reference_audio(None)
            else:
                self._ref_audio_state = None
                self._ref_audio_bound = False
        finally:
            self._ref_audio_waveform = None
            self._ref_audio_sample_rate = None
            self._ref_audio_keep_mask = None
            self._bound_stg_blocks = ()
            self._bound_disable_av_cross_attn = False

    def _clear_ref_audio_state(self) -> None:
        self._ref_audio_state = None
        self._ref_audio_bound = False
        self._ref_audio_waveform = None
        self._ref_audio_sample_rate = None
        self._ref_audio_keep_mask = None

    def _clear_subclass_vram_caches(self) -> None:
        hdl = getattr(self, "_handle", None)
        if hdl is not None:
            ref_fn = getattr(hdl, "reference_audio_pending", None)
            if callable(ref_fn):
                try:
                    if bool(ref_fn()):
                        return
                except Exception:  # noqa: BLE001
                    return
        self._clear_ref_audio_state()

    def close(self) -> None:
        """Close session, destroy native handle, and unconditionally clear ref-audio caches once closed."""
        try:
            super().close()
        finally:
            if self._closed:
                self._clear_ref_audio_state()

    # ── Latent-level frozen audio restoration ───────────────────────────────

    @staticmethod
    def restore_frozen_audio(
        stage2_audio_latents: torch.Tensor,
        stage1_audio_latents: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Restore Stage-1 frozen audio latents where mask == 0, keeping Stage-2 where mask > 0."""
        return restore_frozen_audio(stage2_audio_latents, stage1_audio_latents, mask)

    # ── Geometry, context & timestep scale extraction ───────────────────────

    def _unpack_video_latent(
        self,
        hidden_states: torch.Tensor,
        *,
        num_frames: int | None,
        height: int | None,
        width: int | None,
    ) -> tuple[torch.Tensor, bool, int, int, int, int, int, int]:
        """Return (vid_tokens_3d, was_5d, batch, ppf, pph, ppw, pixel_h, pixel_w)."""
        vid_ch = self._video_channels()
        spatial_scale = self._spatial_scale()
        temporal_scale = self._temporal_scale()

        if hidden_states.ndim == _RANK_5D:
            batch, ch, ppf, pph, ppw = (int(d) for d in hidden_states.shape)
            if ch != vid_ch:
                raise ValueError(
                    f"LTX-2.5 5D hidden_states channels={ch} must match config.in_channels={vid_ch}"
                )
            n_tok = ppf * pph * ppw
            tokens = hidden_states.reshape(batch, ch, n_tok).transpose(1, 2).contiguous()
            return tokens, True, batch, ppf, pph, ppw, pph * spatial_scale, ppw * spatial_scale

        if hidden_states.ndim == _RANK_3D:
            batch, n_tok, ch = (int(d) for d in hidden_states.shape)
            if ch != vid_ch:
                raise ValueError(
                    f"LTX-2.5 3D hidden_states channels={ch} must match config.in_channels={vid_ch}"
                )
            if num_frames is None or height is None or width is None:
                raise ValueError(
                    "LTX-2.5 3D hidden_states requires num_frames, height, and width"
                )
            nf = int(num_frames)
            h_arg = int(height)
            w_arg = int(width)
            if nf <= 0 or h_arg <= 0 or w_arg <= 0:
                raise ValueError(
                    f"LTX-2.5 num_frames/height/width must be positive, got ({nf}, {h_arg}, {w_arg})"
                )

            if nf * h_arg * w_arg == n_tok:
                ppf, pph, ppw = nf, h_arg, w_arg
            else:
                cand_f = (nf - 1) // temporal_scale + 1 if (nf - 1) % temporal_scale == 0 else nf
                cand_h = h_arg // spatial_scale if h_arg % spatial_scale == 0 else h_arg
                cand_w = w_arg // spatial_scale if w_arg % spatial_scale == 0 else w_arg
                if cand_f * cand_h * cand_w == n_tok:
                    ppf, pph, ppw = cand_f, cand_h, cand_w
                elif nf * cand_h * cand_w == n_tok:
                    ppf, pph, ppw = nf, cand_h, cand_w
                else:
                    raise ValueError(
                        f"LTX-2.5 cannot reconcile 3D token count {n_tok} with "
                        f"num_frames={nf}, height={h_arg}, width={w_arg}"
                    )
            return hidden_states.contiguous(), False, batch, ppf, pph, ppw, pph * spatial_scale, ppw * spatial_scale

        raise ValueError(f"LTX-2.5 hidden_states must be 3D or 5D, got {hidden_states.ndim}D")

    def _unpack_audio_latent(
        self,
        audio_hidden_states: torch.Tensor | None,
        batch: int,
    ) -> tuple[torch.Tensor | None, bool, int]:
        """Return (aud_3d, was_4d, audio_rows)."""
        if audio_hidden_states is None:
            return None, False, 0
        packed_ch = self._audio_packed_channels()
        aud_ch, mel_bins = self._audio_unpacked_geometry()

        if audio_hidden_states.ndim == _RANK_4D:
            ab, ca, la, mel = (int(d) for d in audio_hidden_states.shape)
            if ab != batch or ca != aud_ch or mel != mel_bins or la <= 0:
                raise ValueError(
                    f"LTX-2.5 4D audio_hidden_states shape {tuple(audio_hidden_states.shape)} "
                    f"must be [{batch}, {aud_ch}, La>0, {mel_bins}]"
                )
            packed = audio_hidden_states.permute(0, 2, 1, 3).reshape(batch, la, packed_ch).contiguous()
            return packed, True, la

        if audio_hidden_states.ndim == _RANK_3D:
            ab, la, ch = (int(d) for d in audio_hidden_states.shape)
            if ab != batch or la <= 0 or ch != packed_ch:
                raise ValueError(
                    f"LTX-2.5 3D audio_hidden_states shape {tuple(audio_hidden_states.shape)} "
                    f"must be [{batch}, La>0, {packed_ch}]"
                )
            return audio_hidden_states.contiguous(), False, la

        raise ValueError(f"LTX-2.5 audio_hidden_states must be 3D or 4D, got {audio_hidden_states.ndim}D")

    def _prepare_context(
        self,
        encoder_hidden_states: torch.Tensor | None,
        audio_encoder_hidden_states: torch.Tensor | None,
        batch: int,
        unprocessed: bool,
    ) -> torch.Tensor:
        if encoder_hidden_states is None:
            raise ValueError("LTX-2.5 requires encoder_hidden_states")
        if encoder_hidden_states.ndim != _RANK_3D or int(encoder_hidden_states.shape[0]) != batch:
            raise ValueError(
                f"LTX-2.5 encoder_hidden_states must be 3D with batch={batch}, "
                f"got {tuple(encoder_hidden_states.shape)}"
            )

        if unprocessed:
            if self._connectors_path is None:
                raise RuntimeError(
                    "LTX-2.5 av_unprocessed_ctx=True requires a discovered or configured connectors_path"
                )
            return encoder_hidden_states.contiguous()

        vc_dim, ac_dim = self._context_dims()
        if audio_encoder_hidden_states is not None:
            if audio_encoder_hidden_states.ndim != _RANK_3D:
                raise ValueError(
                    f"LTX-2.5 audio_encoder_hidden_states must be 3D, got {audio_encoder_hidden_states.ndim}D"
                )
            if (
                int(audio_encoder_hidden_states.shape[0]) != batch
                or int(audio_encoder_hidden_states.shape[1]) != int(encoder_hidden_states.shape[1])
            ):
                raise ValueError(
                    f"LTX-2.5 audio_encoder_hidden_states shape {tuple(audio_encoder_hidden_states.shape)} "
                    f"must match batch and seq_len of encoder_hidden_states {tuple(encoder_hidden_states.shape)}"
                )
            if int(encoder_hidden_states.shape[2]) != vc_dim or int(audio_encoder_hidden_states.shape[2]) != ac_dim:
                raise ValueError(
                    f"LTX-2.5 processed context dims ({int(encoder_hidden_states.shape[2])}, "
                    f"{int(audio_encoder_hidden_states.shape[2])}) must match ({vc_dim}, {ac_dim})"
                )
            aud_aligned = audio_encoder_hidden_states.to(
                device=encoder_hidden_states.device,
                dtype=encoder_hidden_states.dtype,
            )
            return torch.cat([encoder_hidden_states, aud_aligned], dim=-1).contiguous()

        ctx_dim = int(encoder_hidden_states.shape[2])
        if ctx_dim not in (vc_dim, vc_dim + ac_dim):
            raise ValueError(
                f"LTX-2.5 processed encoder_hidden_states last dim={ctx_dim} "
                f"must be {vc_dim} or {vc_dim + ac_dim}"
            )
        return encoder_hidden_states.contiguous()

    def _extract_video_sigma_and_frame_scales(
        self,
        timestep: Any,
        sigma_override: Any,
        batch: int,
        ppf: int,
        pph: int,
        ppw: int,
    ) -> tuple[list[float], list[float] | None]:
        """Extract normalized per-batch sigmas and optional per-frame I2V frame_t_scales."""
        if sigma_override is not None and timestep is None:
            return self._extract_batch_sigmas(sigma_override, batch), None

        if not torch.is_tensor(timestep):
            base = self._normalize_scalar_sigma(
                float(sigma_override) if sigma_override is not None else float(timestep)
            )
            return [base] * batch, None

        t_det = timestep.detach().float()
        if t_det.ndim <= _RANK_1D:
            t_vals = t_det.reshape(-1).cpu().tolist()
            for v in t_vals:
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError("LTX-2.5 video timestep must be finite")
                if fv < 0.0:
                    raise ValueError("LTX-2.5 video timestep must be non-negative")
            if sigma_override is not None:
                return self._extract_batch_sigmas(sigma_override, batch), None
            if len(t_vals) == 0:
                raise ValueError("timestep tensor must be non-empty")
            if len(t_vals) == 1:
                return [self._normalize_scalar_sigma(float(t_vals[0]))] * batch, None
            if len(t_vals) >= batch:
                return [self._normalize_scalar_sigma(float(t_vals[i])) for i in range(batch)], None
            raise ValueError(f"timestep length {len(t_vals)} does not match batch size {batch}")

        # Multi-dimensional video_timestep: [B, N_vid], [B, F], or [B, F, H, W] / [B, C, F, H, W]
        if int(t_det.shape[0]) != batch:
            raise ValueError(
                f"LTX-2.5 multi-dim video_timestep batch {int(t_det.shape[0])} != {batch}"
            )
        frame_tokens = pph * ppw
        per_item_shape = tuple(int(d) for d in t_det.shape[1:])
        per_item_numel = int(t_det[0].numel()) if batch > 0 else 0

        if len(per_item_shape) == _RANK_4D:
            # [B, C, F, H, W] -> [B, F, C*H*W]
            if per_item_numel <= 0 or per_item_numel % ppf != 0:
                raise ValueError(
                    f"LTX-2.5 video_timestep per-item shape {per_item_shape} does not match "
                    f"ppf={ppf} or ppf*pph*ppw={ppf * frame_tokens}"
                )
            t_frames = t_det.movedim(2, 1).reshape(batch, ppf, -1)
        elif per_item_numel == ppf * frame_tokens:
            t_frames = t_det.reshape(batch, ppf, frame_tokens)
        elif per_item_numel == ppf:
            t_frames = t_det.reshape(batch, ppf, 1)
        else:
            raise ValueError(
                f"LTX-2.5 video_timestep per-item shape {per_item_shape} does not match "
                f"ppf={ppf} or ppf*pph*ppw={ppf * frame_tokens}"
            )

        # Single vectorized D2H sync for all batch items and frames (amin/amax propagate NaN/Inf).
        bounds = torch.stack([t_frames.amin(dim=-1), t_frames.amax(dim=-1)], dim=-1).cpu().tolist()
        ov_vals = (
            sigma_override.detach().float().reshape(-1).cpu().tolist()
            if sigma_override is not None and torch.is_tensor(sigma_override)
            else None
        )

        sigmas_out: list[float] = []
        per_batch_scales: list[list[float]] = []
        for b in range(batch):
            frame_bounds = bounds[b]
            raw_max = 0.0
            for lo_raw, hi_raw in frame_bounds:
                lo_f = float(lo_raw)
                hi_f = float(hi_raw)
                if not math.isfinite(lo_f) or not math.isfinite(hi_f):
                    raise ValueError("LTX-2.5 video timestep must be finite")
                if lo_f < 0.0 or hi_f < 0.0:
                    raise ValueError("LTX-2.5 video timestep must be non-negative")
                if hi_f > raw_max:
                    raw_max = hi_f

            if sigma_override is not None:
                if ov_vals is not None:
                    ov = float(ov_vals[b] if len(ov_vals) > 1 else ov_vals[0])
                else:
                    ov = float(sigma_override)
                sig_norm = self._normalize_scalar_sigma(ov)
                scale_denom = ov if ov > 0.0 else raw_max
            else:
                sig_norm = self._normalize_scalar_sigma(raw_max)
                scale_denom = raw_max
            sigmas_out.append(sig_norm)

            scales_b: list[float] = []
            for f, (lo_raw, hi_raw) in enumerate(frame_bounds):
                if scale_denom > 0.0:
                    lo = float(lo_raw) / scale_denom
                    hi = float(hi_raw) / scale_denom
                else:
                    lo = 1.0
                    hi = 1.0
                if hi - lo > _FRAME_SCALE_VARIANCE_TOL:
                    raise ValueError(
                        f"LTX-2.5 video_timestep varies within latent frame {f} "
                        f"(spread={hi - lo:.6g} > {_FRAME_SCALE_VARIANCE_TOL}); per-frame scales only"
                    )
                scales_b.append(max(0.0, min(1.0, hi)))
            per_batch_scales.append(scales_b)

        if batch > 1 and any(s != per_batch_scales[0] for s in per_batch_scales[1:]):
            raise ValueError("LTX-2.5 video_timestep per-frame scales must match across batch items")

        final_scales = per_batch_scales[0]
        if all(v >= _FULL_DENOISE_EPS for v in final_scales):
            return sigmas_out, None
        return sigmas_out, final_scales

    def _extract_audio_frame_scales(
        self,
        audio_timestep: Any,
        video_sigmas: list[float],
        batch: int,
        audio_rows: int,
    ) -> list[float] | None:
        if audio_timestep is None or audio_rows <= 0:
            return None
        if not torch.is_tensor(audio_timestep):
            _ = self._normalize_scalar_sigma(float(audio_timestep))
            return None

        at = audio_timestep.detach().float()
        if at.ndim <= _RANK_1D:
            at_vals = at.reshape(-1).cpu().tolist()
            for val in at_vals:
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError("LTX-2.5 audio_timestep must be finite")
                if fv < 0.0:
                    raise ValueError("LTX-2.5 audio_timestep must be non-negative")
                _ = self._normalize_scalar_sigma(fv)
            return None

        if int(at.shape[0]) != batch:
            raise ValueError(
                f"LTX-2.5 audio_timestep batch {int(at.shape[0])} != {batch}"
            )
        aud_ch, mel_bins = self._audio_unpacked_geometry()
        per_item_shape = tuple(int(d) for d in at.shape[1:])
        per_item_numel = int(at[0].numel()) if batch > 0 else 0

        if len(per_item_shape) == _RANK_3D and per_item_shape == (aud_ch, audio_rows, mel_bins):
            at_rows = at.movedim(2, 1).reshape(batch, audio_rows, aud_ch * mel_bins)
        elif len(per_item_shape) == _RANK_2D and per_item_shape[0] == audio_rows and per_item_shape[1] > 0:
            at_rows = at
        elif per_item_numel == audio_rows:
            at_rows = at.reshape(batch, audio_rows, 1)
        elif per_item_numel > 0 and per_item_numel % audio_rows == 0:
            at_rows = at.reshape(batch, audio_rows, per_item_numel // audio_rows)
        else:
            raise ValueError(
                f"LTX-2.5 audio_timestep per-item shape {per_item_shape} does not align with audio_rows={audio_rows}"
            )

        # Single vectorized D2H sync for all batch items and audio rows (amin/amax propagate NaN/Inf).
        bounds = torch.stack([at_rows.amin(dim=-1), at_rows.amax(dim=-1)], dim=-1).cpu().tolist()

        per_batch_scales: list[list[float]] = []
        for b in range(batch):
            row_bounds = bounds[b]
            raw_max = 0.0
            for lo_raw, hi_raw in row_bounds:
                lo_f = float(lo_raw)
                hi_f = float(hi_raw)
                if not math.isfinite(lo_f) or not math.isfinite(hi_f):
                    raise ValueError("LTX-2.5 audio_timestep must be finite")
                if lo_f < 0.0 or hi_f < 0.0:
                    raise ValueError("LTX-2.5 audio_timestep must be non-negative")
                if hi_f > raw_max:
                    raw_max = hi_f

            denom = raw_max if raw_max > 0.0 else video_sigmas[b]
            scales_b: list[float] = []
            for r, (lo_raw, hi_raw) in enumerate(row_bounds):
                if denom > 0.0:
                    lo = float(lo_raw) / denom
                    hi = float(hi_raw) / denom
                else:
                    lo = 1.0
                    hi = 1.0
                if hi - lo > _FRAME_SCALE_VARIANCE_TOL:
                    raise ValueError(
                        f"LTX-2.5 audio_timestep varies within audio row {r} "
                        f"(spread={hi - lo:.6g} > {_FRAME_SCALE_VARIANCE_TOL}); per-audio-frame scales only"
                    )
                scales_b.append(max(0.0, min(1.0, hi)))
            per_batch_scales.append(scales_b)

        if batch > 1 and any(s != per_batch_scales[0] for s in per_batch_scales[1:]):
            raise ValueError("LTX-2.5 audio_timestep per-row scales must match across batch items")

        final_scales = per_batch_scales[0]
        if all(v >= _FULL_DENOISE_EPS for v in final_scales):
            return None
        return final_scales

    # ── Forward pass ────────────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        audio_encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | float | int | None = None,
        audio_timestep: torch.Tensor | float | int | None = None,
        sigma: torch.Tensor | float | int | None = None,
        num_frames: int | None = None,
        height: int | None = None,
        width: int | None = None,
        fps: float | None = None,
        av_unprocessed_ctx: bool | None = None,
        ref_audio: torch.Tensor | Mapping[str, Any] | None = None,
        spatio_temporal_guidance_blocks: Sequence[int] | None = None,
        stg_blocks: Sequence[int] | None = None,
        isolate_modalities: bool | None = None,
        disable_av_cross_attn: bool | None = None,
        return_dict: bool = True,
        *,
        ref_audio_waveform: Any = None,
        ref_audio_sample_rate: float | None = None,
        audio_keep_mask: Any = None,
        ref_pixels: Sequence[Any] | None = None,
        ref_keep_masks: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor, ...]:
        """Run one LTX-2.5 AV denoising step via qf_xfm_step_av."""
        for forbidden in (
            "text_keep_plan",
            "step_ref_keep_masks",
            "cond_select_schedule",
        ):
            if kwargs.get(forbidden) is not None:
                raise ValueError(f"LTX-2.5 does not support '{forbidden}' conditioning")
        if ref_audio_sample_rate is not None:
            ref_audio_sample_rate = _validate_positive_sample_rate(
                ref_audio_sample_rate, "ref_audio_sample_rate"
            )
        if ref_audio_waveform is not None and ref_audio_sample_rate is None and self._ref_audio_sample_rate is None:
            raise ValueError(
                "LTX-2.5 ref_audio_waveform requires a positive finite ref_audio_sample_rate"
            )
        if "video_timestep" in kwargs and timestep is None:
            timestep = kwargs.pop("video_timestep")
        if timestep is None and sigma is None:
            raise ValueError("LTX-2.5 forward requires timestep or sigma")

        eff_unprocessed = self._av_unprocessed_ctx if av_unprocessed_ctx is None else bool(av_unprocessed_ctx)
        raw_stg = (
            spatio_temporal_guidance_blocks
            if spatio_temporal_guidance_blocks is not None
            else stg_blocks
        )
        cur_stg = _normalize_stg_blocks(raw_stg)
        if isolate_modalities is not None and disable_av_cross_attn is not None:
            if bool(isolate_modalities) != bool(disable_av_cross_attn):
                raise ValueError("Conflicting values for isolate_modalities and disable_av_cross_attn")
        cur_disable_av = bool(
            isolate_modalities if isolate_modalities is not None else (disable_av_cross_attn or False)
        )

        orig_vid_dtype = hidden_states.dtype
        orig_aud_dtype = audio_hidden_states.dtype if audio_hidden_states is not None else orig_vid_dtype
        dev = hidden_states.device

        vid_3d, vid_was_5d, batch, ppf, pph, ppw, pixel_h, pixel_w = self._unpack_video_latent(
            hidden_states,
            num_frames=num_frames,
            height=height,
            width=width,
        )
        aud_3d, aud_was_4d, audio_rows = self._unpack_audio_latent(audio_hidden_states, batch)
        ctx = self._prepare_context(
            encoder_hidden_states,
            audio_encoder_hidden_states,
            batch,
            eff_unprocessed,
        )

        sigmas, frame_t_scales = self._extract_video_sigma_and_frame_scales(
            timestep, sigma, batch, ppf, pph, ppw
        )
        audio_frame_t_scales = self._extract_audio_frame_scales(
            audio_timestep, sigmas, batch, audio_rows
        )

        temporal_scale = self._temporal_scale()
        eff_num_frames = (
            int(num_frames)
            if (num_frames is not None and not vid_was_5d and int(num_frames) == (ppf - 1) * temporal_scale + 1)
            else ((ppf - 1) * temporal_scale + 1)
        )
        eff_fps = self._default_fps() if fps is None else float(fps)
        if not math.isfinite(eff_fps) or eff_fps <= 0.0:
            raise ValueError(f"LTX-2.5 fps must be finite and positive, got {eff_fps!r}")

        # Mid-session STG / isolate_modalities guard.
        if self._session_is_open() and (
            cur_stg != self._bound_stg_blocks or cur_disable_av != self._bound_disable_av_cross_attn
        ):
            if not self.allow_stg_session_reset:
                raise RuntimeError(
                    "LTX-2.5 spatio_temporal_guidance_blocks / isolate_modalities cannot change mid-session "
                    "(set allow_stg_session_reset=True to safely close and reopen the session)"
                )
            self._end_session_if_open()

        opening = not self._session_is_open()
        ref_active = self._reconcile_ref_audio_for_call(
            ref_audio,
            dev,
            opening,
            require_preserved_sr=(ref_audio_waveform is not None and ref_audio_sample_rate is None),
        )
        if ref_audio_waveform is not None and ref_audio_sample_rate is None and self._ref_audio_sample_rate is None:
            raise ValueError(
                "LTX-2.5 ref_audio_waveform requires a positive finite ref_audio_sample_rate"
            )

        act_dtype = self.dtype if self.dtype in (torch.float16, torch.bfloat16, torch.float32) else orig_vid_dtype
        vid_in = vid_3d if vid_3d.dtype == act_dtype else vid_3d.to(dtype=act_dtype)
        ctx_in = ctx if (ctx.dtype == act_dtype and ctx.device == dev) else ctx.to(device=dev, dtype=act_dtype)

        vid_ch = self._video_channels()
        aud_pack = self._audio_packed_channels()
        aud_ch, mel_bins = self._audio_unpacked_geometry()
        out_vid_3d = torch.empty_like(vid_in)
        out_aud_3d = (
            torch.empty((batch, audio_rows, aud_pack), dtype=torch.float32, device=dev)
            if aud_3d is not None
            else None
        )

        eff_plan = condition_keep_plan if condition_keep_plan is not None else self._active_condition_keep_plan
        if eff_plan is not None and eff_plan.text_keep_plan_wire_dict() is not None:
            raise ValueError("LTX-2.5 does not support 'text_keep_plan' conditioning")
        eff_cfg, is_auto = self._resolve_effective_condition_select(condition_select)
        eff_aud_cfg = (
            eff_cfg.audio
            if (eff_cfg is not None and isinstance(eff_cfg.audio, AudioSelectConfig))
            else None
        )

        # Resolve RefAudio keep mask (cond_index=0, orig_frames=ref_audio_rows)
        audio_keep_b64: str | None = None
        if ref_active and self._ref_audio_state is not None:
            ref_upload = self._ref_audio_state[-1]
            ref_audio_rows = int(ref_upload.shape[1])
            eff_audio_mask = audio_keep_mask if audio_keep_mask is not None else self._ref_audio_keep_mask
            plan_audio_b64: str | None = None
            if eff_plan is not None and eff_plan.audio_entries:
                if len(eff_plan.audio_entries) != 1 or eff_plan.audio_entries[0].cond_index != 0:
                    raise ValueError(
                        "LTX-2.5 condition_keep_plan.audio_entries must contain a single entry with cond_index=0"
                    )
                aent = eff_plan.audio_entries[0]
                if aent.orig_frames != ref_audio_rows:
                    raise ValueError(
                        f"LTX-2.5 condition_keep_plan audio orig_frames ({aent.orig_frames}) != {ref_audio_rows}"
                    )
                plan_audio_b64 = aent.audio_keep_mask_b64

            if eff_audio_mask is not None or plan_audio_b64 is not None:
                if ref_audio_rows > MAX_LTX25_AUDIO_ROWS:
                    raise ValueError(
                        f"LTX-2.5 ref_audio rows ({ref_audio_rows}) exceeds maximum {MAX_LTX25_AUDIO_ROWS}"
                    )
                if eff_audio_mask is not None:
                    explicit_aud_b64 = CustomAudioMaskProvider().compute_entry(
                        eff_audio_mask,
                        cond_index=0,
                        orig_frames=ref_audio_rows,
                        config=eff_aud_cfg if eff_aud_cfg is not None else AudioSelectConfig(),
                    ).audio_keep_mask_b64
                    if plan_audio_b64 is not None and plan_audio_b64 != explicit_aud_b64:
                        raise ValueError(
                            "LTX-2.5 conflicting explicit audio_keep_mask and condition_keep_plan"
                        )
                    audio_keep_b64 = explicit_aud_b64
                else:
                    audio_keep_b64 = plan_audio_b64
            elif (
                eff_cfg is not None
                and eff_cfg.enabled
                and eff_aud_cfg is not None
                and eff_aud_cfg.enabled
            ):
                eff_wf = ref_audio_waveform if ref_audio_waveform is not None else self._ref_audio_waveform
                eff_sr = (
                    ref_audio_sample_rate
                    if ref_audio_sample_rate is not None
                    else self._ref_audio_sample_rate
                )
                is_custom_aud = (
                    eff_cfg.provider == "custom_mask" and eff_aud_cfg.custom_masks is not None
                )
                if (eff_wf is not None and eff_sr is not None) or is_custom_aud:
                    if ref_audio_rows > MAX_LTX25_AUDIO_ROWS:
                        raise ValueError(
                            f"LTX-2.5 ref_audio rows ({ref_audio_rows}) exceeds maximum {MAX_LTX25_AUDIO_ROWS}"
                        )
                    a_task: dict[str, Any] = {
                        "cond_index": 0,
                        "orig_frames": ref_audio_rows,
                    }
                    if eff_wf is not None and eff_sr is not None:
                        a_task["waveform"] = eff_wf
                        a_task["sample_rate"] = float(eff_sr)
                    computed_audio = compute_audio_condition_masks_parallel([a_task], config=eff_cfg)
                    if computed_audio:
                        aent = computed_audio[0]
                        drop_frac = float(aent.orig_frames - aent.kept_frames) / float(
                            max(1, aent.orig_frames)
                        )
                        if (not is_auto) or drop_frac >= _AUTO_AUDIO_MIN_DROP_FRAC:
                            audio_keep_b64 = aent.audio_keep_mask_b64
                elif is_auto:
                    if not self._warned_missing_ref_audio_waveform:
                        self._warned_missing_ref_audio_waveform = True
                        warnings.warn(
                            "LTX-2.5 refs_speedup is enabled with reference audio, but no waveform/"
                            "sample_rate was provided; keeping all reference audio frames.",
                            UserWarning,
                            stacklevel=2,
                        )
                else:
                    raise ValueError(
                        "LTX-2.5 explicit audio condition_select requires ref_audio_waveform and "
                        "ref_audio_sample_rate (or audio_keep_mask)"
                    )

        def _resolve_frozen_video_and_schedule(
            batch_index: int,
        ) -> tuple[list[dict[str, Any] | None] | None, dict[str, Any] | None, tuple[Any, ...]]:
            strict_frozen_frames = _count_strict_frozen_frames(
                frame_t_scales, ppf=ppf, batch_index=batch_index
            )
            has_explicit_vid_mask = (
                (ref_keep_masks is not None and len(ref_keep_masks) > 0)
                or (self._active_ref_keep_masks is not None and len(self._active_ref_keep_masks) > 0)
                or (eff_plan is not None and len(eff_plan.entries) > 0)
            )
            step_ref_masks: list[dict[str, Any] | None] | None = None
            vid_sched: dict[str, Any] | None = None
            if strict_frozen_frames <= 0:
                if has_explicit_vid_mask:
                    raise ValueError(
                        "LTX-2.5 video ref_keep_masks / condition_keep_plan requires leading frozen "
                        "frames (frame_t_scales == 0.0)"
                    )
            else:
                if ref_pixels is not None:
                    eff_px = ref_pixels
                else:
                    tl_px = getattr(self._thread_local_ref_pixels, "pixels", _SCOPE_UNSET)
                    eff_px = self._active_ref_pixels if tl_px is _SCOPE_UNSET else tl_px
                use_is_video = bool(strict_frozen_frames > 1 or _is_video_5d_or_multiframe(eff_px))
                virtual_ref = torch.empty((1, 1, strict_frozen_frames, pph, ppw), device="meta")
                step_ref_masks, vid_sched = self._resolve_step_ref_select_options(
                    refs=[virtual_ref],
                    ref_keep_masks=ref_keep_masks,
                    ref_pixels=ref_pixels,
                    condition_keep_plan=condition_keep_plan,
                    condition_select=condition_select,
                    ref_patch_size=1,
                    is_video=use_is_video,
                    temporal_grid=(temporal_scale, None),
                )

            eff_sched: dict[str, Any] | None = None
            if audio_keep_b64 is not None or step_ref_masks is not None:
                if vid_sched is not None:
                    eff_sched = vid_sched
                elif eff_plan is not None:
                    eff_sched = eff_plan.schedule.to_wire_dict()
                else:
                    eff_sched = self._active_cond_select_schedule_wire(
                        eff_plan, condition_select=condition_select
                    ) or {"mode": "static", "dense_tail_steps": 0}

            masks_sig = (
                tuple(
                    (int(m["orig_tokens"]), str(m["keep_mask_b64"])) if m is not None else None
                    for m in step_ref_masks
                )
                if step_ref_masks is not None
                else None
            )
            sched_sig = (
                (eff_sched.get("mode"), eff_sched.get("dense_tail_steps"))
                if eff_sched is not None
                else None
            )
            return step_ref_masks, eff_sched, (audio_keep_b64, masks_sig, sched_sig)

        geom_key_base = (
            ppf,
            pph,
            ppw,
            audio_rows,
            eff_unprocessed,
            tuple(frame_t_scales) if frame_t_scales is not None else None,
            tuple(audio_frame_t_scales) if audio_frame_t_scales is not None else None,
            cur_stg,
            cur_disable_av,
            ref_active,
        )
        stream_ptr = self._producer_stream_ptr(vid_in)
        cond_qf_dtype = _torch_dtype_to_qf(ctx_in.dtype)

        raw_attn_mask = kwargs.get("attention_mask")
        if raw_attn_mask is None:
            raw_attn_mask = kwargs.get("encoder_attention_mask")

        def _is_ltx_cfg_parallel_base_eligible() -> bool:
            if (
                batch != 2
                or not self.supports_cfg_parallel()
                or self._parallel_rank_pin is not None
                or sigmas[0] != sigmas[1]
            ):
                return False
            if frame_t_scales is not None and len(frame_t_scales) == 2 * ppf:
                if list(frame_t_scales[:ppf]) != list(frame_t_scales[ppf:]):
                    return False
            if audio_frame_t_scales is not None and audio_rows > 0 and len(audio_frame_t_scales) == 2 * audio_rows:
                if list(audio_frame_t_scales[:audio_rows]) != list(audio_frame_t_scales[audio_rows:]):
                    return False
            return True

        def _has_symmetric_ltx_legacy_context() -> bool:
            if isinstance(raw_attn_mask, torch.Tensor) and raw_attn_mask.ndim >= 2 and int(raw_attn_mask.shape[0]) == batch:
                if not torch.equal(raw_attn_mask[0].ne(0), raw_attn_mask[1].ne(0)):
                    return False
            elif ctx_in.device.type == "cpu":
                active0 = int(ctx_in[0].ne(0).any(dim=-1).sum().item())
                active1 = int(ctx_in[1].ne(0).any(dim=-1).sum().item())
                if active0 != active1:
                    return False
            return True

        def _prepare_ltx_step_opts(
            item_batch: int,
            single_cond_group: bool,
            *,
            batch_index: int = 0,
            step_ref_masks: list[dict[str, Any] | None] | None = None,
            eff_sched: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            opts = self._build_base_session_options(
                has_refs=False,
                batch=item_batch,
                single_cond_group=single_cond_group,
            )
            opts["num_frames"] = int(eff_num_frames)
            opts["fps"] = float(eff_fps)
            opts["av_unprocessed_ctx"] = bool(eff_unprocessed)
            if aud_3d is not None:
                opts["audio_dims"] = [int(item_batch), int(audio_rows), int(aud_pack)]
            if frame_t_scales is not None:
                if item_batch == 1 and batch > 1 and len(frame_t_scales) == batch * ppf:
                    start = batch_index * ppf
                    opts["frame_t_scales"] = list(frame_t_scales[start : start + ppf])
                else:
                    opts["frame_t_scales"] = list(frame_t_scales)
            if audio_frame_t_scales is not None:
                opts["audio_frame_t_scales"] = list(audio_frame_t_scales)
            if cur_stg:
                opts["stg_blocks"] = list(cur_stg)
            if cur_disable_av:
                opts["disable_av_cross_attn"] = True
            if step_ref_masks is not None:
                opts["step_ref_keep_masks"] = step_ref_masks
            if eff_sched is not None:
                opts["cond_select_schedule"] = eff_sched
            return opts

        b2_dispatched = False
        if _is_ltx_cfg_parallel_base_eligible():
            idx1 = 1 if int(encoder_hidden_states.shape[0]) > 1 else 0
            mask_t = raw_attn_mask if isinstance(raw_attn_mask, torch.Tensor) else None
            sig_i = sigmas[0]
            b2_step_masks, b2_sched, b2_cs_sig = _resolve_frozen_video_and_schedule(0)
            geom_key_b2 = geom_key_base + b2_cs_sig
            opts = _prepare_ltx_step_opts(
                2,
                False,
                batch_index=0,
                step_ref_masks=b2_step_masks,
                eff_sched=b2_sched,
            )

            before_cb = None
            after_cb = None
            if ref_active and self._ref_audio_state is not None:
                upload = self._ref_audio_state[-1]
                av_entry_b2: dict[str, Any] = {
                    "kind": "audio",
                    "audio_latent_ptr": hex(upload.data_ptr()),
                    "audio_latent_dims": [int(d) for d in upload.shape],
                    "audio_latent_dtype": int(_torch_dtype_to_qf(upload.dtype)),
                }
                if audio_keep_b64 is not None:
                    av_entry_b2["audio_keep_mask_b64"] = audio_keep_b64
                opts["av_conds"] = [av_entry_b2]

                def _before_ref_b2(u: torch.Tensor = upload) -> None:
                    self._handle.retain_reference_audio(u)

                def _after_ref_b2() -> None:
                    self._handle.reference_audio_copy_completed()
                    self._ref_audio_bound = True

                before_cb = _before_ref_b2
                after_cb = _after_ref_b2

            supports_pairs = self._engine_supports_cfg_context_pairs()
            if supports_pairs:
                c0_slice, c1_slice = self._slice_b2_cfg_contexts(ctx_in, attention_mask=raw_attn_mask)
                seq0 = int(c0_slice.shape[1])
                seq1 = int(c1_slice.shape[1])
                fp0 = (self._context_fingerprint((encoder_hidden_states, audio_encoder_hidden_states, mask_t), 0), seq0)
                fp1 = (self._context_fingerprint((encoder_hidden_states, audio_encoder_hidden_states, mask_t), idx1), seq1)

                def _exec_ltx_b2(step_idx: int, total_steps: int, ctx_key: int, ci_b2: torch.Tensor) -> None:
                    vi = vid_in.contiguous()
                    vo = self._ensure_scratch("ltx25_vid_out", tuple(vi.shape), vi.dtype, dev)
                    self._bound_stg_blocks = cur_stg
                    self._bound_disable_av_cross_attn = cur_disable_av
                    if aud_3d is not None and out_aud_3d is not None:
                        ai = aud_3d.to(device=dev, dtype=torch.float32).contiguous()
                        ao = self._ensure_scratch("ltx25_aud_out", (2, audio_rows, aud_pack), torch.float32, dev)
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
                            audio_scale=1.0,
                            audio_reference_active=1 if (ref_active and self._ref_audio_bound) else 0,
                            producer_stream=stream_ptr,
                        )
                        out_aud_3d.copy_(ao)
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
                    out_vid_3d.copy_(vo)

                b2_dispatched = self._run_cfg_parallel_b2(
                    c0=c0_slice,
                    c1=c1_slice,
                    sig0_id=fp0,
                    sig1_id=fp1,
                    sigma=sig_i,
                    opts=opts,
                    geometry_key=geom_key_b2,
                    width=pixel_w,
                    height=pixel_h,
                    producer_stream=stream_ptr,
                    prepare_and_run=_exec_ltx_b2,
                    allow_busy_retry=not ref_active,
                    use_ctx_identity_factory=True,
                    before_begin=before_cb,
                    after_begin=after_cb,
                )
            elif _has_symmetric_ltx_legacy_context():
                b2_dispatched = True
                legacy_seq = int(ctx_in.shape[1])
                with self._step_error_cleanup():
                    vi = vid_in.contiguous()
                    vo = self._ensure_scratch("ltx25_vid_out", tuple(vi.shape), vi.dtype, dev)
                    ci = ctx_in.contiguous()
                    step_idx, total_steps, ctx_key = self._ensure_session_step(
                        width=pixel_w,
                        height=pixel_h,
                        sigma=sig_i,
                        max_context_dims=self._max_context_dims_for(ci),
                        cond_dtype=cond_qf_dtype,
                        options=opts,
                        geometry_key=geom_key_b2,
                        ctx_identity_factory=lambda: (
                            "b2_cfg",
                            self._context_fingerprint((encoder_hidden_states, audio_encoder_hidden_states, mask_t), 0),
                            self._context_fingerprint((encoder_hidden_states, audio_encoder_hidden_states, mask_t), idx1),
                            legacy_seq,
                            legacy_seq,
                        ),
                        producer_stream=stream_ptr,
                        allow_busy_retry=not ref_active,
                        before_begin=before_cb,
                        after_begin=after_cb,
                    )
                    self._bound_stg_blocks = cur_stg
                    self._bound_disable_av_cross_attn = cur_disable_av

                    if aud_3d is not None and out_aud_3d is not None:
                        ai = aud_3d.to(device=dev, dtype=torch.float32).contiguous()
                        ao = self._ensure_scratch("ltx25_aud_out", (2, audio_rows, aud_pack), torch.float32, dev)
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
                            audio_scale=1.0,
                            audio_reference_active=1 if (ref_active and self._ref_audio_bound) else 0,
                            producer_stream=stream_ptr,
                        )
                        out_aud_3d.copy_(ao)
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
                out_vid_3d.copy_(vo)

        if not b2_dispatched:
            for i in range(batch):
                with self._step_error_cleanup():
                    vi = vid_in[i : i + 1].contiguous()
                    vo = self._ensure_scratch("ltx25_vid_out", tuple(vi.shape), vi.dtype, dev)
                    ci = ctx_in[i : i + 1].contiguous()
                    sig_i = sigmas[i]
                    b1_step_masks, b1_sched, b1_cs_sig = _resolve_frozen_video_and_schedule(i)
                    geom_key_i = geom_key_base + b1_cs_sig
                    opts = _prepare_ltx_step_opts(
                        1,
                        batch == 1,
                        batch_index=i,
                        step_ref_masks=b1_step_masks,
                        eff_sched=b1_sched,
                    )

                    before_cb = None
                    after_cb = None
                    if ref_active and self._ref_audio_state is not None:
                        upload = self._ref_audio_state[-1]
                        av_entry_b1: dict[str, Any] = {
                            "kind": "audio",
                            "audio_latent_ptr": hex(upload.data_ptr()),
                            "audio_latent_dims": [int(d) for d in upload.shape],
                            "audio_latent_dtype": int(_torch_dtype_to_qf(upload.dtype)),
                        }
                        if audio_keep_b64 is not None:
                            av_entry_b1["audio_keep_mask_b64"] = audio_keep_b64
                        opts["av_conds"] = [av_entry_b1]

                        def _before_ref(u: torch.Tensor = upload) -> None:
                            self._handle.retain_reference_audio(u)

                        def _after_ref() -> None:
                            self._handle.reference_audio_copy_completed()
                            self._ref_audio_bound = True

                        before_cb = _before_ref
                        after_cb = _after_ref

                    step_idx, total_steps, ctx_key = self._ensure_session_step(
                        width=pixel_w,
                        height=pixel_h,
                        sigma=sig_i,
                        max_context_dims=self._max_context_dims_for(ci),
                        cond_dtype=cond_qf_dtype,
                        options=opts,
                        geometry_key=geom_key_i,
                        ctx_identity_factory=lambda idx=i: self._context_fingerprint(
                            (encoder_hidden_states, audio_encoder_hidden_states), idx
                        ),
                        producer_stream=stream_ptr,
                        allow_busy_retry=not ref_active,
                        before_begin=before_cb,
                        after_begin=after_cb,
                    )
                    self._bound_stg_blocks = cur_stg
                    self._bound_disable_av_cross_attn = cur_disable_av

                    if aud_3d is not None and out_aud_3d is not None:
                        ai = aud_3d[i : i + 1].to(device=dev, dtype=torch.float32).contiguous()
                        ao = self._ensure_scratch("ltx25_aud_out", (1, audio_rows, aud_pack), torch.float32, dev)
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
                            audio_scale=1.0,
                            audio_reference_active=1 if (ref_active and self._ref_audio_bound) else 0,
                            producer_stream=stream_ptr,
                        )
                        out_aud_3d[i : i + 1] = ao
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
                out_vid_3d[i : i + 1] = vo

        if vid_was_5d:
            vid_out = out_vid_3d.transpose(1, 2).reshape(batch, vid_ch, ppf, pph, ppw).to(dtype=orig_vid_dtype)
        else:
            vid_out = out_vid_3d.to(dtype=orig_vid_dtype)

        if out_aud_3d is not None:
            if aud_was_4d:
                aud_out = (
                    out_aud_3d.reshape(batch, audio_rows, aud_ch, mel_bins)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .to(dtype=orig_aud_dtype)
                )
            else:
                aud_out = out_aud_3d.to(dtype=orig_aud_dtype)
            return (vid_out, aud_out)

        if return_dict:
            return Transformer2DModelOutput(sample=vid_out)
        return (vid_out,)
