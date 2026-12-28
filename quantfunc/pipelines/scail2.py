"""SCAIL-2 (14B video-only) pipeline, mask extraction, CLIP feature cache, and loader."""

from __future__ import annotations

import hashlib
import inspect
import math
import os
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from quantfunc.core._pipe_hooks import _get_hook_state
from quantfunc.core.session import StagedSchedule, is_stochastic_scheduler
from quantfunc.core.sol import SolConfig
from quantfunc.core.tensor_bytes import tensor_cpu_bytes_view
from quantfunc.models.scail2 import (
    QuantFuncScail2Transformer3DModel,
    validate_scail2_rope_options,
)
from quantfunc.pipelines._common import (
    _TRANSFORMER_LOAD_KWARGS,
    apply_loader_accel_options,
    apply_loader_refine_options,
    build_loader_xfm_accel_kwargs,
    finalize_pipeline_load,
    normalize_pixels_to_neg1_1,
    infer_module_device_dtype,
    resolve_pipeline_execution_device,
    resolve_pipeline_parallel_args,
    validate_loader_accel_options,
    validate_loader_refine_options,
)
from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline
from quantfunc.pipelines.wan import _WAN21_LATENTS_MEAN, _WAN21_LATENTS_STD
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    bypass_explicit_sigma_shift,
)
from quantfunc.sampling.sigmas import build_linear_sigmas

SCAIL2_DEFAULT_SHIFT: float = 5.0
SCAIL2_DEFAULT_STEPS: int = 40
SCAIL2_DEFAULT_GUIDANCE_SCALE: float = 5.0
SCAIL2_DEFAULT_FPS: float = 16.0
SCAIL2_DEFAULT_WIDTH: int = 512
SCAIL2_DEFAULT_HEIGHT: int = 896
SCAIL2_DEFAULT_LENGTH: int = 81
SCAIL2_DEFAULT_OVERLAP: int = 5
SCAIL2_MASK_ON_THRESH: float = 225.0 / 255.0
SCAIL2_REF_MATTE_THRESH: float = 0.1

SCAIL2_CLIP_CACHE_MAX_ENTRIES: int = 4
SCAIL2_CLIP_CACHE_MAX_ENTRY_BYTES: int = 4 * 1024 * 1024
SCAIL2_CLIP_CACHE_MAX_TOTAL_BYTES: int = 64 * 1024 * 1024

_VALID_OUTPUT_TYPES: tuple[str, ...] = ("pt", "latent", "np")
_MASK_DOWNSAMPLE_STEPS: int = 3
_MASK_TEMPORAL_STRIDE: int = 4
_MASK_CHANNELS: int = 28


def build_scail2_sigmas(
    num_steps: int = SCAIL2_DEFAULT_STEPS,
    shift: float = SCAIL2_DEFAULT_SHIFT,
) -> list[float]:
    """Build shifted FlowMatch sigmas for SCAIL-2 (``num_steps + 1`` entries ending in ``0.0``)."""
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"SCAIL-2 num_steps must be a positive int, got {num_steps!r}")
    if isinstance(shift, bool) or not isinstance(shift, int | float):
        raise ValueError(f"SCAIL-2 shift must be a finite positive number, got {shift!r}")
    f_shift = float(shift)
    if not math.isfinite(f_shift) or f_shift <= 0.0:
        raise ValueError(f"SCAIL-2 shift must be finite and > 0, got {shift!r}")
    return build_linear_sigmas(num_steps, shift=f_shift)


def _resize_nhwc_center(
    frames: torch.Tensor,
    target_h: int,
    target_w: int,
    mode: str,
) -> torch.Tensor:
    """Resize ``[N, H, W, C]`` frames with center crop to match aspect ratio."""
    if not torch.is_tensor(frames) or frames.ndim != 4:
        raise ValueError(f"SCAIL-2 expected 4D NHWC tensor, got {type(frames).__name__}")
    th = int(target_h)
    tw = int(target_w)
    if th <= 0 or tw <= 0:
        raise ValueError(f"SCAIL-2 target spatial size must be positive, got ({th}, {tw})")
    nchw = frames.movedim(-1, 1)
    _, _, h, w = (int(d) for d in nchw.shape)
    if h == th and w == tw:
        return frames
    old_aspect = w / h
    new_aspect = tw / th
    if old_aspect > new_aspect:
        crop_w = max(1, round(h * new_aspect))
        x0 = (w - crop_w) // 2
        nchw = nchw[:, :, :, x0 : x0 + crop_w]
    elif old_aspect < new_aspect:
        crop_h = max(1, round(w / new_aspect))
        y0 = (h - crop_h) // 2
        nchw = nchw[:, :, y0 : y0 + crop_h, :]
    if mode in ("bicubic", "bilinear"):
        out = F.interpolate(nchw.float(), size=(th, tw), mode=mode, align_corners=False)
    else:
        out = F.interpolate(nchw.float(), size=(th, tw), mode=mode)
    return out.to(dtype=frames.dtype).movedim(1, -1)


def extract_scail2_mask_to_28ch(
    rgb_video: torch.Tensor,
    *,
    strict: bool = True,
) -> torch.Tensor:
    """Convert colored RGB mask ``(T, H, W, 3)`` in ``[0, 1]`` to ``[1, 28, T_lat, H_lat, W_lat]``.

    Extracts 7 binary color channels (white/red/green/blue/yellow/magenta/cyan) thresholded at
    ``225/255``, applies 8x area spatial downsampling, and stacks 4 frames temporally with 3
    leading copies of frame 0.
    """
    if not torch.is_tensor(rgb_video) or rgb_video.ndim != 4:
        raise ValueError(
            "SCAIL-2 mask must be a 4D tensor [T, H, W, 3], got "
            f"{tuple(rgb_video.shape) if torch.is_tensor(rgb_video) else type(rgb_video).__name__}"
        )
    if not rgb_video.is_floating_point():
        raise ValueError(f"SCAIL-2 mask must be floating point, got {rgb_video.dtype}")
    t, h, w, c = (int(d) for d in rgb_video.shape)
    if c != 3 or t < 1 or h < 1 or w < 1:
        raise ValueError(f"SCAIL-2 mask shape must be [T>=1, H>=1, W>=1, 3], got {tuple(rgb_video.shape)}")
    if not bool(torch.isfinite(rgb_video).all().item()):
        raise ValueError("SCAIL-2 mask contains NaN or Inf values")
    if strict:
        if (t - 1) % _MASK_TEMPORAL_STRIDE != 0:
            raise ValueError(
                f"SCAIL-2 strict mask frame count T={t} must satisfy (T - 1) % 4 == 0"
            )
        lo = float(rgb_video.min().item())
        hi = float(rgb_video.max().item())
        if lo < 0.0 or hi > 1.0:
            raise ValueError(
                f"SCAIL-2 strict mask values must lie in [0.0, 1.0], got [{lo:.6g}, {hi:.6g}]"
            )

    mask = rgb_video.movedim(-1, 1).float()
    r = (mask[:, 0:1] > SCAIL2_MASK_ON_THRESH).float()
    g = (mask[:, 1:2] > SCAIL2_MASK_ON_THRESH).float()
    b = (mask[:, 2:3] > SCAIL2_MASK_ON_THRESH).float()
    nr, ng, nb = 1.0 - r, 1.0 - g, 1.0 - b
    binary_7ch = torch.cat(
        [
            r * g * b,
            r * ng * nb,
            nr * g * nb,
            nr * ng * b,
            r * g * nb,
            r * ng * b,
            nr * g * b,
        ],
        dim=1,
    )
    h_lat, w_lat = h, w
    for _ in range(_MASK_DOWNSAMPLE_STEPS):
        h_lat = (h_lat + 1) // 2
        w_lat = (w_lat + 1) // 2
    binary_7ch = F.interpolate(binary_7ch, size=(h_lat, w_lat), mode="area")
    t_lat = (t - 1) // _MASK_TEMPORAL_STRIDE + 1
    usable_t = 1 + (t_lat - 1) * _MASK_TEMPORAL_STRIDE
    binary_7ch = binary_7ch[:usable_t]
    padded = torch.cat([binary_7ch[:1].repeat(_MASK_TEMPORAL_STRIDE, 1, 1, 1), binary_7ch[1:]], dim=0)
    out_tchw = padded.view(t_lat, _MASK_CHANNELS, h_lat, w_lat)
    return out_tchw.permute(1, 0, 2, 3).unsqueeze(0).contiguous()


def prepare_scail2_replacement_refs(
    reference_image: torch.Tensor,
    reference_image_mask: torch.Tensor | None,
    *,
    width: int,
    height: int,
    replacement_mode: bool,
) -> torch.Tensor:
    """Resize reference image(s) and, in Replacement mode, apply binary cutout with tail-repeat padding."""
    if not torch.is_tensor(reference_image) or reference_image.ndim != 4 or int(reference_image.shape[0]) < 1:
        raise ValueError("SCAIL-2 reference_image must be a non-empty 4D NHWC tensor")
    ref_imgs = _resize_nhwc_center(reference_image, height, width, "bicubic")
    if replacement_mode and reference_image_mask is not None:
        if (
            not torch.is_tensor(reference_image_mask)
            or reference_image_mask.ndim != 4
            or int(reference_image_mask.shape[0]) < 1
        ):
            raise ValueError("SCAIL-2 reference_image_mask must be a non-empty 4D NHWC tensor")
        n_ref = int(ref_imgs.shape[0])
        rm = _resize_nhwc_center(reference_image_mask, height, width, "nearest-exact")
        rm = rm[[min(i, int(rm.shape[0]) - 1) for i in range(n_ref)]]
        is_char = (rm[..., :3].max(dim=-1, keepdim=True).values > SCAIL2_REF_MATTE_THRESH).to(
            ref_imgs.dtype
        )
        ref_imgs = ref_imgs * is_char
    return ref_imgs


def truncate_scail2_pose_and_mask(
    pose_video: torch.Tensor | None,
    pose_video_mask: torch.Tensor | None,
    *,
    video_frame_offset: int = 0,
    length: int = SCAIL2_DEFAULT_LENGTH,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Slice from ``video_frame_offset`` and jointly truncate pose & mask to ``((min(min(ts), length)-1)//4)*4+1``."""
    offset = max(0, int(video_frame_offset))
    target_len = int(length)
    if target_len < 1:
        raise ValueError(f"SCAIL-2 length must be >= 1, got {length!r}")
    pv = pose_video
    pm = pose_video_mask
    if pv is not None:
        pv = None if int(pv.shape[0]) <= offset else pv[offset:]
    if pm is not None:
        pm = None if int(pm.shape[0]) <= offset else pm[offset:]
    ts = [int(v.shape[0]) for v in (pv, pm) if v is not None]
    if ts:
        t_kept = ((min(min(ts), target_len) - 1) // _MASK_TEMPORAL_STRIDE) * _MASK_TEMPORAL_STRIDE + 1
        if t_kept < 1:
            return None, None
        if pv is not None:
            pv = pv[:t_kept]
        if pm is not None:
            pm = pm[:t_kept]
    return pv, pm


def _resolve_scail2_vae_stats(vae: Any) -> tuple[torch.Tensor, torch.Tensor, float]:
    cfg = getattr(vae, "config", None)
    raw_mean = getattr(cfg, "latents_mean", None) if cfg is not None else None
    if raw_mean is None:
        raw_mean = getattr(vae, "latents_mean", None)
    if raw_mean is None:
        raw_mean = _WAN21_LATENTS_MEAN
    raw_std = getattr(cfg, "latents_std", None) if cfg is not None else None
    if raw_std is None:
        raw_std = getattr(vae, "latents_std", None)
    if raw_std is None:
        raw_std = _WAN21_LATENTS_STD
    raw_scale = getattr(cfg, "scaling_factor", None) if cfg is not None else None
    scale = float(1.0 if raw_scale is None else raw_scale)
    mean = torch.as_tensor(raw_mean, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
    std = torch.as_tensor(raw_std, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
    return mean, std, scale


def encode_scail2_latent(
    pipe_or_vae: Any,
    video: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    pixel_range: str = "auto",
) -> torch.Tensor:
    """Encode a 5D video tensor ``[B, 3, F, H, W]`` into a normalized 16ch SCAIL-2 latent."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise RuntimeError("SCAIL-2 video encoding requires a loaded VAE with encode().")
    if not torch.is_tensor(video) or video.ndim != 5:
        raise ValueError(f"SCAIL-2 video tensor must be 5D [B, 3, F, H, W], got {type(video).__name__}")
    vid = normalize_pixels_to_neg1_1(video, pixel_range=pixel_range)
    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    to_kw: dict[str, Any] = {}
    if vae_dev is not None:
        to_kw["device"] = vae_dev
    if vae_dtype is not None:
        to_kw["dtype"] = vae_dtype
    if to_kw:
        vid = vid.to(**to_kw)
    with torch.inference_mode():
        enc = vae.encode(vid)
        if hasattr(enc, "latent_dist"):
            dist = enc.latent_dist
            lat = dist.mode() if callable(getattr(dist, "mode", None)) else dist.sample()
        elif hasattr(enc, "latents"):
            lat = enc.latents
        elif isinstance(enc, tuple):
            lat = enc[0]
        else:
            lat = enc
        if not torch.is_tensor(lat) or lat.ndim != 5:
            raise RuntimeError(f"SCAIL-2 VAE encode() returned invalid 5D latent: {type(lat).__name__}")
        mean, std, scale = _resolve_scail2_vae_stats(vae)
        mean = mean.to(device=lat.device, dtype=lat.dtype)
        std = std.to(device=lat.device, dtype=lat.dtype)
        lat = (lat - mean) * scale / std
    target_kw: dict[str, Any] = {}
    if device is not None:
        target_kw["device"] = torch.device(device)
    if dtype is not None:
        target_kw["dtype"] = dtype
    return lat.to(**target_kw) if target_kw else lat


def decode_scail2_latent(pipe_or_vae: Any, latents: torch.Tensor) -> torch.Tensor:
    """Decode a normalized 16ch SCAIL-2 latent ``[B, 16, T, H, W]`` via VAE."""
    vae = getattr(pipe_or_vae, "vae", pipe_or_vae)
    if vae is None or not callable(getattr(vae, "decode", None)):
        raise RuntimeError("SCAIL-2 video decoding requires a loaded VAE with decode().")
    if not torch.is_tensor(latents) or latents.ndim != 5:
        raise ValueError(f"SCAIL-2 latents must be 5D [B, 16, T, H, W], got {type(latents).__name__}")
    z = latents
    vae_dev, vae_dtype = infer_module_device_dtype(vae)
    to_kw: dict[str, Any] = {}
    if vae_dev is not None:
        to_kw["device"] = vae_dev
    if vae_dtype is not None:
        to_kw["dtype"] = vae_dtype
    if to_kw:
        z = z.to(**to_kw)
    with torch.inference_mode():
        mean, std, scale = _resolve_scail2_vae_stats(vae)
        mean = mean.to(device=z.device, dtype=z.dtype)
        std = std.to(device=z.device, dtype=z.dtype)
        z = z * std / scale + mean
        dec = vae.decode(z)
        if hasattr(dec, "sample"):
            vid = dec.sample
        elif isinstance(dec, tuple):
            vid = dec[0]
        else:
            vid = dec
        if not torch.is_tensor(vid) or vid.ndim != 5:
            raise RuntimeError(f"SCAIL-2 VAE decode() returned invalid 5D video: {type(vid).__name__}")
        return vid


_SCAIL2_VISION_CACHES_LOCK = threading.Lock()
_SCAIL2_VISION_CACHES: "weakref.WeakSet[ClipVisionFeatureCache]" = weakref.WeakSet()


def _clean_scail2_vision_caches(mode: str, device_id: int | None) -> int:
    if mode != "release_all" or device_id is not None:
        return 0
    with _SCAIL2_VISION_CACHES_LOCK:
        caches = list(_SCAIL2_VISION_CACHES)
    for c in caches:
        try:
            c.clear()
        except Exception:  # noqa: BLE001
            pass
    return 0


from quantfunc.core import memory as _scail2_memory

_scail2_memory.register_vram_cache_cleaner("scail2_clip_vision", _clean_scail2_vision_caches)


class ClipVisionFeatureCache:
    """Bounded thread-safe LRU cache for CLIP vision features keyed by full-byte SHA-256."""

    def __init__(
        self,
        *,
        max_entries: int = SCAIL2_CLIP_CACHE_MAX_ENTRIES,
        max_entry_bytes: int = SCAIL2_CLIP_CACHE_MAX_ENTRY_BYTES,
        max_total_bytes: int = SCAIL2_CLIP_CACHE_MAX_TOTAL_BYTES,
    ) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive int, got {max_entries!r}")
        if isinstance(max_entry_bytes, bool) or not isinstance(max_entry_bytes, int) or max_entry_bytes < 1:
            raise ValueError(f"max_entry_bytes must be a positive int, got {max_entry_bytes!r}")
        if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int) or max_total_bytes < 1:
            raise ValueError(f"max_total_bytes must be a positive int, got {max_total_bytes!r}")
        self._max_entries = max_entries
        self._max_entry_bytes = max_entry_bytes
        self._max_total_bytes = max_total_bytes
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[torch.Tensor, int]] = OrderedDict()
        self._total_bytes: int = 0
        self._encoder_tokens: dict[int, tuple[weakref.ReferenceType[Any], int]] = {}
        self._next_encoder_token: int = 0
        self.hits: int = 0
        self.misses: int = 0
        with _SCAIL2_VISION_CACHES_LOCK:
            _SCAIL2_VISION_CACHES.add(self)

    def namespace_for(self, encoder: Any) -> int:
        """Return a monotonic identity-keyed namespace token for ``encoder`` without strong retention."""
        enc_id = id(encoder)
        with self._lock:
            entry = self._encoder_tokens.get(enc_id)
            if entry is not None:
                ref, tok = entry
                if ref() is encoder:
                    return tok
                self._encoder_tokens.pop(enc_id, None)

            self._next_encoder_token += 1
            tok = self._next_encoder_token

            def _cleanup(dead_ref: weakref.ReferenceType[Any], _eid: int = enc_id) -> None:
                with self._lock:
                    cur = self._encoder_tokens.get(_eid)
                    if cur is not None and cur[0] is dead_ref:
                        self._encoder_tokens.pop(_eid, None)

            try:
                ref = weakref.ref(encoder, _cleanup)
            except TypeError:
                return tok
            self._encoder_tokens[enc_id] = (ref, tok)
            return tok

    @staticmethod
    def key_for(
        item: torch.Tensor | bytes | bytearray | memoryview | str,
        *,
        namespace: str | int | None = None,
    ) -> str:
        """Compute a full-byte SHA-256 key including tensor shape, dtype, and optional namespace."""
        if isinstance(item, str):
            return f"{namespace}:{item}" if namespace is not None else item
        h = hashlib.sha256()
        if namespace is not None:
            h.update(f"ns:{namespace}:".encode("utf-8"))
        if isinstance(item, bytes | bytearray | memoryview):
            h.update(b"bytes:")
            h.update(item)
            return h.hexdigest()
        if not torch.is_tensor(item):
            raise ValueError(f"ClipVisionFeatureCache key must be Tensor, bytes, or str; got {type(item).__name__}")
        cpu_t = item.detach().to(device="cpu").contiguous()
        header = f"tensor:{cpu_t.dtype}:{tuple(int(d) for d in cpu_t.shape)}:".encode("utf-8")
        h.update(header)
        h.update(tensor_cpu_bytes_view(cpu_t))
        return h.hexdigest()

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def get(self, key_or_input: torch.Tensor | bytes | bytearray | memoryview | str) -> torch.Tensor | None:
        key = self.key_for(key_or_input)
        with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return hit[0].clone()

    def put(
        self,
        key_or_input: torch.Tensor | bytes | bytearray | memoryview | str,
        features: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_tensor(features) or not features.is_floating_point():
            raise ValueError("ClipVisionFeatureCache features must be a floating-point Tensor")
        if not bool(torch.isfinite(features).all().item()):
            raise ValueError("ClipVisionFeatureCache refuses non-finite features")
        key = self.key_for(key_or_input)
        # Keep cached vision features in host CPU memory so dormant pipelines never pin CUDA VRAM.
        stored = features.detach().to(device="cpu").clone().contiguous()
        nbytes = int(stored.numel() * stored.element_size())
        if nbytes > self._max_entry_bytes or nbytes > self._max_total_bytes:
            return stored.clone()
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._total_bytes -= prev[1]
            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._total_bytes + nbytes > self._max_total_bytes
            ):
                _, (_, evicted_bytes) = self._entries.popitem(last=False)
                self._total_bytes -= evicted_bytes
            self._entries[key] = (stored, nbytes)
            self._total_bytes += nbytes
        return stored.clone()

    def get_or_compute(
        self,
        key_or_input: torch.Tensor | bytes | bytearray | memoryview | str,
        compute_fn: Callable[[], torch.Tensor],
    ) -> torch.Tensor:
        key = self.key_for(key_or_input)
        cached = self.get(key)
        if cached is not None:
            return cached
        val = compute_fn()
        return self.put(key, val)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


def _append_ones_mask_ch(lat_16ch: torch.Tensor, extra_ch: int) -> torch.Tensor:
    ones = torch.ones(
        (int(lat_16ch.shape[0]), extra_ch, int(lat_16ch.shape[2]), int(lat_16ch.shape[3]), int(lat_16ch.shape[4])),
        device=lat_16ch.device,
        dtype=lat_16ch.dtype,
    )
    return torch.cat([lat_16ch, ones], dim=1)


class QuantFuncScail2Pipeline(BaseQuantFuncPipeline):
    """Native SCAIL-2 pipeline supporting Animation, Replacement, Multi-Ref, and 81f/5f extension."""

    def __init__(
        self,
        *,
        transformer: QuantFuncScail2Transformer3DModel,
        vae: Any | None = None,
        text_encoder: Any | None = None,
        tokenizer: Any | None = None,
        clip_vision_encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        scheduler: Any | None = None,
        clip_vision_cache: ClipVisionFeatureCache | None = None,
    ) -> None:
        self.transformer = transformer
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.clip_vision_encoder = clip_vision_encoder
        self.clip_vision_cache = (
            clip_vision_cache if clip_vision_cache is not None else ClipVisionFeatureCache()
        )
        self.scheduler = (
            scheduler
            if scheduler is not None
            else FlowMatchResMultistepScheduler(
                num_train_timesteps=1000,
                shift=SCAIL2_DEFAULT_SHIFT,
                sampler_mode="res_multistep",
            )
        )

    @property
    def components(self) -> dict[str, Any]:
        return {
            "transformer": self.transformer,
            "vae": self.vae,
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "clip_vision_encoder": self.clip_vision_encoder,
            "scheduler": self.scheduler,
        }

    def close(self) -> None:
        self.clip_vision_cache.clear()
        super().close()

    def _unload_vram_inner(
        self,
        *,
        eff_bytes: int,
        eff_mode: str,
        eff_dev: int | None,
    ) -> int:
        try:
            return super()._unload_vram_inner(
                eff_bytes=eff_bytes,
                eff_mode=eff_mode,
                eff_dev=eff_dev,
            )
        finally:
            if eff_mode == "release_all" and eff_dev is None:
                self.clip_vision_cache.clear()

    def _encode_ref_inputs(
        self,
        *,
        reference_image: torch.Tensor | None,
        reference_image_mask: torch.Tensor | None,
        width: int,
        height: int,
        lat_t: int,
        replacement_mode: bool,
        device: torch.device,
        act_dtype: torch.dtype,
        extra_mask_ch: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if reference_image is None:
            return None, None
        ref_imgs = prepare_scail2_replacement_refs(
            reference_image,
            reference_image_mask,
            width=width,
            height=height,
            replacement_mode=replacement_mode,
        )
        n_ref = int(ref_imgs.shape[0])
        # Encode each reference frame individually so it stays a single latent frame, then
        # reorder as [additional..., primary] so the primary remains adjacent to the video.
        raw_latents: list[torch.Tensor] = []
        for i in range(n_ref):
            vid_1f = ref_imgs[i : i + 1, :, :, :3].permute(3, 0, 1, 2).unsqueeze(0)
            lat_1f = encode_scail2_latent(
                self,
                vid_1f,
                device=device,
                dtype=act_dtype,
                pixel_range="0_1",
            )
            raw_latents.append(_append_ones_mask_ch(lat_1f, extra_mask_ch))
        ordered_latents = raw_latents[1:] + raw_latents[:1]
        ref_latent_cat = torch.cat(ordered_latents, dim=2).contiguous()

        ref_mask_28ch: torch.Tensor | None = None
        if reference_image_mask is not None:
            ref_mask_hw = _resize_nhwc_center(reference_image_mask, height, width, "nearest-exact")
            n_masks = int(ref_mask_hw.shape[0])
            add_masks = [
                extract_scail2_mask_to_28ch(ref_mask_hw[min(i, n_masks - 1)][None, ..., :3])
                for i in range(1, n_ref)
            ]
            ref_mask_1f = extract_scail2_mask_to_28ch(ref_mask_hw[:1, ..., :3])
            zeros = torch.zeros(
                (1, _MASK_CHANNELS, lat_t, int(ref_mask_1f.shape[-2]), int(ref_mask_1f.shape[-1])),
                device=ref_mask_1f.device,
                dtype=ref_mask_1f.dtype,
            )
            ref_mask_28ch = (
                torch.cat(add_masks + [ref_mask_1f, zeros], dim=2)
                .to(device=device, dtype=act_dtype)
                .contiguous()
            )
        return ref_latent_cat, ref_mask_28ch

    def _encode_pose_inputs(
        self,
        *,
        pose_video: torch.Tensor | None,
        pose_video_mask: torch.Tensor | None,
        video_frame_offset: int,
        length: int,
        width: int,
        height: int,
        pose_strength: float,
        device: torch.device,
        act_dtype: torch.dtype,
        extra_mask_ch: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        pv, pm = truncate_scail2_pose_and_mask(
            pose_video,
            pose_video_mask,
            video_frame_offset=video_frame_offset,
            length=length,
        )
        pose_latents: torch.Tensor | None = None
        driving_mask_28ch: torch.Tensor | None = None
        if pv is not None:
            pv_hw = _resize_nhwc_center(pv, height // 2, width // 2, "area")
            pv_5d = pv_hw[:, :, :, :3].permute(3, 0, 1, 2).unsqueeze(0)
            p_lat = encode_scail2_latent(
                self,
                pv_5d,
                device=device,
                dtype=act_dtype,
                pixel_range="0_1",
            )
            p_lat = p_lat * float(pose_strength)
            pose_latents = _append_ones_mask_ch(p_lat, extra_mask_ch).contiguous()
        if pm is not None:
            pm_hw = _resize_nhwc_center(pm, height // 2, width // 2, "area")
            driving_mask_28ch = (
                extract_scail2_mask_to_28ch(pm_hw[:, :, :, :3], strict=False)
                .to(device=device, dtype=act_dtype)
                .contiguous()
            )
        return pose_latents, driving_mask_28ch

    def _resolve_clip_fea(
        self,
        *,
        clip_fea: torch.Tensor | None,
        reference_image: torch.Tensor | None,
        device: torch.device,
        act_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if clip_fea is not None:
            return clip_fea.to(device=device, dtype=act_dtype)
        if reference_image is None or self.clip_vision_encoder is None:
            return None
        primary = reference_image[0:1, :, :, :3]
        cache_key = self.clip_vision_cache.key_for(
            primary,
            namespace=self.clip_vision_cache.namespace_for(self.clip_vision_encoder),
        )
        feat = self.clip_vision_cache.get_or_compute(
            cache_key,
            lambda: self.clip_vision_encoder(primary),
        )
        return feat.to(device=device, dtype=act_dtype)

    def __call__(
        self,
        *,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None = None,
        reference_image: torch.Tensor | None = None,
        reference_image_mask: torch.Tensor | None = None,
        reference_latent: torch.Tensor | None = None,
        ref_mask_28ch: torch.Tensor | None = None,
        pose_video: torch.Tensor | None = None,
        pose_video_mask: torch.Tensor | None = None,
        pose_latents: torch.Tensor | None = None,
        driving_mask_28ch: torch.Tensor | None = None,
        clip_fea: torch.Tensor | None = None,
        previous_frames: torch.Tensor | None = None,
        previous_frame_count: int = SCAIL2_DEFAULT_OVERLAP,
        video_frame_offset: int = 0,
        replacement_mode: bool = False,
        pose_strength: float = 1.0,
        pose_start: float = 0.0,
        pose_end: float = 1.0,
        rope_options: Mapping[str, float] | None = None,
        width: int = SCAIL2_DEFAULT_WIDTH,
        height: int = SCAIL2_DEFAULT_HEIGHT,
        length: int = SCAIL2_DEFAULT_LENGTH,
        num_inference_steps: int = SCAIL2_DEFAULT_STEPS,
        guidance_scale: float = SCAIL2_DEFAULT_GUIDANCE_SCALE,
        shift: float = SCAIL2_DEFAULT_SHIFT,
        sigmas: Sequence[float] | None = None,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        output_type: str = "latent",
        callback_on_step_end: Callable[[int, float, torch.Tensor], None] | None = None,
    ) -> SimpleNamespace:
        if output_type not in _VALID_OUTPUT_TYPES:
            raise ValueError(f"Unsupported output_type {output_type!r}; expected one of {_VALID_OUTPUT_TYPES}")
        if not isinstance(replacement_mode, bool):
            raise ValueError(f"replacement_mode must be bool, got {replacement_mode!r}")
        if not (0.0 <= float(pose_start) <= float(pose_end) <= 1.0):
            raise ValueError(
                f"pose_start ({pose_start}) and pose_end ({pose_end}) must satisfy 0.0 <= start <= end <= 1.0"
            )
        validate_scail2_rope_options(rope_options)

        w = int(width)
        h = int(height)
        num_frames = int(length)
        if w % 32 != 0 or h % 32 != 0 or w <= 0 or h <= 0:
            raise ValueError(f"SCAIL-2 width/height must be positive multiples of 32, got ({w}, {h})")
        if num_frames < 1 or (num_frames - 1) % _MASK_TEMPORAL_STRIDE != 0:
            raise ValueError(f"SCAIL-2 length must satisfy 4n + 1, got {num_frames}")

        scale = self.transformer._spatial_scale()
        lat_h = h // scale
        lat_w = w // scale
        lat_t = (num_frames - 1) // self.transformer._temporal_scale() + 1
        batch = int(prompt_embeds.shape[0])
        dev = resolve_pipeline_execution_device(
            self.transformer,
            latents=latents,
            prompt_embeds=prompt_embeds,
        )
        act_dtype = (
            self.transformer.dtype
            if self.transformer.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else prompt_embeds.dtype
        )
        prompt_embeds = prompt_embeds.to(device=dev, dtype=act_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(device=dev, dtype=act_dtype)

        ref_mask_flag = not replacement_mode
        eff_offset = max(0, int(video_frame_offset))
        prev_trimmed: torch.Tensor | None = None
        if previous_frames is not None and int(previous_frames.shape[0]) > 0:
            prev_n = max(1, int(previous_frame_count))
            prev_trimmed = previous_frames[-prev_n:]
            eff_offset = max(0, eff_offset - int(prev_trimmed.shape[0]))

        extra_mask_ch = self.transformer.in_channels - self.transformer.out_channels
        if reference_latent is None:
            eff_ref_lat, derived_ref_mask = self._encode_ref_inputs(
                reference_image=reference_image,
                reference_image_mask=reference_image_mask,
                width=w,
                height=h,
                lat_t=lat_t,
                replacement_mode=replacement_mode,
                device=dev,
                act_dtype=act_dtype,
                extra_mask_ch=extra_mask_ch,
            )
            eff_ref_mask = ref_mask_28ch if ref_mask_28ch is not None else derived_ref_mask
        else:
            eff_ref_lat = reference_latent.to(device=dev, dtype=act_dtype)
            eff_ref_mask = ref_mask_28ch.to(device=dev, dtype=act_dtype) if ref_mask_28ch is not None else None

        if pose_latents is None:
            eff_pose_lat, derived_drv_mask = self._encode_pose_inputs(
                pose_video=pose_video,
                pose_video_mask=pose_video_mask,
                video_frame_offset=eff_offset,
                length=num_frames,
                width=w,
                height=h,
                pose_strength=pose_strength,
                device=dev,
                act_dtype=act_dtype,
                extra_mask_ch=extra_mask_ch,
            )
            eff_drv_mask = driving_mask_28ch if driving_mask_28ch is not None else derived_drv_mask
        else:
            eff_pose_lat = pose_latents.to(device=dev, dtype=act_dtype)
            eff_drv_mask = (
                driving_mask_28ch.to(device=dev, dtype=act_dtype)
                if driving_mask_28ch is not None
                else None
            )

        eff_clip = self._resolve_clip_fea(
            clip_fea=clip_fea,
            reference_image=reference_image,
            device=dev,
            act_dtype=act_dtype,
        )

        sched_sigmas = list(sigmas) if sigmas is not None else build_scail2_sigmas(num_inference_steps, shift=shift)
        active_sigmas = sched_sigmas[:-1] if (len(sched_sigmas) >= 2 and sched_sigmas[-1] == 0.0) else sched_sigmas
        if not active_sigmas or all(float(s) == 0.0 for s in active_sigmas):
            raise ValueError(
                "SCAIL-2 requires at least 1 active denoising step (sigmas must not be empty)"
            )
        expected_latent_shape = (batch, self.transformer.out_channels, lat_t, lat_h, lat_w)
        if latents is None:
            latents = torch.randn(expected_latent_shape, generator=generator, device="cpu", dtype=torch.float32).to(
                device=dev, dtype=torch.float32
            )
        else:
            if not torch.is_tensor(latents) or not latents.is_floating_point():
                raise ValueError("SCAIL-2 latents must be a floating-point Tensor")
            if latents.ndim != 5 or tuple(int(d) for d in latents.shape) != expected_latent_shape:
                raise ValueError(
                    f"SCAIL-2 latents must have 5D shape {expected_latent_shape}, "
                    f"got {tuple(int(d) for d in latents.shape)}"
                )
            latents = latents.to(device=dev, dtype=torch.float32)

        anchor_lat: torch.Tensor | None = None
        history_mask: torch.Tensor | None = None
        anchor_frames = 0
        if prev_trimmed is not None:
            pf_hw = _resize_nhwc_center(prev_trimmed, h, w, "bicubic")
            pf_5d = pf_hw[:, :, :, :3].permute(3, 0, 1, 2).unsqueeze(0)
            prev_lat = encode_scail2_latent(
                self,
                pf_5d,
                device=dev,
                dtype=torch.float32,
                pixel_range="0_1",
            )
            anchor_frames = min(int(prev_lat.shape[2]), lat_t)
            anchor_lat = prev_lat[:, :, :anchor_frames].clone()
            latents[:, :, :anchor_frames] = anchor_lat
            history_mask = torch.zeros((batch, extra_mask_ch, lat_t, lat_h, lat_w), device=dev, dtype=act_dtype)
            history_mask[:, :, :anchor_frames] = 1.0

        do_cfg = float(guidance_scale) > 1.0 and negative_prompt_embeds is not None
        self.transformer.reset_request_state()
        hooks_active = _get_hook_state(self) is not None
        bind_sched_fn = getattr(self.transformer, "set_bound_scheduler", None)
        if callable(bind_sched_fn):
            bind_sched_fn(self.scheduler)
        with bypass_explicit_sigma_shift(self.scheduler):
            self.scheduler.set_timesteps(sigmas=active_sigmas, device=dev)
        # Anchor begin_index=0 so duplicate FP32 leading custom sigmas cannot skip index 0 and raise IndexError.
        set_begin_fn = getattr(self.scheduler, "set_begin_index", None)
        if callable(set_begin_fn):
            set_begin_fn(0)

        sched_cfg = getattr(self.scheduler, "config", None)
        num_train = float(
            sched_cfg.get("num_train_timesteps", 1000.0)
            if isinstance(sched_cfg, Mapping)
            else getattr(sched_cfg, "num_train_timesteps", 1000.0)
        )
        is_qf_scail2_xfm = isinstance(self.transformer, QuantFuncScail2Transformer3DModel)
        target_t_scale = (
            self.transformer._timestep_scale_multiplier()
            if is_qf_scail2_xfm
            else 1000.0
        )
        raw_timesteps = getattr(self.scheduler, "timesteps", None)
        if raw_timesteps is not None and len(raw_timesteps) >= len(active_sigmas):
            sched_timesteps: list[Any] = [raw_timesteps[i] for i in range(len(active_sigmas))]
        else:
            sched_timesteps = [
                torch.tensor(float(s) * num_train, device=dev, dtype=torch.float32)
                for s in active_sigmas
            ]
        t_model_scale = (
            (target_t_scale / num_train)
            if (num_train > 0.0 and num_train != target_t_scale)
            else 1.0
        )

        step_fn = getattr(self.scheduler, "step", None)
        step_accepts_generator = False
        step_accepts_return_dict = False
        if callable(step_fn):
            try:
                step_sig = inspect.signature(step_fn)
                step_params = step_sig.parameters
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in step_params.values())
                step_accepts_generator = has_var_kw or "generator" in step_params
                step_accepts_return_dict = has_var_kw or "return_dict" in step_params
            except (TypeError, ValueError):
                step_accepts_generator = False
                step_accepts_return_dict = False

        # Pre-pack [pos, neg] CFG embeddings ONCE before denoising so data_ptr() stays
        # constant across all steps when 2-GPU B=2 CFG-parallel is eligible.
        cfg_embeds: torch.Tensor | None = None
        can_batch_fn = getattr(self.transformer, "can_batch_cfg_pair", None)
        if (
            do_cfg
            and batch == 1
            and negative_prompt_embeds is not None
            and callable(can_batch_fn)
            and can_batch_fn(prompt_embeds, negative_prompt_embeds, device=dev)
        ):
            neg_aligned = (
                negative_prompt_embeds
                if negative_prompt_embeds.device == prompt_embeds.device
                else negative_prompt_embeds.to(device=prompt_embeds.device)
            )
            cfg_embeds = torch.cat([prompt_embeds, neg_aligned], dim=0).contiguous()

        n_steps = len(active_sigmas)
        prev_default_steps = getattr(self.transformer, "_default_steps", None)
        prev_staged_schedule = getattr(self.transformer, "_staged_schedule", None)
        prev_sol_sigmas = getattr(self.transformer, "_sol_sigmas", None)
        set_def_steps = getattr(self.transformer, "set_default_steps", None)
        set_sched_fn = getattr(self.transformer, "set_staged_schedule", None)
        set_sol_sigmas = getattr(self.transformer, "set_sol_sigmas", None)
        if not hooks_active:
            if callable(set_def_steps):
                set_def_steps(n_steps)
            if callable(set_sched_fn):
                is_stoch, stoch_reason = is_stochastic_scheduler(self.scheduler)
                set_sched_fn(
                    StagedSchedule(
                        sigmas=tuple(float(s) for s in active_sigmas),
                        num_steps=n_steps,
                        guidance_scale=float(guidance_scale),
                        do_cfg=do_cfg,
                        use_cursor_indexing=True,
                        is_stochastic_sampler=is_stoch,
                        stochastic_reason=stoch_reason,
                    )
                )
            elif callable(set_sol_sigmas):
                set_sol_sigmas(active_sigmas)
        set_cursor_fn = getattr(self.transformer, "set_hook_step_cursor", None)
        try:
            for step_idx, (sig_val, t_val) in enumerate(zip(active_sigmas, sched_timesteps, strict=True)):
                if not hooks_active and callable(set_cursor_fn):
                    set_cursor_fn(step_idx)
                frac = float(step_idx) / max(1, n_steps)
                pose_active = float(pose_start) <= frac <= float(pose_end)
                cur_pose = eff_pose_lat if pose_active else None
                cur_drv_mask = eff_drv_mask if pose_active else None
                call_kw: dict[str, Any] = {
                    "history_mask": history_mask,
                    "clip_fea": eff_clip,
                    "reference_latent": eff_ref_lat,
                    "pose_latents": cur_pose,
                    "ref_mask_latents": eff_ref_mask,
                    "driving_mask_28ch": cur_drv_mask,
                    "ref_mask_flag": ref_mask_flag,
                    "rope_options": rope_options,
                    "return_dict": True,
                }
                if is_qf_scail2_xfm:
                    call_kw["timestep_is_normalized"] = False
                t_model = t_val * t_model_scale if t_model_scale != 1.0 else t_val
                if do_cfg:
                    if (
                        cfg_embeds is not None
                        and callable(can_batch_fn)
                        and can_batch_fn(prompt_embeds, negative_prompt_embeds, device=dev)
                    ):
                        lat_model = latents.to(dtype=act_dtype)
                        lat_b2 = torch.cat([lat_model, lat_model], dim=0)
                        pred_both = self.transformer(lat_b2, cfg_embeds, timestep=t_model, **call_kw).sample
                        pos, neg = pred_both.chunk(2, dim=0)
                        pred = neg + float(guidance_scale) * (pos - neg)
                    else:
                        with self.transformer.cache_context("cond"):
                            pos = self.transformer(latents, prompt_embeds, timestep=t_model, **call_kw).sample
                        with self.transformer.cache_context("uncond"):
                            neg = self.transformer(
                                latents, negative_prompt_embeds, timestep=t_model, **call_kw
                            ).sample
                        pred = neg + float(guidance_scale) * (pos - neg)
                else:
                    pred = self.transformer(latents, prompt_embeds, timestep=t_model, **call_kw).sample
                if callable(step_fn):
                    step_kw: dict[str, Any] = {}
                    if generator is not None and step_accepts_generator:
                        step_kw["generator"] = generator
                    if step_accepts_return_dict:
                        step_kw["return_dict"] = True
                    step_out = step_fn(pred.float(), t_val, latents.float(), **step_kw)
                    latents = step_out.prev_sample if hasattr(step_out, "prev_sample") else step_out[0]
                else:
                    sig_next = sched_sigmas[step_idx + 1] if step_idx + 1 < len(sched_sigmas) else 0.0
                    latents = latents.float() + (float(sig_next) - float(sig_val)) * pred.float()
                if anchor_lat is not None and anchor_frames > 0:
                    latents[:, :, :anchor_frames] = anchor_lat
                if callback_on_step_end is not None:
                    callback_on_step_end(step_idx, float(sig_val), latents)
        finally:
            try:
                self.transformer.end_session_if_open()
            finally:
                if not hooks_active:
                    if callable(set_sched_fn):
                        set_sched_fn(prev_staged_schedule)
                    if callable(set_sol_sigmas):
                        if prev_sol_sigmas is not None:
                            set_sol_sigmas(prev_sol_sigmas)
                        elif hasattr(self.transformer, "_sol_sigmas"):
                            self.transformer._sol_sigmas = None
                    if callable(set_cursor_fn):
                        set_cursor_fn(0)
                    if (
                        callable(set_def_steps)
                        and isinstance(prev_default_steps, int)
                        and not isinstance(prev_default_steps, bool)
                        and prev_default_steps > 0
                    ):
                        set_def_steps(prev_default_steps)
                    else:
                        if hasattr(self.transformer, "_default_steps"):
                            self.transformer._default_steps = prev_default_steps
                        tracker = getattr(self.transformer, "_session_tracker", None)
                        if tracker is not None and isinstance(prev_default_steps, int) and prev_default_steps > 0:
                            tracker.set_default_steps(prev_default_steps)

        next_offset = eff_offset + num_frames
        if output_type == "latent":
            return SimpleNamespace(frames=latents, video_frame_offset=next_offset)
        decoded = decode_scail2_latent(self, latents)
        vid_01 = (decoded.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        return SimpleNamespace(
            frames=vid_01 if output_type == "pt" else vid_01.detach().cpu().numpy(),
            video_frame_offset=next_offset,
        )

    generate = __call__


def load_scail2_pipeline(
    model_id_or_path: str,
    *,
    transformer_path: str | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    clip_vision_encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    quality_enhance: bool = False,
    block_cache: float = 0.0,
    step_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    scheduler: str | None = "res_multistep",
    parallel: Any = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    weight_bit_mode: str = "auto",
    prefix_2x: str | None = None,
    cuda_graph_mode: str | None = None,
    pipeline_cls: Any | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    **kwargs: Any,
) -> Any:
    """Load a SCAIL-2 (14B video-only) pipeline with a QuantFunc transformer."""
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_scail2_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_scail2_pipeline()",
    )
    if kwargs.get("vae") is not None and vae_path is not None:
        raise ValueError("Cannot pass both 'vae' and 'vae_path' to load_scail2_pipeline().")
    eff_parallel, eff_devices = resolve_pipeline_parallel_args(parallel, devices, gpu_devices)

    xfm_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in _TRANSFORMER_LOAD_KWARGS}
    xfm_kwargs.update(
        build_loader_xfm_accel_kwargs(
            vram_budget_mb=vram_budget_mb,
            step_cache_diff_beta=step_cache_diff_beta,
            step_cache=step_cache,
            block_cache=block_cache,
            sol_config=sol_config,
            quality_enhance=quality_enhance,
            include_defaults=True,
        )
    )
    transformer = kwargs.pop("transformer", None)
    if transformer is None:
        transformer = QuantFuncScail2Transformer3DModel.from_pretrained(
            transformer_path or model_id_or_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
            parallel=eff_parallel,
            devices=eff_devices,
            license_path=license_path,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
            weight_bit_mode=weight_bit_mode,
            prefix_2x=prefix_2x,
            cuda_graph_mode=cuda_graph_mode,
            **xfm_kwargs,
        )
    else:
        apply_loader_accel_options(
            transformer,
            step_cache=step_cache,
            block_cache=block_cache,
            sol_config=sol_config,
            quality_enhance=quality_enhance,
            attention_backend=attention_backend,
            step_cache_diff_beta=step_cache_diff_beta,
            vram_budget_mb=vram_budget_mb,
        )
        apply_loader_refine_options(
            transformer,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )

    pipe_kwargs: dict[str, Any] = dict(kwargs)
    if vae_path is not None:
        from quantfunc.models.vae import load_vae

        pipe_kwargs["vae"] = load_vae(
            vae_path,
            torch_dtype=torch_dtype,
            parallel=eff_parallel,
            devices=eff_devices,
            license_path=license_path,
            vram_budget_mb=vram_budget_mb,
        )

    if pipeline_cls is not None:
        if clip_vision_encoder is not None:
            if "clip_vision_encoder" in pipe_kwargs:
                raise ValueError("Cannot pass 'clip_vision_encoder' twice to load_scail2_pipeline().")
            pipe_kwargs["clip_vision_encoder"] = clip_vision_encoder
        if torch_dtype is not None:
            pipe_kwargs["torch_dtype"] = torch_dtype
        pipe = pipeline_cls.from_pretrained(model_id_or_path, transformer=transformer, **pipe_kwargs)
        return finalize_pipeline_load(
            pipe,
            attach_hooks=attach_hooks,
            offload=offload_mode,
            scheduler=scheduler,
        )

    pipe = QuantFuncScail2Pipeline(
        transformer=transformer,
        vae=pipe_kwargs.pop("vae", None),
        text_encoder=pipe_kwargs.pop("text_encoder", None),
        tokenizer=pipe_kwargs.pop("tokenizer", None),
        clip_vision_encoder=clip_vision_encoder,
    )
    if pipe_kwargs:
        raise ValueError(f"load_scail2_pipeline() received unexpected kwargs: {sorted(pipe_kwargs)}")
    return finalize_pipeline_load(
        pipe,
        attach_hooks=attach_hooks,
        offload=offload_mode,
        scheduler=scheduler,
    )


__all__ = [
    "SCAIL2_CLIP_CACHE_MAX_ENTRIES",
    "SCAIL2_CLIP_CACHE_MAX_ENTRY_BYTES",
    "SCAIL2_CLIP_CACHE_MAX_TOTAL_BYTES",
    "SCAIL2_DEFAULT_FPS",
    "SCAIL2_DEFAULT_GUIDANCE_SCALE",
    "SCAIL2_DEFAULT_HEIGHT",
    "SCAIL2_DEFAULT_LENGTH",
    "SCAIL2_DEFAULT_OVERLAP",
    "SCAIL2_DEFAULT_SHIFT",
    "SCAIL2_DEFAULT_STEPS",
    "SCAIL2_DEFAULT_WIDTH",
    "SCAIL2_MASK_ON_THRESH",
    "SCAIL2_REF_MATTE_THRESH",
    "ClipVisionFeatureCache",
    "QuantFuncScail2Pipeline",
    "build_scail2_sigmas",
    "decode_scail2_latent",
    "encode_scail2_latent",
    "extract_scail2_mask_to_28ch",
    "load_scail2_pipeline",
    "prepare_scail2_replacement_refs",
    "truncate_scail2_pose_and_mask",
]
