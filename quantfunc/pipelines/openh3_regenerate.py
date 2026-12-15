"""L4 high-level QuantFunc Open-H3-Regenerate (2K / -IC / Native 4K) SDK Pipeline.

Implements ABI v17 bindings (#64..#73), exact HF-verified sigma schedules skipping timeSnrShift,
100T & 516T Sharp split-routing, strict ``lms_curve.bin`` binary security checks (reject_symlinks=True),
``silence_audio_124f.safetensors`` temporal framing, native 4K (3840x2160 odd H_lat=135) tiling,
and multi-GPU parallel support.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import stat
import struct
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import torch

from quantfunc.core.checkpoint import is_reparse_point as _is_reparse_point
from quantfunc.core.checkpoint import sniff_safetensors_header
from quantfunc.core.config import AuthConfig, resolve_auth, sync_native_auth_config
from quantfunc.native import capi as _capi
from quantfunc.native import handle as _handle
from quantfunc.native import loader as _loader
from quantfunc.native.capi import (
    QF_DTYPE_BF16,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_UPSCALER_FLAG_INPUT_IS_HOST,
    QF_UPSCALER_FLAG_OUTPUT_IS_HOST,
    QFStepRoi,
)
from quantfunc.native.capi import (
    QFUpscalerCreateParams as QFUpscalerCreateParams,
)
from quantfunc.native.capi import (
    QFUpscalerRunParams as QFUpscalerRunParams,
)
from quantfunc.pipelines._common import _callable_accepts_kwarg, resolve_pipeline_execution_device

MIN_OPENH3_REGEN_ENGINE_VERSION: tuple[int, int, int] = _handle.MIN_ENGINE_VERSION_FOR_V028_FEATURES
_CUDA_STREAM_LEGACY: int = 1

QF_ENHANCE_CURVE_OPENH3_REGEN: int = _capi.QF_ENHANCE_CURVE_OPENH3_REGEN
QF_ENHANCE_CURVE_OPENH3_REGEN_IC: int = _capi.QF_ENHANCE_CURVE_OPENH3_REGEN_IC
QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO: int = _capi.QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO

VALID_REGEN_VARIANTS: tuple[str, ...] = ("regenerate_2k", "regenerate_2k_ic")
VALID_REGEN_RESOLUTIONS: tuple[str, ...] = ("1080p", "2k", "4k", "4k_dci")
VALID_REGEN_UPSCALE_METHODS: tuple[str, ...] = ("bilinear", "bicubic", "area", "bislerp", "nearest-exact")
VALID_HYPERFLOW_ENDPOINT_MODES: tuple[str, ...] = ("auto", "on", "off")
VALID_REGEN_PARALLEL_STRATEGIES: tuple[str, ...] = ("auto", "stage_split", "ulysses_sp", "cfg_parallel", "hybrid_cfg_sp")

REGEN_RESOLUTION_MAP: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "2k": (2560, 1440),
    "4k": (3840, 2160),
    "4k_dci": (4096, 2304),
}

_SIGMAS_2K_3STEP: tuple[float, ...] = (0.909375, 6.0 / 7.0, 2.0 / 3.0, 0.0)
_SIGMAS_IC_UP3: tuple[float, ...] = (0.834942, 0.696852, 0.468753, 0.0)
_SIGMAS_IC_UP4: tuple[float, ...] = (0.923077, 0.834942, 0.696852, 0.468753, 0.0)
_SIGMAS_IC_HF8: tuple[float, ...] = (
    1.0,
    0.99391,
    0.984288,
    0.966064,
    0.923077,
    0.834942,
    0.696852,
    0.468753,
    0.0,
)

_SHARP_CURVE_MAX_BYTES: int = 4 * 1024 * 1024
_SHARP_CURVE_STRIDE_BYTES: int = 32
_MAX_SILENCE_BYTES: int = 64 * 1024 * 1024
_SPATIAL_COMPRESSION: int = 16
_PATCH_SIZE: int = 2
_DEFAULT_SILENCE_FRAMES: int = 124


# ── ABI v17 ctypes Structs (#64..#73) imported from quantfunc.native.capi ─────


def bind_openh3_regen_capi(lib: Any) -> bool:
    """Bind ABI v17 #64..#73 symbols via L0 loader."""
    return _loader.bind_optional_openh3_regen(lib)


def assert_openh3_regen_engine_version(lib: Any) -> None:
    """Fail-closed unless effective engine version >= 0.0.28 and binds #64..#73 symbols."""
    eff_ver = _loader.resolve_effective_engine_version(lib)
    if eff_ver is None or eff_ver < MIN_OPENH3_REGEN_ENGINE_VERSION:
        ver_desc = _loader.describe_engine_version(lib, eff_ver)
        min_str = ".".join(str(x) for x in MIN_OPENH3_REGEN_ENGINE_VERSION)
        raise RuntimeError(f"Open-H3-Regenerate requires QuantFunc Engine >= {min_str}, found {ver_desc}.")
    if not bind_openh3_regen_capi(lib):
        raise RuntimeError("QuantFunc Engine library is missing Open-H3-Regenerate ABI v17 symbols (#64..#73).")


# ── Domain Helpers ────────────────────────────────────────────────────────────


def build_openh3_regen_sigmas(variant: str, refine_steps: int) -> tuple[float, ...]:
    """Return exact HF-verified Open-H3-Regenerate sigmas skipping timeSnrShift."""
    if variant == "regenerate_2k":
        if isinstance(refine_steps, bool) or refine_steps not in (1, 2, 3):
            raise ValueError(f"ENH_PR_H3S: regenerate_2k requires refine_steps in (1, 2, 3), got {refine_steps!r}")
        return _SIGMAS_2K_3STEP[-(refine_steps + 1) :]
    if variant == "regenerate_2k_ic":
        ic_map = {3: _SIGMAS_IC_UP3, 4: _SIGMAS_IC_UP4, 8: _SIGMAS_IC_HF8}
        if isinstance(refine_steps, bool) or refine_steps not in ic_map:
            raise ValueError(f"ENH_PR_ICS: regenerate_2k_ic requires refine_steps in (3, 4, 8), got {refine_steps!r}")
        return ic_map[refine_steps]
    raise ValueError(f"Unsupported Open-H3-Regenerate variant {variant!r}")


def inspect_sharp_branches(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Detect 100T ``sharp_curve_branches`` vs 516T ``minimax_h3_lms_v1.0_r64`` split-routing."""
    p = os.fspath(path)
    if not os.path.lexists(p):
        raise FileNotFoundError(f"Sharp checkpoint does not exist: {p!r}")
    real = os.path.realpath(p)
    st = os.stat(real)
    if not stat.S_ISREG(st.st_mode) or _is_reparse_point(os.lstat(real)):
        raise ValueError(f"Sharp checkpoint must resolve to a regular file: {p!r}")
    hdr = sniff_safetensors_header(real)
    if not hdr:
        raise ValueError(f"Empty safetensors header in {p!r}")
    keys = [k for k in hdr if k != "__metadata__"]
    curve_keys = [k for k in keys if ".curve_A." in k or ".curve_B." in k]
    adaln_lora = [k for k in keys if "adaln_proj.linear.lora_A" in k or "adaln_proj.linear.lora_B" in k]
    std_lora = [k for k in keys if (".lora_A." in k or ".lora_B." in k) and k not in set(adaln_lora)]
    if curve_keys and not adaln_lora and not std_lora:
        fmt = "sharp_100t"
    elif adaln_lora and std_lora:
        fmt = "lms_516t_split"
    elif adaln_lora:
        fmt = "sharp_adaln_lora"
    else:
        raise ValueError(f"Checkpoint {p!r} does not contain Sharp curve or LMS LoRA tensors")
    return {
        "format": fmt,
        "path": p,
        "sharp_keys_count": len(curve_keys) + len(adaln_lora),
        "lora_keys_count": len(std_lora),
        "split_lora_exclude_prefix": "adaln_proj.linear" if fmt == "lms_516t_split" else None,
    }


def validate_sharp_curve_bin(path: str | os.PathLike[str]) -> tuple[int, bytes]:
    """Fail-closed binary parser for ``lms_curve.bin`` (rejects symlinks/reparse points, >4MiB, non-32B, NaN/Inf)."""
    p = os.fspath(path)
    if not p or "\x00" in p:
        raise ValueError(f"SHARP_CURVE_BAD: invalid path {p!r}")
    if not os.path.lexists(p):
        raise FileNotFoundError(f"SHARP_CURVE_BAD: file does not exist: {p!r}")
    lst = os.lstat(p)
    if stat.S_ISLNK(lst.st_mode) or _is_reparse_point(lst):
        raise ValueError(f"SHARP_CURVE_BAD: symlinks/reparse points are rejected: {p!r}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"SHARP_CURVE_BAD: not a regular file: {p!r}")
    size = int(lst.st_size)
    if size <= 0 or size > _SHARP_CURVE_MAX_BYTES or (size % _SHARP_CURVE_STRIDE_BYTES) != 0:
        raise ValueError(
            f"SHARP_CURVE_BAD: invalid size {size} (must be in (0, {_SHARP_CURVE_MAX_BYTES}] and divisible by {_SHARP_CURVE_STRIDE_BYTES})"
        )
    with open(p, "rb") as fh:
        raw = fh.read(size + 1)
    if len(raw) != size:
        raise ValueError(f"SHARP_CURVE_BAD: truncated read on {p!r}")
    vals = struct.unpack(f"<{size // 4}f", raw)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"SHARP_CURVE_BAD: non-finite float values in {p!r}")
    return size // _SHARP_CURVE_STRIDE_BYTES, raw


def load_silence_audio_124f(
    path: str | os.PathLike[str] | None,
    target_frames: int = _DEFAULT_SILENCE_FRAMES,
) -> torch.Tensor:
    """Load ``silence_audio_124f.safetensors`` and crop/pad along temporal axis to ``target_frames``."""
    if path is None:
        raise FileNotFoundError(
            "Missing silence_audio_124f.safetensors: download Official assets/silence_audio_124f.safetensors "
            "or pass explicit audio_latents."
        )
    p = os.fspath(path)
    if isinstance(target_frames, bool) or not isinstance(target_frames, int) or target_frames < 1:
        raise ValueError(f"target_frames must be >= 1, got {target_frames!r}")
    if not os.path.lexists(p):
        raise FileNotFoundError(f"Silence audio file does not exist: {p!r}")
    real = os.path.realpath(p)
    st = os.stat(real)
    if not stat.S_ISREG(st.st_mode) or _is_reparse_point(os.lstat(real)):
        raise ValueError(f"Silence audio path must resolve to a regular file: {p!r}")
    if st.st_size > _MAX_SILENCE_BYTES or st.st_size < 8:
        raise ValueError(f"Invalid silence audio file size ({st.st_size} bytes): {p!r}")
    with open(real, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len <= 0 or 8 + hdr_len > st.st_size:
            raise ValueError(f"Malformed safetensors header in {p!r}")
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        entries = [(k, v) for k, v in header.items() if k != "__metadata__"]
        if not entries:
            raise ValueError(f"Silence audio file {p!r} has zero tensors")
        _, meta = entries[0]
        for pref in ("audio_latent", "silence_audio", "latents", "audio"):
            for k, v in entries:
                if k == pref:
                    meta = v
                    break
        dt_map = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
        dt_name = meta.get("dtype")
        shape = meta.get("shape")
        offs = meta.get("data_offsets")
        if dt_name not in dt_map or not isinstance(shape, list) or len(shape) not in (2, 3):
            raise ValueError(f"Unsupported silence audio metadata in {p!r}")
        begin, end = int(offs[0]), int(offs[1])
        fh.seek(8 + hdr_len + begin)
        buf = bytearray(fh.read(end - begin))
    tensor = torch.frombuffer(buf, dtype=dt_map[dt_name]).clone().reshape(*shape)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Non-finite values in silence audio {p!r}")
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    t_axis = 1 if (int(tensor.shape[1]) == _DEFAULT_SILENCE_FRAMES or int(tensor.shape[2]) != _DEFAULT_SILENCE_FRAMES) else 2
    cur_t = int(tensor.shape[t_axis])
    if cur_t == target_frames:
        return tensor
    if cur_t > target_frames:
        slc = [slice(None)] * tensor.ndim
        slc[t_axis] = slice(0, target_frames)
        return tensor[tuple(slc)].contiguous()
    tail_slc = [slice(None)] * tensor.ndim
    tail_slc[t_axis] = slice(cur_t - 1, cur_t)
    rep = [1] * tensor.ndim
    rep[t_axis] = target_frames - cur_t
    return torch.cat([tensor, tensor[tuple(tail_slc)].repeat(*rep)], dim=t_axis).contiguous()


def compute_latent_padding_4k(out_w_px: int, out_h_px: int) -> dict[str, int]:
    """Compute latent canvas and even patch-grid padding for native 4K (3840x2160 odd H_lat=135)."""
    lat_w = (out_w_px + _SPATIAL_COMPRESSION - 1) // _SPATIAL_COMPRESSION
    lat_h = (out_h_px + _SPATIAL_COMPRESSION - 1) // _SPATIAL_COMPRESSION
    pad_w = ((lat_w + _PATCH_SIZE - 1) // _PATCH_SIZE) * _PATCH_SIZE - lat_w
    pad_h = ((lat_h + _PATCH_SIZE - 1) // _PATCH_SIZE) * _PATCH_SIZE - lat_h
    return {
        "out_w_px": int(out_w_px),
        "out_h_px": int(out_h_px),
        "lat_w": int(lat_w),
        "lat_h": int(lat_h),
        "pad_w": int(pad_w),
        "pad_h": int(pad_h),
        "full_pw": int((lat_w + pad_w) // _PATCH_SIZE),
        "full_ph": int((lat_h + pad_h) // _PATCH_SIZE),
    }


def _normalize_regen_parallel(
    parallel: Mapping[str, Any] | None = None,
    *,
    devices: Sequence[int] | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
) -> dict[str, Any] | None:
    merged: dict[str, Any] = dict(parallel) if parallel is not None else {}
    if devices is not None:
        merged["devices"] = list(devices)
    if not merged:
        return None
    devs = [int(d) for d in (merged.get("devices") or [])]
    if len(devs) != len(set(devs)) or any(d < 0 for d in devs):
        raise ValueError(f"Invalid GPU device list {devs!r}")
    strategy = str(merged.get("strategy", "auto")).strip().lower()
    if strategy not in VALID_REGEN_PARALLEL_STRATEGIES:
        raise ValueError(f"Unsupported parallel strategy {strategy!r}; expected {VALID_REGEN_PARALLEL_STRATEGIES}")
    if len(devs) <= 1:
        return None
    if sm_probe is not None:
        sms = [sm_probe(d) for d in devs]
        valid = [s for s in sms if s is not None]
        if valid and len(set(valid)) > 1:
            raise RuntimeError(f"PAR_HETEROG_SM: heterogeneous SM architectures detected: {sms!r}")
    merged["devices"] = devs
    merged["strategy"] = strategy
    return merged


class QuantFuncOpenH3RegeneratePipeline:
    """High-level L4 SDK pipeline for Open-H3-Regenerate-2K, -IC, and Native 4K."""

    def __init__(
        self,
        *,
        transformer: Any = None,
        vae: Any = None,
        variant: str = "regenerate_2k",
        upscale_model_path: str | None = None,
        sharp_model_path: str | None = None,
        sharp_curve_path: str | None = None,
        silence_audio_path: str | None = None,
        prompt_embeds: torch.Tensor | None = None,
        parallel: Mapping[str, Any] | None = None,
        devices: Sequence[int] | None = None,
        license_path: str | os.PathLike[str] | None = None,
        auth: AuthConfig | str | None = None,
        _runner: Callable[..., dict[str, Any]] | None = None,
        _lib: Any = None,
        _sm_probe: Callable[[int], int | None] | None = None,
    ) -> None:
        if variant not in VALID_REGEN_VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of {VALID_REGEN_VARIANTS}")
        self.transformer = transformer
        self.vae = vae
        self.variant = variant
        self.upscale_model_path = upscale_model_path
        self.sharp_model_path = sharp_model_path
        self.sharp_info = inspect_sharp_branches(sharp_model_path) if sharp_model_path is not None else None
        self.sharp_curve_path = sharp_curve_path
        if sharp_curve_path is not None:
            validate_sharp_curve_bin(sharp_curve_path)
        self.silence_audio_path = silence_audio_path
        self.prompt_embeds = prompt_embeds
        self.parallel = _normalize_regen_parallel(parallel, devices=devices, sm_probe=_sm_probe)
        self.license_path = os.fspath(license_path) if license_path is not None else None
        if auth is None:
            self._auth: AuthConfig | None = getattr(transformer, "_auth", None)
        elif isinstance(auth, AuthConfig):
            self._auth = auth
        elif isinstance(auth, str):
            self._auth = resolve_auth(api_key=auth, required=False)
        else:
            raise TypeError(f"auth must be AuthConfig, str, or None, got {type(auth).__name__}")
        self._runner = _runner
        eff_lib = (
            _lib
            if _lib is not None
            else (
                getattr(getattr(transformer, "_handle", None), "lib", None)
                or getattr(transformer, "_lib", None)
            )
        )
        self._lib_load_error: Exception | None = getattr(transformer, "_lib_load_error", None)
        if eff_lib is None and _runner is None:
            dev_id = int(self.parallel["devices"][0]) if self.parallel else 0
            eff_lib, self._lib_load_error = _loader.try_load_lib(device_id=dev_id)
        self._lib = eff_lib

    def _encode_video_frames(self, video_frames: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(video_frames) or video_frames.ndim not in (4, 5):
            raise ValueError(
                f"Expected 4D [T, H, W, 3] or 5D [B, 3, T, H, W] video_frames, got {getattr(video_frames, 'shape', None)}"
            )
        if self.vae is None or (
            not callable(getattr(self.vae, "encode", None))
            and not callable(getattr(self.vae, "encode_pixels_to_normalized_latents", None))
        ):
            raise RuntimeError("Open-H3-Regenerate requires a bound vae with encode() when invoked with video_frames.")
        vid = video_frames
        if vid.ndim == 4:
            if vid.shape[-1] in (3, 4):
                vid = vid[..., :3].permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            else:
                vid = vid.unsqueeze(0).contiguous()
        elif vid.shape[-1] in (3, 4) and (
            vid.shape[1] not in (3, 4) or (vid.shape[2] > 4 and vid.shape[3] > 4)
        ):
            vid = vid[..., :3].permute(0, 4, 1, 2, 3).contiguous()
        vid_01 = vid.float()
        if vid_01.numel() > 0 and (float(vid_01.min().item()) < 0.0 or float(vid_01.max().item()) > 1.0):
            vid_01 = (vid_01 * 0.5 + 0.5).clamp(0.0, 1.0)
        enc_norm_fn = getattr(self.vae, "encode_pixels_to_normalized_latents", None)
        if callable(enc_norm_fn):
            enc = enc_norm_fn(vid_01)
        else:
            from quantfunc.pipelines.minimax_h3 import _encode_h3_pixels_01_to_vae_input

            vae_in = _encode_h3_pixels_01_to_vae_input(self.vae, vid_01)
            enc = self.vae.encode(vae_in)
            if isinstance(enc, tuple):
                enc = enc[0]
            if hasattr(enc, "latent_dist"):
                dist = enc.latent_dist
                enc = dist.mode() if callable(getattr(dist, "mode", None)) else dist.sample()
            elif hasattr(enc, "sample"):
                enc = enc.sample
            norm_lat_fn = getattr(self.vae, "normalize_latents", None)
            if callable(norm_lat_fn):
                enc = norm_lat_fn(enc)
        if not torch.is_tensor(enc) or enc.ndim != 5:
            raise RuntimeError(f"Open-H3-Regenerate VAE encode() returned invalid latents: {type(enc).__name__}")
        return enc

    def __call__(
        self,
        latents: torch.Tensor | None = None,
        *,
        video_frames: torch.Tensor | None = None,
        audio_latents: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
        target_resolution: str = "2k",
        target_size: tuple[int, int] | None = None,
        refine_steps: int = 3,
        upscale_method: str = "bilinear",
        sharpness: int = 1,
        sharp_strength: float = 1.0,
        tile_mode: str = "auto",
        latent_tile_size: int = 64,
        latent_tile_overlap: int = 8,
        video_cond_noise_aug: float = 0.999,
        hyperflow_endpoint_mode: str = "auto",
        freeze_clean_audio: bool = False,
        has_keyframes: bool = False,
        seed: int = 42,
        parallel: Mapping[str, Any] | None = None,
        devices: Sequence[int] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
    ) -> SimpleNamespace:
        if latents is None:
            if video_frames is None:
                raise ValueError("Expected 5D video latents [B, C, T, H, W] or video_frames tensor")
            latents = self._encode_video_frames(video_frames)
        if not torch.is_tensor(latents) or latents.ndim != 5:
            raise ValueError(f"Expected 5D video latents [B, C, T, H, W], got {getattr(latents, 'shape', None)}")
        if upscale_method not in VALID_REGEN_UPSCALE_METHODS:
            raise ValueError(f"Unsupported upscale_method {upscale_method!r}")
        if hyperflow_endpoint_mode not in VALID_HYPERFLOW_ENDPOINT_MODES:
            raise ValueError(f"Unsupported hyperflow_endpoint_mode {hyperflow_endpoint_mode!r}")
        if isinstance(sharp_strength, bool) or not math.isfinite(float(sharp_strength)) or not (0.0 <= float(sharp_strength) <= 2.0):
            raise ValueError(f"sharp_strength must be finite in [0.0, 2.0], got {sharp_strength!r}")
        if isinstance(video_cond_noise_aug, bool) or not math.isfinite(float(video_cond_noise_aug)) or not (0.0 <= float(video_cond_noise_aug) <= 1.0):
            raise ValueError(f"video_cond_noise_aug must be finite in [0.0, 1.0], got {video_cond_noise_aug!r}")

        is_fl2va = (self.variant == "regenerate_2k") or bool(has_keyframes)
        if upscale_method == "nearest-exact" and is_fl2va:
            raise ValueError("FL2VA Open-H3-Regenerate strictly forbids upscale_method='nearest-exact'")

        sigmas = build_openh3_regen_sigmas(self.variant, refine_steps)
        if target_size is not None:
            out_w_px, out_h_px = int(target_size[0]), int(target_size[1])
            if out_w_px < 64 or out_h_px < 64 or out_w_px % 16 != 0 or out_h_px % 16 != 0:
                raise ValueError(f"Custom target_size {target_size!r} must be >= 64 and divisible by 16")
        else:
            if target_resolution not in VALID_REGEN_RESOLUTIONS:
                raise ValueError(f"Unsupported target_resolution {target_resolution!r}")
            out_w_px, out_h_px = REGEN_RESOLUTION_MAP[target_resolution]

        geom = compute_latent_padding_4k(out_w_px, out_h_px)
        aud = audio_latents
        if aud is None:
            aud = load_silence_audio_124f(self.silence_audio_path, target_frames=_DEFAULT_SILENCE_FRAMES)

        eff_par = _normalize_regen_parallel(parallel, devices=devices, sm_probe=_sm_probe) or self.parallel
        roi_calls: list[Any] = []
        xfm_ptr = None
        if self.transformer is not None:
            xfm_ptr = getattr(self.transformer, "xfm", None)
            if xfm_ptr is None:
                xfm_ptr = getattr(getattr(self.transformer, "_handle", None), "xfm", None)

        def _set_roi(roi: QFStepRoi | None) -> None:
            handle = getattr(self.transformer, "_handle", None) if self.transformer is not None else None
            if (
                handle is not None
                and callable(getattr(handle, "set_step_roi", None))
                and (roi is not None or getattr(handle, "xfm", None) is not None)
                and callable(getattr(getattr(handle, "lib", None), "qf_xfm_set_step_roi", None))
            ):
                handle.set_step_roi(roi)
            elif self._lib is not None and xfm_ptr is not None:
                fn = getattr(self._lib, "qf_xfm_set_step_roi", None)
                if callable(fn):
                    rc = fn(xfm_ptr, ctypes.byref(roi) if roi is not None else None)
                    if rc != 0:
                        raise RuntimeError(
                            f"qf_xfm_set_step_roi failed with status {rc}{_loader.last_error_detail(self._lib)}"
                        )
            roi_calls.append(roi)

        meta = {
            "variant": self.variant,
            "curve_id": QF_ENHANCE_CURVE_OPENH3_REGEN if self.variant == "regenerate_2k" else QF_ENHANCE_CURVE_OPENH3_REGEN_IC,
            "sigmas": sigmas,
            "target_px": (out_w_px, out_h_px),
            "geom": geom,
            "sharp_info": self.sharp_info,
            "sharp_strength": float(sharp_strength),
            "sharp_curve_path": self.sharp_curve_path,
            "upscale_model_path": self.upscale_model_path,
            "upscale_method": upscale_method,
            "sharpness": int(sharpness),
            "tile_mode": tile_mode,
            "latent_tile_size": int(latent_tile_size),
            "latent_tile_overlap": int(latent_tile_overlap),
            "video_cond_noise_aug": float(video_cond_noise_aug),
            "hyperflow_endpoint_mode": hyperflow_endpoint_mode,
            "freeze_clean_audio": bool(freeze_clean_audio),
            "prog_flags": QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO if freeze_clean_audio else 0,
            "seed": int(seed),
            "parallel": eff_par,
        }

        try:
            if self._runner is not None:
                res = self._runner(
                    latents=latents,
                    audio_latents=aud,
                    meta=meta,
                    set_roi_fn=_set_roi,
                )
            else:
                if self._lib is None and self.transformer is not None:
                    self._lib = (
                        getattr(getattr(self.transformer, "_handle", None), "lib", None)
                        or getattr(self.transformer, "_lib", None)
                    )
                if self._lib is None:
                    dev_id = int(eff_par["devices"][0]) if eff_par else 0
                    self._lib, load_exc = _loader.try_load_lib(device_id=dev_id)
                    err = load_exc or self._lib_load_error
                    if self._lib is None:
                        detail = f" ({err})" if err is not None else ""
                        raise RuntimeError(
                            f"QuantFunc Engine (>= 0.0.28) native handle is required for Open-H3-Regenerate{detail}"
                        ) from err
                assert_openh3_regen_engine_version(self._lib)
                if self.transformer is None or self.vae is None:
                    raise RuntimeError(
                        "Open-H3-Regenerate native execution requires bound transformer and vae instances."
                    )
                if self.upscale_model_path is None:
                    raise RuntimeError(
                        "Open-H3-Regenerate native execution requires upscale_model_path (.safetensors)."
                    )
                if self.sharp_model_path is not None:
                    handle = getattr(self.transformer, "_handle", None) if self.transformer is not None else None
                    if handle is not None and callable(getattr(handle, "set_sharp_branches", None)):
                        handle.set_sharp_branches(
                            self.sharp_model_path,
                            self.sharp_curve_path,
                            float(sharp_strength),
                        )
                    elif xfm_ptr is not None:
                        rc_sharp = int(
                            self._lib.qf_xfm_set_sharp_branches(
                                xfm_ptr,
                                os.fsencode(self.sharp_model_path),
                                os.fsencode(self.sharp_curve_path) if self.sharp_curve_path else None,
                                ctypes.c_float(float(sharp_strength)),
                            )
                        )
                        if rc_sharp != 0:
                            raise RuntimeError(
                                f"qf_xfm_set_sharp_branches failed with status {rc_sharp}"
                                f"{_loader.last_error_detail(self._lib)}"
                            )

                b, c, t, in_h, in_w = (int(v) for v in latents.shape)
                lat_h = int(geom["lat_h"])
                lat_w = int(geom["lat_w"])
                eff_pe = prompt_embeds if prompt_embeds is not None else self.prompt_embeds
                exec_dev = resolve_pipeline_execution_device(
                    self.transformer,
                    latents=latents,
                    prompt_embeds=eff_pe,
                )
                if (
                    exec_dev.type == "cpu"
                    and torch.cuda.is_available()
                    and (
                        isinstance(self._lib, ctypes.CDLL)
                        or bool(getattr(self._lib, "_qf_requires_device_ptrs", False))
                    )
                ):
                    raw_dev_id = (
                        int(eff_par["devices"][0])
                        if (eff_par and eff_par.get("devices"))
                        else getattr(self.transformer, "_device_id", None)
                    )
                    fb_id = int(raw_dev_id) if raw_dev_id is not None and int(raw_dev_id) >= 0 else 0
                    exec_dev = torch.device(f"cuda:{fb_id}")
                elif (
                    exec_dev.type == "cuda"
                    and eff_par
                    and eff_par.get("devices")
                    and latents.device.type != "cuda"
                ):
                    exec_dev = torch.device(f"cuda:{int(eff_par['devices'][0])}")

                if exec_dev.type == "cuda" and torch.cuda.is_available():
                    dev_id = int(exec_dev.index) if exec_dev.index is not None else 0
                    stage_dev = exec_dev
                else:
                    raw_id = (
                        int(eff_par["devices"][0])
                        if (eff_par and eff_par.get("devices"))
                        else getattr(self.transformer, "_device_id", 0)
                    )
                    dev_id = int(raw_id) if raw_id is not None and int(raw_id) >= 0 else 0
                    stage_dev = latents.device

                up_cfg: dict[str, Any] = {"offload_mode": "auto"}
                if eff_par is not None:
                    up_cfg["parallel"] = eff_par
                elif self.parallel is not None:
                    up_cfg["parallel"] = self.parallel
                sync_native_auth_config(self._lib, self._auth, device_id=dev_id)
                up_handle = _handle.NativeUpscalerHandle.create(
                    self._lib,
                    weights_path=self.upscale_model_path,
                    device_id=dev_id,
                    config_json=up_cfg,
                )
                try:
                    lat_in_c = (
                        latents if latents.device == stage_dev else latents.to(device=stage_dev)
                    ).contiguous()
                    dt_map = {torch.float32: QF_DTYPE_FP32, torch.float16: QF_DTYPE_FP16, torch.bfloat16: QF_DTYPE_BF16}
                    if lat_in_c.dtype not in dt_map:
                        lat_in_c = lat_in_c.float()
                    qf_dt = dt_map[lat_in_c.dtype]
                    up_lat = torch.empty((b, c, t, lat_h, lat_w), dtype=lat_in_c.dtype, device=stage_dev)
                    rp = up_handle.new_run_params()
                    rp.latent_in = int(lat_in_c.data_ptr())
                    rp.latent_in_bytes = int(lat_in_c.numel() * lat_in_c.element_size())
                    rp.latent_out = int(up_lat.data_ptr())
                    rp.latent_out_capacity = int(up_lat.numel() * up_lat.element_size())
                    rp.in_dims = (ctypes.c_int32 * 5)(b, c, t, in_h, in_w)
                    rp.target_latent_t = t
                    rp.target_latent_h = lat_h
                    rp.target_latent_w = lat_w
                    rp.scale_override = 0.0
                    rp.in_dtype = int(qf_dt)
                    rp.out_dtype = int(qf_dt)
                    rp.sharpness = int(sharpness)
                    rp.tile_h = int(latent_tile_size) if tile_mode != "auto" else 0
                    rp.tile_w = int(latent_tile_size) if tile_mode != "auto" else 0
                    rp.tile_overlap = int(latent_tile_overlap) if tile_mode != "auto" else 0
                    rp.chunk_t = 0
                    flags = 0
                    if not lat_in_c.is_cuda:
                        flags |= QF_UPSCALER_FLAG_INPUT_IS_HOST
                    if not up_lat.is_cuda:
                        flags |= QF_UPSCALER_FLAG_OUTPUT_IS_HOST
                    rp.flags = int(flags)
                    if lat_in_c.is_cuda and torch.cuda.is_available():
                        raw_stream = int(torch.cuda.current_stream(lat_in_c.device).cuda_stream)
                        rp.producer_stream = raw_stream if raw_stream != 0 else _CUDA_STREAM_LEGACY
                    else:
                        rp.producer_stream = 0
                    rp.options_json = None
                    up_handle.run(rp)
                finally:
                    up_handle.destroy()

                pad_h, pad_w = int(geom["pad_h"]), int(geom["pad_w"])
                cur_lat = (
                    torch.nn.functional.pad(up_lat, (0, pad_w, 0, pad_h, 0, 0), mode="replicate")
                    if (pad_h > 0 or pad_w > 0)
                    else up_lat
                )
                s0 = float(sigmas[0]) if sigmas else 0.0
                if s0 > 0.0:
                    noise_gen = torch.Generator(device="cpu").manual_seed(int(seed))
                    noise = torch.randn(
                        cur_lat.shape,
                        generator=noise_gen,
                        dtype=torch.float32,
                        device="cpu",
                    ).to(device=cur_lat.device)
                    cur_lat = ((1.0 - s0) * cur_lat.float() + s0 * noise).to(dtype=cur_lat.dtype).contiguous()
                roi = QFStepRoi(
                    struct_size=ctypes.sizeof(QFStepRoi),
                    target_patch_y0=0,
                    target_patch_x0=0,
                    target_full_ph=int(geom["full_ph"]),
                    target_full_pw=int(geom["full_pw"]),
                    ref_patch_y0=-1,
                    ref_patch_x0=-1,
                    ref_patch_h=0,
                    ref_patch_w=0,
                )
                _set_roi(roi)
                eff_prompt = prompt_embeds if prompt_embeds is not None else self.prompt_embeds
                if eff_prompt is None:
                    txt_dim_fn = getattr(self.transformer, "_text_dim", None)
                    if callable(txt_dim_fn):
                        txt_dim = int(txt_dim_fn())
                    else:
                        cfg_obj = getattr(self.transformer, "config", None)
                        raw_dim = (
                            cfg_obj.get("text_dim")
                            if isinstance(cfg_obj, Mapping)
                            else getattr(cfg_obj, "text_dim", None)
                        )
                        txt_dim = int(raw_dim) if raw_dim else 4096
                    eff_prompt = torch.zeros((b, 1, txt_dim), dtype=cur_lat.dtype, device=cur_lat.device)
                else:
                    eff_prompt = eff_prompt.to(device=cur_lat.device, dtype=cur_lat.dtype)
                accepts_data_dir = _callable_accepts_kwarg(self.transformer, "data_direction")
                for s_cur, s_next in zip(sigmas[:-1], sigmas[1:], strict=True):
                    step_kw: dict[str, Any] = {
                        "encoder_hidden_states": eff_prompt,
                        "timestep": float(s_cur),
                        "return_dict": False,
                    }
                    if accepts_data_dir:
                        step_kw["data_direction"] = False
                    step_out = self.transformer(cur_lat, **step_kw)
                    vel = step_out[0] if isinstance(step_out, tuple) else getattr(step_out, "sample", step_out)
                    cur_lat = cur_lat + (float(s_next) - float(s_cur)) * vel
                regen_lat = cur_lat[:, :, :, :lat_h, :lat_w].contiguous()
                from quantfunc.pipelines.minimax_h3 import _decode_h3_latent_to_01

                decoded = _decode_h3_latent_to_01(self.vae, regen_lat)
                if not torch.is_tensor(decoded):
                    raise RuntimeError("Open-H3-Regenerate VAE decode failed to return frame tensor.")
                frames = decoded[:, :, :, :out_h_px, :out_w_px] if decoded.ndim == 5 else decoded
                res = {"latents": regen_lat, "audio_latents": aud, "frames": frames}
        finally:
            _set_roi(None)

        return SimpleNamespace(
            latents=res.get("latents", latents),
            audio_latents=res.get("audio_latents", aud),
            frames=res.get("frames"),
            meta=meta,
            roi_reset_verified=(len(roi_calls) > 0 and roi_calls[-1] is None),
        )


def load_openh3_regenerate_pipeline(
    *,
    transformer: Any = None,
    vae: Any = None,
    variant: str = "regenerate_2k",
    upscale_model_path: str | os.PathLike[str] | None = None,
    sharp_model_path: str | os.PathLike[str] | None = None,
    sharp_curve_path: str | os.PathLike[str] | None = None,
    silence_audio_path: str | os.PathLike[str] | None = None,
    prompt_embeds: torch.Tensor | None = None,
    parallel: Mapping[str, Any] | None = None,
    devices: Sequence[int] | None = None,
    license_path: str | os.PathLike[str] | None = None,
    auth: AuthConfig | str | None = None,
    _runner: Callable[..., dict[str, Any]] | None = None,
    _lib: Any = None,
    _sm_probe: Callable[[int], int | None] | None = None,
) -> QuantFuncOpenH3RegeneratePipeline:
    """Factory creating ``QuantFuncOpenH3RegeneratePipeline`` reusing H3 transformer/VAE."""
    return QuantFuncOpenH3RegeneratePipeline(
        transformer=transformer,
        vae=vae,
        variant=variant,
        upscale_model_path=os.fspath(upscale_model_path) if upscale_model_path is not None else None,
        sharp_model_path=os.fspath(sharp_model_path) if sharp_model_path is not None else None,
        sharp_curve_path=os.fspath(sharp_curve_path) if sharp_curve_path is not None else None,
        silence_audio_path=os.fspath(silence_audio_path) if silence_audio_path is not None else None,
        prompt_embeds=prompt_embeds,
        parallel=parallel,
        devices=devices,
        license_path=license_path,
        auth=auth,
        _runner=_runner,
        _lib=_lib,
        _sm_probe=_sm_probe,
    )
