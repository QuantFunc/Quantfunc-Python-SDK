"""Universal Fast VAE (`QuantFuncVAE`) and `load_vae` factory backed by the QuantFunc PC Engine.

Provides a Diffusers-compatible interface for 2D and 3D Conv-ResNet VAEs
(AutoencoderKL 2D and Wan Causal 3D families, dense FP16/BF16/FP32 and
`int8_tensorwise` checkpoints) and transparently delegates MiniMax-H3 VAE
checkpoints to ``QuantFuncMiniMaxH3VideoVAE``.

Normalization boundary contract (zero double-scaling):
- VAE-internal operators whose weights live inside the VAE checkpoint (such as
  batch-norm statistics, 2x2 patchify/unpatchify, and opaque alpha channel
  padding) are executed natively by the engine.
- External sampler latent scaling (``scaling_factor`` / ``shift_factor`` /
  ``latents_mean`` / ``latents_std``) is exposed via ``.config`` and explicit
  ``scale_latents`` / ``unscale_latents`` helpers; ``decode`` and ``encode``
  operate directly on the VAE's native latent domain without implicit rescaling.
"""

from __future__ import annotations

import copy
import ctypes
import dataclasses
import json
import logging
import math
import operator
import os
import re
import struct
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from quantfunc.core._vae_latent_norm import (
    scale_vae_latents,
    unscale_vae_latents,
    validate_vae_channel_stats,
    validate_vae_scalar_stats,
)
from quantfunc.core.checkpoint import (
    _open_regular_safetensors,
    _read_header_from_fh,
    estimate_object_bytes,
    resolve_checkpoint,
    stat_identity_key,
)
from quantfunc.core.config import (
    MAX_VRAM_BUDGET_MB,
    resolve_vram_budget_mb,
    AuthConfig,
    ParallelConfig,
    normalize_parallel_config,
    resolve_auth,
    sync_native_auth_config,
    validate_api_key,
    validate_runtime_memory_options,
)
from quantfunc.core.memory import (
    cleanup_on_oom,
    register_vram_cache_cleaner,
    validate_unload_bytes,
    validate_unload_mode,
)
from quantfunc.core.quant_ops import MAX_CHECKPOINT_HEADER_BYTES, MAX_COMFY_QUANT_BYTES
from quantfunc.core.vae_tile_algebra import (
    align_decode_latent_tiles,
    align_encode_pixel_tiles,
    plan_causal_decode_temporal_windows,
    plan_causal_encode_temporal_windows,
    stitch_temporal_chunks,
)
from quantfunc.models.base import _BaseConfigMixin, _BaseModelMixin, _parse_to_args
from quantfunc.models.minimax_h3_vae import (
    AutoencoderKLOutput,
    DecoderOutput,
    DiagonalGaussianDistribution,
    QuantFuncMiniMaxH3VideoVAE,
    _has_crisp_vae_signature,
    _is_sealed_h3_video_vae_header,
    _resolve_sealed_h3_temporal_ratio,
    detect_minimax_h3_vae_checkpoint,
)
from quantfunc.native import loader as _native_loader
from quantfunc.native.capi import (
    QF_AUDIO_VAE_EX_FLAG_INPUT_IS_HOST,
    QF_AUDIO_VAE_EX_FLAG_OUTPUT_IS_HOST,
    QF_DTYPE_BF16,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_DTYPE_UINT8,
    QF_UINT64_MAX,
    QF_VAE_COLOR_RAW,
    QF_VAE_COLOR_RGB_01,
    QF_VAE_COLOR_RGB_NEG1_1,
    QF_VAE_COLOR_RGB_U8,
    QF_VAE_ENC_FLAG_APPLY_LATENT_NORM,
    QF_VAE_ENC_FLAG_OUTPUT_IS_HOST,
    QF_VAE_ENC_FLAG_PIXELS_IS_HOST,
    QF_VAE_ENC_FLAG_RETURN_MOMENTS,
    QF_VAE_ENC_FLAGS_KNOWN_MASK,
    QF_VAE_FLAG_APPLY_LATENT_DENORM,
    QF_VAE_FLAG_LATENT_IS_HOST,
    QF_VAE_FLAG_OUTPUT_IS_HOST,
    QF_VAE_LAYOUT_BCTHW,
    QF_VAE_TEMPORAL_AUTO,
    ColdNeed,
    QFVaeEncodeParams,
)
from quantfunc.native.errors import UnsupportedError
from quantfunc.native.handle import (
    MIN_ENGINE_VERSION_FOR_MULTIGPU,
    LazyNativeVaeHandle,
    NativeAudioVaeHandle,
    NativeVaeHandle,
)
from quantfunc.native.installer import has_ready_so, validate_https_url
from quantfunc.native.loader import (
    _bind_optional_vae_encode as bind_optional_vae_encode,
)
from quantfunc.native.loader import (
    describe_engine_version,
    device_supports_native_bf16,
    has_native_audio_vae_ex_api,
    has_native_vae_api,
    has_native_vae_encode_api,
    load_lib,
    resolve_effective_engine_version,
)

_logger = logging.getLogger(__name__)
_DEFAULT_LOAD_LIB = load_lib

MIN_ENGINE_VERSION_FAST_VAE: tuple[int, int, int] = (0, 0, 27)
MIN_ENGINE_VERSION_LTX25_VAE: tuple[int, int, int] = (0, 0, 28)
_CUDA_STREAM_LEGACY: int = 1
_MAX_DECODE_BATCH_ITEMS: int = 64
_DEFAULT_SPATIAL_OVERLAP_LATENT: int = 2
_DEFAULT_FLUX2_BN_EPS: float = 1e-4

_LTX25_VIDEO_LATENT_CH: int = 128
_LTX25_VIDEO_PIXEL_CH: int = 3
_LTX25_VIDEO_SPATIAL_RATIO: int = 32
_LTX25_VIDEO_TEMPORAL_RATIO: int = 8
_LTX25_VIDEO_TEMPORAL_KERNEL: int = 3
_LTX25_AUDIO_LATENT_CH: int = 8
_LTX25_AUDIO_FREQ_BINS: int = 16
_LTX25_AUDIO_STEREO_CH: int = 2
_LTX25_AUDIO_IN_SR: int = 16000
_LTX25_AUDIO_OUT_SR: int = 48000
_LTX25_AUDIO_HOP: int = 160
_LTX25_AUDIO_DOWNSAMPLE: int = 4
_LTX25_VIDEO_FAMILIES: frozenset[str] = frozenset({"ltx25_video_na", "ltx25_video_conv"})
# Only the convolutional LTX-2.5 video VAE variant accepts decode_timestep conditioning.
_LTX25_TIMESTEP_COND_FAMILIES: frozenset[str] = frozenset({"ltx25_video_conv"})

# Canonical Wan 2.1 / Qwen-Image 16-ch and Wan 2.2 TI2V 48-ch Diffusers AutoencoderKLWan stats.
_WAN21_LATENTS_MEAN: tuple[float, ...] = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
_WAN21_LATENTS_STD: tuple[float, ...] = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)
_WAN22_LATENTS_MEAN: tuple[float, ...] = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
_WAN22_LATENTS_STD: tuple[float, ...] = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)
# Canonical Qwen-Image-2.1 64-ch 16x spatial RGBA VAE stats.
_QWEN_IMAGE21_LATENTS_MEAN: tuple[float, ...] = (
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
)
_QWEN_IMAGE21_LATENTS_STD: tuple[float, ...] = (
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
)

NativeFastVaeHandle = NativeVaeHandle
LazyNativeFastVaeHandle = LazyNativeVaeHandle

_VALID_BACKENDS: frozenset[str] = frozenset({"auto", "native", "python"})
_ENV_VAE_BACKEND: str = "QF_VAE_BACKEND"
_DENSE_ST_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32"})
_FP8_ST_DTYPES: frozenset[str] = frozenset({"F8_E4M3", "F8_E5M2"})
_SUPPORTED_CONV_QUANT_FORMAT: str = "int8_tensorwise"
_ST_DTYPE_BYTES: Mapping[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_TORCH_TO_QF_DTYPE: Mapping[torch.dtype, int] = {
    torch.float32: QF_DTYPE_FP32,
    torch.float16: QF_DTYPE_FP16,
    torch.bfloat16: QF_DTYPE_BF16,
    torch.uint8: QF_DTYPE_UINT8,
}

_H3_ANCHOR_PREFIXES: tuple[str, ...] = (
    "decoder.blocks.0.attn.to_qkv",
    "blocks.0.attn.to_qkv",
    "decoder.transformer_blocks.0.attn.to_qkv",
    "transformer_blocks.0.attn.to_qkv",
)
_H3_ANCHOR_SUFFIXES: tuple[str, ...] = (
    ".weight",
    ".qw_i4_packed",
    ".qw_fp4_packed",
    ".qweight",
)
_H3_ANCHOR_KEYS: tuple[str, ...] = tuple(
    f"{pfx}{sfx}" for pfx in _H3_ANCHOR_PREFIXES for sfx in _H3_ANCHOR_SUFFIXES
)

_DIFFUSERS_UP_BLOCK_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.")
_DIFFUSERS_UPSAMPLER_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.conv\.weight$")
_COMFY_UP_BLOCK_RE = re.compile(r"^decoder\.up\.(\d+)\.")
_COMFY_UPSAMPLER_RE = re.compile(r"^decoder\.up\.(\d+)\.upsample\.conv\.weight$")
_WAN_DIFFUSERS_SPATIAL_UP_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.resample\.1\.weight$")
_WAN_DIFFUSERS_TIME_UP_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.time_conv\.weight$")
_WAN_FLAT_SPATIAL_UP_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.resample\.1\.weight$")
_WAN_FLAT_TIME_UP_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.time_conv\.weight$")
_WAN_NESTED_STAGE_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.")
_WAN_NESTED_SPATIAL_UP_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.resample\.1\.weight$")
_WAN_NESTED_TIME_UP_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.time_conv\.weight$")

_GLOBAL_PROVENANCE_HOOKS_LOCK = threading.RLock()
_GLOBAL_PROVENANCE_HOOKS: list[Callable[..., Any]] = []
_PROVENANCE_TLS = threading.local()


def assert_engine_supports_fast_vae(
    lib: Any,
    *,
    feature: str = "QuantFuncVAE",
    min_version: tuple[int, int, int] = MIN_ENGINE_VERSION_FAST_VAE,
) -> None:
    """Fail closed with UnsupportedError when engine version is missing, legacy, or below ``min_version``."""
    min_str = ".".join(str(x) for x in min_version)
    ver = resolve_effective_engine_version(lib)
    if ver is None:
        raise UnsupportedError(
            f"{feature} requires QuantFunc PC Engine >= {min_str}, "
            "but the loaded engine version could not be determined."
        )
    if ver == (0, 0, 0):
        raise UnsupportedError(
            f"{feature} requires QuantFunc PC Engine >= {min_str} (legacy build detected)."
        )
    if ver < min_version:
        ver_str = ".".join(str(x) for x in ver)
        raise UnsupportedError(
            f"{feature} requires QuantFunc PC Engine >= {min_str} (loaded {ver_str}); "
            f"please upgrade QuantFunc PC Engine to >= {min_str}."
        )


# ── Validation & dtype helpers ───────────────────────────────────────────────


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} in VAE metadata")


def _strict_json_loads(raw_text: str, *, context: str) -> Any:
    try:
        return json.loads(raw_text, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"QuantFuncVAE: invalid {context}: {exc}") from exc


def _validate_uint64_bytes(bytes_requested: Any) -> int:
    if isinstance(bytes_requested, bool):
        raise ValueError("unload_vram bytes_requested must be an integer, not bool")
    req = operator.index(bytes_requested)
    if not 0 <= req <= QF_UINT64_MAX:
        raise ValueError(f"unload_vram bytes_requested must fit uint64, got {bytes_requested!r}")
    return req


def _resolve_vae_backend(backend: str | None) -> str:
    if backend is None or (isinstance(backend, str) and backend.strip().lower() == "auto"):
        raw = os.environ.get(_ENV_VAE_BACKEND, "auto").strip().lower()
        mode = raw or "auto"
    elif isinstance(backend, str):
        mode = backend.strip().lower()
    else:
        raise ValueError(f"QuantFuncVAE: backend must be a string, got {backend!r}")
    if mode not in _VALID_BACKENDS:
        raise ValueError(
            f"QuantFuncVAE: backend must be one of {sorted(_VALID_BACKENDS)}, got {backend!r}"
        )
    return mode


_resolve_vram_budget_mb = resolve_vram_budget_mb


def resolve_fast_vae_compute_dtype(
    dtype: torch.dtype | str | None,
    device: torch.device | str,
    *,
    lib: Any | None = None,
    checkpoint_dtype: str | None = None,
) -> torch.dtype:
    """Resolve target torch.dtype with hardware BF16 guard on pre-Ampere GPUs."""
    dev = torch.device(device)
    if dtype is None or (isinstance(dtype, str) and dtype.strip().lower() == "auto"):
        if dev.type != "cuda":
            return torch.float32
        if not device_supports_native_bf16(dev, lib=lib):
            return torch.float16
        return torch.float16 if checkpoint_dtype == "F16" else torch.bfloat16

    if isinstance(dtype, str):
        key = dtype.strip().lower()
        mapping = {
            "fp16": torch.float16,
            "float16": torch.float16,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        if key not in mapping:
            raise ValueError(
                f"QuantFuncVAE: unsupported dtype {dtype!r}; expected 'auto', 'bf16', 'fp16', or 'fp32'"
            )
        resolved = mapping[key]
    elif isinstance(dtype, torch.dtype):
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"QuantFuncVAE: unsupported torch.dtype {dtype!r}")
        resolved = dtype
    else:
        raise ValueError(f"QuantFuncVAE: invalid dtype {dtype!r}")

    if dev.type == "cpu" and resolved == torch.float16:
        raise ValueError("QuantFuncVAE: float16 is not supported on CPU; select 'auto', 'bf16', or 'fp32'")
    if dev.type == "cuda" and resolved == torch.bfloat16 and not device_supports_native_bf16(dev, lib=lib):
        _logger.warning(
            "QuantFuncVAE: target GPU lacks native BF16 tensor support; falling back to float16."
        )
        return torch.float16
    return resolved


def _is_physical_cuda_device(dev: torch.device) -> bool:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = 0 if dev.index is None else int(dev.index)
    return 0 <= idx < torch.cuda.device_count()


def _resolve_producer_stream(t: torch.Tensor) -> int:
    if not t.is_cuda or not torch.cuda.is_available():
        return 0
    try:
        cs = torch.cuda.current_stream(t.device)
        raw = int(getattr(cs, "cuda_stream", 0) or 0)
        return raw if raw != 0 else _CUDA_STREAM_LEGACY
    except Exception:  # noqa: BLE001
        return 0


def _require_qf_dtype(dt: torch.dtype, *, role: str, allow_uint8: bool = False) -> int:
    code = _TORCH_TO_QF_DTYPE.get(dt)
    if code is None or (dt == torch.uint8 and not allow_uint8):
        raise ValueError(f"QuantFuncVAE: unsupported {role} dtype {dt!r}")
    return int(code)


# ── Checkpoint detection & trust-boundary validation ─────────────────────────


@dataclass(frozen=True)
class FastVAECheckpointInfo:
    """Validated structural and quantization summary probed from a VAE safetensors header."""

    path: Path
    family: str  # "h3" | "autoencoder_kl_2d" | "wan_causal_3d"
    arch: str  # C-API vae_arch
    key_style: str  # "h3" | "comfy" | "diffusers" | "wan21" | "wan22" | "diffusers_wan"
    latent_channels: int
    in_channels: int
    out_channels: int
    spatial_compression_ratio: int
    temporal_compression_ratio: int
    latent_dim: int
    is_video: bool
    truncates_unaligned_video_frames: bool
    pad_channel_value: float | None
    has_encoder: bool
    has_bn: bool
    has_quant_conv: bool
    has_post_quant_conv: bool
    patch_size: int
    temporal_kernel: int
    quant: str  # "dense" | "int8_tensorwise"
    checkpoint_dtype: str


def _parse_validated_safetensors_header(
    path: str | os.PathLike[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], Any, int]:
    """Open regular safetensors once (TOCTOU-safe) and return validated tensors, metadata, fh, data_base."""
    p = os.fspath(path)
    if not p:
        raise ValueError("QuantFuncVAE: checkpoint path must be non-empty")
    if os.path.islink(p) and not os.path.exists(p):
        raise ValueError(f"QuantFuncVAE: checkpoint path is a broken symlink: {p!r}")
    fh, file_size = _open_regular_safetensors(p)
    try:
        raw_hdr, data_base, data_size = _read_header_from_fh(
            fh, file_size, p, max_header_bytes=MAX_CHECKPOINT_HEADER_BYTES
        )
        try:
            hdr_text = raw_hdr.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"QuantFuncVAE: safetensors header is not valid UTF-8: {exc}") from exc
        header_obj = _strict_json_loads(hdr_text, context="safetensors header")
        if not isinstance(header_obj, dict):
            raise ValueError("QuantFuncVAE: safetensors header must be a JSON object")
        raw_meta = header_obj.pop("__metadata__", None)
        if raw_meta is None:
            metadata: dict[str, Any] = {}
        elif isinstance(raw_meta, dict):
            metadata = raw_meta
        else:
            raise ValueError("QuantFuncVAE: safetensors __metadata__ must be a JSON object")

        tensors: dict[str, dict[str, Any]] = {}
        for name, info in header_obj.items():
            if not isinstance(name, str) or not isinstance(info, dict):
                raise ValueError(f"QuantFuncVAE: malformed safetensors entry {name!r}")
            dt_name = info.get("dtype")
            shape = info.get("shape")
            offsets = info.get("data_offsets")
            if not isinstance(dt_name, str) or not dt_name:
                raise ValueError(f"QuantFuncVAE: missing dtype for tensor {name!r}")
            if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
                raise ValueError(f"QuantFuncVAE: invalid shape for tensor {name!r}: {shape!r}")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(type(o) is int and o >= 0 for o in offsets)
            ):
                raise ValueError(f"QuantFuncVAE: invalid data_offsets for tensor {name!r}: {offsets!r}")
            off0, off1 = offsets
            if off0 > off1 or off1 > data_size:
                raise ValueError(
                    f"QuantFuncVAE: data_offsets {offsets!r} out of bounds for tensor {name!r}"
                )
            bpe = _ST_DTYPE_BYTES.get(dt_name)
            if bpe is not None:
                expected_bytes = math.prod(shape) * bpe
                if (off1 - off0) != expected_bytes:
                    raise ValueError(
                        f"QuantFuncVAE: byte span {off1 - off0} != expected {expected_bytes} for {name!r}"
                    )
            tensors[name] = {
                "dtype": dt_name,
                "shape": tuple(shape),
                "data_offsets": (off0, off1),
            }
        return tensors, metadata, fh, data_base
    except BaseException:
        fh.close()
        raise


def _validate_conv_quant_metadata(
    fh: Any,
    data_base: int,
    tensors: Mapping[str, Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> str:
    quant_layers = 0

    if "_quantization_metadata" in metadata:
        raw_qm = metadata["_quantization_metadata"]
        if not isinstance(raw_qm, str):
            raise ValueError("QuantFuncVAE: _quantization_metadata must be a JSON string")
        qmeta = _strict_json_loads(raw_qm, context="_quantization_metadata")
        if not isinstance(qmeta, dict):
            raise ValueError("QuantFuncVAE: _quantization_metadata must be a JSON object")
        layers = qmeta.get("layers", {})
        if not isinstance(layers, dict):
            raise ValueError("QuantFuncVAE: _quantization_metadata.layers must be a JSON object")
        for layer_name, desc in layers.items():
            if not isinstance(desc, dict):
                raise ValueError(f"QuantFuncVAE: invalid quantization entry for {layer_name!r}")
            fmt = desc.get("format")
            if fmt != _SUPPORTED_CONV_QUANT_FORMAT:
                raise ValueError(
                    f"QuantFuncVAE: unsupported quantization format {fmt!r} on {layer_name!r}; "
                    f"only {_SUPPORTED_CONV_QUANT_FORMAT!r} is supported"
                )
            convrot = desc.get("convrot", False)
            if not isinstance(convrot, bool) or convrot:
                raise ValueError(f"QuantFuncVAE: convrot must be false on Conv-ResNet VAE layer {layer_name!r}")
            w_info = tensors.get(f"{layer_name}.weight")
            ws_info = tensors.get(f"{layer_name}.weight_scale")
            if w_info is None or w_info["dtype"] != "I8":
                raise ValueError(f"QuantFuncVAE: quantized layer {layer_name!r} requires I8 weight")
            if ws_info is None or ws_info["dtype"] not in _DENSE_ST_DTYPES:
                raise ValueError(f"QuantFuncVAE: quantized layer {layer_name!r} requires floating weight_scale")
            w_shape = w_info["shape"]
            if len(w_shape) not in (2, 4, 5) or int(w_shape[0]) <= 0:
                raise ValueError(f"QuantFuncVAE: invalid quantized weight shape on {layer_name!r}")
            out_ch = int(w_shape[0])
            ws_shape = tuple(ws_info["shape"])
            if ws_shape not in ((), (1,), (out_ch,), (out_ch, 1)):
                raise ValueError(
                    f"QuantFuncVAE: weight_scale shape {ws_shape!r} incompatible with out_ch={out_ch} on {layer_name!r}"
                )
            quant_layers += 1

    for k, info in tensors.items():
        if not k.endswith(".comfy_quant"):
            continue
        off0, off1 = info["data_offsets"]
        nbytes = off1 - off0
        if nbytes <= 0 or nbytes > MAX_COMFY_QUANT_BYTES:
            raise ValueError(f"QuantFuncVAE: .comfy_quant tensor {k!r} size {nbytes} out of bounds")
        if info["dtype"] not in ("U8", "I8"):
            raise ValueError(f"QuantFuncVAE: .comfy_quant tensor {k!r} must be U8/I8, got {info['dtype']!r}")
        fh.seek(data_base + off0)
        raw_cq = fh.read(nbytes)
        if len(raw_cq) != nbytes:
            raise ValueError(f"QuantFuncVAE: unexpected EOF reading {k!r}")
        try:
            cq_text = raw_cq.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"QuantFuncVAE: .comfy_quant {k!r} is not valid UTF-8: {exc}") from exc
        cq_obj = _strict_json_loads(cq_text, context=f".comfy_quant ({k})")
        if not isinstance(cq_obj, dict):
            raise ValueError(f"QuantFuncVAE: .comfy_quant {k!r} must be a JSON object")
        fmt = cq_obj.get("format")
        if fmt != _SUPPORTED_CONV_QUANT_FORMAT:
            raise ValueError(
                f"QuantFuncVAE: unsupported quantization format {fmt!r} on {k!r}; "
                f"only {_SUPPORTED_CONV_QUANT_FORMAT!r} is supported"
            )
        convrot = cq_obj.get("convrot", False)
        if not isinstance(convrot, bool) or convrot:
            raise ValueError(f"QuantFuncVAE: convrot must be false on Conv-ResNet VAE layer {k!r}")
        base = k[: -len(".comfy_quant")]
        w_info = tensors.get(f"{base}.weight")
        ws_info = tensors.get(f"{base}.weight_scale")
        if w_info is None or w_info["dtype"] != "I8":
            raise ValueError(f"QuantFuncVAE: quantized layer {base!r} requires I8 weight")
        if ws_info is None or ws_info["dtype"] not in _DENSE_ST_DTYPES:
            raise ValueError(f"QuantFuncVAE: quantized layer {base!r} requires floating weight_scale")
        out_ch = int(w_info["shape"][0]) if w_info["shape"] else 0
        ws_shape = tuple(ws_info["shape"])
        if out_ch <= 0 or ws_shape not in ((), (1,), (out_ch,), (out_ch, 1)):
            raise ValueError(
                f"QuantFuncVAE: weight_scale shape {ws_shape!r} incompatible with out_ch={out_ch} on {base!r}"
            )
        quant_layers += 1

    if quant_layers == 0 and any(
        info["dtype"] == "I8" and k.endswith(".weight") for k, info in tensors.items()
    ):
        raise ValueError(
            "QuantFuncVAE: found I8 weights without valid int8_tensorwise quantization metadata"
        )
    return _SUPPORTED_CONV_QUANT_FORMAT if quant_layers > 0 else "dense"


def _dominant_float_dtype(tensors: Mapping[str, Mapping[str, Any]]) -> str:
    for key in (
        "decoder.conv_in.weight",
        "decoder.conv1.weight",
        "decoder.conv_out.weight",
        "decoder.head.2.weight",
    ):
        info = tensors.get(key)
        if info is not None and info["dtype"] in _DENSE_ST_DTYPES:
            return str(info["dtype"])
    for info in tensors.values():
        if info["dtype"] in _DENSE_ST_DTYPES:
            return str(info["dtype"])
    return "F32"


_FAST_VAE_SPEC_CACHE_MAX_ENTRIES: int = 16
_FAST_VAE_SPEC_CACHE_MAX_BYTES: int = 10 << 20  # 10 MiB
_FAST_VAE_SPEC_CACHE: OrderedDict[
    tuple[str, int, int, int, int],
    tuple[FastVAECheckpointInfo, int],
] = OrderedDict()
_FAST_VAE_SPEC_CACHE_CUR_BYTES: int = 0
_FAST_VAE_SPEC_CACHE_LOCK = threading.Lock()


def clear_fast_vae_spec_cache() -> None:
    """Clear the bounded ``stat4``-keyed Fast VAE checkpoint spec LRU."""
    global _FAST_VAE_SPEC_CACHE_CUR_BYTES
    with _FAST_VAE_SPEC_CACHE_LOCK:
        _FAST_VAE_SPEC_CACHE.clear()
        _FAST_VAE_SPEC_CACHE_CUR_BYTES = 0


if __name__ == "quantfunc.models.vae":
    register_vram_cache_cleaner(
        "fast_vae_spec_cache",
        lambda mode, dev_id: clear_fast_vae_spec_cache() if (mode == "release_all" and dev_id is None) else None,
    )


def _get_cached_fast_vae_spec(
    key: tuple[str, int, int, int, int],
    *,
    ckpt_path: Path,
) -> FastVAECheckpointInfo | None:
    with _FAST_VAE_SPEC_CACHE_LOCK:
        entry = _FAST_VAE_SPEC_CACHE.get(key)
        if entry is None:
            return None
        _FAST_VAE_SPEC_CACHE.move_to_end(key)
        cloned = copy.deepcopy(entry[0])
    return dataclasses.replace(cloned, path=ckpt_path)


def _put_cached_fast_vae_spec(
    key: tuple[str, int, int, int, int],
    info: FastVAECheckpointInfo,
) -> None:
    global _FAST_VAE_SPEC_CACHE_CUR_BYTES
    cloned = copy.deepcopy(info)
    est_bytes = estimate_object_bytes(cloned)
    if est_bytes <= 0 or est_bytes > _FAST_VAE_SPEC_CACHE_MAX_BYTES:
        return
    with _FAST_VAE_SPEC_CACHE_LOCK:
        old = _FAST_VAE_SPEC_CACHE.pop(key, None)
        if old is not None:
            _FAST_VAE_SPEC_CACHE_CUR_BYTES -= old[1]
        while _FAST_VAE_SPEC_CACHE and (
            len(_FAST_VAE_SPEC_CACHE) >= _FAST_VAE_SPEC_CACHE_MAX_ENTRIES
            or _FAST_VAE_SPEC_CACHE_CUR_BYTES + est_bytes > _FAST_VAE_SPEC_CACHE_MAX_BYTES
        ):
            _, evicted = _FAST_VAE_SPEC_CACHE.popitem(last=False)
            _FAST_VAE_SPEC_CACHE_CUR_BYTES -= evicted[1]
        _FAST_VAE_SPEC_CACHE[key] = (cloned, est_bytes)
        _FAST_VAE_SPEC_CACHE_CUR_BYTES += est_bytes


def detect_fast_vae_checkpoint(path: str | os.PathLike[str]) -> FastVAECheckpointInfo:
    """Detect and fail-closed validate a VAE safetensors checkpoint from its header."""
    ckpt_path = Path(os.fspath(path))
    pre_key = stat_identity_key(ckpt_path, follow_symlinks=True)
    if pre_key is not None:
        cached = _get_cached_fast_vae_spec(pre_key, ckpt_path=ckpt_path)
        if cached is not None:
            return cached

    tensors, metadata, fh, data_base = _parse_validated_safetensors_header(ckpt_path)

    def _classify_open() -> FastVAECheckpointInfo:
        dom_dtype = _dominant_float_dtype(tensors)

        # 1. Fail-closed rejections & LTX-2.5 Audio / Video VAE detection.
        has_ltx_aud_dec = (
            "audio_vae.decoder.conv_in.conv.weight" in tensors
            or "audio_vae.decoder.conv_in.weight" in tensors
        )
        has_ltx_voc = (
            "vocoder.vocoder.resblocks.0.convs1.0.weight" in tensors
            or "vocoder.resblocks.0.convs1.0.weight" in tensors
        )
        if "pre_block.attn.zero_k_bias" in tensors or (has_ltx_aud_dec != has_ltx_voc):
            raise UnsupportedError("QuantFuncVAE [VF_REJ_AUD]: Audio VAE checkpoints are not supported")

        is_h3_ckpt = _is_sealed_h3_video_vae_header(metadata, tensors) or any(
            k in tensors for k in _H3_ANCHOR_KEYS
        )
        if any(
            info["dtype"] in _FP8_ST_DTYPES and not (is_h3_ckpt and info["dtype"] == "F8_E4M3")
            for info in tensors.values()
        ):
            raise UnsupportedError("QuantFuncVAE [VF_REJ_FP8]: FP8 VAE checkpoints are not supported")

        # Validate CrispVAE signatures BEFORE LTX / sealed / generic branches to prevent mixed-header bypass.
        has_ltx_video_na = "decoder.conv_in_x_t.weight" in tensors
        has_ltx_video_conv = "decoder.conv_in.conv.weight" in tensors
        if _has_crisp_vae_signature(metadata, tensors):
            if (has_ltx_aud_dec and has_ltx_voc) or has_ltx_video_na or has_ltx_video_conv:
                raise ValueError(
                    "Mixed LTX and CrispVAE checkpoint header is not supported (fail-closed)."
                )
            h3_info = detect_minimax_h3_vae_checkpoint(ckpt_path)
            return FastVAECheckpointInfo(
                path=ckpt_path,
                family="h3",
                arch="minimax_h3_crisp",
                key_style="h3",
                latent_channels=int(h3_info.latent_channels),
                in_channels=int(h3_info.in_channels),
                out_channels=int(h3_info.out_channels),
                spatial_compression_ratio=int(h3_info.vae_ratio),
                temporal_compression_ratio=int(h3_info.vae_ratio_t),
                latent_dim=3,
                is_video=True,
                truncates_unaligned_video_frames=False,
                pad_channel_value=None,
                has_encoder=bool(h3_info.has_encoder),
                has_bn=False,
                has_quant_conv=(h3_info.quant_conv_key is not None),
                has_post_quant_conv=(h3_info.post_quant_conv_key is not None),
                patch_size=1,
                temporal_kernel=1,
                quant=str(h3_info.quant),
                checkpoint_dtype=dom_dtype,
            )

        if has_ltx_aud_dec and has_ltx_voc:
            quant_aud = _validate_conv_quant_metadata(fh, data_base, tensors, metadata)
            has_aud_enc = (
                "audio_vae.encoder.conv_in.conv.weight" in tensors
                or "audio_vae.encoder.conv_in.weight" in tensors
            )
            return FastVAECheckpointInfo(
                path=ckpt_path,
                family="ltx25_audio",
                arch="ltx25_audio",
                key_style="ltx25_audio",
                latent_channels=_LTX25_AUDIO_LATENT_CH,
                in_channels=_LTX25_AUDIO_STEREO_CH,
                out_channels=_LTX25_AUDIO_STEREO_CH,
                spatial_compression_ratio=_LTX25_AUDIO_DOWNSAMPLE,
                temporal_compression_ratio=_LTX25_AUDIO_HOP,
                latent_dim=2,
                is_video=False,
                truncates_unaligned_video_frames=False,
                pad_channel_value=None,
                has_encoder=has_aud_enc,
                has_bn=("audio_vae.per_channel_statistics.mean-of-means" in tensors),
                has_quant_conv=False,
                has_post_quant_conv=False,
                patch_size=1,
                temporal_kernel=1,
                quant=quant_aud,
                checkpoint_dtype=dom_dtype,
            )

        if "decoder.conv_in_x_t.weight" in tensors:
            quant_na = _validate_conv_quant_metadata(fh, data_base, tensors, metadata)
            has_na_enc = "encoder.conv_in.conv.weight" in tensors or "encoder.conv_in.weight" in tensors
            return FastVAECheckpointInfo(
                path=ckpt_path,
                family="ltx25_video_na",
                arch="ltx25_video_na",
                key_style="ltx25_na",
                latent_channels=_LTX25_VIDEO_LATENT_CH,
                in_channels=_LTX25_VIDEO_PIXEL_CH,
                out_channels=_LTX25_VIDEO_PIXEL_CH,
                spatial_compression_ratio=_LTX25_VIDEO_SPATIAL_RATIO,
                temporal_compression_ratio=_LTX25_VIDEO_TEMPORAL_RATIO,
                latent_dim=3,
                is_video=True,
                truncates_unaligned_video_frames=True,
                pad_channel_value=None,
                has_encoder=has_na_enc,
                has_bn=("per_channel_statistics.mean-of-means" in tensors),
                has_quant_conv=False,
                has_post_quant_conv=False,
                patch_size=1,
                temporal_kernel=_LTX25_VIDEO_TEMPORAL_KERNEL,
                quant=quant_na,
                checkpoint_dtype=dom_dtype,
            )

        if "decoder.conv_in.conv.weight" in tensors:
            if "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight" not in tensors:
                raise UnsupportedError("QuantFuncVAE [VF_REJ_COG]: CogVideoX VAE checkpoints are not supported")
            cin_ltx_conv = tensors["decoder.conv_in.conv.weight"]
            if len(cin_ltx_conv["shape"]) != 5:
                raise UnsupportedError(
                    f"QuantFuncVAE [VF_REJ_UNSUPPORTED]: LTX Conv3D decoder.conv_in.conv.weight rank {len(cin_ltx_conv['shape'])}"
                )
            quant_ltx = _validate_conv_quant_metadata(fh, data_base, tensors, metadata)
            has_conv_enc = "encoder.conv_in.conv.weight" in tensors or "encoder.conv_in.weight" in tensors
            return FastVAECheckpointInfo(
                path=ckpt_path,
                family="ltx25_video_conv",
                arch="ltx25_video_conv",
                key_style="ltx25_conv3d",
                latent_channels=int(cin_ltx_conv["shape"][1]),
                in_channels=_LTX25_VIDEO_PIXEL_CH,
                out_channels=_LTX25_VIDEO_PIXEL_CH,
                spatial_compression_ratio=_LTX25_VIDEO_SPATIAL_RATIO,
                temporal_compression_ratio=_LTX25_VIDEO_TEMPORAL_RATIO,
                latent_dim=3,
                is_video=True,
                truncates_unaligned_video_frames=True,
                pad_channel_value=None,
                has_encoder=has_conv_enc,
                has_bn=("per_channel_statistics.mean-of-means" in tensors),
                has_quant_conv=False,
                has_post_quant_conv=False,
                patch_size=1,
                temporal_kernel=_LTX25_VIDEO_TEMPORAL_KERNEL,
                quant=quant_ltx,
                checkpoint_dtype=dom_dtype,
            )

        if (
            "decoder.up_blocks.2.upsamplers.0.upscale_conv.weight" in tensors
            or any(k.endswith(".upscale_conv.weight") for k in tensors)
        ):
            raise UnsupportedError("QuantFuncVAE [VF_REJ_SEEDVR2]: SeedVR2 VAE checkpoints are not supported")

        if "decoder.mid.block_1.mix_factor" in tensors:
            raise UnsupportedError(
                "QuantFuncVAE [VF_REJ_SVD]: SVD Temporal VideoDecoder checkpoints are not supported"
            )

        if any(k.startswith("student.dconv_encoder.") for k in tensors):
            raise UnsupportedError("QuantFuncVAE [VF_REJ_MAGE]: Mage-VAE checkpoints are not supported")

        if "decoder.22.bias" in tensors or (
            "decoder.1.weight" in tensors and "decoder.conv_in.weight" not in tensors
        ):
            raise UnsupportedError("QuantFuncVAE [VF_REJ_TAE]: TAESD/TAEHV checkpoints are not supported")

        # 2. MiniMax-H3 video/image VAE detection (for load_vae delegation).
        # Never let sealed-header detection preempt a Crisp signature (force fail-closed Crisp validation!).
        if _is_sealed_h3_video_vae_header(metadata, tensors) and not _has_crisp_vae_signature(metadata, tensors):
            enc_conv_out_c = int(tensors["encoder.conv_out.weight"]["shape"][0])
            enc_in_c = int(tensors["encoder.conv_in.weight"]["shape"][1])
            ratio_t, _ = _resolve_sealed_h3_temporal_ratio(metadata, default_ratio_t=4)
            return FastVAECheckpointInfo(
                path=ckpt_path,
                family="h3",
                arch="minimax_h3_sealed",
                key_style="h3",
                latent_channels=enc_conv_out_c // 2,
                in_channels=enc_in_c,
                out_channels=enc_in_c,
                spatial_compression_ratio=1,
                temporal_compression_ratio=int(ratio_t),
                latent_dim=3,
                is_video=(int(ratio_t) > 1),
                truncates_unaligned_video_frames=False,
                pad_channel_value=None,
                has_encoder=True,
                has_bn=False,
                has_quant_conv=False,
                has_post_quant_conv=False,
                patch_size=1,
                temporal_kernel=1,
                quant="quantfunc_sealed",
                checkpoint_dtype=dom_dtype,
            )

        if any(k in tensors for k in _H3_ANCHOR_KEYS):
            return FastVAECheckpointInfo(
                path=ckpt_path,
                family="h3",
                arch="minimax_h3",
                key_style="h3",
                latent_channels=0,
                in_channels=3,
                out_channels=3,
                spatial_compression_ratio=1,
                temporal_compression_ratio=1,
                latent_dim=3,
                is_video=True,
                truncates_unaligned_video_frames=False,
                pad_channel_value=None,
                has_encoder=("encoder.conv_in.weight" in tensors),
                has_bn=False,
                has_quant_conv=any(k.endswith("quant_conv.weight") for k in tensors),
                has_post_quant_conv=any(k.endswith("post_quant_conv.weight") for k in tensors),
                patch_size=1,
                temporal_kernel=1,
                quant="dense",
                checkpoint_dtype=dom_dtype,
            )

        # 3. Family B: Wan Causal 3D
        is_diffusers_wan = (
            "decoder.up_blocks.0.resnets.0.norm1.gamma" in tensors
            and "decoder.conv_in.weight" in tensors
            and len(tensors["decoder.conv_in.weight"]["shape"]) == 5
        )
        is_native_wan = "decoder.middle.0.residual.0.gamma" in tensors

        if is_diffusers_wan or is_native_wan:
            quant = _validate_conv_quant_metadata(fh, data_base, tensors, metadata)
            if is_diffusers_wan:
                cin = tensors["decoder.conv_in.weight"]["shape"]
                cout_info = tensors.get("decoder.conv_out.weight")
                if cout_info is None or len(cout_info["shape"]) != 5:
                    raise ValueError("QuantFuncVAE: Diffusers Wan checkpoint missing 5D decoder.conv_out.weight")
                z_dim = int(cin[1])
                out_ch = int(cout_info["shape"][0])
                tk = int(cout_info["shape"][2])
                has_enc = "encoder.conv_in.weight" in tensors
                in_ch = int(tensors["encoder.conv_in.weight"]["shape"][1]) if has_enc else out_ch
                n_sp = len({int(m.group(1)) for k in tensors for m in (_WAN_DIFFUSERS_SPATIAL_UP_RE.match(k),) if m})
                n_tm = len({int(m.group(1)) for k in tensors for m in (_WAN_DIFFUSERS_TIME_UP_RE.match(k),) if m})
                sp_ratio = 1 << (n_sp if n_sp > 0 else 3)
                tm_ratio = 1 << (n_tm if n_tm > 0 else 2)
                return FastVAECheckpointInfo(
                    path=ckpt_path,
                    family="wan_causal_3d",
                    arch="wan21_causal3d",
                    key_style="diffusers_wan",
                    latent_channels=z_dim,
                    in_channels=in_ch,
                    out_channels=out_ch,
                    spatial_compression_ratio=sp_ratio,
                    temporal_compression_ratio=tm_ratio,
                    latent_dim=3,
                    is_video=True,
                    truncates_unaligned_video_frames=(tm_ratio > 1),
                    pad_channel_value=1.0 if (out_ch == 4 or in_ch == 4) else None,
                    has_encoder=has_enc,
                    has_bn=False,
                    has_quant_conv=("quant_conv.weight" in tensors),
                    has_post_quant_conv=("post_quant_conv.weight" in tensors),
                    patch_size=1,
                    temporal_kernel=tk,
                    quant=quant,
                    checkpoint_dtype=dom_dtype,
                )

            conv1 = tensors.get("decoder.conv1.weight")
            head2 = tensors.get("decoder.head.2.weight")
            if conv1 is None or head2 is None or len(conv1["shape"]) != 5 or len(head2["shape"]) != 5:
                raise ValueError("QuantFuncVAE: Wan checkpoint missing 5D decoder.conv1.weight / decoder.head.2.weight")
            z_dim = int(conv1["shape"][1])
            head_out_ch = int(head2["shape"][0])
            tk = int(head2["shape"][2])
            has_enc = "encoder.conv1.weight" in tensors
            is_nested = "decoder.upsamples.0.upsamples.0.residual.2.weight" in tensors

            if is_nested and tk == 1:
                stages = {int(m.group(1)) for k in tensors for m in (_WAN_NESTED_STAGE_RE.match(k),) if m}
                sp_ups = {
                    (int(m.group(1)), int(m.group(2)))
                    for k in tensors
                    for m in (_WAN_NESTED_SPATIAL_UP_RE.match(k),)
                    if m
                }
                n_sp = len(sp_ups) if sp_ups else max(1, len(stages) - 1)
                sp_ratio = 1 << n_sp
                in_ch = int(tensors["encoder.conv1.weight"]["shape"][1]) if has_enc else head_out_ch
                return FastVAECheckpointInfo(
                    path=ckpt_path,
                    family="wan_causal_3d",
                    arch="qwen_image21_causal3d",
                    key_style="wan22",
                    latent_channels=z_dim,
                    in_channels=in_ch,
                    out_channels=head_out_ch,
                    spatial_compression_ratio=sp_ratio,
                    temporal_compression_ratio=1,
                    latent_dim=2,
                    is_video=False,
                    truncates_unaligned_video_frames=False,
                    pad_channel_value=1.0,
                    has_encoder=has_enc,
                    has_bn=False,
                    has_quant_conv=("conv1.weight" in tensors),
                    has_post_quant_conv=("conv2.weight" in tensors),
                    patch_size=1,
                    temporal_kernel=1,
                    quant=quant,
                    checkpoint_dtype=dom_dtype,
                )

            if is_nested:
                patch_size = 2 if (head_out_ch > 4 and head_out_ch % 4 == 0) else 1
                patch_area = patch_size * patch_size
                out_ch = head_out_ch // patch_area
                enc_in_raw = int(tensors["encoder.conv1.weight"]["shape"][1]) if has_enc else head_out_ch
                in_ch = enc_in_raw // patch_area if (patch_size > 1 and enc_in_raw % patch_area == 0) else out_ch
                sp_ups = {
                    (int(m.group(1)), int(m.group(2)))
                    for k in tensors
                    for m in (_WAN_NESTED_SPATIAL_UP_RE.match(k),)
                    if m
                }
                tm_ups = {
                    (int(m.group(1)), int(m.group(2)))
                    for k in tensors
                    for m in (_WAN_NESTED_TIME_UP_RE.match(k),)
                    if m
                }
                n_sp = len(sp_ups) if sp_ups else 3
                n_tm = len(tm_ups) if tm_ups else 2
                sp_ratio = (1 << n_sp) * patch_size
                tm_ratio = 1 << n_tm
                return FastVAECheckpointInfo(
                    path=ckpt_path,
                    family="wan_causal_3d",
                    arch="wan22_ti2v_causal3d",
                    key_style="wan22",
                    latent_channels=z_dim,
                    in_channels=in_ch,
                    out_channels=out_ch,
                    spatial_compression_ratio=sp_ratio,
                    temporal_compression_ratio=tm_ratio,
                    latent_dim=3,
                    is_video=True,
                    truncates_unaligned_video_frames=(tm_ratio > 1),
                    pad_channel_value=1.0 if (out_ch == 4 or in_ch == 4) else None,
                    has_encoder=has_enc,
                    has_bn=False,
                    has_quant_conv=("conv1.weight" in tensors),
                    has_post_quant_conv=("conv2.weight" in tensors),
                    patch_size=patch_size,
                    temporal_kernel=tk,
                    quant=quant,
                    checkpoint_dtype=dom_dtype,
                )

            n_sp = len({int(m.group(1)) for k in tensors for m in (_WAN_FLAT_SPATIAL_UP_RE.match(k),) if m})
            n_tm = len({int(m.group(1)) for k in tensors for m in (_WAN_FLAT_TIME_UP_RE.match(k),) if m})
            sp_ratio = 1 << (n_sp if n_sp > 0 else 3)
            tm_ratio = 1 << (n_tm if n_tm > 0 else 2)
            in_ch = int(tensors["encoder.conv1.weight"]["shape"][1]) if has_enc else head_out_ch
            return FastVAECheckpointInfo(
                path=ckpt_path,
                family="wan_causal_3d",
                arch="wan21_causal3d",
                key_style="wan21",
                latent_channels=z_dim,
                in_channels=in_ch,
                out_channels=head_out_ch,
                spatial_compression_ratio=sp_ratio,
                temporal_compression_ratio=tm_ratio,
                latent_dim=3,
                is_video=True,
                truncates_unaligned_video_frames=(tm_ratio > 1),
                pad_channel_value=1.0 if (head_out_ch == 4 or in_ch == 4) else None,
                has_encoder=has_enc,
                has_bn=False,
                has_quant_conv=("conv1.weight" in tensors),
                has_post_quant_conv=("conv2.weight" in tensors),
                patch_size=1,
                temporal_kernel=tk,
                quant=quant,
                checkpoint_dtype=dom_dtype,
            )

        # 4. Family A: AutoencoderKL 2D
        if "decoder.conv_in.weight" in tensors:
            cin_shape = tensors["decoder.conv_in.weight"]["shape"]
            if len(cin_shape) == 5 and int(cin_shape[1]) in (1 << 5, 1 << 6):
                raise UnsupportedError(
                    "QuantFuncVAE [VF_REJ_HUNYUAN]: 5D HunyuanVideo VAE checkpoints are not supported"
                )
            if len(cin_shape) == 4 and int(cin_shape[1]) == (1 << 6):
                raise UnsupportedError(
                    "QuantFuncVAE [VF_REJ_HUNYUAN]: 64ch 32x HunyuanVideo VAE checkpoints are not supported"
                )
            if len(cin_shape) != 4:
                raise UnsupportedError(
                    f"QuantFuncVAE [VF_REJ_UNSUPPORTED]: unsupported decoder.conv_in.weight rank {len(cin_shape)}"
                )

            is_diffusers = (
                "decoder.up_blocks.0.resnets.0.conv1.weight" in tensors
                or "decoder.up_blocks.0.resnets.0.norm1.weight" in tensors
            )
            is_comfy = "decoder.up.0.block.0.conv1.weight" in tensors
            if is_diffusers == is_comfy:
                raise UnsupportedError(
                    "QuantFuncVAE [VF_REJ_UNSUPPORTED]: 2D VAE checkpoint must match ComfyUI/BFL or Diffusers layout"
                )
            cout_info = tensors.get("decoder.conv_out.weight")
            if cout_info is None or len(cout_info["shape"]) != 4:
                raise ValueError("QuantFuncVAE: 2D VAE checkpoint missing 4D decoder.conv_out.weight")

            quant = _validate_conv_quant_metadata(fh, data_base, tensors, metadata)
            z_ch = int(cin_shape[1])
            out_ch = int(cout_info["shape"][0])
            has_enc = "encoder.conv_in.weight" in tensors
            in_ch = int(tensors["encoder.conv_in.weight"]["shape"][1]) if has_enc else out_ch
            has_bn = "bn.running_mean" in tensors or "bn.running_var" in tensors
            if has_bn:
                if "bn.running_mean" not in tensors or "bn.running_var" not in tensors:
                    raise ValueError("QuantFuncVAE: incomplete batch-norm statistics in checkpoint")
                bm = tensors["bn.running_mean"]
                bv = tensors["bn.running_var"]
                if bm["dtype"] not in _DENSE_ST_DTYPES or bv["dtype"] not in _DENSE_ST_DTYPES:
                    raise ValueError("QuantFuncVAE: bn.running_mean/var must have floating dtype")
                expected_bn_ch = 4 * z_ch
                if tuple(bm["shape"]) != (expected_bn_ch,) or tuple(bv["shape"]) != (expected_bn_ch,):
                    raise ValueError(
                        f"QuantFuncVAE: bn.running_mean/var shape {bm['shape']}/{bv['shape']} != {(expected_bn_ch,)}"
                    )

            if is_diffusers:
                ups = {int(m.group(1)) for k in tensors for m in (_DIFFUSERS_UPSAMPLER_RE.match(k),) if m}
                lvls = {int(m.group(1)) for k in tensors for m in (_DIFFUSERS_UP_BLOCK_RE.match(k),) if m}
            else:
                ups = {int(m.group(1)) for k in tensors for m in (_COMFY_UPSAMPLER_RE.match(k),) if m}
                lvls = {int(m.group(1)) for k in tensors for m in (_COMFY_UP_BLOCK_RE.match(k),) if m}
            n_up = len(ups) if ups else max(1, len(lvls) - 1)
            base_ratio = 1 << n_up

            has_qc = "quant_conv.weight" in tensors or "encoder.quant_conv.weight" in tensors
            has_pqc = "post_quant_conv.weight" in tensors or "decoder.post_quant_conv.weight" in tensors
            flux1_ch = 1 << 4
            if has_bn:
                arch = "flux2_kl2d"
                patch_size = 2
                latent_ch = 4 * z_ch
                sp_ratio = base_ratio * 2
            elif z_ch == flux1_ch and not has_pqc:
                arch = "flux1_kl2d"
                patch_size = 1
                latent_ch = z_ch
                sp_ratio = base_ratio
            else:
                arch = "sdxl_kl2d"
                patch_size = 1
                latent_ch = z_ch
                sp_ratio = base_ratio

            return FastVAECheckpointInfo(
                path=ckpt_path,
                family="autoencoder_kl_2d",
                arch=arch,
                key_style="diffusers" if is_diffusers else "comfy",
                latent_channels=latent_ch,
                in_channels=in_ch,
                out_channels=out_ch,
                spatial_compression_ratio=sp_ratio,
                temporal_compression_ratio=1,
                latent_dim=2,
                is_video=False,
                truncates_unaligned_video_frames=False,
                pad_channel_value=1.0 if (out_ch == 4 or in_ch == 4) else None,
                has_encoder=has_enc,
                has_bn=has_bn,
                has_quant_conv=has_qc,
                has_post_quant_conv=has_pqc,
                patch_size=patch_size,
                temporal_kernel=1,
                quant=quant,
                checkpoint_dtype=dom_dtype,
            )

        raise UnsupportedError("QuantFuncVAE [VF_REJ_UNSUPPORTED]: unrecognized VAE checkpoint layout")

    with fh:
        fstat_match = False
        if pre_key is not None:
            try:
                fst = os.fstat(fh.fileno())
                if fst.st_ino != 0:
                    fstat_s4 = (int(fst.st_dev), int(fst.st_ino), int(fst.st_size), int(fst.st_mtime_ns))
                    fstat_match = (pre_key[1:] == fstat_s4)
            except OSError:
                fstat_match = False
        info = _classify_open()
        if fstat_match:
            try:
                fst_post = os.fstat(fh.fileno())
                fstat_post_s4 = (
                    int(fst_post.st_dev),
                    int(fst_post.st_ino),
                    int(fst_post.st_size),
                    int(fst_post.st_mtime_ns),
                )
                fstat_match = (fst_post.st_ino != 0 and pre_key is not None and pre_key[1:] == fstat_post_s4)
            except OSError:
                fstat_match = False
    if pre_key is not None and fstat_match:
        post_key = stat_identity_key(ckpt_path, follow_symlinks=True)
        if post_key == pre_key:
            _put_cached_fast_vae_spec(pre_key, info)
    return info


# ── Provenance hook registry (global + per-instance) ─────────────────────────


def register_vae_provenance_hook(hook: Callable[..., Any]) -> None:
    """Register a process-wide provenance callback invoked once per top-level VAE encode."""
    if not callable(hook):
        raise TypeError("provenance hook must be callable")
    with _GLOBAL_PROVENANCE_HOOKS_LOCK:
        if hook not in _GLOBAL_PROVENANCE_HOOKS:
            _GLOBAL_PROVENANCE_HOOKS.append(hook)


def unregister_vae_provenance_hook(hook: Callable[..., Any]) -> bool:
    """Remove a previously registered process-wide VAE provenance callback."""
    with _GLOBAL_PROVENANCE_HOOKS_LOCK:
        if hook in _GLOBAL_PROVENANCE_HOOKS:
            _GLOBAL_PROVENANCE_HOOKS.remove(hook)
            return True
        return False


def clear_vae_provenance_hooks() -> None:
    """Clear all registered process-wide VAE provenance callbacks."""
    with _GLOBAL_PROVENANCE_HOOKS_LOCK:
        _GLOBAL_PROVENANCE_HOOKS.clear()


def _acquire_native_lib_for_vae(dev_id: int, *, require_native: bool) -> Any | None:
    mod_patched = load_lib is not _DEFAULT_LOAD_LIB
    loader_patched = _native_loader.load_lib is not _DEFAULT_LOAD_LIB
    try:
        if mod_patched:
            return load_lib(device_id=dev_id)
        if loader_patched:
            return _native_loader.load_lib(device_id=dev_id)
        if _native_loader._LIB is not None:
            return _native_loader._LIB
        if not has_ready_so(device_id=dev_id):
            if require_native:
                raise UnsupportedError(
                    "QuantFuncVAE: backend='native' requested, but no QuantFunc PC Engine library is installed"
                )
            return None
        return _native_loader.load_lib(device_id=dev_id, auto_install=False, check_updates=False)
    except UnsupportedError:
        if require_native:
            raise
        return None
    except Exception as exc:  # noqa: BLE001
        if require_native:
            raise RuntimeError(f"QuantFuncVAE: failed to load native engine: {exc}") from exc
        _logger.info("QuantFuncVAE native engine unavailable: %s", exc)
        return None


_DEFAULT_VAE_BLOCK_OUT_CHANNELS: tuple[int, ...] = (128, 256, 512, 512)
_DEFAULT_VAE_SAMPLE_SIZE: int = 1024


def _default_block_out_channels(info: FastVAECheckpointInfo) -> tuple[int, ...]:
    """Derive Diffusers-compatible ``block_out_channels`` so ``2**(len-1) == base_spatial_ratio``."""
    base_ratio = max(1, int(info.spatial_compression_ratio) // max(1, int(info.patch_size)))
    n_stages = max(1, int(base_ratio).bit_length())
    if n_stages <= len(_DEFAULT_VAE_BLOCK_OUT_CHANNELS):
        return _DEFAULT_VAE_BLOCK_OUT_CHANNELS[:n_stages]
    return _DEFAULT_VAE_BLOCK_OUT_CHANNELS + (_DEFAULT_VAE_BLOCK_OUT_CHANNELS[-1],) * (
        n_stages - len(_DEFAULT_VAE_BLOCK_OUT_CHANNELS)
    )


def _default_temperal_downsample(info: FastVAECheckpointInfo) -> list[bool]:
    """Compute Diffusers AutoencoderKLWan ``temperal_downsample`` flags matching spatial & temporal compression."""
    if info.family != "wan_causal_3d":
        return []
    n_sp = max(0, int(info.spatial_compression_ratio).bit_length() - 1)
    n_tm = min(n_sp, max(0, int(info.temporal_compression_ratio).bit_length() - 1))
    return [False] * (n_sp - n_tm) + [True] * n_tm


def _resolve_local_vae_path_and_config(
    pretrained_model_name_or_path: str | os.PathLike[str],
    *,
    filename: str | None = None,
    subfolder: str | None = None,
) -> tuple[Path | None, dict[str, Any]]:
    """Resolve a local VAE file or Diffusers VAE directory (``config.json`` + ``.safetensors``)."""
    raw_path = Path(os.path.expanduser(os.fspath(pretrained_model_name_or_path)))
    if (raw_path.exists() or raw_path.is_symlink()) and not raw_path.is_dir():
        return raw_path, {}
    if not raw_path.is_dir():
        return None, {}

    if subfolder:
        search_dir = raw_path / subfolder
    elif (
        (raw_path / "vae").is_dir()
        and not (raw_path / "diffusion_pytorch_model.safetensors").is_file()
        and not any(raw_path.glob("*.safetensors"))
    ):
        search_dir = raw_path / "vae"
    else:
        search_dir = raw_path

    if not search_dir.is_dir():
        return None, {}

    dir_cfg: dict[str, Any] = {}
    cfg_file = search_dir / "config.json"
    if cfg_file.is_file():
        cfg_obj = _strict_json_loads(cfg_file.read_text(encoding="utf-8"), context=f"{cfg_file}")
        if isinstance(cfg_obj, dict):
            for key in ("latents_mean", "latents_std", "scaling_factor", "shift_factor", "temperal_downsample"):
                if key in cfg_obj and cfg_obj[key] is not None:
                    dir_cfg[key] = cfg_obj[key]

    ckpt_path: Path | None = None
    if filename:
        cand = search_dir / filename
        if cand.is_file():
            ckpt_path = cand
    else:
        std_file = search_dir / "diffusion_pytorch_model.safetensors"
        if std_file.is_file():
            ckpt_path = std_file
        else:
            st_files = sorted(p for p in search_dir.glob("*.safetensors") if p.is_file())
            if len(st_files) == 1:
                ckpt_path = st_files[0]

    return ckpt_path, dir_cfg


# ── Main L2 Universal Fast VAE class ─────────────────────────────────────────


def _validate_decode_timestep(
    timestep: torch.Tensor | float | int | None,
) -> float | None:
    """Validate optional VAE decode timestep (scalar or uniform 0D/1D tensor in ``[0.0, 1.0]``)."""
    if timestep is None:
        return None
    if isinstance(timestep, torch.Tensor):
        if not timestep.is_floating_point():
            raise ValueError(
                f"QuantFuncVAE.decode(): timestep tensor must be floating-point, got dtype={timestep.dtype}"
            )
        if timestep.ndim > 1 or int(timestep.numel()) < 1:
            raise ValueError(
                f"QuantFuncVAE.decode(): timestep tensor must be 0D or non-empty 1D, got shape={tuple(timestep.shape)}"
            )
        if not bool(torch.isfinite(timestep).all().item()):
            raise ValueError("QuantFuncVAE.decode(): timestep tensor contains non-finite values")
        flat = timestep.reshape(-1)
        if int(flat.numel()) > 1 and not bool((flat == flat[0]).all().item()):
            raise ValueError(
                "QuantFuncVAE.decode(): heterogeneous per-sample timestep tensor requires "
                "enable_slicing() or uniform values"
            )
        ts_val = float(flat[0].item())
    else:
        if isinstance(timestep, bool) or not isinstance(timestep, int | float):
            raise ValueError(
                f"QuantFuncVAE.decode(): timestep must be a float, int, or floating torch.Tensor, got {type(timestep).__name__}"
            )
        try:
            ts_val = float(timestep)
        except OverflowError as exc:
            raise ValueError(
                f"QuantFuncVAE.decode(): timestep overflows float64, got {timestep!r}"
            ) from exc
        if not math.isfinite(ts_val):
            raise ValueError(f"QuantFuncVAE.decode(): timestep must be finite, got {timestep!r}")
    if not (0.0 <= ts_val <= 1.0):
        raise ValueError(f"QuantFuncVAE.decode(): timestep must be in [0.0, 1.0], got {ts_val!r}")
    return ts_val


def _resolve_canonical_latents_stats(
    info: FastVAECheckpointInfo,
    latents_mean: Any,
    latents_std: Any,
) -> tuple[Any, Any]:
    """Backfill canonical per-channel stats for single-file 3D checkpoints when both are None."""
    if latents_mean is None and latents_std is None and info.family == "wan_causal_3d":
        ch = info.latent_channels
        if not isinstance(ch, bool) and isinstance(ch, int) and ch > 0:
            if ch == len(_WAN21_LATENTS_MEAN):
                return _WAN21_LATENTS_MEAN, _WAN21_LATENTS_STD
            if ch == len(_WAN22_LATENTS_MEAN):
                return _WAN22_LATENTS_MEAN, _WAN22_LATENTS_STD
            if info.arch == "qwen_image21_causal3d" and ch == len(_QWEN_IMAGE21_LATENTS_MEAN):
                return _QWEN_IMAGE21_LATENTS_MEAN, _QWEN_IMAGE21_LATENTS_STD
    return latents_mean, latents_std


def _validate_timestep_conditioning(
    info: FastVAECheckpointInfo,
    timestep_conditioning: bool | None,
) -> bool:
    """Resolve and fail-closed validate ``timestep_conditioning`` against checkpoint capabilities."""
    if timestep_conditioning is None:
        return bool(info.family in _LTX25_TIMESTEP_COND_FAMILIES)
    if not isinstance(timestep_conditioning, bool):
        raise ValueError(
            f"QuantFuncVAE: timestep_conditioning must be bool or None, got {timestep_conditioning!r}"
        )
    if timestep_conditioning and info.family not in _LTX25_TIMESTEP_COND_FAMILIES:
        raise ValueError(
            f"QuantFuncVAE: timestep_conditioning=True is not supported for family={info.family!r} "
            f"(arch={info.arch!r})"
        )
    return bool(timestep_conditioning)


class QuantFuncVAE(_BaseModelMixin, _BaseConfigMixin):
    """Universal Diffusers-compatible 2D/3D Fast VAE backed by the QuantFunc PC Engine.

    Supports AutoencoderKL 2D and Wan Causal 3D families (dense FP16/BF16/FP32 and
    ``int8_tensorwise`` checkpoints), native ``decode`` / ``decode_batch`` / ``decode_tiled`` /
    ``encode`` / ``encode_tiled``, VRAM offload, and encode provenance hooks.
    """

    config_name: str = "config.json"

    def __init__(
        self,
        info: FastVAECheckpointInfo,
        *,
        native_handle: NativeFastVaeHandle | LazyNativeFastVaeHandle,
        compute_dtype: torch.dtype,
        device: torch.device,
        scaling_factor: float | None = 1.0,
        shift_factor: float | None = 0.0,
        latents_mean: Sequence[float] | None = None,
        latents_std: Sequence[float] | None = None,
        temperal_downsample: Sequence[bool] | None = None,
        auth_config: AuthConfig | None = None,
        timestep_conditioning: bool | None = None,
        sample_size: int | None = None,
        block_out_channels: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.info = info
        self.arch = info.arch
        self.family = info.family
        self.key_style = info.key_style
        self.quant = info.quant
        eff_timestep_cond = _validate_timestep_conditioning(info, timestep_conditioning)
        eff_lm, eff_ls = _resolve_canonical_latents_stats(info, latents_mean, latents_std)
        validated_stats = validate_vae_channel_stats(
            eff_lm, eff_ls, info.latent_channels, label="QuantFuncVAE"
        )
        lm_list, ls_list = (None, None) if validated_stats is None else validated_stats
        sf_val, sh_val = validate_vae_scalar_stats(scaling_factor, shift_factor, label="QuantFuncVAE")

        self.latent_channels = int(info.latent_channels)
        self.z_dim = self.latent_channels
        self.in_channels = int(info.in_channels)
        self.out_channels = int(info.out_channels)
        self.spatial_compression_ratio = int(info.spatial_compression_ratio)
        self.temporal_compression_ratio = int(info.temporal_compression_ratio)
        self.patch_size = int(info.patch_size)
        self.temporal_kernel = int(info.temporal_kernel)
        self.latent_dim = int(info.latent_dim)
        self.is_video = bool(info.is_video)
        self.handles_tiling: bool = True
        self.use_slicing: bool = False
        self.use_tiling: bool = False
        self.tile_sample_min_height: int | None = None
        self.tile_sample_min_width: int | None = None
        self.tile_sample_stride_height: int | None = None
        self.tile_sample_stride_width: int | None = None
        self.tile_sample_min_num_frames: int | None = None
        self.tile_sample_stride_num_frames: int | None = None
        self.tile_overlap_factor_height: float = 0.25
        self.tile_overlap_factor_width: float = 0.25
        self.tile_overlap_factor_num_frames: float = 0.25
        self.timestep_conditioning: bool = eff_timestep_cond
        self.truncates_unaligned_video_frames: bool = bool(info.truncates_unaligned_video_frames)
        self.pad_channel_value: float | None = info.pad_channel_value
        self._has_encoder: bool = bool(info.has_encoder)
        self._native_handle: NativeFastVaeHandle | LazyNativeFastVaeHandle | None = native_handle
        self._native_device: torch.device = torch.device(device)
        self._compute_dtype: torch.dtype = compute_dtype
        self._auth_config: AuthConfig | None = auth_config
        self._explicit_api_key: str | None = None
        self._explicit_server_url: str | None = None
        self._explicit_cache_dir: str | None = None
        self._parallel_rank_pin: int | None = None
        self._qf_is_native_vae: bool = True
        self.backend: str = "native"
        self._provenance_hooks: list[Callable[..., Any]] = []
        self._provenance_lock = threading.RLock()

        if temperal_downsample is not None:
            if not isinstance(temperal_downsample, Sequence) or isinstance(temperal_downsample, str | bytes) or any(
                not isinstance(v, bool) for v in temperal_downsample
            ):
                raise ValueError(f"QuantFuncVAE: temperal_downsample must be Sequence[bool], got {temperal_downsample!r}")
            self._temperal_downsample: list[bool] = list(temperal_downsample)
        else:
            self._temperal_downsample = _default_temperal_downsample(info)

        if sample_size is not None:
            if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
                raise ValueError(f"QuantFuncVAE: sample_size must be a positive int, got {sample_size!r}")
            eff_sample_size = int(sample_size)
        else:
            eff_sample_size = _DEFAULT_VAE_SAMPLE_SIZE
        if block_out_channels is not None:
            if (
                not isinstance(block_out_channels, Sequence)
                or isinstance(block_out_channels, str | bytes)
                or not block_out_channels
                or any(isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in block_out_channels)
            ):
                raise ValueError(
                    f"QuantFuncVAE: block_out_channels must be a non-empty Sequence[int], got {block_out_channels!r}"
                )
            eff_block_out_channels = [int(c) for c in block_out_channels]
        else:
            eff_block_out_channels = list(_default_block_out_channels(info))
        self.sample_size: int = eff_sample_size

        self.register_to_config(
            arch=info.arch,
            family=info.family,
            key_style=info.key_style,
            quant=info.quant,
            latent_channels=self.latent_channels,
            z_dim=self.latent_channels,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            block_out_channels=eff_block_out_channels,
            sample_size=eff_sample_size,
            spatial_compression_ratio=self.spatial_compression_ratio,
            temporal_compression_ratio=self.temporal_compression_ratio,
            scale_factor_spatial=self.spatial_compression_ratio,
            scale_factor_temporal=self.temporal_compression_ratio,
            temperal_downsample=list(self._temperal_downsample),
            patch_size=self.patch_size,
            temporal_kernel=self.temporal_kernel,
            has_encoder=self._has_encoder,
            has_bn=info.has_bn,
            batch_norm_eps=_DEFAULT_FLUX2_BN_EPS if info.has_bn else None,
            pad_channel_value=self.pad_channel_value,
            scaling_factor=sf_val,
            shift_factor=sh_val,
            latents_mean=lm_list,
            latents_std=ls_list,
            timestep_conditioning=self.timestep_conditioning,
        )

    @property
    def temperal_downsample(self) -> list[bool]:
        return list(self._temperal_downsample)

    @property
    def temperal_upsample(self) -> list[bool]:
        return list(reversed(self._temperal_downsample))

    def enable_slicing(self) -> None:
        self.use_slicing = True

    def disable_slicing(self) -> None:
        self.use_slicing = False

    def enable_tiling(
        self,
        tile_sample_min_height: int | None = None,
        tile_sample_min_width: int | None = None,
        tile_sample_stride_height: int | None = None,
        tile_sample_stride_width: int | None = None,
        tile_sample_min_num_frames: int | None = None,
        tile_sample_stride_num_frames: int | None = None,
        tile_overlap_factor_height: float | None = None,
        tile_overlap_factor_width: float | None = None,
        tile_overlap_factor_num_frames: float | None = None,
    ) -> None:
        self.use_tiling = True
        if tile_sample_min_height is not None:
            self.tile_sample_min_height = int(tile_sample_min_height)
        if tile_sample_min_width is not None:
            self.tile_sample_min_width = int(tile_sample_min_width)
        if tile_sample_stride_height is not None:
            self.tile_sample_stride_height = int(tile_sample_stride_height)
        if tile_sample_stride_width is not None:
            self.tile_sample_stride_width = int(tile_sample_stride_width)
        if tile_sample_min_num_frames is not None:
            self.tile_sample_min_num_frames = int(tile_sample_min_num_frames)
        if tile_sample_stride_num_frames is not None:
            self.tile_sample_stride_num_frames = int(tile_sample_stride_num_frames)
        if tile_overlap_factor_height is not None:
            self.tile_overlap_factor_height = float(tile_overlap_factor_height)
        if tile_overlap_factor_width is not None:
            self.tile_overlap_factor_width = float(tile_overlap_factor_width)
        if tile_overlap_factor_num_frames is not None:
            self.tile_overlap_factor_num_frames = float(tile_overlap_factor_num_frames)

    def disable_tiling(self) -> None:
        self.use_tiling = False

    @property
    def device(self) -> torch.device:
        return self._native_device

    @property
    def dtype(self) -> torch.dtype:
        return self._compute_dtype

    @property
    def materialized(self) -> bool:
        nh = self._native_handle
        if nh is None:
            return False
        if isinstance(nh, LazyNativeFastVaeHandle):
            return nh.materialized
        return nh.vae is not None

    # ── Explicit external LatentFormat scaling (NEVER applied implicitly) ────

    def scale_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Apply external diffusion LatentFormat forward scaling (for pipeline callers)."""
        return scale_vae_latents(self, z)

    def unscale_latents(self, z_scaled: torch.Tensor) -> torch.Tensor:
        """Invert external diffusion LatentFormat scaling before calling ``decode()``."""
        return unscale_vae_latents(self, z_scaled)

    # ── Provenance hooks ─────────────────────────────────────────────────────

    def register_provenance_hook(self, hook: Callable[..., Any]) -> None:
        """Register an instance-level provenance hook fired once per top-level encode."""
        if not callable(hook):
            raise TypeError("provenance hook must be callable")
        with self._provenance_lock:
            if hook not in self._provenance_hooks:
                self._provenance_hooks.append(hook)

    def unregister_provenance_hook(self, hook: Callable[..., Any]) -> bool:
        with self._provenance_lock:
            if hook in self._provenance_hooks:
                self._provenance_hooks.remove(hook)
                return True
            return False

    def clear_provenance_hooks(self) -> None:
        with self._provenance_lock:
            self._provenance_hooks.clear()

    def _emit_provenance(self, pixels: torch.Tensor, latent: torch.Tensor, *, tiled: bool) -> None:
        with self._provenance_lock:
            inst_hooks = list(self._provenance_hooks)
        with _GLOBAL_PROVENANCE_HOOKS_LOCK:
            glob_hooks = list(_GLOBAL_PROVENANCE_HOOKS)
        for hook in (*inst_hooks, *glob_hooks):
            try:
                hook(self, pixels, latent, tiled=tiled)
            except Exception as exc:  # noqa: BLE001
                _logger.debug("QuantFuncVAE provenance hook skipped: %s", exc)

    # ── Lifecycle & VRAM management ──────────────────────────────────────────

    def _resolve_live_auth(self) -> AuthConfig:
        if self._auth_config is not None:
            return self._auth_config
        return resolve_auth(
            api_key=self._explicit_api_key,
            server_url=self._explicit_server_url,
            cache_dir=self._explicit_cache_dir,
            required=False,
        )

    def _sync_live_auth(self, lib: Any, device_id: int = 0) -> AuthConfig:
        return sync_native_auth_config(lib, self._resolve_live_auth(), device_id=device_id)

    def ensure(self) -> NativeFastVaeHandle:
        nh = self._native_handle
        if nh is None:
            raise RuntimeError("QuantFuncVAE.ensure(): native handle has been closed")
        if self._native_device.type != "cuda":
            raise RuntimeError(
                f"QuantFuncVAE.ensure() requires a CUDA device, got {self._native_device}; move with `.to('cuda')`."
            )
        if isinstance(nh, LazyNativeFastVaeHandle):
            if not nh.materialized and getattr(nh, "_on_before_create", None) is None:
                self._sync_live_auth(nh.lib, device_id=nh.device_id)
            return nh.ensure()
        nh._require_live("ensure()")
        return nh

    def estimate_vram(self) -> ColdNeed:
        nh = self._native_handle
        if nh is None:
            return ColdNeed(None, "native VAE handle closed")
        if isinstance(nh, LazyNativeVaeHandle):
            if getattr(nh, "_on_before_create", None) is None:
                self._sync_live_auth(nh.lib, device_id=nh.device_id)
            return nh.estimate_vram()
        return NativeVaeHandle.estimate_vram(
            nh.lib,
            weights_path=nh.weights_path,
            device_id=nh.device_id,
            config_json=nh.create_cfg or None,
            on_before_create=self._sync_live_auth,
        )

    def resident_vram_bytes(self) -> int:
        if self._native_handle is None:
            return 0
        return self._native_handle.resident_vram_bytes()

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
    ) -> int:
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        if self._native_handle is None:
            return 0
        if eff_mode == "release_all":
            try:
                before = self.resident_vram_bytes()
            except Exception:  # noqa: BLE001
                before = 0
            self.close()
            return int(before)
        return self._native_handle.unload_vram(req)

    def has_encoder(self) -> bool:
        if not self._has_encoder or self._native_handle is None:
            return False
        if self.materialized:
            return self._native_handle.has_encoder()
        return has_native_vae_encode_api(self._native_handle.lib)

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncVAE:
        target_dev, target_dtype = _parse_to_args(*args, **kwargs)
        nh = self._native_handle
        if target_dtype is not None:
            _require_qf_dtype(target_dtype, role="compute", allow_uint8=False)
            eff_dev = target_dev if target_dev is not None else self._native_device
            eff_dt = resolve_fast_vae_compute_dtype(
                target_dtype, eff_dev, lib=None if nh is None else nh.lib
            )
            self._compute_dtype = eff_dt
            if (
                isinstance(nh, LazyNativeFastVaeHandle)
                and not nh.materialized
                and eff_dt in (torch.float16, torch.bfloat16, torch.float32)
            ):
                nh.create_cfg["compute_dtype"] = (
                    "fp16" if eff_dt == torch.float16 else ("bf16" if eff_dt == torch.bfloat16 else "auto")
                )
        if target_dev is not None:
            if target_dev.type == "cpu":
                if nh is not None:
                    nh.unload_vram(QF_UINT64_MAX)
                self._native_device = torch.device("cpu")
            elif target_dev.type == "cuda":
                new_dev_id = (
                    int(target_dev.index)
                    if target_dev.index is not None
                    else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
                )
                if nh is not None:
                    if isinstance(nh, LazyNativeFastVaeHandle):
                        if (
                            nh.materialized
                            and new_dev_id != nh.device_id
                            and getattr(nh, "_on_before_create", None) is None
                        ):
                            self._sync_live_auth(nh.lib, device_id=new_dev_id)
                        nh.migrate_device(new_dev_id)
                    elif new_dev_id != nh.device_id:
                        old = nh
                        self._native_handle = None
                        old.destroy()
                        self._native_handle = NativeFastVaeHandle.create(
                            old.lib,
                            weights_path=old.weights_path,
                            device_id=new_dev_id,
                            config_dict=old.create_cfg or None,
                            on_before_create=self._sync_live_auth,
                        )
                self._native_device = torch.device("cuda", new_dev_id)
            else:
                raise ValueError(f"QuantFuncVAE.to(): unsupported device {target_dev!r}")
        return self

    def close(self) -> None:
        self.clear_provenance_hooks()
        nh = getattr(self, "_native_handle", None)
        self._native_handle = None
        if nh is not None:
            nh.destroy()

    def __del__(self, _sys: Any = sys) -> None:
        try:
            if _sys is None or _sys.is_finalizing():
                return
            nh = getattr(self, "_native_handle", None)
            if nh is not None:
                nh.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass

    # ── Shape validation & calculation ───────────────────────────────────────

    def decode_output_shape(self, input_shape: Sequence[int]) -> tuple[int, ...]:
        r_s = self.spatial_compression_ratio
        r_t = self.temporal_compression_ratio
        if len(input_shape) == 4:
            b, _c, h, w = (int(v) for v in input_shape)
            return (b, self.out_channels, h * r_s, w * r_s)
        if len(input_shape) == 5:
            b, _c, t, h, w = (int(v) for v in input_shape)
            frames = 1 if r_t == 1 else max(1, (t - 1) * r_t + 1)
            return (b, self.out_channels, frames, h * r_s, w * r_s)
        raise ValueError(f"QuantFuncVAE: expected 4D or 5D latent shape, got {tuple(input_shape)}")

    def encode_output_shape(self, input_shape: Sequence[int]) -> tuple[int, ...]:
        r_s = self.spatial_compression_ratio
        r_t = self.temporal_compression_ratio
        if len(input_shape) == 4:
            b, _c, h, w = (int(v) for v in input_shape)
            return (b, self.latent_channels, h // r_s, w // r_s)
        if len(input_shape) == 5:
            b, _c, f, h, w = (int(v) for v in input_shape)
            t_lat = 1 if r_t == 1 else (1 + max(0, f - 1) // r_t)
            return (b, self.latent_channels, t_lat, h // r_s, w // r_s)
        raise ValueError(f"QuantFuncVAE: expected 4D or 5D pixel shape, got {tuple(input_shape)}")

    def _normalize_latent(self, z: torch.Tensor, caller: str) -> tuple[torch.Tensor, bool]:
        if not isinstance(z, torch.Tensor) or not z.is_floating_point():
            raise ValueError(f"QuantFuncVAE.{caller}: latent must be a floating-point torch.Tensor")
        if z.ndim == 4:
            z_5d = z.unsqueeze(2)
            was_4d = True
        elif z.ndim == 5:
            if not self.is_video and int(z.shape[2]) != 1:
                raise ValueError(
                    f"QuantFuncVAE.{caller}: 2D VAE requires T=1 for 5D latents, got {tuple(z.shape)}"
                )
            z_5d = z
            was_4d = False
        else:
            raise ValueError(f"QuantFuncVAE.{caller}: expected 4D or 5D latent, got {tuple(z.shape)}")
        if int(z_5d.shape[1]) != self.latent_channels or any(int(d) <= 0 for d in z_5d.shape):
            raise ValueError(
                f"QuantFuncVAE.{caller}: invalid latent shape {tuple(z.shape)} (expected C={self.latent_channels})"
            )
        if not bool(torch.isfinite(z_5d).all().item()):
            raise ValueError(f"QuantFuncVAE.{caller}: latent contains non-finite values")
        return z_5d, was_4d

    def _resolve_decode_color_and_dtype(self, output_range: str) -> tuple[int, torch.dtype, int]:
        # CRITICAL (Test 39 / M7): qf_vae_decode strictly rejects QF_VAE_COLOR_RGB_NEG1_1.
        # "neg1_1" / "raw" uses QF_VAE_COLOR_RAW (native [-1, 1] pixel domain).
        if output_range in ("neg1_1", "raw"):
            return QF_VAE_COLOR_RAW, self._compute_dtype, _require_qf_dtype(self._compute_dtype, role="output")
        if output_range == "0_1":
            return QF_VAE_COLOR_RGB_01, torch.float32, QF_DTYPE_FP32
        if output_range == "u8":
            return QF_VAE_COLOR_RGB_U8, torch.uint8, QF_DTYPE_UINT8
        raise ValueError(
            f"QuantFuncVAE: unsupported output_range {output_range!r}; expected 'neg1_1', 'raw', '0_1', or 'u8'"
        )

    def _resolve_encode_color(self, input_range: str, pixels_dtype: torch.dtype) -> int:
        if input_range == "u8" or pixels_dtype == torch.uint8:
            if pixels_dtype != torch.uint8 or input_range != "u8":
                raise ValueError("QuantFuncVAE: input_range='u8' requires torch.uint8 input tensor (and vice versa)")
            return QF_VAE_COLOR_RGB_U8
        if input_range == "neg1_1":
            return QF_VAE_COLOR_RGB_NEG1_1
        if input_range == "0_1":
            return QF_VAE_COLOR_RGB_01
        if input_range == "raw":
            return QF_VAE_COLOR_RAW
        raise ValueError(
            f"QuantFuncVAE: unsupported input_range {input_range!r}; expected 'neg1_1', '0_1', 'u8', or 'raw'"
        )

    def set_parallel_rank_pin(self, rank: int | None) -> int | None:
        """Pin native VAE decode/encode calls to a multi-GPU rank (>= 0), or clear with None/-1."""
        if rank is None:
            prev = self._parallel_rank_pin
            self._parallel_rank_pin = None
            return prev
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < -1:
            raise ValueError(f"parallel_rank_pin must be int >= -1 or None, got {rank!r}")
        prev = self._parallel_rank_pin
        self._parallel_rank_pin = None if rank < 0 else int(rank)
        return prev

    def _build_native_options_bytes(
        self,
        *,
        parallel_rank_pin: int | None = None,
        decode_timestep: float | None = None,
    ) -> bytes | None:
        opts: dict[str, Any] = {}
        pin = self._parallel_rank_pin if parallel_rank_pin is None else int(parallel_rank_pin)
        if pin is not None and pin >= 0:
            opts["parallel_rank_pin"] = int(pin)
        if decode_timestep is not None and self.family in _LTX25_TIMESTEP_COND_FAMILIES:
            opts["decode_timestep"] = float(decode_timestep)
        if not opts:
            return None
        return json.dumps(opts, separators=(",", ":")).encode("utf-8")

    # ── Decode / DecodeTiled / DecodeBatch ───────────────────────────────────

    def _decode_native(
        self,
        z: torch.Tensor,
        *,
        caller: str,
        output_range: str = "neg1_1",
        tile_h: int = 0,
        tile_w: int = 0,
        tile_overlap: int = 0,
        tile_t: int = 0,
        apply_latent_denorm: bool | None = None,
        parallel_rank_pin: int | None = None,
        decode_timestep: float | None = None,
    ) -> torch.Tensor:
        nh = self.ensure()
        z_5d, was_4d = self._normalize_latent(z, caller)
        color_space, out_torch_dt, out_qf_dt = self._resolve_decode_color_and_dtype(output_range)

        in_qf_dt = _TORCH_TO_QF_DTYPE.get(z_5d.dtype)
        if in_qf_dt is None or z_5d.dtype == torch.uint8:
            z_in = z_5d.to(dtype=self._compute_dtype)
            in_qf_dt = _require_qf_dtype(z_in.dtype, role="latent")
        else:
            z_in = z_5d
        if z_in.is_cuda and int(z_in.device.index or 0) != nh.device_id:
            z_in = z_in.to(device=torch.device("cuda", nh.device_id))
        if not z_in.is_contiguous():
            z_in = z_in.contiguous()

        is_real_cdll = isinstance(nh.lib, ctypes.CDLL)
        if z_in.is_cuda or (is_real_cdll and torch.cuda.is_available()):
            out_dev = torch.device("cuda", nh.device_id)
        else:
            out_dev = torch.device("cpu")

        # CRITICAL (M18): NEVER set QF_VAE_FLAG_APPLY_LATENT_DENORM on universal VAEs!
        flags = 0
        # Single-sided per_channel_statistics un-normalize applies strictly to ltx25_video_*.
        if self.family in _LTX25_VIDEO_FAMILIES and (apply_latent_denorm is not False):
            flags |= QF_VAE_FLAG_APPLY_LATENT_DENORM
        if not z_in.is_cuda:
            flags |= QF_VAE_FLAG_LATENT_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_VAE_FLAG_OUTPUT_IS_HOST

        params = nh.new_decode_params()
        params.latent_in = int(z_in.data_ptr())
        params.pixels_out = None
        params.pixels_out_capacity = 0
        params.dims = (ctypes.c_int32 * 5)(*(int(d) for d in z_in.shape))
        params.latent_dtype = int(in_qf_dt)
        params.out_dtype = int(out_qf_dt)
        params.out_layout = QF_VAE_LAYOUT_BCTHW
        params.color_space = int(color_space)
        params.temporal_mode = QF_VAE_TEMPORAL_AUTO
        params.flags = int(flags)
        params.t_global_offset = 0
        params.tile_h = int(tile_h)
        params.tile_w = int(tile_w)
        params.tile_overlap = int(tile_overlap)
        params.tile_t = int(tile_t)
        params.producer_stream = _resolve_producer_stream(z_in)
        opt_bytes = self._build_native_options_bytes(
            parallel_rank_pin=parallel_rank_pin,
            decode_timestep=decode_timestep,
        )
        if opt_bytes is not None:
            params._opts = opt_bytes
            params.options_json = opt_bytes
        else:
            params.options_json = None

        queried_dims, queried_bytes = nh.query_output_shape(params)
        out_shape = (
            queried_dims if all(d > 0 for d in queried_dims) else self.decode_output_shape(z_in.shape)
        )
        out_buf = torch.empty(out_shape, dtype=out_torch_dt, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"QuantFuncVAE: allocated output buffer ({buf_bytes} B) < required ({queried_bytes} B)"
            )
        params.pixels_out = int(out_buf.data_ptr())
        params.pixels_out_capacity = buf_bytes
        try:
            nh.decode(params)
        except BaseException as exc:
            cleanup_on_oom(self, exc)
            raise
        return out_buf.squeeze(2) if was_4d else out_buf

    def _resolve_decode_tiling_params(self) -> tuple[int, int, int, int | None, int | None]:
        th_lat, tw_lat, ov_lat = align_decode_latent_tiles(
            self.tile_sample_min_height,
            self.tile_sample_min_width,
            self.tile_overlap_factor_height,
            self.tile_overlap_factor_width,
            self.spatial_compression_ratio,
        )
        r_s = self.spatial_compression_ratio
        if self.tile_sample_stride_height is not None and self.tile_sample_min_height is not None:
            ov_h = max(0, (int(self.tile_sample_min_height) - int(self.tile_sample_stride_height)) // r_s)
            ov_lat = min(ov_h, max(0, min(th_lat, tw_lat) - 1))
        if self.tile_sample_stride_width is not None and self.tile_sample_min_width is not None:
            ov_w = max(0, (int(self.tile_sample_min_width) - int(self.tile_sample_stride_width)) // r_s)
            ov_lat = min(max(ov_lat, ov_w), max(0, min(th_lat, tw_lat) - 1))
        tt_lat: int | None = None
        ov_t_lat: int | None = None
        if self.is_video and self.tile_sample_min_num_frames is not None:
            r_t = max(1, self.temporal_compression_ratio)
            tt_lat = max(1, (int(self.tile_sample_min_num_frames) + r_t - 1) // r_t)
            if self.tile_sample_stride_num_frames is not None:
                ov_f = max(0, int(self.tile_sample_min_num_frames) - int(self.tile_sample_stride_num_frames))
                ov_t_lat = max(0, ov_f // r_t)
            else:
                ov_t_lat = max(0, int(round(tt_lat * float(self.tile_overlap_factor_num_frames))))
        return tw_lat, th_lat, ov_lat, tt_lat, ov_t_lat

    def decode(
        self,
        z: torch.Tensor,
        timestep: torch.Tensor | float | int | None = None,
        *,
        return_dict: bool = True,
        output_range: str = "neg1_1",
        apply_latent_denorm: bool | None = None,
        parallel_rank_pin: int | None = None,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        """Decode latents directly in the VAE's native latent domain (no implicit external rescaling)."""
        if self.use_slicing and isinstance(z, torch.Tensor) and z.ndim in (4, 5) and int(z.shape[0]) > 1:
            batch_n = int(z.shape[0])
            per_sample_ts = (
                isinstance(timestep, torch.Tensor)
                and timestep.ndim == 1
                and int(timestep.shape[0]) == batch_n
            )
            validated_ts = [
                _validate_decode_timestep(timestep[idx : idx + 1] if per_sample_ts else timestep)
                for idx in range(batch_n)
            ]
            slices: list[torch.Tensor] = []
            for idx in range(batch_n):
                z_i = z[idx : idx + 1]
                ts_val = validated_ts[idx]
                if self.use_tiling:
                    tw_lat, th_lat, ov_lat, tt_lat, ov_t_lat = self._resolve_decode_tiling_params()
                    dec_i = self.decode_tiled(
                        z_i,
                        tile_x=tw_lat,
                        tile_y=th_lat,
                        overlap=ov_lat,
                        tile_t=tt_lat,
                        overlap_t=ov_t_lat,
                        timestep=ts_val,
                        return_dict=False,
                        output_range=output_range,
                        apply_latent_denorm=apply_latent_denorm,
                        parallel_rank_pin=parallel_rank_pin,
                    )[0]
                else:
                    dec_i = self._decode_native(
                        z_i,
                        caller="decode()",
                        output_range=output_range,
                        apply_latent_denorm=apply_latent_denorm,
                        parallel_rank_pin=parallel_rank_pin,
                        decode_timestep=ts_val,
                    )
                slices.append(dec_i)
            sample = torch.cat(slices, dim=0)
            return DecoderOutput(sample=sample) if return_dict else (sample,)

        ts_val = _validate_decode_timestep(timestep)
        if self.use_tiling:
            tw_lat, th_lat, ov_lat, tt_lat, ov_t_lat = self._resolve_decode_tiling_params()
            return self.decode_tiled(
                z,
                tile_x=tw_lat,
                tile_y=th_lat,
                overlap=ov_lat,
                tile_t=tt_lat,
                overlap_t=ov_t_lat,
                timestep=ts_val,
                return_dict=return_dict,
                output_range=output_range,
                apply_latent_denorm=apply_latent_denorm,
                parallel_rank_pin=parallel_rank_pin,
            )
        sample = self._decode_native(
            z,
            caller="decode()",
            output_range=output_range,
            apply_latent_denorm=apply_latent_denorm,
            parallel_rank_pin=parallel_rank_pin,
            decode_timestep=ts_val,
        )
        return DecoderOutput(sample=sample) if return_dict else (sample,)

    def decode_tiled(
        self,
        z: torch.Tensor,
        *,
        tile_x: int | None = None,
        tile_y: int | None = None,
        overlap: int | None = None,
        tile_t: int | None = None,
        overlap_t: int | None = None,
        timestep: torch.Tensor | float | int | None = None,
        return_dict: bool = True,
        output_range: str = "neg1_1",
        apply_latent_denorm: bool | None = None,
        parallel_rank_pin: int | None = None,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        """Spatially/temporally tiled native decode with latent-grid tile sizes."""
        for name, val, min_v in (
            ("tile_x", tile_x, 1),
            ("tile_y", tile_y, 1),
            ("overlap", overlap, 0),
            ("tile_t", tile_t, 0),
            ("overlap_t", overlap_t, 0),
        ):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < min_v):
                raise ValueError(f"QuantFuncVAE.decode_tiled(): {name} must be int >= {min_v}, got {val!r}")
        ts_val = _validate_decode_timestep(timestep)
        z_5d, was_4d = self._normalize_latent(z, "decode_tiled()")
        _b, _c, t_lat, h_lat, w_lat = (int(v) for v in z_5d.shape)
        if tile_x is not None or tile_y is not None:
            th = h_lat if tile_y is None else min(h_lat, int(tile_y))
            tw = w_lat if tile_x is None else min(w_lat, int(tile_x))
            ov = (
                min(_DEFAULT_SPATIAL_OVERLAP_LATENT, max(0, min(th, tw) - 1))
                if overlap is None
                else min(int(overlap), max(0, min(th, tw) - 1))
            )
        else:
            th, tw, ov = 0, 0, 0
        tt = 0 if (t_lat == 1 or tile_t is None or int(tile_t) == 0) else min(t_lat, int(tile_t))
        r_t = max(1, self.temporal_compression_ratio)
        is_causal_t = bool(self.is_video and r_t > 1)
        if is_causal_t and tt > 0:
            tt = min(t_lat, max(2, tt))
        if overlap_t is not None and int(overlap_t) > 0 and tt > 0 and t_lat > 1:
            windows = plan_causal_decode_temporal_windows(t_lat, tt, int(overlap_t), r_t, is_causal_t)
            if len(windows) > 1:
                from quantfunc.core.vae_tile_algebra import CausalTemporalStitcher

                total_out_t = (1 + (t_lat - 1) * r_t) if is_causal_t else (t_lat * r_t)
                stitcher = CausalTemporalStitcher(total_out_t, dim=2)
                for win in windows:
                    dec_w = self._decode_native(
                        z_5d[:, :, win.start : win.end, :, :],
                        caller="decode_tiled()",
                        output_range=output_range,
                        tile_h=th,
                        tile_w=tw,
                        tile_overlap=ov,
                        tile_t=0,
                        apply_latent_denorm=apply_latent_denorm,
                        parallel_rank_pin=parallel_rank_pin,
                        decode_timestep=ts_val,
                    )
                    stitcher.append(dec_w, win.overlap_prev_out)
                    del dec_w
                stitched = stitcher.finalize()
                sample = stitched.squeeze(2) if was_4d else stitched
                return DecoderOutput(sample=sample) if return_dict else (sample,)
        sample = self._decode_native(
            z,
            caller="decode_tiled()",
            output_range=output_range,
            tile_h=th,
            tile_w=tw,
            tile_overlap=ov,
            tile_t=tt,
            apply_latent_denorm=apply_latent_denorm,
            parallel_rank_pin=parallel_rank_pin,
            decode_timestep=ts_val,
        )
        return DecoderOutput(sample=sample) if return_dict else (sample,)

    def decode_batch(
        self,
        latents: Sequence[torch.Tensor],
        *,
        tile_x: int | None = None,
        tile_y: int | None = None,
        overlap: int | None = None,
        tile_t: int | None = None,
        output_range: str = "neg1_1",
        return_dict: bool = True,
    ) -> list[DecoderOutput] | list[torch.Tensor]:
        """Decode a sequence of same-shape B=1 latents via native ``qf_vae_decode_batch``."""
        if not latents:
            raise ValueError("QuantFuncVAE.decode_batch(): latents must be non-empty")
        nh = self.ensure()
        color_space, out_torch_dt, out_qf_dt = self._resolve_decode_color_and_dtype(output_range)

        norm_items: list[torch.Tensor] = []
        was_4d_flags: list[bool] = []
        ref_shape: tuple[int, ...] | None = None
        ref_dtype: torch.dtype | None = None
        ref_is_cuda: bool | None = None
        for idx, z_item in enumerate(latents):
            z_5d, was_4d = self._normalize_latent(z_item, "decode_batch()")
            if int(z_5d.shape[0]) != 1:
                raise ValueError(
                    f"QuantFuncVAE.decode_batch(): item[{idx}] must have batch size 1, got {tuple(z_5d.shape)}"
                )
            if z_5d.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                z_5d = z_5d.to(dtype=self._compute_dtype)
            if z_5d.is_cuda and int(z_5d.device.index or 0) != nh.device_id:
                z_5d = z_5d.to(device=torch.device("cuda", nh.device_id))
            if not z_5d.is_contiguous():
                z_5d = z_5d.contiguous()
            if ref_shape is None:
                ref_shape = tuple(int(d) for d in z_5d.shape)
                ref_dtype = z_5d.dtype
                ref_is_cuda = bool(z_5d.is_cuda)
            else:
                if tuple(int(d) for d in z_5d.shape) != ref_shape:
                    raise ValueError(
                        f"QuantFuncVAE.decode_batch(): item[{idx}] shape {tuple(z_5d.shape)} != {ref_shape}"
                    )
                if z_5d.dtype != ref_dtype:
                    z_5d = z_5d.to(dtype=ref_dtype).contiguous()
                if bool(z_5d.is_cuda) != ref_is_cuda:
                    raise ValueError("QuantFuncVAE.decode_batch(): all items must reside on the same device type")
            norm_items.append(z_5d)
            was_4d_flags.append(was_4d)

        assert ref_shape is not None and ref_dtype is not None and ref_is_cuda is not None
        in_qf_dt = _require_qf_dtype(ref_dtype, role="latent")
        is_real_cdll = isinstance(nh.lib, ctypes.CDLL)
        out_dev = (
            torch.device("cuda", nh.device_id)
            if (ref_is_cuda or (is_real_cdll and torch.cuda.is_available()))
            else torch.device("cpu")
        )

        flags = 0
        if self.family in _LTX25_VIDEO_FAMILIES:
            flags |= QF_VAE_FLAG_APPLY_LATENT_DENORM
        if not ref_is_cuda:
            flags |= QF_VAE_FLAG_LATENT_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_VAE_FLAG_OUTPUT_IS_HOST

        _b, _c, t_lat, h_lat, w_lat = ref_shape
        if tile_x is not None or tile_y is not None:
            th = h_lat if tile_y is None else min(h_lat, int(tile_y))
            tw = w_lat if tile_x is None else min(w_lat, int(tile_x))
            ov = (
                min(_DEFAULT_SPATIAL_OVERLAP_LATENT, max(0, min(th, tw) - 1))
                if overlap is None
                else min(int(overlap), max(0, min(th, tw) - 1))
            )
        else:
            th, tw, ov = 0, 0, 0
        tt = 0 if (t_lat == 1 or tile_t is None or int(tile_t) == 0) else min(t_lat, int(tile_t))

        probe = nh.new_decode_params()
        probe.dims = (ctypes.c_int32 * 5)(*ref_shape)
        probe.latent_dtype = int(in_qf_dt)
        probe.out_dtype = int(out_qf_dt)
        probe.out_layout = QF_VAE_LAYOUT_BCTHW
        probe.color_space = int(color_space)
        probe.temporal_mode = QF_VAE_TEMPORAL_AUTO
        probe.flags = int(flags)
        probe.tile_h = int(th)
        probe.tile_w = int(tw)
        probe.tile_overlap = int(ov)
        probe.tile_t = int(tt)
        probe.producer_stream = _resolve_producer_stream(norm_items[0])
        queried_dims, queried_bytes = nh.query_output_shape(probe)
        out_item_shape = (
            queried_dims if all(d > 0 for d in queried_dims) else self.decode_output_shape(ref_shape)
        )

        outputs: list[torch.Tensor] = []
        for start in range(0, len(norm_items), _MAX_DECODE_BATCH_ITEMS):
            chunk = norm_items[start : start + _MAX_DECODE_BATCH_ITEMS]
            n_items = len(chunk)
            chunk_bufs = [torch.empty(out_item_shape, dtype=out_torch_dt, device=out_dev) for _ in chunk]
            in_ptrs = (ctypes.c_void_p * n_items)(*(int(t.data_ptr()) for t in chunk))
            out_ptrs = (ctypes.c_void_p * n_items)(*(int(b.data_ptr()) for b in chunk_bufs))
            caps_arr = (ctypes.c_uint64 * n_items)(
                *(int(b.numel()) * int(b.element_size()) for b in chunk_bufs)
            )
            if queried_bytes > 0 and any(int(c) < queried_bytes for c in caps_arr):
                raise RuntimeError("QuantFuncVAE.decode_batch(): allocated buffer smaller than queried size")

            bp = nh.new_decode_batch_params()
            bp.base = probe
            bp.num_items = n_items
            bp.latents_in = in_ptrs
            bp.pixels_out = out_ptrs
            bp.out_capacities = caps_arr
            try:
                nh.decode_batch(bp)
            except BaseException as exc:
                cleanup_on_oom(self, exc)
                raise
            outputs.extend(chunk_bufs)

        final = [
            buf.squeeze(2) if was_4d else buf
            for buf, was_4d in zip(outputs, was_4d_flags, strict=True)
        ]
        if return_dict:
            return [DecoderOutput(sample=s) for s in final]
        return final

    # ── Encode / EncodeTiled ─────────────────────────────────────────────────

    def _encode_native(
        self,
        x: torch.Tensor,
        *,
        caller: str,
        input_range: str = "neg1_1",
        return_moments: bool = False,
        tile_h: int = 0,
        tile_w: int = 0,
        tile_overlap: int = 0,
        parallel_rank_pin: int | None = None,
    ) -> tuple[torch.Tensor, bool]:
        if not self._has_encoder:
            raise RuntimeError(
                f"QuantFuncVAE.{caller}: checkpoint does not contain encoder weights"
            )
        nh = self.ensure()
        if not has_native_vae_encode_api(nh.lib):
            raise UnsupportedError(
                f"QuantFuncVAE.{caller}: loaded QuantFunc PC Engine lacks qf_vae_encode* C-API symbols"
            )
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"QuantFuncVAE.{caller}: input must be a torch.Tensor")
        if x.ndim == 4:
            x_5d = x.unsqueeze(2)
            was_4d = True
        elif x.ndim == 5:
            if not self.is_video and int(x.shape[2]) != 1:
                raise ValueError(
                    f"QuantFuncVAE.{caller}: 2D VAE requires T=1 for 5D inputs, got {tuple(x.shape)}"
                )
            x_5d = x
            was_4d = False
        else:
            raise ValueError(f"QuantFuncVAE.{caller}: expected 4D or 5D pixel tensor, got {tuple(x.shape)}")

        b, c_in, f_in, h_in, w_in = (int(v) for v in x_5d.shape)
        r_s = self.spatial_compression_ratio
        if b <= 0 or f_in <= 0 or h_in < r_s or w_in < r_s or (h_in % r_s) != 0 or (w_in % r_s) != 0:
            raise ValueError(
                f"QuantFuncVAE.{caller}: spatial dims ({h_in}, {w_in}) must be positive multiples of {r_s}"
            )
        allowed_c = {self.in_channels}
        if self.in_channels == 4 and self.pad_channel_value is not None:
            allowed_c.add(3)
        if c_in not in allowed_c:
            raise ValueError(
                f"QuantFuncVAE.{caller}: channel count {c_in} not in allowed {sorted(allowed_c)}"
            )
        if x_5d.is_floating_point() and not bool(torch.isfinite(x_5d).all().item()):
            raise ValueError(f"QuantFuncVAE.{caller}: input pixels contain non-finite values")

        for name, val in (("tile_h", tile_h), ("tile_w", tile_w), ("tile_overlap", tile_overlap)):
            iv = int(val)
            if iv < 0 or (iv > 0 and iv % r_s != 0):
                raise ValueError(f"QuantFuncVAE.{caller}: {name}={iv} must be 0 or a multiple of {r_s}")

        color_space = self._resolve_encode_color(input_range, x_5d.dtype)
        in_qf_dt = _TORCH_TO_QF_DTYPE.get(x_5d.dtype)
        if in_qf_dt is None:
            x_in = x_5d.to(dtype=self._compute_dtype)
            in_qf_dt = _require_qf_dtype(x_in.dtype, role="pixels", allow_uint8=True)
        else:
            x_in = x_5d
        if x_in.is_cuda and int(x_in.device.index or 0) != nh.device_id:
            x_in = x_in.to(device=torch.device("cuda", nh.device_id))
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()

        out_torch_dt = self._compute_dtype
        out_qf_dt = _require_qf_dtype(out_torch_dt, role="latent")
        is_real_cdll = isinstance(nh.lib, ctypes.CDLL)
        out_dev = (
            torch.device("cuda", nh.device_id)
            if (x_in.is_cuda or (is_real_cdll and torch.cuda.is_available()))
            else torch.device("cpu")
        )

        # CRITICAL (M18): NEVER set QF_VAE_ENC_FLAG_APPLY_LATENT_NORM on universal VAEs!
        # Single-sided latent normalization applies strictly to ltx25_video_*.
        flags = 0
        if self.family in _LTX25_VIDEO_FAMILIES:
            flags |= QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
        if not x_in.is_cuda:
            flags |= QF_VAE_ENC_FLAG_PIXELS_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
        if return_moments:
            flags |= QF_VAE_ENC_FLAG_RETURN_MOMENTS

        params = nh.new_encode_params()
        params.pixels_in = int(x_in.data_ptr())
        params.latent_out = None
        params.latent_out_capacity = 0
        params.dims = (ctypes.c_int32 * 5)(*(int(d) for d in x_in.shape))
        params.pixels_dtype = int(in_qf_dt)
        params.out_dtype = int(out_qf_dt)
        params.in_layout = QF_VAE_LAYOUT_BCTHW
        params.color_space = int(color_space)
        params.flags = int(flags)
        params.tile_h = int(tile_h)
        params.tile_w = int(tile_w)
        params.tile_overlap = int(tile_overlap)
        params.producer_stream = _resolve_producer_stream(x_in)
        opt_bytes = self._build_native_options_bytes(parallel_rank_pin=parallel_rank_pin)
        if opt_bytes is not None:
            params._opts = opt_bytes
            params.options_json = opt_bytes
        else:
            params.options_json = None

        queried_dims, queried_bytes = nh.query_encode_output_shape(params)
        if all(d > 0 for d in queried_dims):
            out_shape: tuple[int, ...] = queried_dims
        else:
            est = self.encode_output_shape(x_in.shape)
            out_c = 2 * self.latent_channels if return_moments else self.latent_channels
            out_shape = (est[0], out_c, est[2], est[3], est[4])

        out_buf = torch.empty(out_shape, dtype=out_torch_dt, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"QuantFuncVAE.{caller}: allocated encode buffer ({buf_bytes} B) < required ({queried_bytes} B)"
            )
        params.latent_out = int(out_buf.data_ptr())
        params.latent_out_capacity = buf_bytes
        try:
            nh.encode(params)
        except BaseException as exc:
            cleanup_on_oom(self, exc)
            raise
        raw_out = out_buf.squeeze(2) if was_4d else out_buf
        return raw_out, return_moments

    def _wrap_posterior(self, raw: torch.Tensor, is_moments: bool) -> DiagonalGaussianDistribution:
        if is_moments and int(raw.shape[1]) == 2 * self.latent_channels:
            return DiagonalGaussianDistribution(raw, deterministic=False)
        return DiagonalGaussianDistribution(torch.cat([raw, torch.zeros_like(raw)], dim=1), deterministic=True)

    def _resolve_encode_tiling_params(self, x: torch.Tensor) -> tuple[int, int, int, int | None, int | None]:
        r_s = self.spatial_compression_ratio
        h_in = int(x.shape[-2]) if x.ndim >= 2 else r_s
        w_in = int(x.shape[-1]) if x.ndim >= 2 else r_s
        raw_th = self.tile_sample_min_height if self.tile_sample_min_height is not None else h_in
        raw_tw = self.tile_sample_min_width if self.tile_sample_min_width is not None else w_in
        if self.tile_sample_stride_height is not None and self.tile_sample_min_height is not None:
            raw_ov = max(0, int(self.tile_sample_min_height) - int(self.tile_sample_stride_height))
        elif self.tile_sample_stride_width is not None and self.tile_sample_min_width is not None:
            raw_ov = max(0, int(self.tile_sample_min_width) - int(self.tile_sample_stride_width))
        else:
            ov_f = max(float(self.tile_overlap_factor_height), float(self.tile_overlap_factor_width))
            raw_ov = int(round(min(raw_th, raw_tw) * max(0.0, min(0.5, ov_f))))
        th, tw, ov = align_encode_pixel_tiles(raw_th, raw_tw, raw_ov, r_s)
        tt_px = self.tile_sample_min_num_frames if self.is_video else None
        ov_t_px: int | None = None
        if tt_px is not None:
            if self.tile_sample_stride_num_frames is not None:
                ov_t_px = max(0, int(tt_px) - int(self.tile_sample_stride_num_frames))
            else:
                ov_t_px = max(0, int(round(int(tt_px) * float(self.tile_overlap_factor_num_frames))))
        return tw, th, ov, tt_px, ov_t_px

    def encode(
        self,
        x: torch.Tensor,
        *,
        return_dict: bool = True,
        input_range: str = "neg1_1",
        return_moments: bool = False,
        parallel_rank_pin: int | None = None,
    ) -> AutoencoderKLOutput | tuple[DiagonalGaussianDistribution]:
        """Encode pixels ``[B, C, (F,) H, W]`` into a Diffusers-compatible posterior."""
        depth = int(getattr(_PROVENANCE_TLS, "depth", 0)) + 1
        _PROVENANCE_TLS.depth = depth
        try:
            if self.use_slicing and isinstance(x, torch.Tensor) and x.ndim in (4, 5) and int(x.shape[0]) > 1:
                raw_slices: list[torch.Tensor] = []
                is_moments = return_moments
                for idx in range(int(x.shape[0])):
                    x_i = x[idx : idx + 1]
                    if self.use_tiling:
                        tw, th, ov, tt_px, ov_t_px = self._resolve_encode_tiling_params(x_i)
                        post_i = self.encode_tiled(
                            x_i,
                            tile_x=tw,
                            tile_y=th,
                            overlap=ov,
                            tile_t=tt_px,
                            overlap_t=ov_t_px,
                            return_dict=False,
                            input_range=input_range,
                            return_moments=return_moments,
                            parallel_rank_pin=parallel_rank_pin,
                        )[0]
                        raw_i = post_i.parameters if return_moments else post_i.mode()
                    else:
                        raw_i, is_moments = self._encode_native(
                            x_i,
                            caller="encode()",
                            input_range=input_range,
                            return_moments=return_moments,
                            parallel_rank_pin=parallel_rank_pin,
                        )
                    raw_slices.append(raw_i)
                raw = torch.cat(raw_slices, dim=0)
                posterior = self._wrap_posterior(raw, is_moments)
                if depth == 1:
                    self._emit_provenance(x, posterior.mode(), tiled=bool(self.use_tiling))
                return AutoencoderKLOutput(latent_dist=posterior) if return_dict else (posterior,)

            if self.use_tiling:
                tw, th, ov, tt_px, ov_t_px = self._resolve_encode_tiling_params(x)
                out_tiled = self.encode_tiled(
                    x,
                    tile_x=tw,
                    tile_y=th,
                    overlap=ov,
                    tile_t=tt_px,
                    overlap_t=ov_t_px,
                    return_dict=return_dict,
                    input_range=input_range,
                    return_moments=return_moments,
                    parallel_rank_pin=parallel_rank_pin,
                )
                if depth == 1:
                    post_obj = out_tiled.latent_dist if return_dict else out_tiled[0]
                    self._emit_provenance(x, post_obj.mode(), tiled=True)
                return out_tiled

            raw, is_moments = self._encode_native(
                x,
                caller="encode()",
                input_range=input_range,
                return_moments=return_moments,
                parallel_rank_pin=parallel_rank_pin,
            )
            posterior = self._wrap_posterior(raw, is_moments)
            if depth == 1:
                self._emit_provenance(x, posterior.mode(), tiled=False)
            return AutoencoderKLOutput(latent_dist=posterior) if return_dict else (posterior,)
        finally:
            _PROVENANCE_TLS.depth = max(0, depth - 1)

    def encode_tiled(
        self,
        x: torch.Tensor,
        *,
        tile_x: int | None = None,
        tile_y: int | None = None,
        overlap: int | None = None,
        tile_t: int | None = None,
        overlap_t: int | None = None,
        return_dict: bool = True,
        input_range: str = "neg1_1",
        return_moments: bool = False,
        parallel_rank_pin: int | None = None,
    ) -> AutoencoderKLOutput | tuple[DiagonalGaussianDistribution]:
        """Spatially/temporally tiled native encode with auto-rounded pixel-grid tile dimensions."""
        r_s = self.spatial_compression_ratio
        for name, val, min_v in (
            ("tile_x", tile_x, r_s),
            ("tile_y", tile_y, r_s),
            ("overlap", overlap, 0),
            ("tile_t", tile_t, 1),
            ("overlap_t", overlap_t, 0),
        ):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < min_v):
                raise ValueError(f"QuantFuncVAE.encode_tiled(): {name} must be int >= {min_v}, got {val!r}")
        if tile_x is not None or tile_y is not None:
            raw_th = int(tile_y) if tile_y is not None else int(tile_x)
            raw_tw = int(tile_x) if tile_x is not None else int(tile_y)
            th, tw, ov = align_encode_pixel_tiles(raw_th, raw_tw, 0 if overlap is None else int(overlap), r_s)
        else:
            th, tw, ov = 0, 0, 0
        depth = int(getattr(_PROVENANCE_TLS, "depth", 0)) + 1
        _PROVENANCE_TLS.depth = depth
        try:
            r_t = max(1, self.temporal_compression_ratio)
            is_causal_t = bool(self.is_video and r_t > 1)
            if tile_t is not None and isinstance(x, torch.Tensor) and x.ndim == 5 and int(x.shape[2]) > 1:
                windows = plan_causal_encode_temporal_windows(
                    int(x.shape[2]),
                    int(tile_t),
                    0 if overlap_t is None else int(overlap_t),
                    r_t,
                    is_causal_t,
                )
                if len(windows) > 1:
                    from quantfunc.core.vae_tile_algebra import CausalTemporalStitcher

                    f_tot = int(x.shape[2])
                    total_lat_t = (1 + (f_tot - 1) // r_t) if is_causal_t else max(1, f_tot // r_t)
                    stitcher = CausalTemporalStitcher(total_lat_t, dim=2)
                    is_moments = return_moments
                    for win in windows:
                        raw_w, is_moments = self._encode_native(
                            x[:, :, win.start : win.end, :, :],
                            caller="encode_tiled()",
                            input_range=input_range,
                            return_moments=return_moments,
                            tile_h=th,
                            tile_w=tw,
                            tile_overlap=ov,
                            parallel_rank_pin=parallel_rank_pin,
                        )
                        stitcher.append(raw_w, win.overlap_prev_out)
                        del raw_w
                    raw = stitcher.finalize()
                    posterior = self._wrap_posterior(raw, is_moments)
                    if depth == 1:
                        self._emit_provenance(x, posterior.mode(), tiled=True)
                    return AutoencoderKLOutput(latent_dist=posterior) if return_dict else (posterior,)
            raw, is_moments = self._encode_native(
                x,
                caller="encode_tiled()",
                input_range=input_range,
                return_moments=return_moments,
                tile_h=th,
                tile_w=tw,
                tile_overlap=ov,
                parallel_rank_pin=parallel_rank_pin,
            )
            posterior = self._wrap_posterior(raw, is_moments)
            if depth == 1:
                self._emit_provenance(x, posterior.mode(), tiled=True)
            return AutoencoderKLOutput(latent_dist=posterior) if return_dict else (posterior,)
        finally:
            _PROVENANCE_TLS.depth = max(0, depth - 1)

    # ── Factory ──────────────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        backend: str = "auto",
        dtype: torch.dtype | str | None = None,
        torch_dtype: torch.dtype | str | None = None,
        device: torch.device | str | None = None,
        pinned_memory: bool = False,
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        vram_budget_bytes: int | None = None,
        lazy: bool = True,
        scaling_factor: float | None = None,
        shift_factor: float | None = None,
        latents_mean: Sequence[float] | None = None,
        latents_std: Sequence[float] | None = None,
        temperal_downsample: Sequence[bool] | None = None,
        timestep_conditioning: bool | None = None,
        filename: str | None = None,
        source: str = "auto",
        revision: str | None = None,
        subfolder: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
        api_key: str | None = None,
        server_url: str | None = None,
        license_path: str | os.PathLike[str] | None = None,
        parallel: ParallelConfig | Mapping[str, Any] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        sample_size: int | None = None,
        block_out_channels: Sequence[int] | None = None,
    ) -> QuantFuncVAE:
        """Load a universal Conv-ResNet 2D/3D Fast VAE from a local ``.safetensors`` file, Diffusers dir, or Hub repo."""
        eff_backend = _resolve_vae_backend(backend)
        if not isinstance(lazy, bool):
            raise ValueError(f"QuantFuncVAE: lazy must be bool, got {lazy!r}")
        pinned_memory, offload_mode, vram_budget_mb = validate_runtime_memory_options(
            pinned_memory=pinned_memory,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
        )
        eff_budget_mb = _resolve_vram_budget_mb(vram_budget_bytes, vram_budget_mb)
        eff_par = normalize_parallel_config(parallel, devices=devices, gpu_devices=gpu_devices)

        local_ckpt, dir_cfg = _resolve_local_vae_path_and_config(
            pretrained_model_name_or_path,
            filename=filename,
            subfolder=subfolder,
        )
        if local_ckpt is not None:
            ckpt_path = local_ckpt
        else:
            ckpt_path = resolve_checkpoint(
                pretrained_model_name_or_path,
                filename=filename,
                source=source,
                revision=revision,
                subfolder=subfolder,
                cache_dir=cache_dir,
                token=token,
            )

        if scaling_factor is None:
            scaling_factor = dir_cfg.get("scaling_factor", 1.0)
        if shift_factor is None:
            shift_factor = dir_cfg.get("shift_factor", 0.0)
        if latents_mean is None and "latents_mean" in dir_cfg:
            latents_mean = dir_cfg["latents_mean"]
        if latents_std is None and "latents_std" in dir_cfg:
            latents_std = dir_cfg["latents_std"]
        if temperal_downsample is None and "temperal_downsample" in dir_cfg:
            temperal_downsample = dir_cfg["temperal_downsample"]
        if sample_size is None and "sample_size" in dir_cfg:
            raw_ss = dir_cfg["sample_size"]
            if isinstance(raw_ss, int) and not isinstance(raw_ss, bool) and raw_ss > 0:
                sample_size = int(raw_ss)
        if block_out_channels is None and "block_out_channels" in dir_cfg:
            raw_boc = dir_cfg["block_out_channels"]
            if (
                isinstance(raw_boc, list | tuple)
                and raw_boc
                and all(isinstance(c, int) and not isinstance(c, bool) and c > 0 for c in raw_boc)
            ):
                block_out_channels = [int(c) for c in raw_boc]

        info = detect_fast_vae_checkpoint(ckpt_path)
        if info.family == "h3":
            raise ValueError(
                "MiniMax-H3 VAE checkpoints should be loaded via quantfunc.load_vae() "
                "or QuantFuncMiniMaxH3VideoVAE.from_pretrained()."
            )
        if info.family == "ltx25_audio":
            raise ValueError(
                "LTX-2.5 Audio VAE checkpoints must be loaded via quantfunc.load_vae() "
                "or QuantFuncAudioVAE.from_pretrained()."
            )
        # Fail fast before load_lib / NativeFastVaeHandle.create so invalid stats allocate zero native handles.
        _validate_timestep_conditioning(info, timestep_conditioning)
        eff_lm, eff_ls = _resolve_canonical_latents_stats(info, latents_mean, latents_std)
        validate_vae_channel_stats(eff_lm, eff_ls, info.latent_channels, label="QuantFuncVAE")
        validate_vae_scalar_stats(scaling_factor, shift_factor, label="QuantFuncVAE")

        if device is None:
            if eff_par is not None and eff_par.devices and (torch.cuda.is_available() or eff_backend == "native"):
                target_device = torch.device(f"cuda:{eff_par.primary_device}")
            else:
                target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            target_device = torch.device(device)
            if (
                target_device.type == "cuda"
                and target_device.index is None
                and eff_par is not None
                and eff_par.devices
            ):
                target_device = torch.device(f"cuda:{eff_par.primary_device}")
        if eff_backend == "python":
            raise UnsupportedError(
                f"QuantFuncVAE ({info.arch}) does not include a standalone pure-Python Conv-ResNet "
                "implementation; use backend='auto' or backend='native' with QuantFunc PC Engine >= 0.0.27."
            )
        if target_device.type != "cuda":
            raise UnsupportedError(
                f"QuantFuncVAE ({info.arch}) requires a CUDA device, got {target_device}"
            )

        dev_id = (
            int(target_device.index)
            if target_device.index is not None
            else (
                int(eff_par.primary_device)
                if (eff_par is not None and eff_par.devices)
                else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
            )
        )
        lib = _acquire_native_lib_for_vae(dev_id, require_native=True)
        if lib is None or not has_native_vae_api(lib):
            raise UnsupportedError(
                "QuantFuncVAE requires QuantFunc PC Engine >= 0.0.27 with native VAE C-API symbols."
            )
        min_ver = (
            MIN_ENGINE_VERSION_LTX25_VAE
            if info.family in _LTX25_VIDEO_FAMILIES
            else MIN_ENGINE_VERSION_FAST_VAE
        )
        assert_engine_supports_fast_vae(lib, feature=f"QuantFuncVAE ({info.arch})", min_version=min_ver)
        bind_optional_vae_encode(lib)

        dt_arg = torch_dtype if torch_dtype is not None else dtype
        if torch_dtype is not None and dtype not in (None, "auto"):
            dt_a = resolve_fast_vae_compute_dtype(
                torch_dtype, target_device, lib=lib, checkpoint_dtype=info.checkpoint_dtype
            )
            dt_b = resolve_fast_vae_compute_dtype(
                dtype, target_device, lib=lib, checkpoint_dtype=info.checkpoint_dtype
            )
            if dt_a != dt_b:
                raise ValueError(f"Conflicting torch_dtype={torch_dtype!r} and dtype={dtype!r}")
            compute_dtype = dt_a
        else:
            compute_dtype = resolve_fast_vae_compute_dtype(
                dt_arg, target_device, lib=lib, checkpoint_dtype=info.checkpoint_dtype
            )

        if dt_arg is None or (isinstance(dt_arg, str) and dt_arg.strip().lower() == "auto"):
            cfg_dtype = "auto"
        elif compute_dtype == torch.bfloat16:
            cfg_dtype = "bf16"
        elif compute_dtype == torch.float16:
            cfg_dtype = "fp16"
        else:
            cfg_dtype = "auto"

        create_cfg: dict[str, Any] = {
            "vae_arch": info.arch,
            "compute_dtype": cfg_dtype,
            "attention_mode": "auto",
            "offload_mode": offload_mode,
            "pinned_memory": pinned_memory,
            "vram_budget_mb": eff_budget_mb,
        }
        if eff_par is not None:
            vae_wire = eff_par.to_wire_dict(role="vae")
            if vae_wire is not None:
                eff_ver = resolve_effective_engine_version(lib)
                if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_MULTIGPU:
                    ver_desc = describe_engine_version(lib, eff_ver)
                    raise UnsupportedError(
                        f"Multi-GPU VAE requires QuantFunc Engine >= {'.'.join(str(x) for x in MIN_ENGINE_VERSION_FOR_MULTIGPU)}, "
                        f"found {ver_desc}; run `quantfunc update`."
                    )
                create_cfg["parallel"] = vae_wire

        eff_license_path: str | None = None
        if license_path is not None:
            raw_lic = os.fspath(license_path)
            if not isinstance(raw_lic, str) or not raw_lic.strip() or "\x00" in raw_lic:
                raise ValueError(
                    f"license_path must be a non-empty string without NUL bytes, got {license_path!r}"
                )
            eff_license_path = raw_lic.strip()
        explicit_api_key: str | None = (
            validate_api_key(str(api_key))
            if api_key is not None and str(api_key).strip()
            else None
        )
        explicit_server_url: str | None = (
            validate_https_url(str(server_url).strip())
            if server_url is not None and str(server_url).strip()
            else None
        )
        raw_cache = os.fspath(cache_dir) if cache_dir is not None else None
        explicit_cache_dir: str | None = (
            os.fsdecode(os.path.abspath(os.path.expanduser(raw_cache)))
            if raw_cache is not None and raw_cache.strip()
            else None
        )
        if eff_license_path is not None:
            create_cfg["license_path"] = eff_license_path

        owner_ref_box: list[weakref.ReferenceType[QuantFuncVAE] | None] = [None]

        def _on_before_create(target_lib: Any, device_id: int = 0) -> None:
            owner_ref = owner_ref_box[0]
            owner = owner_ref() if owner_ref is not None else None
            if owner is not None:
                owner._sync_live_auth(target_lib, device_id=device_id)
                return
            sync_native_auth_config(
                target_lib,
                resolve_auth(
                    api_key=explicit_api_key,
                    server_url=explicit_server_url,
                    cache_dir=explicit_cache_dir,
                    required=False,
                ),
                device_id=device_id,
            )

        if lazy:
            handle: LazyNativeFastVaeHandle = LazyNativeFastVaeHandle(
                lib,
                weights_path=ckpt_path,
                device_id=dev_id,
                config_dict=create_cfg,
                on_before_create=_on_before_create,
            )
        else:
            real = NativeFastVaeHandle.create(
                lib,
                weights_path=ckpt_path,
                device_id=dev_id,
                config_dict=create_cfg,
                on_before_create=_on_before_create,
            )
            handle = LazyNativeFastVaeHandle(
                lib,
                weights_path=ckpt_path,
                device_id=dev_id,
                config_dict=create_cfg,
                real_handle=real,
                on_before_create=_on_before_create,
            )

        try:
            model = cls(
                info,
                native_handle=handle,
                compute_dtype=compute_dtype,
                device=torch.device("cuda", dev_id),
                scaling_factor=scaling_factor,
                shift_factor=shift_factor,
                latents_mean=latents_mean,
                latents_std=latents_std,
                temperal_downsample=temperal_downsample,
                auth_config=None,
                timestep_conditioning=timestep_conditioning,
                sample_size=sample_size,
                block_out_channels=block_out_channels,
            )
            model._explicit_api_key = explicit_api_key
            model._explicit_server_url = explicit_server_url
            model._explicit_cache_dir = explicit_cache_dir
            owner_ref_box[0] = weakref.ref(model)
            model.eval()
            return model
        except BaseException:
            handle.destroy()
            raise


# Explicit alias for callers referencing QuantFuncFastVAE directly.
QuantFuncFastVAE = QuantFuncVAE


class QuantFuncAudioVAE(_BaseModelMixin, _BaseConfigMixin):
    """Native Audio VAE + Vocoder wrapper routing strictly through ``qf_audio_vae_*`` (#43..#63)."""

    config_name: str = "config.json"

    def __init__(
        self,
        info: FastVAECheckpointInfo,
        *,
        native_handle: NativeAudioVaeHandle,
        compute_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.info = info
        self.arch = info.arch
        self.family = info.family
        self._handle = native_handle
        self._native_device = torch.device(device)
        self._compute_dtype = compute_dtype
        self._includes_vocoder = True
        self._qf_is_native_audio_vae = True
        self.sample_rate = _LTX25_AUDIO_OUT_SR
        self.input_sample_rate = _LTX25_AUDIO_IN_SR
        self.output_sample_rate = _LTX25_AUDIO_OUT_SR
        self.mel_hop_length = _LTX25_AUDIO_HOP
        self.latent_downsample_factor = _LTX25_AUDIO_DOWNSAMPLE
        self.latent_channels = int(info.latent_channels)
        self.latent_freq_bins = _LTX25_AUDIO_FREQ_BINS
        try:
            qinfo = native_handle.query_info()
            if int(qinfo.output_sample_rate) > 0:
                self.output_sample_rate = int(qinfo.output_sample_rate)
                self.sample_rate = int(qinfo.output_sample_rate)
            if int(qinfo.input_sample_rate) > 0:
                self.input_sample_rate = int(qinfo.input_sample_rate)
            if int(getattr(qinfo, "mel_hop_length", 0)) > 0:
                self.mel_hop_length = int(qinfo.mel_hop_length)
            if int(getattr(qinfo, "latent_downsample_factor", 0)) > 0:
                self.latent_downsample_factor = int(qinfo.latent_downsample_factor)
            if int(getattr(qinfo, "latent_channels", 0)) > 0:
                self.latent_channels = int(qinfo.latent_channels)
            if int(getattr(qinfo, "latent_freq_bins", 0)) > 0:
                self.latent_freq_bins = int(qinfo.latent_freq_bins)
        except Exception:  # noqa: BLE001
            pass
        self.register_to_config(
            arch=self.arch,
            sample_rate=self.sample_rate,
            input_sample_rate=self.input_sample_rate,
            output_sample_rate=self.output_sample_rate,
            mel_hop_length=self.mel_hop_length,
            latent_downsample_factor=self.latent_downsample_factor,
            latent_channels=self.latent_channels,
            latent_freq_bins=self.latent_freq_bins,
        )

    @property
    def device(self) -> torch.device:
        return self._native_device

    @property
    def dtype(self) -> torch.dtype:
        return self._compute_dtype

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        dtype: torch.dtype | str | None = None,
        torch_dtype: torch.dtype | str | None = None,
        device: torch.device | str | None = None,
        vram_budget_mb: int = 0,
        pinned_memory: bool = False,
        filename: str | None = None,
        source: str = "auto",
        revision: str | None = None,
        subfolder: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
        api_key: str | None = None,
        server_url: str | None = None,
        license_path: str | os.PathLike[str] | None = None,
        lib: Any | None = None,
    ) -> QuantFuncAudioVAE:
        pinned_memory, _offload, vram_budget_mb = validate_runtime_memory_options(
            pinned_memory=pinned_memory,
            offload_mode="auto",
            vram_budget_mb=vram_budget_mb,
        )
        local_ckpt, _ = _resolve_local_vae_path_and_config(
            pretrained_model_name_or_path,
            filename=filename,
            subfolder=subfolder,
        )
        ckpt_path = (
            local_ckpt
            if local_ckpt is not None
            else resolve_checkpoint(
                pretrained_model_name_or_path,
                filename=filename,
                source=source,
                revision=revision,
                subfolder=subfolder,
                cache_dir=cache_dir,
                token=token,
            )
        )
        info = detect_fast_vae_checkpoint(ckpt_path)
        if info.family != "ltx25_audio":
            raise UnsupportedError(f"QuantFuncAudioVAE expected LTX-2.5 Audio VAE checkpoint, got {info.family!r}")
        target_device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        dev_id = int(target_device.index) if target_device.type == "cuda" and target_device.index is not None else 0
        eff_lib = lib if lib is not None else _acquire_native_lib_for_vae(dev_id, require_native=True)
        assert_engine_supports_fast_vae(
            eff_lib, feature="QuantFuncAudioVAE", min_version=MIN_ENGINE_VERSION_LTX25_VAE
        )
        if not has_native_audio_vae_ex_api(eff_lib):
            raise UnsupportedError(
                "QuantFuncAudioVAE requires QuantFunc PC Engine >= 0.0.28 with qf_audio_vae_*_ex C-API"
            )
        compute_dtype = resolve_fast_vae_compute_dtype(
            torch_dtype if torch_dtype is not None else dtype,
            target_device,
            lib=eff_lib,
            checkpoint_dtype=info.checkpoint_dtype,
        )
        create_cfg: dict[str, Any] = {
            "vram_budget_mb": int(vram_budget_mb),
            "pinned_memory": bool(pinned_memory),
        }
        if license_path is not None:
            raw_lic = os.fspath(license_path)
            if not isinstance(raw_lic, str) or not raw_lic.strip() or "\x00" in raw_lic:
                raise ValueError(
                    f"license_path must be a non-empty string without NUL bytes, got {license_path!r}"
                )
            create_cfg["license_path"] = raw_lic.strip()
        auth_cfg: AuthConfig | None = (
            resolve_auth(
                api_key=api_key,
                server_url=server_url,
                cache_dir=cache_dir,
                required=False,
            )
            if any(v is not None for v in (api_key, server_url, cache_dir))
            else None
        )
        sync_native_auth_config(eff_lib, auth_cfg, device_id=dev_id)
        handle = NativeAudioVaeHandle.create(
            eff_lib, weights_path=ckpt_path, device_id=dev_id, config_json=create_cfg
        )
        return cls(info, native_handle=handle, compute_dtype=compute_dtype, device=target_device)

    def decode(self, z: torch.Tensor, *, return_dict: bool = False) -> torch.Tensor | tuple[torch.Tensor]:
        if not isinstance(z, torch.Tensor) or z.ndim != 4:
            raise ValueError(f"QuantFuncAudioVAE.decode expected 4D [B,C,T,F] latents, got {getattr(z, 'shape', None)}")
        z_in = z.contiguous()
        in_qf_dt = _require_qf_dtype(z_in.dtype, role="latent")
        is_real_cdll = isinstance(self._handle.lib, ctypes.CDLL)
        out_dev = (
            torch.device("cuda", self._handle.device_id)
            if (z_in.is_cuda or (is_real_cdll and torch.cuda.is_available()))
            else torch.device("cpu")
        )
        flags = 0
        if not z_in.is_cuda:
            flags |= QF_AUDIO_VAE_EX_FLAG_INPUT_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_AUDIO_VAE_EX_FLAG_OUTPUT_IS_HOST

        p = self._handle.new_decode_ex_params()
        p.latent_in = int(z_in.data_ptr())
        p.latent_in_bytes = int(z_in.numel()) * int(z_in.element_size())
        p.latent_dims = (ctypes.c_int32 * 4)(*(int(d) for d in z_in.shape))
        p.latent_dtype = int(in_qf_dt)
        p.flags = int(flags)
        p.producer_stream = _resolve_producer_stream(z_in)
        ch, n_samples, out_bytes = self._handle.query_output_shape(p)
        out_buf = torch.empty((int(z_in.shape[0]), ch, n_samples), dtype=torch.float32, device=out_dev)
        if out_bytes > 0 and int(out_buf.numel()) * int(out_buf.element_size()) < out_bytes:
            raise RuntimeError("QuantFuncAudioVAE: output PCM buffer smaller than queried size")
        p.pcm_out = int(out_buf.data_ptr())
        p.pcm_out_capacity = int(out_buf.numel()) * int(out_buf.element_size())
        try:
            self._handle.decode_ex(p)
        except BaseException as exc:
            cleanup_on_oom(self, exc)
            raise
        return DecoderOutput(sample=out_buf) if return_dict else (out_buf,)

    def encode(
        self,
        waveform: torch.Tensor,
        *,
        sample_rate: int | None = None,
        return_dict: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor]:
        if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
            raise ValueError("QuantFuncAudioVAE.encode expected 3D [B, C, num_samples] FP32 waveform")
        w_in = waveform.to(dtype=torch.float32).contiguous()
        out_dev = w_in.device if w_in.is_cuda else torch.device("cpu")
        flags = 0
        if not w_in.is_cuda:
            flags |= QF_AUDIO_VAE_EX_FLAG_INPUT_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_AUDIO_VAE_EX_FLAG_OUTPUT_IS_HOST
        in_sr = int(sample_rate) if sample_rate is not None else self.input_sample_rate
        target_sr = max(1, int(self.input_sample_rate))
        n_samp = int(w_in.shape[2])
        if in_sr == target_sr or in_sr <= 0:
            resampled_len = n_samp
        else:
            g = math.gcd(int(in_sr), int(target_sr))
            f_len = struct.unpack(
                "<f",
                struct.pack(
                    "<f",
                    float((int(target_sr) // g) * int(n_samp)) / float(int(in_sr) // g),
                ),
            )[0]
            resampled_len = max(1, int(math.ceil(f_len)))
        mel_hop = max(1, int(self.mel_hop_length))
        ds = max(1, int(self.latent_downsample_factor))
        mel_frames = (resampled_len // mel_hop) + 1
        t_lat = max(1, (mel_frames + ds - 1) // ds)
        out_dt = self._compute_dtype
        out_buf = torch.empty(
            (int(w_in.shape[0]), self.latent_channels, t_lat, self.latent_freq_bins),
            dtype=out_dt,
            device=out_dev,
        )
        p = self._handle.new_encode_ex_params()
        p.pcm_in = int(w_in.data_ptr())
        p.pcm_in_bytes = int(w_in.numel()) * int(w_in.element_size())
        p.latent_out = int(out_buf.data_ptr())
        p.latent_out_capacity = int(out_buf.numel()) * int(out_buf.element_size())
        p.batch = int(w_in.shape[0])
        p.in_channels = int(w_in.shape[1])
        p.num_samples = n_samp
        p.input_sample_rate = in_sr
        p.out_dtype = _require_qf_dtype(out_dt, role="latent")
        p.flags = int(flags)
        p.producer_stream = _resolve_producer_stream(w_in)
        try:
            self._handle.encode_ex(p)
        except BaseException as exc:
            cleanup_on_oom(self, exc)
            raise
        return out_buf if return_dict else (out_buf,)

    def resident_vram_bytes(self) -> int:
        if self._handle is None:
            return 0
        return self._handle.resident_vram_bytes()

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
    ) -> int:
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        if self._handle is None:
            return 0
        if eff_mode == "release_all":
            try:
                before = self.resident_vram_bytes()
            except Exception:  # noqa: BLE001
                before = 0
            self.close()
            return int(before)
        return self._handle.unload_vram(req)

    def close(self) -> None:
        h = self._handle
        self._handle = None
        if h is not None:
            h.destroy()

    def destroy(self) -> None:
        self.close()


def load_vae(
    pretrained_model_name_or_path: str | os.PathLike[str],
    *,
    backend: str = "auto",
    require_native: bool | None = None,
    dtype: torch.dtype | str | None = None,
    torch_dtype: torch.dtype | str | None = None,
    device: torch.device | str | None = None,
    vram_budget_mb: int = 0,
    vram_budget_bytes: int | None = None,
    offload_mode: str = "auto",
    pinned_memory: bool = False,
    lazy: bool = True,
    filename: str | None = None,
    source: str = "auto",
    revision: str | None = None,
    subfolder: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    token: str | None = None,
    api_key: str | None = None,
    server_url: str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    devices: int | Sequence[int] | str | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    **kwargs: Any,
) -> QuantFuncVAE | QuantFuncMiniMaxH3VideoVAE | QuantFuncAudioVAE:
    """Universal VAE loader dispatching MiniMax-H3, LTX-2.5 3-VAE (NA / Conv3D / Audio), and Conv-ResNet 2D/3D VAEs."""
    if require_native is not None and not isinstance(require_native, bool):
        raise ValueError(f"require_native must be bool or None, got {require_native!r}")
    local_ckpt, dir_cfg = _resolve_local_vae_path_and_config(
        pretrained_model_name_or_path,
        filename=filename,
        subfolder=subfolder,
    )
    if local_ckpt is not None:
        ckpt_path = local_ckpt
    else:
        ckpt_path = resolve_checkpoint(
            pretrained_model_name_or_path,
            filename=filename,
            source=source,
            revision=revision,
            subfolder=subfolder,
            cache_dir=cache_dir,
            token=token,
        )

    info = detect_fast_vae_checkpoint(ckpt_path)
    if info.family == "h3":
        return QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            ckpt_path,
            backend=backend,
            require_native=require_native,
            dtype="auto" if dtype is None else dtype,
            torch_dtype=torch_dtype,
            device=device,
            vram_budget_mb=vram_budget_mb,
            vram_budget_bytes=vram_budget_bytes,
            offload_mode=offload_mode,
            pinned_memory=pinned_memory,
            lazy=lazy,
            cache_dir=cache_dir,
            api_key=api_key,
            server_url=server_url,
            license_path=license_path,
            parallel=parallel,
            devices=devices,
            gpu_devices=gpu_devices,
            **kwargs,
        )
    if info.family == "ltx25_audio":
        if require_native is False:
            raise UnsupportedError(
                "load_vae: LTX-2.5 Audio VAE requires native CUDA execution (require_native=False is unsupported)."
            )
        return QuantFuncAudioVAE.from_pretrained(
            ckpt_path,
            dtype=dtype,
            torch_dtype=torch_dtype,
            device=device,
            vram_budget_mb=vram_budget_mb,
            pinned_memory=pinned_memory,
            cache_dir=cache_dir,
            api_key=api_key,
            server_url=server_url,
            license_path=license_path,
            **kwargs,
        )

    if require_native is False:
        raise UnsupportedError(
            f"load_vae: QuantFuncVAE ({info.arch}) requires native CUDA execution "
            "(require_native=False is unsupported)."
        )

    fwd_kw = dict(kwargs)
    for cfg_key in ("latents_mean", "latents_std", "scaling_factor", "shift_factor"):
        if fwd_kw.get(cfg_key) is None and cfg_key in dir_cfg:
            fwd_kw[cfg_key] = dir_cfg[cfg_key]
    for cfg_key in ("temperal_downsample", "sample_size", "block_out_channels"):
        if cfg_key not in fwd_kw and cfg_key in dir_cfg:
            fwd_kw[cfg_key] = dir_cfg[cfg_key]

    return QuantFuncVAE.from_pretrained(
        ckpt_path,
        backend=backend,
        dtype=dtype,
        torch_dtype=torch_dtype,
        device=device,
        vram_budget_mb=vram_budget_mb,
        vram_budget_bytes=vram_budget_bytes,
        offload_mode=offload_mode,
        pinned_memory=pinned_memory,
        lazy=lazy,
        cache_dir=cache_dir,
        api_key=api_key,
        server_url=server_url,
        license_path=license_path,
        parallel=parallel,
        devices=devices,
        gpu_devices=gpu_devices,
        **fwd_kw,
    )


__all__ = [
    "AutoencoderKLOutput",
    "DecoderOutput",
    "DiagonalGaussianDistribution",
    "FastVAECheckpointInfo",
    "LazyNativeFastVaeHandle",
    "MIN_ENGINE_VERSION_FAST_VAE",
    "MIN_ENGINE_VERSION_LTX25_VAE",
    "NativeFastVaeHandle",
    "QF_VAE_COLOR_RGB_NEG1_1",
    "QF_VAE_ENC_FLAGS_KNOWN_MASK",
    "QF_VAE_ENC_FLAG_APPLY_LATENT_NORM",
    "QF_VAE_ENC_FLAG_OUTPUT_IS_HOST",
    "QF_VAE_ENC_FLAG_PIXELS_IS_HOST",
    "QF_VAE_ENC_FLAG_RETURN_MOMENTS",
    "QFVaeEncodeParams",
    "QuantFuncAudioVAE",
    "QuantFuncFastVAE",
    "QuantFuncVAE",
    "assert_engine_supports_fast_vae",
    "bind_optional_vae_encode",
    "clear_vae_provenance_hooks",
    "detect_fast_vae_checkpoint",
    "device_supports_native_bf16",
    "has_native_vae_encode_api",
    "load_vae",
    "register_vae_provenance_hook",
    "resolve_fast_vae_compute_dtype",
    "unregister_vae_provenance_hook",
]
