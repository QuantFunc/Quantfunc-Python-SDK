"""Standalone MiniMax-H3 video/image VAE (lightweight & standard architectures, INT8 ConvRot & dense).

Follows the ``diffusers`` ``AutoencoderKLMiniMaxH3`` normalization contract:
- ``encode(x)`` accepts ImageNet-normalized pixels and returns unnormalized posterior moments.
- ``decode(z)`` accepts already-denormalized latents and returns ImageNet-space pixel tensors.
- Standalone convenience helpers (``normalize_latents``, ``denormalize_latents``,
  ``normalize_pixels``, ``denormalize_pixels``, ``decode_normalized_latents_to_pixels``,
  ``encode_pixels_to_normalized_latents``) are provided for direct end-to-end use.
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import operator
import os
import re
import stat
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantfunc.core.checkpoint import (
    resolve_checkpoint,
    sniff_safetensors_header_with_slices,
)
from quantfunc.core.config import (
    MAX_VRAM_BUDGET_MB,
    ParallelConfig,
    normalize_parallel_config,
    resolve_auth,
    sync_native_auth_config,
    validate_runtime_memory_options,
)
from quantfunc.core.quant_ops import (
    DEFAULT_MAX_TILE_BATCH,
    MAX_CHECKPOINT_HEADER_BYTES,
    MAX_COMFY_QUANT_BYTES,
    Int8ConvRotLinear,
    QuantLinearMeta,
    ShiftedWindow3DPlan,
    build_nd_rope_table,
    build_periodic_3d_rope_for_grid,
    build_shifted_window_3d_plan,
    can_use_kitchen_conv3d_ndhwc,
    compute_vram_budget,
    fused_fp16_conv3d,
    fused_group_norm_silu_pad3d,
    fused_int8_attention,
    fused_rms_rope_split_half,
    linear_with_fused_act,
    next_oom_spatial_tile,
    next_oom_temporal_chunk,
    parse_comfy_quant_entry,
    parse_quantization_metadata_map,
    plan_ffn_chunk_rows,
    plan_temporal_chunk,
    plan_tile_batch,
    query_device_memory,
    run_with_oom_backoff,
)
from quantfunc.models.base import _BaseConfigMixin, _BaseModelMixin, _parse_to_args
from quantfunc.native import loader as _native_loader
from quantfunc.native.capi import (
    QF_DTYPE_BF16,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_ERR_INTERNAL,
    QF_OK,
    QF_UINT64_MAX,
    QF_VAE_COLOR_RAW,
    QF_VAE_COLOR_RGB_01,
    QF_VAE_ENC_FLAG_APPLY_LATENT_NORM,
    QF_VAE_ENC_FLAG_OUTPUT_IS_HOST,
    QF_VAE_ENC_FLAG_PIXELS_IS_HOST,
    QF_VAE_ENC_FLAG_RETURN_MOMENTS,
    QF_VAE_FLAG_APPLY_LATENT_DENORM,
    QF_VAE_FLAG_LATENT_IS_HOST,
    QF_VAE_FLAG_OUTPUT_IS_HOST,
    QF_VAE_FLAG_STILL_FRAME_SINGLE,
    QF_VAE_LAYOUT_BCTHW,
    QF_VAE_TEMPORAL_AUTO,
    ColdNeed,
    QFVaeCreateParams,
    QFVaeDecodeParams,
    QFVaeEncodeParams,
    QFVramEstimate,
)
from quantfunc.native.errors import UnsupportedError, raise_for_status
from quantfunc.native.handle import (
    MIN_ENGINE_VERSION_FOR_MULTIGPU,
    MIN_ENGINE_VERSION_FOR_V028_FEATURES,
    _enter_destroy_scope,
    _exit_destroy_scope,
    _queue_or_flush_discards,
    _refresh_cache_dir_best_effort,
    discard_live_handle,
    register_live_handle,
)
from quantfunc.native.installer import has_ready_so
from quantfunc.native.loader import (
    _bind_optional_vae_encode as bind_optional_vae_encode,
)
from quantfunc.native.loader import (
    describe_engine_version,
    has_native_vae_api,
    has_native_vae_encode_api,
    last_err,
    load_lib,
    resolve_effective_engine_version,
)

_logger = logging.getLogger(__name__)
_DEFAULT_LOAD_LIB = load_lib

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_LATENTS_MEAN: tuple[float, ...] = (
    0.858090341091156,
    -0.9606591463088989,
    1.0661640167236328,
    -0.5090325474739075,
    -0.2727581858634949,
    -1.3675414323806763,
    -0.2553254961967468,
    -0.26907554268836975,
    -0.5376840829849243,
    -0.0464097298681736,
    0.6657370328903198,
    0.19690127670764923,
    -0.5460608005523682,
    -0.4035342037677765,
    -0.23683024942874908,
    0.25928452610969543,
    -0.30133944749832153,
    0.211341992020607,
    -1.1206848621368408,
    0.3581933379173279,
    -0.04225143790245056,
    0.2604829967021942,
    0.22864092886447906,
    0.7056031823158264,
)

DEFAULT_LATENTS_STD: tuple[float, ...] = (
    1.2223774194717407,
    1.2767263650894165,
    1.6831774711608887,
    1.7549455165863037,
    1.5636216402053833,
    2.194143533706665,
    0.9653137922286987,
    1.0569885969161987,
    0.841948926448822,
    0.7729952931404114,
    1.8955937623977661,
    0.946841835975647,
    0.7996809482574463,
    0.44988900423049927,
    0.7197399735450745,
    0.6936293244361877,
    2.961095094680786,
    2.7694199085235596,
    3.0496184825897217,
    2.1088054180145264,
    3.276226282119751,
    3.1627357006073,
    2.2816812992095947,
    2.6127843856811523,
)

_DEFAULT_VAE_RATIO: int = 16
_DEFAULT_VAE_RATIO_T: int = 4
_DEFAULT_SOL_TIME_BLOCK: int = 5
_DEFAULT_SOL_WINDOW: int = 16
_DEFAULT_SOL_TIME_SHIFT: int = 2
_DEFAULT_SOL_SPACE_SHIFT: int = 8
_DEFAULT_DIM_HEAD: int = 64
_DEFAULT_ROPE_THETA: float = 100.0
_DEFAULT_ROPE_DIM_RATIO: float = 0.75
_DEFAULT_IMAGE_2D_ROPE_DIM_RATIO: float = 0.5
_PH3_FIXED_T_COORD: float = 2.0 * (0.5 / 7.0) - 1.0
_DEFAULT_EPS: float = 1e-5
_DEFAULT_CLIP_LENGTH: int = 17
_DEFAULT_TOKEN_DROP: int = 3
_DEFAULT_TILE_SIZE: int = 256
_DEFAULT_TILE_OVERLAP_MIN: int = 64
_DEFAULT_PROJ_OUT_FP16_MAX: float = 60000.0
_DEFAULT_ENCODER_CH: int = 128
_DEFAULT_ENCODER_CH_MULT: tuple[int, ...] = (1, 2, 2, 4, 4, 8)
_DEFAULT_ENCODER_SPACE_DOWN: tuple[int, ...] = (2, 2, 2, 2, 1, 1)
_DEFAULT_ENCODER_TIME_DOWN: tuple[int, ...] = (1, 2, 2, 1, 1, 1)
_DEFAULT_ENCODER_NUM_RES_BLOCKS: int = 2
_DEFAULT_ENCODER_GN_GROUPS: int = 32
_DEFAULT_SOL_SPATIAL_OVERLAP_LATENT: int = 2
_GEOM_CACHE_MAX_ENTRIES: int = 8
_IMAGE_VAE_ARCHES: frozenset[str] = frozenset({"image_2d", "ph3_image"})
_ARCH_TO_NATIVE_VAE_ARCH: dict[str, str] = {
    "sol": "minimax_h3_sol",
    "vit3d": "minimax_h3_native",
    "image_2d": "minimax_h3_image",
    "ph3_image": "minimax_ph3_image",
    "sealed_h3": "auto",
}

_DENSE_ST_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32"})
_FLOAT_ST_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32", "F64"})
_VALID_ATTENTION_MODES: frozenset[str] = frozenset({"auto", "sdpa"})
_VALID_VAE_BACKENDS: frozenset[str] = frozenset({"auto", "native", "python"})
_ENV_VAE_BACKEND: str = "QF_VAE_BACKEND"
_CUDA_STREAM_LEGACY: int = 1
_TORCH_TO_QF_VAE_DTYPE: dict[torch.dtype, int] = {
    torch.float32: QF_DTYPE_FP32,
    torch.float16: QF_DTYPE_FP16,
    torch.bfloat16: QF_DTYPE_BF16,
}
_BLOCK_LINEAR_SUFFIXES: tuple[str, ...] = ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")
_BLOCK_REQUIRED_VECTORS: tuple[str, ...] = ("norm1.weight", "norm2.weight", "scale1", "scale2")
_BLOCK_REQUIRED_WEIGHTS: tuple[str, ...] = (
    "norm1.weight",
    "norm2.weight",
    "scale1",
    "scale2",
    "attn.to_qkv.weight",
    "attn.to_out.weight",
    "ff.w1.weight",
    "ff.w2.weight",
)
_H3_PACKED_4BIT_SUFFIXES: tuple[str, ...] = (".qw_i4_packed", ".qw_fp4_packed", ".qweight")
_H3_LINEAR_WEIGHT_SUFFIXES: tuple[str, ...] = (".weight", *_H3_PACKED_4BIT_SUFFIXES)
_H3_4BIT_SCALE_DTYPES: frozenset[str] = frozenset({"F8_E4M3", "U8", "I8", "F16", "BF16", "F32"})
_H3_4BIT_SCALE_SUFFIXES: tuple[str, ...] = (
    ".weight_scale",
    ".scales",
    ".weight_scale_2",
    ".weight_s_rel",
    ".w_scale",
    ".scale",
    ".qscale",
)
_NVFP4_4BIT_FORMATS: frozenset[str] = frozenset({"nvfp4", "w4a4_nvfp4_h256"})
_DEFAULT_INFERRED_INT4_FMT: str = "w4a4_bfly2_sym7"
_SEALED_H3_EXCLUDED_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "pre_block.attn.zero_k_bias",
        "decoder.conv_in.conv.weight",
    }
)
_SEALED_H3_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "decoder.up_blocks.",
    "encoder.down_blocks.",
    "decoder.blocks.",
    "blocks.",
    "decoder.transformer_blocks.",
    "transformer_blocks.",
)
_ENC_LEVEL_RE = re.compile(r"^encoder\.down\.(\d+)\.block\.(\d+)\.conv1\.weight$")


def _is_sealed_h3_video_vae_header(
    metadata: Mapping[str, Any] | None,
    tensors: Mapping[str, Mapping[str, Any]],
) -> bool:
    """Return True iff safetensors metadata and plaintext 5D encoder anchors identify a sealed MiniMax-H3 Video VAE."""
    if not isinstance(metadata, Mapping):
        return False
    meta_kv = metadata.get("quantfunc_metadata_kv")
    model_id = metadata.get("quantfunc_model_id")
    if not isinstance(meta_kv, str) or not meta_kv.strip():
        return False
    if not isinstance(model_id, str) or not model_id.strip():
        return False

    enc_in = tensors.get("encoder.conv_in.weight")
    enc_out = tensors.get("encoder.conv_out.weight")
    if not isinstance(enc_in, Mapping) or not isinstance(enc_out, Mapping):
        return False
    enc_in_sh = enc_in.get("shape")
    enc_out_sh = enc_out.get("shape")
    if (
        not isinstance(enc_in_sh, list | tuple)
        or len(enc_in_sh) != 5
        or any(type(d) is not int or d <= 0 for d in enc_in_sh)
    ):
        return False
    if (
        not isinstance(enc_out_sh, list | tuple)
        or len(enc_out_sh) != 5
        or any(type(d) is not int or d <= 0 for d in enc_out_sh)
        or (int(enc_out_sh[0]) % 2) != 0
    ):
        return False
    if not any(k.startswith("encoder.down.0.") for k in tensors):
        return False

    for excl in _SEALED_H3_EXCLUDED_EXACT_KEYS:
        if excl in tensors:
            return False
    for k in tensors:
        if k.startswith(_SEALED_H3_EXCLUDED_PREFIXES):
            return False
    return True


def _find_h3_linear_weight(
    tensors: Mapping[str, Mapping[str, Any]],
    layer_base: str,
) -> tuple[str, str, Mapping[str, Any], bool] | None:
    """Locate a linear layer's weight tensor in Engine priority order."""
    for suffix in _H3_LINEAR_WEIGHT_SUFFIXES:
        key = f"{layer_base}{suffix}"
        entry = tensors.get(key)
        if entry is not None:
            dt = str(entry.get("dtype") or "")
            is_packed_4bit = (dt == "U8") or (suffix in _H3_PACKED_4BIT_SUFFIXES and dt == "I8")
            return key, suffix, entry, is_packed_4bit
    return None


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} in VAE metadata")


# ── Diffusers-compatible pure-PyTorch output containers ──────────────────────


class DiagonalGaussianDistribution:
    """Diagonal Gaussian posterior matching ``diffusers`` ``DiagonalGaussianDistribution``."""

    def __init__(self, parameters: torch.Tensor, deterministic: bool = False) -> None:
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = bool(deterministic)
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = torch.zeros_like(self.mean)
            self.std = torch.zeros_like(self.mean)

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        noise = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.parameters.device,
            dtype=self.parameters.dtype,
        )
        return self.mean + self.std * noise

    def mode(self) -> torch.Tensor:
        return self.mean

    def kl(self, other: DiagonalGaussianDistribution | None = None) -> torch.Tensor:
        if self.deterministic:
            return torch.zeros((1,), device=self.parameters.device, dtype=self.parameters.dtype)
        sum_dims = list(range(1, self.mean.ndim))
        if other is None:
            return 0.5 * torch.sum(
                torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar,
                dim=sum_dims,
            )
        return 0.5 * torch.sum(
            torch.pow(self.mean - other.mean, 2) / other.var
            + self.var / other.var
            - 1.0
            - self.logvar
            + other.logvar,
            dim=sum_dims,
        )

    def nll(self, sample: torch.Tensor, dims: Sequence[int] | None = None) -> torch.Tensor:
        if self.deterministic:
            return torch.zeros((1,), device=self.parameters.device, dtype=self.parameters.dtype)
        sum_dims = list(range(1, self.mean.ndim)) if dims is None else list(dims)
        logtwopi = math.log(2.0 * math.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=sum_dims,
        )


class AutoencoderKLOutput(OrderedDict):  # type: ignore[type-arg]
    """Drop-in ``diffusers`` ``AutoencoderKLOutput`` without eager ``diffusers`` import."""

    def __init__(self, latent_dist: DiagonalGaussianDistribution) -> None:
        super().__init__(latent_dist=latent_dist)
        self.latent_dist = latent_dist

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, int):
            return tuple(self.values())[item]
        return super().__getitem__(item)


class DecoderOutput(OrderedDict):  # type: ignore[type-arg]
    """Drop-in ``diffusers`` ``DecoderOutput`` without eager ``diffusers`` import."""

    def __init__(self, sample: torch.Tensor, commit_loss: torch.Tensor | None = None) -> None:
        super().__init__(sample=sample)
        if commit_loss is not None:
            self["commit_loss"] = commit_loss
        self.sample = sample
        self.commit_loss = commit_loss

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, int):
            return tuple(self.values())[item]
        return super().__getitem__(item)


# ── Checkpoint detection & trust-boundary validation ─────────────────────────


@dataclass(frozen=True)
class H3VAECheckpointInfo:
    """Validated structural and quantization summary probed from a MiniMax-H3 VAE checkpoint."""

    arch: str  # detected VAE architecture variant
    prefix: str  # "decoder." or ""
    block_prefix: str  # e.g. "decoder.blocks." or "decoder.transformer_blocks."
    num_layers: int
    quant: str  # "int8_convrot", "int8_tensorwise", or "dense"
    convrot_groupsize: int
    has_encoder: bool
    post_quant_conv_key: str | None
    quant_conv_key: str | None
    latent_channels: int
    in_channels: int
    out_channels: int
    dim: int
    ffn_dim: int
    heads: int
    dim_head: int
    rot_dim: int
    rope_theta: float
    vae_ratio: int
    vae_ratio_t: int
    register_count: int
    clip_length: int
    token_drop: int
    dense_dtype: str
    layer_quant: Mapping[str, QuantLinearMeta]
    encoder_ch: int = _DEFAULT_ENCODER_CH
    encoder_ch_mult: tuple[int, ...] = _DEFAULT_ENCODER_CH_MULT
    encoder_space_down: tuple[int, ...] = _DEFAULT_ENCODER_SPACE_DOWN
    encoder_time_down: tuple[int, ...] = _DEFAULT_ENCODER_TIME_DOWN
    encoder_num_res_blocks: tuple[int, ...] = (_DEFAULT_ENCODER_NUM_RES_BLOCKS,) * len(
        _DEFAULT_ENCODER_CH_MULT
    )
    meta_latents_mean: tuple[float, ...] | None = None
    meta_latents_std: tuple[float, ...] | None = None
    is_sealed: bool = False
    is_4bit: bool = False

    @property
    def requires_native(self) -> bool:
        return bool(self.is_sealed or self.is_4bit)


H3VaeSpec = H3VAECheckpointInfo


def _validate_positive_int(val: Any, name: str) -> int:
    if type(val) is not int or val <= 0:
        raise ValueError(f"Invalid {name}: expected positive int, got {val!r}")
    return val


def _validate_nonneg_int(val: Any, name: str) -> int:
    if type(val) is not int or val < 0:
        raise ValueError(f"Invalid {name}: expected non-negative int, got {val!r}")
    return val


def _validate_float_list(raw: Any, expected_len: int, name: str, *, require_positive: bool) -> tuple[float, ...]:
    if not isinstance(raw, list) or len(raw) != expected_len:
        raise ValueError(f"Invalid {name}: expected list of length {expected_len}")
    out: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise ValueError(f"Invalid {name} element {item!r}: expected finite number")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite element in {name}: {item!r}")
        if require_positive and fval <= 0.0:
            raise ValueError(f"Non-positive element in {name}: {item!r}")
        out.append(fval)
    return tuple(out)


def _validate_finite_float(
    val: Any,
    name: str,
    *,
    min_exclusive: float | None = None,
    max_inclusive: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"Invalid {name}: expected finite number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Invalid {name}: non-finite value {val!r}")
    if min_exclusive is not None and fval <= min_exclusive:
        raise ValueError(f"Invalid {name}: expected > {min_exclusive}, got {val!r}")
    if max_inclusive is not None and fval > max_inclusive:
        raise ValueError(f"Invalid {name}: expected <= {max_inclusive}, got {val!r}")
    return fval


def _probe_encoder_config(
    tensors: Mapping[str, Mapping[str, Any]],
    source_cfg: Mapping[str, Any],
    vae_ratio: int,
    vae_ratio_t: int,
) -> tuple[int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Derive and validate encoder channel/level geometry from tensor shapes and optional metadata."""
    allowed_conv_ndims = (4, 5) if vae_ratio_t == 1 else (5,)
    conv_in_shape = tensors["encoder.conv_in.weight"]["shape"]
    if (
        len(conv_in_shape) not in allowed_conv_ndims
        or any(int(d) <= 0 for d in conv_in_shape)
    ):
        raise ValueError(f"Invalid encoder.conv_in.weight shape {conv_in_shape!r}")
    ch_from_tensor = int(conv_in_shape[0])
    in_channels = int(conv_in_shape[1])

    levels: dict[int, set[int]] = {}
    for key in tensors:
        m = _ENC_LEVEL_RE.match(key)
        if m is not None:
            lvl = int(m.group(1))
            blk = int(m.group(2))
            levels.setdefault(lvl, set()).add(blk)
    if not levels:
        raise ValueError("Encoder checkpoint is missing encoder.down.<lvl>.block.<idx>.* tensors")
    sorted_lvls = sorted(levels)
    if sorted_lvls != list(range(len(sorted_lvls))):
        raise ValueError(f"Non-contiguous encoder down levels: {sorted_lvls}")

    inferred_mult: list[int] = []
    inferred_res: list[int] = []
    for lvl in sorted_lvls:
        blks = sorted(levels[lvl])
        if blks != list(range(len(blks))):
            raise ValueError(f"Non-contiguous encoder blocks at level {lvl}: {blks}")
        c1_shape = tensors[f"encoder.down.{lvl}.block.0.conv1.weight"]["shape"]
        if not isinstance(c1_shape, list) or len(c1_shape) not in allowed_conv_ndims or int(c1_shape[0]) <= 0:
            raise ValueError(
                f"Invalid encoder.down.{lvl}.block.0.conv1.weight shape {c1_shape!r}"
            )
        out_c = int(c1_shape[0])
        if out_c % ch_from_tensor != 0:
            raise ValueError(
                f"Encoder level {lvl} out_channels {out_c} not divisible by base ch {ch_from_tensor}"
            )
        inferred_mult.append(out_c // ch_from_tensor)
        inferred_res.append(len(blks))

    num_lvls = len(sorted_lvls)
    ch = _validate_positive_int(source_cfg["ch"], "ch") if "ch" in source_cfg else ch_from_tensor
    if ch != ch_from_tensor:
        raise ValueError(f"Encoder ch mismatch: metadata {ch} vs tensor {ch_from_tensor}")

    if "ch_mult" in source_cfg and isinstance(source_cfg["ch_mult"], list):
        ch_mult = tuple(_validate_positive_int(x, "ch_mult") for x in source_cfg["ch_mult"])
        if ch_mult != tuple(inferred_mult):
            raise ValueError(f"Encoder ch_mult mismatch: metadata {ch_mult} vs tensors {tuple(inferred_mult)}")
    else:
        ch_mult = tuple(inferred_mult)

    if "space_down" in source_cfg and isinstance(source_cfg["space_down"], list):
        space_down = tuple(_validate_positive_int(x, "space_down") for x in source_cfg["space_down"])
    elif num_lvls == len(_DEFAULT_ENCODER_SPACE_DOWN):
        space_down = _DEFAULT_ENCODER_SPACE_DOWN
    else:
        space_down = tuple(
            2 if f"encoder.down.{lvl}.downsample.conv.weight" in tensors else 1 for lvl in sorted_lvls
        )

    if "time_down" in source_cfg and isinstance(source_cfg["time_down"], list):
        time_down = tuple(_validate_positive_int(x, "time_down") for x in source_cfg["time_down"])
    elif num_lvls == len(_DEFAULT_ENCODER_TIME_DOWN) and math.prod(_DEFAULT_ENCODER_TIME_DOWN) == vae_ratio_t:
        time_down = _DEFAULT_ENCODER_TIME_DOWN
    else:
        rem_t = vae_ratio_t
        td_list: list[int] = []
        for lvl in sorted_lvls:
            has_ds = f"encoder.down.{lvl}.downsample.conv.weight" in tensors
            if has_ds and rem_t > 1 and (rem_t % 2) == 0:
                td_list.append(2)
                rem_t //= 2
            else:
                td_list.append(1)
        time_down = tuple(td_list)

    if len(space_down) != num_lvls or len(time_down) != num_lvls:
        raise ValueError("Encoder space_down/time_down length mismatch with down levels")
    if math.prod(space_down) != vae_ratio:
        raise ValueError(f"Encoder space_down product {math.prod(space_down)} != vae_ratio {vae_ratio}")
    if math.prod(time_down) != vae_ratio_t:
        raise ValueError(f"Encoder time_down product {math.prod(time_down)} != vae_ratio_t {vae_ratio_t}")

    return in_channels, ch, ch_mult, space_down, time_down, tuple(inferred_res)


def detect_minimax_h3_vae_checkpoint(path: str | os.PathLike[str]) -> H3VAECheckpointInfo:
    """Strictly inspect a MiniMax-H3 VAE ``.safetensors`` header and validate trust boundaries.

    Architecture and layer count are derived exclusively from actual contiguous tensor keys
    (never trusting ``__metadata__["minimax_h3_video_vae"]`` ``num_layers``).
    """
    p = os.fspath(path)
    header, cq_raw_map = sniff_safetensors_header_with_slices(
        p,
        slice_predicate=lambda k: k.endswith(".comfy_quant"),
        max_header_bytes=MAX_CHECKPOINT_HEADER_BYTES,
        max_slice_bytes=MAX_COMFY_QUANT_BYTES,
        validate_offsets=True,
    )
    metadata = header.get("__metadata__")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError(f"Invalid __metadata__ in {p!r}")

    tensors: dict[str, dict[str, Any]] = {
        k: v for k, v in header.items() if k != "__metadata__"
    }
    if not tensors:
        raise ValueError(f"Safetensors checkpoint {p!r} contains no tensors")

    if _is_sealed_h3_video_vae_header(metadata, tensors):
        enc_in_sh = tensors["encoder.conv_in.weight"]["shape"]
        enc_out_sh = tensors["encoder.conv_out.weight"]["shape"]
        in_channels = int(enc_in_sh[1])
        latent_channels = int(enc_out_sh[0]) // 2
        vae_ratio = math.prod(_DEFAULT_ENCODER_SPACE_DOWN)
        vae_ratio_t = math.prod(_DEFAULT_ENCODER_TIME_DOWN)
        try:
            in_channels, enc_ch, enc_mult, enc_sd, enc_td, enc_res = _probe_encoder_config(
                tensors, {}, vae_ratio, vae_ratio_t
            )
        except ValueError:
            enc_ch = int(enc_in_sh[0])
            enc_mult = _DEFAULT_ENCODER_CH_MULT
            enc_sd = _DEFAULT_ENCODER_SPACE_DOWN
            enc_td = _DEFAULT_ENCODER_TIME_DOWN
            enc_res = (_DEFAULT_ENCODER_NUM_RES_BLOCKS,) * len(_DEFAULT_ENCODER_CH_MULT)
        enc_dt = str(tensors["encoder.conv_in.weight"].get("dtype") or "BF16")
        return H3VAECheckpointInfo(
            arch="sealed_h3",
            prefix="decoder.",
            block_prefix="decoder.blocks.",
            num_layers=0,
            quant="quantfunc_sealed",
            convrot_groupsize=0,
            has_encoder=True,
            post_quant_conv_key=None,
            quant_conv_key=None,
            latent_channels=latent_channels,
            in_channels=in_channels,
            out_channels=in_channels,
            dim=0,
            ffn_dim=0,
            heads=0,
            dim_head=_DEFAULT_DIM_HEAD,
            rot_dim=0,
            rope_theta=_DEFAULT_ROPE_THETA,
            vae_ratio=vae_ratio,
            vae_ratio_t=vae_ratio_t,
            register_count=0,
            clip_length=_DEFAULT_CLIP_LENGTH,
            token_drop=_DEFAULT_TOKEN_DROP,
            dense_dtype=enc_dt,
            layer_quant={},
            encoder_ch=enc_ch,
            encoder_ch_mult=enc_mult,
            encoder_space_down=enc_sd,
            encoder_time_down=enc_td,
            encoder_num_res_blocks=enc_res,
            meta_latents_mean=None,
            meta_latents_std=None,
            is_sealed=True,
            is_4bit=True,
        )

    if "pre_block.attn.zero_k_bias" in tensors:
        raise ValueError(
            f"Checkpoint {p!r} appears to be an Audio VAE (found pre_block.attn.zero_k_bias), "
            "not a MiniMax-H3 Video/Image VAE"
        )
    if any(k.startswith(("decoder.up_blocks.", "up_blocks.")) for k in tensors):
        raise ValueError(
            f"Checkpoint {p!r} appears to be a 2D Conv AutoencoderKLFlux2 VAE "
            "(found decoder.up_blocks.*), not a MiniMax-H3 Video/Image VAE"
        )

    candidates: tuple[tuple[str, str, str], ...] = (
        ("sol", "decoder.", "decoder.blocks."),
        ("sol", "", "blocks."),
        ("vit3d", "decoder.", "decoder.transformer_blocks."),
        ("vit3d", "", "transformer_blocks."),
    )
    matched: list[tuple[str, str, str, set[int]]] = []
    for arch_cand, prefix_cand, bprefix_cand in candidates:
        indices: set[int] = set()
        for key in tensors:
            if not key.startswith(bprefix_cand):
                continue
            rest = key[len(bprefix_cand) :]
            dot = rest.find(".")
            if dot <= 0:
                continue
            idx_str = rest[:dot]
            if not idx_str.isdigit():
                raise ValueError(f"Malformed block index in tensor key {key!r} of {p!r}")
            indices.add(int(idx_str))
        if indices:
            matched.append((arch_cand, prefix_cand, bprefix_cand, indices))

    if not matched:
        raise ValueError(
            f"Checkpoint {p!r} is not a supported MiniMax-H3 Video/Image VAE "
            "(missing decoder.blocks.* / blocks.* / decoder.transformer_blocks.*)"
        )
    if len(matched) > 1:
        found_desc = [(m[0], m[2]) for m in matched]
        raise ValueError(f"Ambiguous VAE checkpoint {p!r}: multiple block layouts {found_desc}")

    arch, prefix, block_prefix, idx_set = matched[0]
    sorted_idx = sorted(idx_set)
    if sorted_idx != list(range(len(sorted_idx))):
        raise ValueError(
            f"Non-contiguous block indices in {p!r}: expected 0..{len(sorted_idx) - 1}, got {sorted_idx}"
        )
    num_layers = len(sorted_idx)

    # Validate required decoder wrapper tensors
    for req in (f"{prefix}x_embedder.weight", f"{prefix}norm_out.weight", f"{prefix}proj_out.weight"):
        if req not in tensors:
            raise ValueError(f"Missing required decoder tensor {req!r} in {p!r}")

    x_emb_shape = tensors[f"{prefix}x_embedder.weight"]["shape"]
    if len(x_emb_shape) != 2 or x_emb_shape[0] <= 0 or x_emb_shape[1] <= 0:
        raise ValueError(f"Invalid {prefix}x_embedder.weight shape {x_emb_shape!r}")
    dim, latent_channels = int(x_emb_shape[0]), int(x_emb_shape[1])

    norm_out_shape = tensors[f"{prefix}norm_out.weight"]["shape"]
    if norm_out_shape != [dim]:
        raise ValueError(f"Invalid {prefix}norm_out.weight shape {norm_out_shape!r}, expected {[dim]}")

    proj_out_shape = tensors[f"{prefix}proj_out.weight"]["shape"]
    if len(proj_out_shape) != 2 or int(proj_out_shape[1]) != dim or int(proj_out_shape[0]) <= 0:
        raise ValueError(f"Invalid {prefix}proj_out.weight shape {proj_out_shape!r}, expected [out, {dim}]")
    out_proj_dim = int(proj_out_shape[0])

    reg_key = f"{prefix}register_tokens"
    if reg_key in tensors:
        reg_shape = tensors[reg_key]["shape"]
        if len(reg_shape) == 3 and int(reg_shape[0]) == 1 and int(reg_shape[2]) == dim:
            register_count = int(reg_shape[1])
        elif len(reg_shape) == 2 and int(reg_shape[1]) == dim:
            register_count = int(reg_shape[0])
        else:
            raise ValueError(f"Invalid {reg_key} shape {reg_shape!r} for dim={dim}")
    else:
        register_count = 0

    # Validate required per-block tensors and shapes (supports dense, INT8, and packed 4-bit weights)
    w1_0_found = _find_h3_linear_weight(tensors, f"{block_prefix}0.ff.w1")
    if w1_0_found is None:
        raise ValueError(f"Invalid {block_prefix}0.ff.w1.weight shape None")
    w1_0_key, _w1_0_sfx, w1_0_entry, w1_0_packed = w1_0_found
    w1_0_shape = w1_0_entry.get("shape")
    if not isinstance(w1_0_shape, list) or len(w1_0_shape) != 2:
        raise ValueError(f"Invalid {w1_0_key} shape {w1_0_shape!r}")
    w1_0_in = int(w1_0_shape[1]) * 2 if w1_0_packed else int(w1_0_shape[1])
    if w1_0_in != dim:
        raise ValueError(f"Invalid {w1_0_key} shape {w1_0_shape!r}")
    if int(w1_0_shape[0]) <= 0 or (int(w1_0_shape[0]) % 2) != 0:
        raise ValueError(f"Invalid gated FFN w1 output dim {w1_0_shape[0]}")
    ffn_dim = int(w1_0_shape[0]) // 2

    expected_linear_shapes: dict[str, list[int]] = {
        "attn.to_qkv": [3 * dim, dim],
        "attn.to_out": [dim, dim],
        "ff.w1": [2 * ffn_dim, dim],
        "ff.w2": [dim, ffn_dim],
    }

    for i in range(num_layers):
        b = f"{block_prefix}{i}."
        for vec_s in _BLOCK_REQUIRED_VECTORS:
            full_k = b + vec_s
            if full_k not in tensors:
                raise ValueError(f"Missing required block tensor {full_k!r} in {p!r}")
            if tensors[full_k]["shape"] != [dim]:
                raise ValueError(
                    f"Invalid shape {tensors[full_k]['shape']!r} for {full_k!r}, expected {[dim]}"
                )
        for lin_s, exp_sh in expected_linear_shapes.items():
            found = _find_h3_linear_weight(tensors, f"{b}{lin_s}")
            if found is None:
                raise ValueError(f"Missing required block tensor {f'{b}{lin_s}.weight'!r} in {p!r}")
            w_key, _w_sfx, w_entry, is_packed = found
            w_sh = w_entry["shape"]
            if is_packed:
                if (
                    not isinstance(w_sh, list)
                    or len(w_sh) != 2
                    or int(w_sh[0]) != exp_sh[0]
                    or (exp_sh[1] % 2) != 0
                    or int(w_sh[1]) * 2 != exp_sh[1]
                ):
                    raise ValueError(
                        f"Invalid packed shape {w_sh!r} for {w_key}, expected {[exp_sh[0], exp_sh[1] // 2]!r}"
                    )
            elif w_sh != exp_sh:
                raise ValueError(
                    f"Invalid shape {w_sh!r} for {w_key}, expected {exp_sh!r}"
                )

    # Dual-prefix probing for post_quant_conv and quant_conv
    pqc_key: str | None = None
    for cand in (f"{prefix}post_quant_conv.weight", "post_quant_conv.weight"):
        if cand in tensors:
            pqc_key = cand
            break
    if pqc_key is None and arch == "vit3d":
        raise ValueError(f"Missing required post_quant_conv.weight for ViT VAE checkpoint {p!r}")
    pqc_ndim = 0
    if pqc_key is not None:
        pqc_sh = tensors[pqc_key]["shape"]
        if pqc_sh not in (
            [latent_channels, latent_channels, 1, 1, 1],
            [latent_channels, latent_channels, 1, 1],
            [latent_channels, latent_channels],
        ):
            raise ValueError(f"Invalid {pqc_key} shape {pqc_sh!r} for latent_channels={latent_channels}")
        pqc_ndim = len(pqc_sh)

    has_encoder = "encoder.conv_in.weight" in tensors
    qc_key: str | None = None
    for cand in ("quant_conv.weight", f"{prefix}quant_conv.weight"):
        if cand in tensors:
            qc_key = cand
            break
    qc_ndim = 0
    if qc_key is not None:
        qc_sh = tensors[qc_key]["shape"]
        if qc_sh not in (
            [2 * latent_channels, 2 * latent_channels, 1, 1, 1],
            [2 * latent_channels, 2 * latent_channels, 1, 1],
            [2 * latent_channels, 2 * latent_channels],
        ):
            raise ValueError(f"Invalid {qc_key} shape {qc_sh!r} for latent_channels={latent_channels}")
        qc_ndim = len(qc_sh)
    if has_encoder:
        if qc_key is None:
            raise ValueError(f"Encoder checkpoint {p!r} is missing quant_conv.weight")
        if "encoder.conv_out.weight" not in tensors:
            raise ValueError(f"Encoder checkpoint {p!r} is missing encoder.conv_out.weight")
        conv_in_sh = tensors["encoder.conv_in.weight"]["shape"]
        conv_in_ndim = len(conv_in_sh)
        if conv_in_ndim not in (4, 5) or any(int(d) <= 0 for d in conv_in_sh):
            raise ValueError(f"Invalid encoder.conv_in.weight shape {conv_in_sh!r}")
        if qc_ndim != 2 and qc_ndim != conv_in_ndim:
            raise ValueError(
                f"Mismatched dimensions between {qc_key} ({qc_ndim}D) and "
                f"encoder.conv_in.weight ({conv_in_ndim}D) in {p!r}"
            )

    # Parse optional minimax_h3_video_vae metadata (strict RFC-8259 JSON, ignoring num_layers!)
    h3_meta: dict[str, Any] = {}
    if metadata and "minimax_h3_video_vae" in metadata:
        raw_h3 = metadata["minimax_h3_video_vae"]
        if isinstance(raw_h3, str):
            try:
                parsed_h3 = json.loads(raw_h3, parse_constant=_reject_json_constant)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"Malformed minimax_h3_video_vae metadata in {p!r}: {exc}") from exc
            if not isinstance(parsed_h3, dict):
                raise ValueError(f"minimax_h3_video_vae metadata in {p!r} must be a JSON object")
            h3_meta = parsed_h3
        elif isinstance(raw_h3, dict):
            h3_meta = raw_h3

    source_cfg = h3_meta.get("source_config")
    if not isinstance(source_cfg, dict):
        source_cfg = {}
    vit_kw = source_cfg.get("vit_decoder_kwargs")
    if not isinstance(vit_kw, dict):
        vit_kw = {}

    if "dim_head" in vit_kw or "heads" in vit_kw:
        if "dim_head" in vit_kw and "heads" in vit_kw:
            dim_head = _validate_positive_int(vit_kw["dim_head"], "dim_head")
            heads = _validate_positive_int(vit_kw["heads"], "heads")
        elif "dim_head" in vit_kw:
            dim_head = _validate_positive_int(vit_kw["dim_head"], "dim_head")
            if dim % dim_head != 0:
                raise ValueError(f"dim {dim} not divisible by metadata dim_head {dim_head}")
            heads = dim // dim_head
        else:
            heads = _validate_positive_int(vit_kw["heads"], "heads")
            if dim % heads != 0:
                raise ValueError(f"dim {dim} not divisible by metadata heads {heads}")
            dim_head = dim // heads
        if heads * dim_head != dim:
            raise ValueError(
                f"Invalid attention head geometry: heads ({heads}) * dim_head ({dim_head}) != dim ({dim})"
            )
    else:
        dim_head = _DEFAULT_DIM_HEAD
        if dim % dim_head != 0:
            raise ValueError(
                f"Metadata missing dim_head/heads and dim {dim} is not divisible by default dim_head {dim_head}"
            )
        heads = dim // dim_head

    out_channels = _validate_positive_int(source_cfg.get("out_ch", 3), "out_ch")
    expected_image_proj = out_channels * _DEFAULT_VAE_RATIO * _DEFAULT_VAE_RATIO
    if "vae_ratio_t" in source_cfg:
        vae_ratio_t = _validate_positive_int(source_cfg["vae_ratio_t"], "vae_ratio_t")
    elif arch == "vit3d" and out_proj_dim == expected_image_proj:
        vae_ratio_t = 1
    else:
        vae_ratio_t = _DEFAULT_VAE_RATIO_T

    if arch == "sol" and vae_ratio_t != _DEFAULT_VAE_RATIO_T:
        raise ValueError(f"Lightweight video VAE requires vae_ratio_t={_DEFAULT_VAE_RATIO_T}, got {vae_ratio_t}")
    if vae_ratio_t not in (1, _DEFAULT_VAE_RATIO_T):
        raise ValueError(f"Unsupported vae_ratio_t={vae_ratio_t}; expected 1 or {_DEFAULT_VAE_RATIO_T}")

    if "vae_ratio" in source_cfg:
        vae_ratio = _validate_positive_int(source_cfg["vae_ratio"], "vae_ratio")
    else:
        patch_area_denom = out_channels * vae_ratio_t
        if out_proj_dim % patch_area_denom != 0:
            raise ValueError(
                f"proj_out dim {out_proj_dim} not divisible by out_channels*vae_ratio_t ({patch_area_denom})"
            )
        patch_sq = out_proj_dim // patch_area_denom
        root = math.isqrt(patch_sq)
        if root * root != patch_sq or root <= 0:
            raise ValueError(f"Cannot infer square patch_size from proj_out dim {out_proj_dim}")
        vae_ratio = root

    if vae_ratio != _DEFAULT_VAE_RATIO:
        raise ValueError(
            f"Unsupported spatial vae_ratio={vae_ratio} (proj_out={out_proj_dim}); expected {_DEFAULT_VAE_RATIO}"
        )

    expected_proj = out_channels * vae_ratio_t * vae_ratio * vae_ratio
    if out_proj_dim != expected_proj:
        raise ValueError(
            f"proj_out dim mismatch: tensor has {out_proj_dim}, expected "
            f"{out_channels}*{vae_ratio_t}*{vae_ratio}^2 = {expected_proj}"
        )

    if arch == "vit3d" and vae_ratio_t == 1:
        has_mask_token = f"{prefix}mask_token" in tensors
        if pqc_ndim == 4 or dim == 1024 or has_mask_token:
            arch = "image_2d"
        elif pqc_ndim == 5 and not has_mask_token:
            raw_ratio_hint = vit_kw.get("rope_dim_ratio")
            if (
                raw_ratio_hint is not None
                and not isinstance(raw_ratio_hint, bool)
                and isinstance(raw_ratio_hint, int | float)
                and abs(float(raw_ratio_hint) - _DEFAULT_IMAGE_2D_ROPE_DIM_RATIO) < 1e-6
            ):
                arch = "image_2d"
            else:
                arch = "ph3_image"
        else:
            arch = "image_2d"
    else:
        if pqc_ndim == 4:
            raise ValueError(f"Video VAE checkpoint {p!r} cannot use 4D {pqc_key}")
        if qc_ndim == 4:
            raise ValueError(f"Video VAE checkpoint {p!r} cannot use 4D {qc_key}")

    rope_theta = _validate_finite_float(
        vit_kw.get("rope_theta", _DEFAULT_ROPE_THETA),
        "rope_theta",
        min_exclusive=0.0,
    )
    default_rope_ratio = _DEFAULT_IMAGE_2D_ROPE_DIM_RATIO if arch == "image_2d" else _DEFAULT_ROPE_DIM_RATIO
    rope_dim_ratio = _validate_finite_float(
        vit_kw.get("rope_dim_ratio", default_rope_ratio),
        "rope_dim_ratio",
        min_exclusive=0.0,
        max_inclusive=1.0,
    )
    rot_dim = int(round(dim_head * rope_dim_ratio))
    rot_divisor = 4 if arch == "image_2d" else 6
    if rot_dim <= 0 or rot_dim > dim_head or (rot_dim % rot_divisor) != 0:
        raise ValueError(f"Derived rot_dim {rot_dim} invalid for arch={arch}, dim_head={dim_head}")

    clip_length = _validate_positive_int(h3_meta.get("vae_clip_length", _DEFAULT_CLIP_LENGTH), "vae_clip_length")
    token_drop = _validate_nonneg_int(h3_meta.get("vae_token_drop", _DEFAULT_TOKEN_DROP), "vae_token_drop")
    if vae_ratio_t == 1:
        clip_length = 1
        token_drop = 0

    meta_lat_mean = (
        _validate_float_list(h3_meta["latents_mean"], latent_channels, "metadata.latents_mean", require_positive=False)
        if "latents_mean" in h3_meta
        else None
    )
    meta_lat_std = (
        _validate_float_list(h3_meta["latents_std"], latent_channels, "metadata.latents_std", require_positive=True)
        if "latents_std" in h3_meta
        else None
    )

    for stat_key in ("latents_mean", "latents_std"):
        if stat_key in tensors:
            st_entry = tensors[stat_key]
            if st_entry["dtype"] not in _FLOAT_ST_DTYPES:
                raise ValueError(f"Invalid {stat_key} dtype {st_entry['dtype']!r} in {p!r}")
            if math.prod(st_entry["shape"]) != latent_channels:
                raise ValueError(
                    f"Invalid {stat_key} shape {st_entry['shape']!r} in {p!r} "
                    f"(expected {latent_channels} elements)"
                )

    # Validate ALL .comfy_quant entries (already read from the same FD) + _quantization_metadata
    quant_meta_map = parse_quantization_metadata_map(metadata, allow_4bit=True)
    parsed_cq_map: dict[str, QuantLinearMeta] = {}
    for cq_k, raw_b in cq_raw_map.items():
        layer_base = cq_k[: -len(".comfy_quant")]
        w_found = _find_h3_linear_weight(tensors, layer_base)
        in_f: int | None = None
        if w_found is not None:
            _wk, _wsfx, w_ent, w_packed = w_found
            w_sh = w_ent.get("shape", [])
            if len(w_sh) == 2:
                in_f = int(w_sh[1]) * 2 if w_packed else int(w_sh[1])
        parsed_cq_map[layer_base] = parse_comfy_quant_entry(raw_b, in_features=in_f, allow_4bit=True)

    for qm_layer, qm_meta in quant_meta_map.items():
        w_found = _find_h3_linear_weight(tensors, qm_layer)
        if w_found is None and prefix:
            w_found = _find_h3_linear_weight(tensors, f"{prefix}{qm_layer}")
        if w_found is not None and qm_meta.convrot:
            _wk, _wsfx, w_cand, w_packed = w_found
            if len(w_cand.get("shape", [])) == 2:
                in_f_qm = int(w_cand["shape"][1]) * 2 if w_packed else int(w_cand["shape"][1])
                if (in_f_qm % qm_meta.convrot_groupsize) != 0:
                    raise ValueError(
                        f"convrot_groupsize {qm_meta.convrot_groupsize} does not divide in_features "
                        f"{in_f_qm} for _quantization_metadata layer {qm_layer!r}"
                    )

    # Validate every block linear layer's quantization invariants
    layer_quant: dict[str, QuantLinearMeta] = {}
    any_4bit = False
    any_nvfp4 = False
    any_i8 = False
    any_convrot = False
    convrot_gs_set: set[int] = set()
    dense_dtypes_seen: list[str] = []

    for i in range(num_layers):
        b = f"{block_prefix}{i}."
        for lin_s in _BLOCK_LINEAR_SUFFIXES:
            base_k = f"{b}{lin_s}"
            w_found = _find_h3_linear_weight(tensors, base_k)
            assert w_found is not None
            w_key, w_sfx, w_entry, is_packed = w_found
            w_dt = w_entry["dtype"]
            out_f = int(w_entry["shape"][0])
            in_f = int(w_entry["shape"][1]) * 2 if is_packed else int(w_entry["shape"][1])

            qmeta = parsed_cq_map.get(base_k)
            if qmeta is None:
                qmeta = quant_meta_map.get(base_k)
                if qmeta is None and prefix and base_k.startswith(prefix):
                    qmeta = quant_meta_map.get(base_k[len(prefix) :])

            if qmeta is not None and qmeta.is_4bit and not is_packed:
                raise ValueError(
                    f"Unsupported quantization format {qmeta.fmt!r} for non-packed {w_dt} weight {w_key!r} in {p!r}"
                )
            if is_packed:
                if qmeta is not None and not qmeta.is_4bit:
                    raise ValueError(
                        f"Unsupported quantization format {qmeta.fmt!r} for packed 4-bit weight {w_key!r} in {p!r}"
                    )
                any_4bit = True
                found_scale = False
                for sc_sfx in _H3_4BIT_SCALE_SUFFIXES:
                    sc_key = f"{base_k}{sc_sfx}"
                    sc_entry = tensors.get(sc_key)
                    if sc_entry is not None:
                        if sc_entry["dtype"] not in _H3_4BIT_SCALE_DTYPES:
                            raise ValueError(
                                f"Invalid 4-bit scale dtype {sc_entry['dtype']!r} for {sc_key!r}"
                            )
                        found_scale = True
                if not found_scale:
                    raise ValueError(f"4-bit layer {base_k!r} is missing required weight scale tensor in {p!r}")
                if qmeta is None:
                    ws_ent = tensors.get(f"{base_k}.weight_scale")
                    ws2_ent = tensors.get(f"{base_k}.weight_scale_2")
                    is_nvfp4_scales = (
                        ws_ent is not None
                        and ws2_ent is not None
                        and ws_ent["dtype"] in ("U8", "F8_E4M3")
                        and ws2_ent["dtype"] == "F32"
                    )
                    inferred_fmt = (
                        "nvfp4"
                        if (w_sfx == ".qw_fp4_packed" or is_nvfp4_scales)
                        else _DEFAULT_INFERRED_INT4_FMT
                    )
                    qmeta = QuantLinearMeta(fmt=inferred_fmt, convrot=False, convrot_groupsize=256)
                elif qmeta.convrot and (in_f % qmeta.convrot_groupsize) != 0:
                    raise ValueError(
                        f"convrot_groupsize {qmeta.convrot_groupsize} does not divide in_features {in_f} "
                        f"for {base_k!r}"
                    )
                layer_quant[base_k] = qmeta
                if w_sfx == ".qw_fp4_packed" or qmeta.fmt in _NVFP4_4BIT_FORMATS:
                    any_nvfp4 = True
                if qmeta.convrot:
                    convrot_gs_set.add(qmeta.convrot_groupsize)
            elif w_dt == "I8":
                any_i8 = True
                ws_key = f"{base_k}.weight_scale"
                if ws_key not in tensors:
                    raise ValueError(f"INT8 layer {base_k!r} is missing required {ws_key!r}")
                ws_entry = tensors[ws_key]
                if ws_entry["dtype"] not in _FLOAT_ST_DTYPES:
                    raise ValueError(
                        f"Invalid weight_scale dtype {ws_entry['dtype']!r} for {ws_key!r}"
                    )
                ws_sh = ws_entry["shape"]
                if ws_sh not in ([], [1], [1, 1], [out_f], [out_f, 1]):
                    raise ValueError(
                        f"Invalid weight_scale shape {ws_sh!r} for {ws_key!r} (out_features={out_f})"
                    )
                if qmeta is None:
                    qmeta = QuantLinearMeta(fmt="int8_tensorwise", convrot=False, convrot_groupsize=256)
                elif qmeta.convrot and (in_f % qmeta.convrot_groupsize) != 0:
                    raise ValueError(
                        f"convrot_groupsize {qmeta.convrot_groupsize} does not divide in_features {in_f} "
                        f"for {base_k!r}"
                    )
                layer_quant[base_k] = qmeta
                if qmeta.convrot:
                    any_convrot = True
                    convrot_gs_set.add(qmeta.convrot_groupsize)
            elif w_dt in _DENSE_ST_DTYPES:
                dense_dtypes_seen.append(w_dt)
            else:
                raise ValueError(f"Unsupported weight dtype {w_dt!r} for {w_key} in {p!r}")

    if any_4bit:
        quant = "nvfp4" if any_nvfp4 else "int4"
        convrot_groupsize = next(iter(sorted(convrot_gs_set))) if convrot_gs_set else 0
    elif any_convrot:
        quant = "int8_convrot"
        convrot_groupsize = next(iter(sorted(convrot_gs_set)))
    elif any_i8:
        quant = "int8_tensorwise"
        convrot_groupsize = 0
    else:
        quant = "dense"
        convrot_groupsize = 0

    dense_dtype = (
        dense_dtypes_seen[0]
        if dense_dtypes_seen
        else str(tensors[f"{prefix}x_embedder.weight"]["dtype"])
    )

    if has_encoder:
        in_channels, enc_ch, enc_mult, enc_sd, enc_td, enc_res = _probe_encoder_config(
            tensors, source_cfg, vae_ratio, vae_ratio_t
        )
    else:
        in_channels = _validate_positive_int(source_cfg.get("in_channels", 3), "in_channels")
        enc_ch = _DEFAULT_ENCODER_CH
        enc_mult = _DEFAULT_ENCODER_CH_MULT
        enc_sd = _DEFAULT_ENCODER_SPACE_DOWN
        enc_td = _DEFAULT_ENCODER_TIME_DOWN
        enc_res = (_DEFAULT_ENCODER_NUM_RES_BLOCKS,) * len(enc_mult)

    return H3VAECheckpointInfo(
        arch=arch,
        prefix=prefix,
        block_prefix=block_prefix,
        num_layers=num_layers,
        quant=quant,
        convrot_groupsize=convrot_groupsize,
        has_encoder=has_encoder,
        post_quant_conv_key=pqc_key,
        quant_conv_key=qc_key,
        latent_channels=latent_channels,
        in_channels=in_channels,
        out_channels=out_channels,
        dim=dim,
        ffn_dim=ffn_dim,
        heads=heads,
        dim_head=dim_head,
        rot_dim=rot_dim,
        rope_theta=rope_theta,
        vae_ratio=vae_ratio,
        vae_ratio_t=vae_ratio_t,
        register_count=register_count,
        clip_length=clip_length,
        token_drop=token_drop,
        dense_dtype=dense_dtype,
        layer_quant=layer_quant,
        encoder_ch=enc_ch,
        encoder_ch_mult=enc_mult,
        encoder_space_down=enc_sd,
        encoder_time_down=enc_td,
        encoder_num_res_blocks=enc_res,
        meta_latents_mean=meta_lat_mean,
        meta_latents_std=meta_lat_std,
        is_sealed=False,
        is_4bit=any_4bit,
    )


def _build_encoder_state_dict(
    enc: nn.Module,
    get_tensor_fn: Callable[[str], torch.Tensor],
    available_keys: set[str],
    path_desc: Any,
    compute_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Validate and prepare finite 5D EncoderFCN3D parameters without silent shape truncation."""
    enc_sd: dict[str, torch.Tensor] = {}
    for pname, param in enc.named_parameters():
        full_k = f"encoder.{pname}"
        if full_k not in available_keys:
            raise ValueError(f"Missing encoder parameter {full_k!r} in {path_desc!r}")
        t = get_tensor_fn(full_k)
        if not torch.isfinite(t.float()).all():
            raise ValueError(f"Checkpoint tensor {full_k!r} contains non-finite values")
        if t.ndim == 4 and param.ndim == 5 and int(param.shape[2]) == 1:
            t = t.unsqueeze(2)
        if tuple(t.shape) != tuple(param.shape):
            raise ValueError(
                f"Encoder parameter {full_k!r} shape {tuple(t.shape)} does not match "
                f"expected 5D EncoderFCN3D shape {tuple(param.shape)}"
            )
        enc_sd[pname] = t.to(dtype=compute_dtype)
    return enc_sd


# ── Standalone 3D Causal CNN Encoder ─────────────────────────────────────────


class CausalConv3d(nn.Conv3d):
    """3D causal convolution: reflect spatial padding, front-only zero temporal padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0)
        self.causal_padding: tuple[int, int, int] = (
            (padding, padding, padding) if isinstance(padding, int) else tuple(padding)
        )

    def forward(
        self,
        x: torch.Tensor,
        pre_norm: nn.GroupNorm | None = None,
        spatial_pad: tuple[int, int, int, int] | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pad_t, pad_h, pad_w = self.causal_padding
        if spatial_pad is None:
            spatial_pad = (pad_w, pad_w, pad_h, pad_h)
        front = 0 if x.shape[2] == 1 else pad_t * 2

        ndhwc = can_use_kitchen_conv3d_ndhwc(x)
        used_kitchen_ndhwc = False
        if pre_norm is not None or front or any(spatial_pad):
            fused = fused_group_norm_silu_pad3d(x, pre_norm, spatial_pad, front) if ndhwc else None
            if fused is not None:
                x = fused
                used_kitchen_ndhwc = True
            else:
                if pre_norm is not None:
                    x = F.silu(pre_norm(x), inplace=True)
                if any(spatial_pad):
                    pl, pr, pt_s, pb = spatial_pad
                    pad_mode = (
                        "reflect"
                        if (x.shape[-1] > max(pl, pr) and x.shape[-2] > max(pt_s, pb))
                        else "replicate"
                    )
                    x = F.pad(x, (*spatial_pad, 0, 0), mode=pad_mode)
                if front:
                    x = F.pad(x, (0, 0, 0, 0, front, 0), mode="constant")
        else:
            used_kitchen_ndhwc = ndhwc

        w = self.weight.to(device=x.device, dtype=x.dtype)
        b = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)

        if x.shape[2] == 1 and pad_t:
            # Single-frame causal zero front-padding reduces to the final temporal kernel tap.
            w_t = w[:, :, -1:, :, :]
            out = F.conv3d(x, w_t, b, self.stride, self.padding, self.dilation, self.groups)
        elif used_kitchen_ndhwc:
            w_cl = w.contiguous(memory_format=torch.channels_last_3d)
            res_dev = None if residual is None else residual.to(device=x.device, dtype=x.dtype)
            out_fused = fused_fp16_conv3d(x, w_cl, b, res_dev, self.stride)
            if out_fused is not None:
                return out_fused
            out = F.conv3d(x, w_cl, b, self.stride, self.padding, self.dilation, self.groups)
        else:
            out = F.conv3d(x, w, b, self.stride, self.padding, self.dilation, self.groups)

        if residual is not None:
            out = out + residual.to(device=out.device, dtype=out.dtype)
        return out


class TemporalIsolatedGroupNorm(nn.GroupNorm):
    """Per-frame GroupNorm computing channel-group statistics independently per temporal frame."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            b, c, t, h, w = x.shape
            x_2d = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, 1, h, w)
            w_p = None if self.weight is None else self.weight.to(device=x.device, dtype=x.dtype)
            b_p = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
            y = F.group_norm(x_2d, self.num_groups, w_p, b_p, self.eps)
            return y.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        return super().forward(x)


def _group_norm_3d(num_channels: int) -> TemporalIsolatedGroupNorm:
    if num_channels >= _DEFAULT_ENCODER_GN_GROUPS and (num_channels % _DEFAULT_ENCODER_GN_GROUPS) == 0:
        groups = _DEFAULT_ENCODER_GN_GROUPS
    elif num_channels >= 2:
        groups = max(1, math.gcd(_DEFAULT_ENCODER_GN_GROUPS, num_channels // 2))
    else:
        groups = 1
    return TemporalIsolatedGroupNorm(
        num_groups=groups,
        num_channels=num_channels,
        eps=1e-6,
        affine=True,
    )


class _Downsample3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_stride: int = 1, space_stride: int = 2) -> None:
        super().__init__()
        self.space_stride = space_stride
        self.conv = CausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=(1, 0, 0),
            stride=(time_stride, space_stride, space_stride),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.space_stride == 2:
            return self.conv(x, spatial_pad=(0, 1, 0, 1))
        return self.conv(x)


class _ResnetBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int | None = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        out_c = in_channels if out_channels is None else out_channels
        self.out_channels = out_c
        self.norm1 = _group_norm_3d(in_channels)
        self.norm2 = _group_norm_3d(out_c)
        self.conv1 = CausalConv3d(in_channels, out_c, kernel_size=3, padding=1)
        self.conv2 = CausalConv3d(out_c, out_c, kernel_size=3, padding=1)
        if in_channels != out_c:
            self.nin_shortcut: CausalConv3d | None = CausalConv3d(in_channels, out_c, kernel_size=1)
        else:
            self.nin_shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, pre_norm=self.norm1)
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return self.conv2(h, pre_norm=self.norm2, residual=x)


class EncoderFCN3D(nn.Module):
    """Standalone pure-PyTorch 3D causal CNN encoder (optional ``comfy_kitchen`` acceleration)."""

    def __init__(
        self,
        ch: int = _DEFAULT_ENCODER_CH,
        ch_mult: Sequence[int] = _DEFAULT_ENCODER_CH_MULT,
        space_down: Sequence[int] = _DEFAULT_ENCODER_SPACE_DOWN,
        time_down: Sequence[int] = _DEFAULT_ENCODER_TIME_DOWN,
        num_res_blocks: int | Sequence[int] = _DEFAULT_ENCODER_NUM_RES_BLOCKS,
        in_channels: int = 3,
        z_channels: int = 24,
        double_z: bool = True,
    ) -> None:
        super().__init__()
        self.num_levels = len(ch_mult)
        if isinstance(num_res_blocks, int):
            res_per_level = [num_res_blocks] * self.num_levels
        else:
            res_per_level = [int(v) for v in num_res_blocks]
        self.num_res_blocks = res_per_level

        block_mid = [ch * int(ch_mult[i]) for i in range(self.num_levels)]
        block_in = [block_mid[0]] + block_mid[:-1]
        block_out = block_mid

        self.conv_in = CausalConv3d(in_channels, block_in[0], kernel_size=3, padding=1)
        self.down = nn.ModuleList()
        for i_level in range(self.num_levels):
            down = nn.Module()
            down.block = nn.ModuleList()
            for i in range(res_per_level[i_level]):
                down.block.append(
                    _ResnetBlock3D(
                        in_channels=block_in[i_level] if i == 0 else block_mid[i_level],
                        out_channels=block_mid[i_level],
                    )
                )
            if int(space_down[i_level]) * int(time_down[i_level]) > 1:
                down.downsample = _Downsample3D(
                    block_mid[i_level],
                    block_out[i_level],
                    time_stride=int(time_down[i_level]),
                    space_stride=int(space_down[i_level]),
                )
            self.down.append(down)

        self.norm_out = _group_norm_3d(block_out[-1])
        self.conv_out = CausalConv3d(
            block_out[-1],
            2 * z_channels if double_z else z_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for i_level in range(self.num_levels):
            level_mod = self.down[i_level]
            for blk in level_mod.block:
                h = blk(h)
            if hasattr(level_mod, "downsample"):
                h = level_mod.downsample(h)
        return self.conv_out(h, pre_norm=self.norm_out)


# ── Shared Transformer Block + Video/Image VAE Decoder Cores ─────────────────


def _make_linear_layer(
    in_features: int,
    out_features: int,
    *,
    has_bias: bool,
    qmeta: QuantLinearMeta | None,
) -> nn.Module:
    if qmeta is not None:
        return Int8ConvRotLinear(
            in_features,
            out_features,
            bias=has_bias,
            convrot=qmeta.convrot,
            convrot_groupsize=qmeta.convrot_groupsize,
        )
    return nn.Linear(in_features, out_features, bias=has_bias)


class _H3AttentionModule(nn.Module):
    def __init__(
        self,
        heads: int,
        dim_head: int,
        *,
        qkv_meta: QuantLinearMeta | None,
        out_meta: QuantLinearMeta | None,
        qkv_bias: bool = True,
        out_bias: bool = True,
        eps: float = _DEFAULT_EPS,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.eps = eps
        dim = heads * dim_head
        self.register_buffer("qk_norm_scale", torch.ones(dim_head, dtype=torch.float32), persistent=False)
        self.to_qkv = _make_linear_layer(dim, 3 * dim, has_bias=qkv_bias, qmeta=qkv_meta)
        self.to_out = _make_linear_layer(dim, dim, has_bias=out_bias, qmeta=out_meta)


class _H3FeedForwardModule(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        *,
        w1_meta: QuantLinearMeta | None,
        w2_meta: QuantLinearMeta | None,
        w1_bias: bool = True,
        w2_bias: bool = True,
    ) -> None:
        super().__init__()
        self.w1 = _make_linear_layer(dim, 2 * ffn_dim, has_bias=w1_bias, qmeta=w1_meta)
        self.w2 = _make_linear_layer(ffn_dim, dim, has_bias=w2_bias, qmeta=w2_meta)


class _AffineRmsNorm(nn.Module):
    """Per-token affine rms_norm using ``F.rms_norm``."""

    def __init__(self, dim: int, eps: float = _DEFAULT_EPS) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            x,
            (self.dim,),
            weight=self.weight.to(device=x.device, dtype=x.dtype),
            eps=self.eps,
        )


class _H3DecoderBlock(nn.Module):
    def __init__(
        self,
        heads: int,
        dim_head: int,
        ffn_dim: int,
        *,
        layer_metas: Mapping[str, QuantLinearMeta | None],
        layer_biases: Mapping[str, bool],
        eps: float = _DEFAULT_EPS,
    ) -> None:
        super().__init__()
        dim = heads * dim_head
        self.norm1 = _AffineRmsNorm(dim, eps=eps)
        self.attn = _H3AttentionModule(
            heads=heads,
            dim_head=dim_head,
            qkv_meta=layer_metas.get("attn.to_qkv"),
            out_meta=layer_metas.get("attn.to_out"),
            qkv_bias=layer_biases.get("attn.to_qkv", True),
            out_bias=layer_biases.get("attn.to_out", True),
            eps=eps,
        )
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = _AffineRmsNorm(dim, eps=eps)
        self.ff = _H3FeedForwardModule(
            dim=dim,
            ffn_dim=ffn_dim,
            w1_meta=layer_metas.get("ff.w1"),
            w2_meta=layer_metas.get("ff.w2"),
            w1_bias=layer_biases.get("ff.w1", True),
            w2_bias=layer_biases.get("ff.w2", True),
        )
        self.scale2 = nn.Parameter(torch.ones(dim))


def _create_token_ids(
    patch_dims: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords_list = []
    for dim_size in patch_dims:
        coords = torch.arange(0.5, float(dim_size), dtype=dtype, device=device)
        coords = (coords / float(dim_size)) * 2.0 - 1.0
        coords_list.append(coords)
    grid = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
    return grid.flatten(0, len(patch_dims) - 1).unsqueeze(0)


def _blend_along_dim(a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
    """Linear overlap feathering along ``dim`` (caller guarantees ``blend_extent > 0``)."""
    extent = min(a.shape[dim], b.shape[dim], blend_extent)
    if extent <= 0:
        return b
    positions = torch.arange(extent, device=b.device, dtype=b.dtype)
    weight_a = 1.0 - positions / float(extent)
    weight_b = positions / float(extent)

    shape = [1] * a.ndim
    shape[dim] = extent
    weight_a = weight_a.view(shape)
    weight_b = weight_b.view(shape)

    slice_a: list[slice] = [slice(None)] * a.ndim
    slice_a[dim] = slice(-extent, None)
    slice_b: list[slice] = [slice(None)] * b.ndim
    slice_b[dim] = slice(0, extent)

    blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b
    if extent < b.shape[dim]:
        slice_b_rest: list[slice] = [slice(None)] * b.ndim
        slice_b_rest[dim] = slice(extent, None)
        return torch.cat((blended, b[tuple(slice_b_rest)]), dim=dim)
    return blended


def _stitch_2d_tiles(
    decoded_grid: Sequence[Sequence[torch.Tensor]],
    y_idx: Sequence[int],
    y_len: Sequence[int],
    y_overlap: Sequence[int],
    x_idx: Sequence[int],
    x_len: Sequence[int],
    x_overlap: Sequence[int],
    height: int,
    width: int,
) -> torch.Tensor:
    """Stitch a 2D grid of decoded tiles onto a canvas; safely handles ``overlap == 0``."""
    canvas: torch.Tensor | None = None
    strip: torch.Tensor | None = None
    out_y = 0
    num_rows = len(y_idx)
    num_cols = len(x_idx)

    for i in range(num_rows):
        new_strip: torch.Tensor | None = None
        left_tail: torch.Tensor | None = None
        out_x = 0
        row_h = 0
        for j in range(num_cols):
            tile = decoded_grid[i][j]
            if i > 0:
                ov_up = y_overlap[i - 1]
                if ov_up > 0 and strip is not None:
                    tile = _blend_along_dim(
                        strip[..., :, x_idx[j] : x_idx[j] + x_len[j]],
                        tile,
                        ov_up,
                        dim=-2,
                    )
            if j > 0:
                ov_left = x_overlap[j - 1]
                if ov_left > 0 and left_tail is not None:
                    tile = _blend_along_dim(left_tail, tile, ov_left, dim=-1)

            if j < num_cols - 1:
                ov_right = x_overlap[j]
                if ov_right > 0:
                    left_tail = tile[..., :, -ov_right:].clone()
                    tile = tile[..., :, :-ov_right]
                else:
                    left_tail = None
            else:
                left_tail = None

            if canvas is None:
                canvas = torch.empty(
                    (*tile.shape[:-2], height, width),
                    dtype=tile.dtype,
                    device=tile.device,
                )

            if i < num_rows - 1:
                ov_down = y_overlap[i]
                if ov_down > 0:
                    if new_strip is None:
                        new_strip = torch.empty(
                            (*tile.shape[:-2], ov_down, width),
                            dtype=tile.dtype,
                            device=tile.device,
                        )
                    new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -ov_down:, :]
                    tile = tile[..., :-ov_down, :]

            canvas[..., out_y : out_y + tile.shape[-2], out_x : out_x + tile.shape[-1]].copy_(tile)
            row_h = tile.shape[-2]
            out_x += tile.shape[-1]
        strip = new_strip
        out_y += row_h

    assert canvas is not None
    return canvas


def resolve_vae_compute_dtype(
    dtype: torch.dtype | str | None,
    device: torch.device | str,
) -> torch.dtype:
    """Resolve target VAE dtype for ``device`` (``auto`` -> fp16 on CUDA, fp32 on CPU).

    Explicit ``fp16``/``torch.float16`` on CPU is permitted at load time to support
    the standard ``from_pretrained(..., torch_dtype=torch.float16).to("cuda")``
    idiom; execution on CPU in ``float16`` is rejected fail-closed at runtime.
    """
    dev = torch.device(device)
    if dtype is None or (isinstance(dtype, str) and dtype.strip().lower() == "auto"):
        return torch.float16 if dev.type == "cuda" else torch.float32

    if isinstance(dtype, str):
        key = dtype.strip().lower()
        mapping = {
            "fp16": torch.float16,
            "float16": torch.float16,
            "half": torch.float16,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp32": torch.float32,
            "float32": torch.float32,
            "float": torch.float32,
        }
        resolved = mapping.get(key)
        if resolved is None:
            raise ValueError(
                f"Unsupported dtype {dtype!r}; expected 'auto', 'fp16', 'bf16', or 'fp32'"
            )
    elif isinstance(dtype, torch.dtype):
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"Unsupported torch_dtype {dtype!r}; expected float16, bfloat16, or float32")
        resolved = dtype
    else:
        raise ValueError(f"Unsupported dtype specification {dtype!r}")

    return resolved


class _H3DecoderCore(nn.Module):
    """Unified lightweight (shifted-window + global) and standard full-attention VAE decoder backbone."""

    def __init__(
        self,
        info: H3VAECheckpointInfo,
        *,
        has_x_emb_bias: bool = True,
        has_norm_out_bias: bool = True,
        has_proj_out_bias: bool = True,
        block_biases: Sequence[Mapping[str, bool]] | None = None,
        eps: float = _DEFAULT_EPS,
    ) -> None:
        super().__init__()
        self.arch = info.arch
        self.num_layers = info.num_layers
        self.dim = info.dim
        self.ffn_dim = info.ffn_dim
        self.heads = info.heads
        self.dim_head = info.dim_head
        self.rot_dim = info.rot_dim
        self.rope_theta = info.rope_theta
        self.patch_size = info.vae_ratio
        self.patch_size_t = info.vae_ratio_t
        self.out_channels = info.out_channels
        self.register_count = info.register_count
        self.globals_per_block = info.register_count + 1
        self.time_block = 1 if info.vae_ratio_t == 1 else _DEFAULT_SOL_TIME_BLOCK
        self.window_size = _DEFAULT_SOL_WINDOW
        self.time_shift = _DEFAULT_SOL_TIME_SHIFT
        self.space_shift = _DEFAULT_SOL_SPACE_SHIFT
        self.token_drop = 0 if info.vae_ratio_t == 1 else info.token_drop
        self.eps = eps
        self._proj_out_keep_fp32: bool = False

        self.x_embedder = nn.Linear(info.latent_channels, info.dim, bias=has_x_emb_bias)
        if info.register_count > 0:
            self.register_tokens: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, info.register_count, info.dim)
            )
        else:
            self.register_parameter("register_tokens", None)

        blocks_list: list[nn.Module] = []
        for i in range(info.num_layers):
            b_prefix = f"{info.block_prefix}{i}."
            metas = {s: info.layer_quant.get(f"{b_prefix}{s}") for s in _BLOCK_LINEAR_SUFFIXES}
            biases = (
                block_biases[i]
                if block_biases is not None
                else {s: True for s in _BLOCK_LINEAR_SUFFIXES}
            )
            blocks_list.append(
                _H3DecoderBlock(
                    heads=info.heads,
                    dim_head=info.dim_head,
                    ffn_dim=info.ffn_dim,
                    layer_metas=metas,
                    layer_biases=biases,
                    eps=eps,
                )
            )
        self.blocks = nn.ModuleList(blocks_list)
        self.norm_out = nn.LayerNorm(info.dim, eps=eps, elementwise_affine=True)
        if not has_norm_out_bias:
            self.norm_out.bias = None  # type: ignore[assignment]
        out_proj_dim = info.out_channels * info.vae_ratio_t * info.vae_ratio * info.vae_ratio
        self.proj_out = nn.Linear(info.dim, out_proj_dim, bias=has_proj_out_bias)
        self._sol_geom_cache: OrderedDict[
            tuple[int, int, int, int, str],
            tuple[
                ShiftedWindow3DPlan,
                tuple[list[tuple[int, int, int, torch.Tensor, torch.Tensor]], ...],
                list[tuple[int, int, int, torch.Tensor, torch.Tensor]],
            ],
        ] = OrderedDict()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> _H3DecoderCore:
        probe_f32 = fn(torch.empty(0, dtype=torch.float32, device=self.x_embedder.weight.device))
        probe_f16 = fn(torch.empty(0, dtype=torch.float16, device=self.x_embedder.weight.device))
        target_device = probe_f32.device
        dtype_cast = probe_f32.dtype == probe_f16.dtype
        target_dtype = probe_f32.dtype if dtype_cast else None

        if target_dtype == torch.float16 and self.proj_out.weight.numel() > 0:
            max_abs = float(self.proj_out.weight.detach().float().abs().max().item())
            if self.arch in _IMAGE_VAE_ARCHES or max_abs > _DEFAULT_PROJ_OUT_FP16_MAX:
                self._proj_out_keep_fp32 = True

        if recurse:
            for name, module in self.named_children():
                if name == "proj_out" and self._proj_out_keep_fp32 and target_dtype == torch.float16:
                    module._apply(lambda t: t.to(device=target_device, dtype=torch.float32))
                else:
                    module._apply(fn)

        if self.register_tokens is not None:
            with torch.no_grad():
                rt_new = fn(self.register_tokens.detach())
            self.register_tokens = nn.Parameter(
                rt_new.detach(), requires_grad=self.register_tokens.requires_grad
            )

        self._sol_geom_cache.clear()
        return self

    def _get_sol_plan_on_device(
        self,
        t_len: int,
        h_len: int,
        w_len: int,
        t_global_offset: int,
        device: torch.device,
    ) -> tuple[
        ShiftedWindow3DPlan,
        tuple[list[tuple[int, int, int, torch.Tensor, torch.Tensor]], ...],
        list[tuple[int, int, int, torch.Tensor, torch.Tensor]],
    ]:
        cache_key = (t_len, h_len, w_len, t_global_offset, str(device))
        cached = self._sol_geom_cache.get(cache_key)
        if cached is not None:
            self._sol_geom_cache.move_to_end(cache_key)
            return cached

        plan = build_shifted_window_3d_plan(
            t_len,
            h_len,
            w_len,
            t_global_offset=t_global_offset,
            time_block=self.time_block,
            window_h=self.window_size,
            window_w=self.window_size,
            time_shift=self.time_shift,
            space_shift=self.space_shift,
            globals_per_block=self.globals_per_block,
            patch_t=self.patch_size_t,
            drop_first_frame_patches=self.token_drop,
        )

        local_dev: list[list[tuple[int, int, int, torch.Tensor, torch.Tensor]]] = []
        for parity in (0, 1):
            plist = [
                (
                    bk.query_length,
                    bk.key_length,
                    bk.sequences,
                    torch.tensor(bk.q_rows, device=device, dtype=torch.long),
                    torch.tensor(bk.k_rows, device=device, dtype=torch.long),
                )
                for bk in plan.local_buckets[parity]
            ]
            local_dev.append(plist)
        global_dev = [
            (
                bk.query_length,
                bk.key_length,
                bk.sequences,
                torch.tensor(bk.q_rows, device=device, dtype=torch.long),
                torch.tensor(bk.k_rows, device=device, dtype=torch.long),
            )
            for bk in plan.global_buckets
        ]
        result = (plan, (local_dev[0], local_dev[1]), global_dev)
        self._sol_geom_cache[cache_key] = result
        while len(self._sol_geom_cache) > _GEOM_CACHE_MAX_ENTRIES:
            self._sol_geom_cache.popitem(last=False)
        return result

    def _run_norm_and_proj_out(self, h: torch.Tensor) -> torch.Tensor:
        out_dt = h.dtype
        h_norm = F.layer_norm(
            h.float(),
            (self.dim,),
            weight=self.norm_out.weight.to(device=h.device, dtype=torch.float32),
            bias=(
                None
                if self.norm_out.bias is None
                else self.norm_out.bias.to(device=h.device, dtype=torch.float32)
            ),
            eps=self.norm_out.eps,
        )
        if self._proj_out_keep_fp32:
            w_p = self.proj_out.weight.to(device=h.device, dtype=torch.float32)
            b_p = None if self.proj_out.bias is None else self.proj_out.bias.to(device=h.device, dtype=torch.float32)
            return F.linear(h_norm, w_p, b_p).to(dtype=out_dt)
        w_dt = self.proj_out.weight.dtype
        w_p = self.proj_out.weight.to(device=h.device)
        b_p = None if self.proj_out.bias is None else self.proj_out.bias.to(device=h.device, dtype=w_dt)
        return F.linear(h_norm.to(dtype=w_dt), w_p, b_p).to(dtype=out_dt)

    def _unpatchify(self, tokens: torch.Tensor, t_len: int, h_len: int, w_len: int) -> torch.Tensor:
        b = tokens.shape[0]
        out = tokens.view(
            b,
            t_len,
            h_len,
            w_len,
            self.out_channels,
            self.patch_size_t,
            self.patch_size,
            self.patch_size,
        )
        out = out.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return out.reshape(
            b,
            self.out_channels,
            t_len * self.patch_size_t,
            h_len * self.patch_size,
            w_len * self.patch_size,
        )

    def forward_sol(
        self,
        z_sub: torch.Tensor,
        *,
        t_global_offset: int,
        attention_mode: str,
        budget_bytes: int,
        ffn_chunk_rows_override: int | None = None,
        emit_t_len: int | None = None,
    ) -> torch.Tensor:
        """Execute lightweight shifted-window + global transformer forward on latent subclip."""
        b, _, t_len, h_len, w_len = z_sub.shape
        device = z_sub.device
        compute_dt = self.x_embedder.weight.dtype

        z_flat = z_sub.flatten(2).transpose(1, 2).to(dtype=compute_dt)
        h_pix = self.x_embedder(z_flat)  # [B, N, D]
        plan, local_dev, global_dev = self._get_sol_plan_on_device(
            t_len, h_len, w_len, t_global_offset, device
        )

        # Build per-block global tokens: [register_tokens..., zero_token] repeated num_blocks times
        zero_row = torch.zeros((b, 1, self.dim), device=device, dtype=compute_dt)
        if self.register_tokens is not None and self.register_count > 0:
            reg = self.register_tokens.to(device=device, dtype=compute_dt).expand(b, -1, -1)
            one_block_glob = torch.cat((reg, zero_row), dim=1)
        else:
            one_block_glob = zero_row
        h_glob = one_block_glob.repeat(1, plan.num_blocks, 1)  # [B, nb * gpb, D]
        x = torch.cat((h_pix, h_glob), dim=1)  # [B, rows, D]
        del h_pix, h_glob

        freqs = (
            build_periodic_3d_rope_for_grid(
                t_len,
                h_len,
                w_len,
                time_block=self.time_block,
                window_h=self.window_size,
                window_w=self.window_size,
                time_shift=self.time_shift,
                space_shift=self.space_shift,
                rot_dim=self.rot_dim,
                theta=self.rope_theta,
                parity=0,
                t_global_offset=t_global_offset,
                num_globals=plan.globals,
                device=device,
                dtype=compute_dt,
            ),
            build_periodic_3d_rope_for_grid(
                t_len,
                h_len,
                w_len,
                time_block=self.time_block,
                window_h=self.window_size,
                window_w=self.window_size,
                time_shift=self.time_shift,
                space_shift=self.space_shift,
                rot_dim=self.rot_dim,
                theta=self.rope_theta,
                parity=1,
                t_global_offset=t_global_offset,
                num_globals=plan.globals,
                device=device,
                dtype=compute_dt,
            ),
        )

        chunk_rows = (
            max(1, min(plan.rows, int(ffn_chunk_rows_override)))
            if ffn_chunk_rows_override is not None
            else plan_ffn_chunk_rows(
                budget_bytes,
                plan.rows,
                self.dim,
                self.ffn_dim,
                x.element_size(),
            )
        )

        inplace_rope = not torch.is_grad_enabled()
        for layer_idx, blk in enumerate(self.blocks):
            parity = layer_idx & 1
            qkv = linear_with_fused_act(
                blk.attn.to_qkv,
                x,
                input_act="rms_norm",
                input_act_weight=blk.norm1.weight,
                input_act_eps=blk.norm1.eps,
                out_dtype=x.dtype,
            )
            qkv = qkv.view(b, plan.rows, self.heads, 3 * self.dim_head)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q, k = fused_rms_rope_split_half(
                q,
                k,
                freqs[parity],
                blk.attn.qk_norm_scale,
                epsilon=self.eps,
                rot_dim=self.rot_dim,
                inplace=inplace_rope,
            )

            attn_out = torch.empty((b, plan.rows, self.dim), device=device, dtype=x.dtype)
            use_int8_local = attention_mode == "auto" and isinstance(blk.attn.to_qkv, Int8ConvRotLinear)

            for sq, sk, seqs, q_idx, k_idx in local_dev[parity]:
                qb = q.index_select(1, q_idx).view(b * seqs, sq, self.heads, self.dim_head).transpose(1, 2)
                kb = k.index_select(1, k_idx).view(b * seqs, sk, self.heads, self.dim_head).transpose(1, 2)
                vb = v.index_select(1, k_idx).view(b * seqs, sk, self.heads, self.dim_head).transpose(1, 2)
                ob = fused_int8_attention(qb, kb, vb, use_int8=use_int8_local)
                ob = ob.transpose(1, 2).reshape(b, seqs * sq, self.dim)
                attn_out.index_copy_(1, q_idx, ob)

            # Global buckets ALWAYS use exact FP16/BF16/FP32 SDPA (never INT8 attention)
            for sq, sk, seqs, q_idx, k_idx in global_dev:
                qb = q.index_select(1, q_idx).view(b * seqs, sq, self.heads, self.dim_head).transpose(1, 2)
                kb = k.index_select(1, k_idx).view(b * seqs, sk, self.heads, self.dim_head).transpose(1, 2)
                vb = v.index_select(1, k_idx).view(b * seqs, sk, self.heads, self.dim_head).transpose(1, 2)
                ob = fused_int8_attention(qb, kb, vb, use_int8=False)
                ob = ob.transpose(1, 2).reshape(b, seqs * sq, self.dim)
                attn_out.index_copy_(1, q_idx, ob)

            del qkv, q, k, v

            for r0 in range(0, plan.rows, chunk_rows):
                r1 = min(r0 + chunk_rows, plan.rows)
                x_sub = x[:, r0:r1, :]
                a_sub = attn_out[:, r0:r1, :]
                x_sub = linear_with_fused_act(
                    blk.attn.to_out,
                    a_sub,
                    residual=x_sub,
                    residual_scale=blk.scale1,
                    out_dtype=x.dtype,
                )
                h_sub = linear_with_fused_act(
                    blk.ff.w1,
                    x_sub,
                    input_act="rms_norm",
                    input_act_weight=blk.norm2.weight,
                    input_act_eps=blk.norm2.eps,
                    out_dtype=x.dtype,
                )
                x_sub = linear_with_fused_act(
                    blk.ff.w2,
                    h_sub,
                    input_act="swiglu",
                    residual=x_sub,
                    residual_scale=blk.scale2,
                    out_dtype=x.dtype,
                )
                x[:, r0:r1, :] = x_sub
            del attn_out

        # Output tail on pixel tokens only, streaming per temporal slice
        pix_tokens = x[:, : plan.pixels, :]
        hw = h_len * w_len
        out_chunks: list[torch.Tensor] = []
        t_emit = t_len if emit_t_len is None else min(t_len, max(1, emit_t_len))
        for tt in range(t_emit):
            tg = t_global_offset + tt
            tok_t = pix_tokens[:, tt * hw : (tt + 1) * hw, :]
            proj_t = self._run_norm_and_proj_out(tok_t)
            vid_t = self._unpatchify(proj_t, 1, h_len, w_len)
            if (tg % self.time_block) == 0:
                vid_t = vid_t[:, :, self.token_drop :, :, :]
            out_chunks.append(vid_t)
        return torch.cat(out_chunks, dim=2)

    def forward_vit3d(
        self,
        z_clip: torch.Tensor,
        *,
        attention_mode: str,
    ) -> torch.Tensor:
        """Execute full-attention decoder forward on a single tile/clip batch."""
        b, _, t_len, h_len, w_len = z_clip.shape
        if self.arch in _IMAGE_VAE_ARCHES and t_len != 1:
            raise ValueError(f"{self.arch} decoder requires T=1, got T={t_len}")
        device = z_clip.device
        compute_dt = self.x_embedder.weight.dtype

        h = self.x_embedder(z_clip.flatten(2).transpose(1, 2).to(dtype=compute_dt))
        num_patches = h.shape[1]
        num_suffix = self.globals_per_block

        zero_row = torch.zeros((b, 1, self.dim), device=device, dtype=compute_dt)
        if self.register_tokens is not None and self.register_count > 0:
            reg = self.register_tokens.to(device=device, dtype=compute_dt).expand(b, -1, -1)
            h = torch.cat((h, reg, zero_row), dim=1)
        else:
            h = torch.cat((h, zero_row), dim=1)

        if self.arch == "image_2d":
            img_ids = _create_token_ids((h_len, w_len), device, compute_dt).expand(b, -1, -1)
            suffix_ids = torch.zeros((b, num_suffix, 2), device=device, dtype=compute_dt)
            coords = torch.cat((img_ids, suffix_ids), dim=1)
            rotary_pos_emb = build_nd_rope_table(
                coords, rot_dim=self.rot_dim, theta=self.rope_theta, n_dim=2, dtype=compute_dt
            )
        elif self.arch == "ph3_image":
            img_2d = _create_token_ids((h_len, w_len), device, compute_dt)
            t_col = torch.full(
                (1, img_2d.shape[1], 1),
                _PH3_FIXED_T_COORD,
                device=device,
                dtype=compute_dt,
            )
            img_ids = torch.cat((t_col, img_2d), dim=-1).expand(b, -1, -1)
            suffix_ids = torch.zeros((b, num_suffix, 3), device=device, dtype=compute_dt)
            coords = torch.cat((img_ids, suffix_ids), dim=1)
            rotary_pos_emb = build_nd_rope_table(
                coords, rot_dim=self.rot_dim, theta=self.rope_theta, n_dim=3, dtype=compute_dt
            )
        else:
            img_ids = _create_token_ids((t_len, h_len, w_len), device, compute_dt).expand(b, -1, -1)
            suffix_ids = torch.zeros((b, num_suffix, 3), device=device, dtype=compute_dt)
            coords = torch.cat((img_ids, suffix_ids), dim=1)
            rotary_pos_emb = build_nd_rope_table(
                coords, rot_dim=self.rot_dim, theta=self.rope_theta, n_dim=3, dtype=compute_dt
            )

        seq_len = h.shape[1]
        inplace_rope = not torch.is_grad_enabled()
        for blk in self.blocks:
            qkv = linear_with_fused_act(
                blk.attn.to_qkv,
                h,
                input_act="rms_norm",
                input_act_weight=blk.norm1.weight,
                input_act_eps=blk.norm1.eps,
                out_dtype=h.dtype,
            )
            qkv = qkv.view(b, seq_len, self.heads, 3 * self.dim_head)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q, k = fused_rms_rope_split_half(
                q,
                k,
                rotary_pos_emb,
                blk.attn.qk_norm_scale,
                epsilon=self.eps,
                rot_dim=self.rot_dim,
                inplace=inplace_rope,
            )
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            use_int8_attn = attention_mode == "auto" and isinstance(blk.attn.to_qkv, Int8ConvRotLinear)
            out = fused_int8_attention(q, k, v, use_int8=use_int8_attn)
            out = out.transpose(1, 2).reshape(b, seq_len, self.dim)
            del qkv, q, k, v

            h = linear_with_fused_act(
                blk.attn.to_out,
                out,
                residual=h,
                residual_scale=blk.scale1,
                out_dtype=h.dtype,
            )
            ff_h = linear_with_fused_act(
                blk.ff.w1,
                h,
                input_act="rms_norm",
                input_act_weight=blk.norm2.weight,
                input_act_eps=blk.norm2.eps,
                out_dtype=h.dtype,
            )
            h = linear_with_fused_act(
                blk.ff.w2,
                ff_h,
                input_act="swiglu",
                residual=h,
                residual_scale=blk.scale2,
                out_dtype=h.dtype,
            )

        proj = self._run_norm_and_proj_out(h[:, :num_patches, :])
        return self._unpatchify(proj, t_len, h_len, w_len)


def resolve_vae_backend(backend: str = "auto") -> str:
    """Resolve VAE backend ('auto', 'native', or 'python'), with ``QF_VAE_BACKEND`` env override."""
    if not isinstance(backend, str):
        raise ValueError(f"Unsupported VAE backend {backend!r}; expected 'auto', 'native', or 'python'")
    arg_mode = backend.strip().lower()
    if not arg_mode or arg_mode not in _VALID_VAE_BACKENDS:
        raise ValueError(f"Unsupported VAE backend {backend!r}; expected 'auto', 'native', or 'python'")

    raw_env = os.environ.get(_ENV_VAE_BACKEND)
    if raw_env is not None:
        env_mode = raw_env.strip().lower()
        if env_mode:
            if env_mode not in _VALID_VAE_BACKENDS:
                raise ValueError(
                    f"Unsupported {_ENV_VAE_BACKEND}={raw_env!r}; expected 'auto', 'native', or 'python'"
                )
            return env_mode
    return arg_mode


def _require_qf_vae_dtype(dtype: torch.dtype, *, role: str) -> int:
    qf_dt = _TORCH_TO_QF_VAE_DTYPE.get(dtype)
    if qf_dt is None:
        raise ValueError(
            f"Unsupported native VAE {role} dtype {dtype!r}; expected float32, float16, or bfloat16"
        )
    return qf_dt


def _validate_uint64_bytes(bytes_requested: int, *, caller: str = "unload_vram") -> int:
    if isinstance(bytes_requested, bool):
        raise ValueError(f"{caller} bytes_requested must fit uint64, not bool")
    req = operator.index(bytes_requested)
    if not 0 <= req <= QF_UINT64_MAX:
        raise ValueError(f"{caller} bytes_requested must fit uint64 [0, 2^64-1]")
    return req


def _is_physical_cuda_device(dev: torch.device) -> bool:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    if dev.index is None:
        return torch.cuda.device_count() > 0
    return 0 <= int(dev.index) < torch.cuda.device_count()


def _resolve_vae_producer_stream(tensor: torch.Tensor) -> int:
    if not tensor.is_cuda or not torch.cuda.is_available():
        return 0
    try:
        raw = int(getattr(torch.cuda.current_stream(tensor.device), "cuda_stream", 0) or 0)
        return raw if raw != 0 else _CUDA_STREAM_LEGACY
    except Exception:
        return 0


def _resolve_latents_stats(
    info: H3VAECheckpointInfo,
    latents_mean: Sequence[float] | None,
    latents_std: Sequence[float] | None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lm_vals = (
        tuple(float(v) for v in latents_mean)
        if latents_mean is not None
        else (
            info.meta_latents_mean
            if info.meta_latents_mean is not None
            else (
                DEFAULT_LATENTS_MEAN
                if info.latent_channels == len(DEFAULT_LATENTS_MEAN)
                else None
            )
        )
    )
    ls_vals = (
        tuple(float(v) for v in latents_std)
        if latents_std is not None
        else (
            info.meta_latents_std
            if info.meta_latents_std is not None
            else (
                DEFAULT_LATENTS_STD
                if info.latent_channels == len(DEFAULT_LATENTS_STD)
                else None
            )
        )
    )
    if lm_vals is None and info.is_sealed:
        lm_vals = (0.0,) * info.latent_channels
    if ls_vals is None and info.is_sealed:
        ls_vals = (1.0,) * info.latent_channels
    if lm_vals is None or ls_vals is None:
        raise ValueError(
            f"Checkpoint has latent_channels={info.latent_channels} without latents_mean/latents_std"
        )
    return lm_vals, ls_vals


def _resolve_vae_vram_budget_mb(vram_budget_bytes: int | None, vram_budget_mb: int) -> int:
    if vram_budget_bytes is not None:
        if type(vram_budget_bytes) is not int or vram_budget_bytes <= 0:
            raise ValueError(f"vram_budget_bytes must be a positive int, got {vram_budget_bytes!r}")
        if vram_budget_mb > 0:
            raise ValueError(
                "Cannot pass both 'vram_budget_bytes' and nonzero 'vram_budget_mb'"
            )
        eff_mb = max(1, int(vram_budget_bytes) >> 20)
        if eff_mb > MAX_VRAM_BUDGET_MB:
            raise ValueError(
                f"vram_budget_bytes ({vram_budget_bytes}) exceeds MAX_VRAM_BUDGET_MB ({MAX_VRAM_BUDGET_MB})"
            )
        return eff_mb
    return int(vram_budget_mb)


def _validate_regular_safetensors_path(path: str | os.PathLike[str]) -> str:
    p = os.fspath(path)
    if not p:
        raise ValueError("Checkpoint path must be a non-empty regular file path")
    try:
        st = os.stat(p)
    except OSError as exc:
        raise ValueError(f"Safetensors path is not an accessible regular file: {p!r} ({exc})") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Safetensors path is not a regular file: {p!r}")
    return p


def _validate_fp32_latents_stats(
    latent_channels: int,
    latents_mean: Sequence[float],
    latents_std: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    lm_t = torch.tensor(latents_mean, dtype=torch.float32)
    ls_t = torch.tensor(latents_std, dtype=torch.float32)
    if tuple(lm_t.shape) != (latent_channels,) or tuple(ls_t.shape) != (latent_channels,):
        raise ValueError("latents_mean and latents_std must be 1D tensors of length latent_channels")
    if not torch.isfinite(lm_t).all() or not torch.isfinite(ls_t).all() or not (ls_t > 0).all():
        raise ValueError("latents_mean must be finite and latents_std must be finite and > 0")
    return lm_t, ls_t


def _make_vae_create_params(
    lib: Any,
    *,
    weights_path: str | os.PathLike[str],
    device_id: int,
    config_dict: Mapping[str, Any] | None,
) -> QFVaeCreateParams:
    if isinstance(device_id, bool):
        raise ValueError("device_id must be a nonnegative int32, not bool")
    dev = operator.index(device_id)
    if not 0 <= dev < (1 << 31):
        raise ValueError("device_id must fit nonnegative int32")
    factory = getattr(lib, "qf_default_vae_create_params", None)
    params = factory() if callable(factory) else None
    if not isinstance(params, QFVaeCreateParams):
        params = QFVaeCreateParams()
    if not params.struct_size:
        params.struct_size = ctypes.sizeof(QFVaeCreateParams)
    wpath_bytes = os.fspath(weights_path).encode("utf-8")
    keep: list[bytes] = [wpath_bytes]
    params.weights_path = keep[0]
    params.device_id = dev
    if config_dict is not None:
        cfg_bytes = json.dumps(dict(config_dict), allow_nan=False, separators=(",", ":")).encode("utf-8")
        keep.append(cfg_bytes)
        params.config_json = keep[-1]
    else:
        params.config_json = None
    params._keep = keep
    return params


def _split_sensitive_create_cfg(
    config_dict: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    """Return a sanitized ``create_cfg`` without plaintext ``api_key``, plus the extracted secret."""
    if not config_dict:
        return {}, None
    safe_cfg = dict(config_dict)
    raw_secret = safe_cfg.pop("api_key", None)
    secret = str(raw_secret) if isinstance(raw_secret, str) and raw_secret else None
    return safe_cfg, secret


def _build_wire_create_cfg(
    safe_cfg: Mapping[str, Any] | None,
    secret_api_key: str | None,
) -> dict[str, Any] | None:
    """Re-inject ``api_key`` transiently for C-API invocation without storing plaintext in ``create_cfg``."""
    out = dict(safe_cfg) if safe_cfg else {}
    if secret_api_key:
        out["api_key"] = secret_api_key
    return out or None


def _redact_secret_text(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "<redacted>")
    return text


def _new_native_encode_params(lib: Any) -> QFVaeEncodeParams:
    bind_optional_vae_encode(lib)
    factory = getattr(lib, "qf_default_vae_encode_params", None)
    params = factory() if callable(factory) else None
    if not isinstance(params, QFVaeEncodeParams):
        params = QFVaeEncodeParams()
    if not params.struct_size:
        params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
    return params


class _NativeVaeHandle:
    """RAII wrapper owning a native ``qf_vae_t`` C-API handle."""

    @classmethod
    def create(
        cls,
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_dict: Mapping[str, Any] | None = None,
    ) -> _NativeVaeHandle:
        if not has_native_vae_api(lib):
            raise UnsupportedError(
                "Loaded QuantFunc engine library does not expose the 11-symbol native VAE C-API"
            )
        bind_optional_vae_encode(lib)
        wpath_str = os.fspath(weights_path)
        safe_cfg, secret_api_key = _split_sensitive_create_cfg(config_dict)
        wire_cfg = _build_wire_create_cfg(safe_cfg, secret_api_key)
        params = _make_vae_create_params(
            lib,
            weights_path=wpath_str,
            device_id=device_id,
            config_dict=wire_cfg,
        )
        sync_native_auth_config(lib, device_id=int(params.device_id))
        _refresh_cache_dir_best_effort(config_json=params.config_json)
        handle = ctypes.c_void_p()
        st = lib.qf_vae_create(ctypes.byref(params), ctypes.byref(handle))
        if st != QF_OK or not handle:
            eff_status = st if st != QF_OK else QF_ERR_INTERNAL
            detail = _redact_secret_text(last_err(lib), secret_api_key)
            raise_for_status(eff_status, context="qf_vae_create", detail=detail)
        return cls(
            lib,
            handle,
            device_id=device_id,
            weights_path=wpath_str,
            create_cfg=safe_cfg,
            _secret_api_key=secret_api_key,
        )

    @staticmethod
    def _estimate_vram_with_params(
        lib: Any,
        params: QFVaeCreateParams,
        *,
        _secret_api_key: str | None = None,
    ) -> ColdNeed:
        fn = getattr(lib, "qf_vae_estimate_vram", None)
        if not callable(fn):
            return ColdNeed(None, "qf_vae_estimate_vram unavailable")
        sync_native_auth_config(lib, device_id=int(params.device_id))
        _refresh_cache_dir_best_effort(config_json=params.config_json)
        est = QFVramEstimate(struct_size=ctypes.sizeof(QFVramEstimate))
        st = fn(ctypes.byref(params), ctypes.byref(est))
        if st == QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
            return ColdNeed(
                int(est.resident_weight_bytes),
                None,
                int(est.min_offload_bytes),
                int(est.working_set_floor_bytes),
                int(est.recommended_offload_mode),
            )
        detail = _redact_secret_text(last_err(lib), _secret_api_key)
        return ColdNeed(None, f"status {st}: {detail}")

    def __init__(
        self,
        lib: Any,
        vae: ctypes.c_void_p | int | None,
        *,
        device_id: int = 0,
        weights_path: str = "",
        create_cfg: Mapping[str, Any] | None = None,
        _secret_api_key: str | None = None,
    ) -> None:
        self.lib = lib
        self.vae = vae
        self.device_id = int(device_id)
        self.weights_path = weights_path
        safe_cfg, extracted_secret = _split_sensitive_create_cfg(create_cfg)
        self.create_cfg = safe_cfg
        self._secret_api_key: str | None = _secret_api_key or extracted_secret
        self._destroy_lock = threading.RLock()
        self._destroying = False
        if self.vae is not None:
            register_live_handle(self)

    def __repr__(self) -> str:
        return (
            f"_NativeVaeHandle(device_id={self.device_id}, "
            f"weights_path={self.weights_path!r}, live={self.vae is not None}, "
            f"create_cfg={self.create_cfg!r})"
        )

    def _require_live(self, op: str) -> ctypes.c_void_p | int:
        if self.vae is None:
            raise RuntimeError(f"QuantFuncMiniMaxH3VideoVAE.{op}: native VAE handle has been closed")
        return self.vae

    def estimate_vram(self) -> ColdNeed:
        params = _make_vae_create_params(
            self.lib,
            weights_path=self.weights_path,
            device_id=self.device_id,
            config_dict=_build_wire_create_cfg(self.create_cfg, self._secret_api_key),
        )
        return self._estimate_vram_with_params(self.lib, params, _secret_api_key=self._secret_api_key)

    def resident_vram_bytes(self) -> int:
        if self.vae is None:
            return 0
        out = ctypes.c_uint64(0)
        st = self.lib.qf_vae_resident_vram_bytes(self.vae, ctypes.byref(out))
        raise_for_status(
            st,
            context="qf_vae_resident_vram_bytes",
            detail=_redact_secret_text(last_err(self.lib), self._secret_api_key),
        )
        return int(out.value)

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        req = _validate_uint64_bytes(bytes_requested)
        if self.vae is None:
            return 0
        freed = ctypes.c_uint64(0)
        st = self.lib.qf_vae_unload_vram(self.vae, req, ctypes.byref(freed))
        raise_for_status(
            st,
            context="qf_vae_unload_vram",
            detail=_redact_secret_text(last_err(self.lib), self._secret_api_key),
        )
        return int(freed.value)

    def new_decode_params(self) -> QFVaeDecodeParams:
        factory = getattr(self.lib, "qf_default_vae_decode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeParams):
            params = QFVaeDecodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def query_output_shape(self, params: QFVaeDecodeParams) -> tuple[tuple[int, int, int, int, int], int]:
        handle = self._require_live("query_output_shape")
        out_dims = (ctypes.c_int32 * 5)()
        out_bytes = ctypes.c_uint64(0)
        st = self.lib.qf_vae_query_output_shape(
            handle,
            ctypes.byref(params),
            out_dims,
            ctypes.byref(out_bytes),
        )
        raise_for_status(
            st,
            context="qf_vae_query_output_shape",
            detail=_redact_secret_text(last_err(self.lib), self._secret_api_key),
        )
        return (
            (int(out_dims[0]), int(out_dims[1]), int(out_dims[2]), int(out_dims[3]), int(out_dims[4])),
            int(out_bytes.value),
        )

    def decode(self, params: QFVaeDecodeParams) -> None:
        handle = self._require_live("decode")
        st = self.lib.qf_vae_decode(handle, ctypes.byref(params))
        raise_for_status(st, context="qf_vae_decode", detail=_redact_secret_text(last_err(self.lib), self._secret_api_key))

    def new_encode_params(self) -> QFVaeEncodeParams:
        return _new_native_encode_params(self.lib)

    def has_encoder(self) -> bool:
        handle = self._require_live("has_encoder")
        bind_optional_vae_encode(self.lib)
        if not has_native_vae_encode_api(self.lib):
            return False
        out = ctypes.c_int32(0)
        st = self.lib.qf_vae_has_encoder(handle, ctypes.byref(out))
        raise_for_status(
            st,
            context="qf_vae_has_encoder",
            detail=_redact_secret_text(last_err(self.lib), self._secret_api_key),
        )
        return bool(out.value)

    def query_encode_output_shape(
        self, params: QFVaeEncodeParams
    ) -> tuple[tuple[int, int, int, int, int], int]:
        handle = self._require_live("query_encode_output_shape")
        bind_optional_vae_encode(self.lib)
        if not has_native_vae_encode_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine does not expose native VAE encode C-API")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        out_dims = (ctypes.c_int32 * 5)()
        out_bytes = ctypes.c_uint64(0)
        st = self.lib.qf_vae_query_encode_output_shape(
            handle,
            ctypes.byref(params),
            out_dims,
            ctypes.byref(out_bytes),
        )
        raise_for_status(
            st,
            context="qf_vae_query_encode_output_shape",
            detail=_redact_secret_text(last_err(self.lib), self._secret_api_key),
        )
        return (
            (int(out_dims[0]), int(out_dims[1]), int(out_dims[2]), int(out_dims[3]), int(out_dims[4])),
            int(out_bytes.value),
        )

    def encode(self, params: QFVaeEncodeParams) -> None:
        handle = self._require_live("encode")
        bind_optional_vae_encode(self.lib)
        if not has_native_vae_encode_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine does not expose native VAE encode C-API")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        st = self.lib.qf_vae_encode(handle, ctypes.byref(params))
        raise_for_status(
            st,
            context="qf_vae_encode",
            detail=_redact_secret_text(last_err(self.lib), self._secret_api_key),
        )

    def _destroy_unlocked(self) -> None:
        vae = getattr(self, "vae", None)
        self.vae = None
        if vae is not None:
            destroy_fn = getattr(getattr(self, "lib", None), "qf_vae_destroy", None)
            if callable(destroy_fn):
                try:
                    destroy_fn(vae)
                except Exception:
                    pass

    def _retire_handle(self, *, nonblocking: bool, suppress_errors: bool) -> None:
        destroyed = False
        _enter_destroy_scope()
        try:
            lock = getattr(self, "_destroy_lock", None)
            acquired = False
            if lock is not None:
                acquired = lock.acquire(blocking=False) if nonblocking else lock.acquire()
                if not acquired:
                    return
            try:
                if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
                    return
                self._destroying = True
                destroyed = True
                try:
                    self._destroy_unlocked()
                except Exception:  # noqa: BLE001
                    if not suppress_errors:
                        raise
                finally:
                    self._destroying = False
            finally:
                if acquired and lock is not None:
                    lock.release()
        finally:
            if destroyed:
                discard_live_handle(self)
            pending_flush = _exit_destroy_scope()
            if pending_flush:
                _queue_or_flush_discards(pending_flush)

    def destroy(self) -> None:
        self._retire_handle(nonblocking=False, suppress_errors=False)

    def _destroy_for_shutdown(self) -> None:
        self._retire_handle(nonblocking=False, suppress_errors=True)

    def __del__(self, _sys: Any = sys) -> None:
        try:
            if _sys is None or getattr(_sys, "is_finalizing", lambda: True)():
                return
            if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
                return
            self._retire_handle(nonblocking=True, suppress_errors=True)
        except Exception:
            pass


class _LazyNativeVaeHandle:
    """Lazy proxy deferring ``qf_vae_create`` until first decode/ensure without retaining global strong refs."""

    def __init__(
        self,
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_dict: Mapping[str, Any] | None = None,
        real_handle: _NativeVaeHandle | None = None,
    ) -> None:
        if isinstance(device_id, bool):
            raise ValueError("device_id must be a nonnegative int32, not bool")
        dev = operator.index(device_id)
        if not 0 <= dev < (1 << 31):
            raise ValueError("device_id must fit nonnegative int32")
        self.lib = lib
        self.weights_path = os.fspath(weights_path)
        self.device_id = int(dev)
        safe_cfg, secret_api_key = _split_sensitive_create_cfg(config_dict)
        self.create_cfg = safe_cfg
        self._secret_api_key: str | None = (
            secret_api_key
            if secret_api_key is not None
            else (real_handle._secret_api_key if real_handle is not None else None)
        )
        self._real: _NativeVaeHandle | None = real_handle
        self._lock = threading.RLock()
        self._destroyed = False

    def __repr__(self) -> str:
        return (
            f"_LazyNativeVaeHandle(device_id={self.device_id}, "
            f"weights_path={self.weights_path!r}, materialized={self.materialized}, "
            f"create_cfg={self.create_cfg!r})"
        )

    @property
    def materialized(self) -> bool:
        real = self._real
        return (not self._destroyed) and (real is not None) and (real.vae is not None)

    @property
    def vae(self) -> ctypes.c_void_p | int | None:
        real = self._real
        return None if (self._destroyed or real is None) else real.vae

    def _is_closed(self) -> bool:
        real = self._real
        return self._destroyed or (real is not None and real.vae is None)

    def _require_not_closed(self, op: str) -> None:
        if self._is_closed():
            raise RuntimeError(f"QuantFuncMiniMaxH3VideoVAE.{op}: native VAE handle has been closed")

    def _require_live(self, op: str) -> ctypes.c_void_p | int:
        self._require_not_closed(op)
        real = self._real
        if real is None:
            raise RuntimeError(f"QuantFuncMiniMaxH3VideoVAE.{op}: native VAE handle is not materialized")
        return real._require_live(op)

    def ensure(self) -> _NativeVaeHandle:
        real = self._real
        if real is not None:
            if self._destroyed or real.vae is None:
                raise RuntimeError("QuantFuncMiniMaxH3VideoVAE.ensure(): native VAE handle has been closed")
            return real
        with self._lock:
            self._require_not_closed("ensure()")
            if self._real is not None:
                return self._real
            real = _NativeVaeHandle.create(
                self.lib,
                weights_path=self.weights_path,
                device_id=self.device_id,
                config_dict=_build_wire_create_cfg(self.create_cfg, self._secret_api_key),
            )
            self._real = real
            return real

    def migrate_device(self, new_dev_id: int) -> None:
        if isinstance(new_dev_id, bool):
            raise ValueError("device_id must be a nonnegative int32, not bool")
        dev = operator.index(new_dev_id)
        if not 0 <= dev < (1 << 31):
            raise ValueError("device_id must fit nonnegative int32")
        with self._lock:
            self._require_not_closed("to()")
            if dev == self.device_id:
                return
            old_real = self._real
            if old_real is None:
                self.device_id = dev
                return
            lib = old_real.lib
            wpath = old_real.weights_path
            cfg = _build_wire_create_cfg(old_real.create_cfg, old_real._secret_api_key or self._secret_api_key)
            self._real = None
            old_real.destroy()
            new_real = _NativeVaeHandle.create(
                lib,
                weights_path=wpath,
                device_id=dev,
                config_dict=cfg,
            )
            if self._destroyed:
                new_real.destroy()
                raise RuntimeError("QuantFuncMiniMaxH3VideoVAE.to(): native VAE handle has been closed")
            self.device_id = dev
            self._real = new_real

    def estimate_vram(self) -> ColdNeed:
        real = self._real
        if real is not None:
            return real.estimate_vram()
        params = _make_vae_create_params(
            self.lib,
            weights_path=self.weights_path,
            device_id=self.device_id,
            config_dict=_build_wire_create_cfg(self.create_cfg, self._secret_api_key),
        )
        return _NativeVaeHandle._estimate_vram_with_params(
            self.lib,
            params,
            _secret_api_key=self._secret_api_key,
        )

    def resident_vram_bytes(self) -> int:
        if self._destroyed:
            return 0
        real = self._real
        if real is None:
            return 0
        return real.resident_vram_bytes()

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        req = _validate_uint64_bytes(bytes_requested)
        if self._destroyed:
            return 0
        real = self._real
        if real is None:
            return 0
        return real.unload_vram(req)

    def new_decode_params(self) -> QFVaeDecodeParams:
        real = self._real
        if real is not None:
            return real.new_decode_params()
        factory = getattr(self.lib, "qf_default_vae_decode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeParams):
            params = QFVaeDecodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def query_output_shape(self, params: QFVaeDecodeParams) -> tuple[tuple[int, int, int, int, int], int]:
        self._require_live("query_output_shape")
        assert self._real is not None
        return self._real.query_output_shape(params)

    def decode(self, params: QFVaeDecodeParams) -> None:
        self._require_live("decode")
        assert self._real is not None
        self._real.decode(params)

    def new_encode_params(self) -> QFVaeEncodeParams:
        real = self._real
        if real is not None:
            return real.new_encode_params()
        return _new_native_encode_params(self.lib)

    def has_encoder(self) -> bool:
        self._require_live("has_encoder")
        assert self._real is not None
        return self._real.has_encoder()

    def query_encode_output_shape(
        self, params: QFVaeEncodeParams
    ) -> tuple[tuple[int, int, int, int, int], int]:
        self._require_live("query_encode_output_shape")
        assert self._real is not None
        return self._real.query_encode_output_shape(params)

    def encode(self, params: QFVaeEncodeParams) -> None:
        self._require_live("encode")
        assert self._real is not None
        self._real.encode(params)

    def destroy(self) -> None:
        with self._lock:
            self._destroyed = True
            real = self._real
            self._real = None
        if real is not None:
            real.destroy()

    def __del__(self, _sys: Any = sys) -> None:
        try:
            if _sys is None or getattr(_sys, "is_finalizing", lambda: True)():
                return
            real = getattr(self, "_real", None)
            if real is not None:
                real.__del__(_sys=_sys)
        except Exception:
            pass


def _acquire_native_lib_for_vae(dev_id: int, *, require_native: bool) -> Any | None:
    """Resolve and bind the host engine library for native VAE routing."""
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
                raise RuntimeError(
                    "QuantFuncMiniMaxH3VideoVAE: backend='native' requested, but no QuantFunc engine library is installed"
                )
            return None
        return _native_loader.load_lib(device_id=dev_id, auto_install=False, check_updates=False)
    except Exception as exc:
        if require_native:
            raise RuntimeError(f"QuantFuncMiniMaxH3VideoVAE: failed to load native engine: {exc}") from exc
        _logger.info("QuantFuncMiniMaxH3VideoVAE native engine load unavailable, falling back to Python: %s", exc)
        return None


def _try_load_native_vae_handle(
    info: H3VAECheckpointInfo,
    ckpt_path: Path,
    target_device: torch.device,
    compute_dtype: torch.dtype,
    *,
    dtype_arg: torch.dtype | str | None,
    attention_mode: str,
    eff_backend: str,
    vram_budget_bytes: int | None,
    latents_mean: Sequence[float],
    latents_std: Sequence[float],
    pinned_memory: bool = False,
    offload_mode: str = "auto",
    vram_budget_mb: int = 0,
    lazy: bool = True,
    parallel_cfg: ParallelConfig | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    api_key: str | None = None,
    server_url: str | None = None,
    license_path: str | os.PathLike[str] | None = None,
) -> _LazyNativeVaeHandle | None:
    if eff_backend == "python":
        if info.requires_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: sealed or 4-bit checkpoints require native CUDA execution; "
                "backend='python' is not supported."
            )
        return None
    require_native = (eff_backend == "native") or info.requires_native

    if target_device.type != "cuda":
        if info.requires_native:
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE: sealed or 4-bit checkpoints require a CUDA device, got {target_device}"
            )
        if require_native:
            raise RuntimeError(
                f"QuantFuncMiniMaxH3VideoVAE: backend='native' requires a CUDA device, got {target_device}"
            )
        return None
    if attention_mode == "sdpa":
        if info.requires_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: sealed or 4-bit checkpoints require native attention_mode='auto'"
            )
        if require_native:
            raise RuntimeError(
                "QuantFuncMiniMaxH3VideoVAE: backend='native' does not support attention_mode='sdpa'"
            )
        return None

    dev_id = (
        int(target_device.index)
        if target_device.index is not None
        else (
            int(parallel_cfg.primary_device)
            if (parallel_cfg is not None and parallel_cfg.devices)
            else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
        )
    )
    lib = _acquire_native_lib_for_vae(dev_id, require_native=require_native)
    if lib is None:
        if info.requires_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: sealed or 4-bit checkpoints require an installed QuantFunc native engine"
            )
        return None

    if not has_native_vae_api(lib):
        if info.requires_native:
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: sealed or 4-bit checkpoints require qf_vae_* C-API symbols "
                "(Engine >= 0.0.28); run `quantfunc update`."
            )
        if require_native:
            raise RuntimeError(
                "QuantFuncMiniMaxH3VideoVAE: backend='native' requested, but loaded engine library lacks qf_vae_* C-API symbols"
            )
        _logger.info("QuantFuncMiniMaxH3VideoVAE loaded engine lacks qf_vae_* symbols, falling back to Python")
        return None

    if info.requires_native:
        is_real_or_versioned_lib = (
            isinstance(lib, ctypes.CDLL)
            or callable(getattr(lib, "qf_version", None))
            or getattr(lib, "_qf_engine_version", None) is not None
            or getattr(lib, "_qf_marker_version", None) is not None
        )
        if is_real_or_versioned_lib:
            eff_ver = resolve_effective_engine_version(lib)
            if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V028_FEATURES:
                ver_desc = describe_engine_version(lib, eff_ver)
                min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V028_FEATURES)
                raise UnsupportedError(
                    f"QuantFuncMiniMaxH3VideoVAE: sealed or 4-bit checkpoints require QuantFunc Engine >= {min_str}, "
                    f"found {ver_desc}; run `quantfunc update`."
                )

    bind_optional_vae_encode(lib)

    if isinstance(dtype_arg, str) and dtype_arg.strip().lower() == "auto":
        cfg_compute_dtype = "auto"
    elif dtype_arg is None:
        cfg_compute_dtype = "auto"
    elif compute_dtype == torch.bfloat16:
        cfg_compute_dtype = "bf16"
    elif compute_dtype == torch.float16:
        cfg_compute_dtype = "fp16"
    else:
        cfg_compute_dtype = "auto"

    pinned_memory, offload_mode, vram_budget_mb = validate_runtime_memory_options(
        pinned_memory=pinned_memory,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
    )
    eff_budget_mb = _resolve_vae_vram_budget_mb(vram_budget_bytes, vram_budget_mb)
    create_cfg: dict[str, Any] = {
        "vae_arch": "auto" if info.is_sealed else _ARCH_TO_NATIVE_VAE_ARCH[info.arch],
        "compute_dtype": cfg_compute_dtype,
        "attention_mode": "auto",
        "offload_mode": offload_mode,
        "pinned_memory": pinned_memory,
        "vram_budget_mb": eff_budget_mb,
        "temporal_mode": "sol_aligned",
        "pixel_mean": list(IMAGENET_MEAN),
        "pixel_std": list(IMAGENET_STD),
    }
    if not info.is_sealed:
        create_cfg["latents_mean"] = [float(v) for v in latents_mean]
        create_cfg["latents_std"] = [float(v) for v in latents_std]

    has_explicit_auth = any(v is not None for v in (api_key, server_url, cache_dir, license_path))
    needs_auth = bool(info.is_sealed or info.is_4bit)
    if needs_auth or has_explicit_auth:
        auth_cfg = resolve_auth(
            api_key=api_key,
            server_url=server_url,
            cache_dir=cache_dir,
            required=False,
        )
        eff_api_key = (
            api_key.strip()
            if isinstance(api_key, str) and api_key.strip()
            else (auth_cfg.api_key if needs_auth and auth_cfg.api_key else None)
        )
        eff_server_url = (
            server_url.strip()
            if isinstance(server_url, str) and server_url.strip()
            else (auth_cfg.server_url if needs_auth and auth_cfg.server_url else None)
        )
        eff_cache_dir = (
            os.fspath(cache_dir).strip()
            if cache_dir is not None and os.fspath(cache_dir).strip()
            else (auth_cfg.cache_dir if needs_auth and auth_cfg.cache_dir else None)
        )
        eff_license_path = (
            os.fspath(license_path).strip()
            if license_path is not None and os.fspath(license_path).strip()
            else (os.environ.get("QF_LICENSE_PATH", "").strip() if needs_auth else "")
        )
        if eff_api_key:
            create_cfg["api_key"] = eff_api_key
        if eff_server_url:
            create_cfg["server_url"] = eff_server_url
        if eff_cache_dir:
            create_cfg["cache_dir"] = eff_cache_dir
        if eff_license_path:
            create_cfg["license_path"] = eff_license_path

    if parallel_cfg is not None:
        vae_wire = parallel_cfg.to_wire_dict(role="vae")
        if vae_wire is not None:
            eff_ver = resolve_effective_engine_version(lib)
            if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_MULTIGPU:
                ver_desc = describe_engine_version(lib, eff_ver)
                raise UnsupportedError(
                    f"Multi-GPU VAE requires QuantFunc Engine >= {'.'.join(str(x) for x in MIN_ENGINE_VERSION_FOR_MULTIGPU)}, "
                    f"found {ver_desc}; run `quantfunc update`."
                )
            create_cfg["parallel"] = vae_wire

    if lazy:
        return _LazyNativeVaeHandle(
            lib,
            weights_path=ckpt_path,
            device_id=dev_id,
            config_dict=create_cfg,
        )

    try:
        real = _NativeVaeHandle.create(
            lib,
            weights_path=ckpt_path,
            device_id=dev_id,
            config_dict=create_cfg,
        )
    except UnsupportedError as exc:
        if info.requires_native:
            raise
        if require_native:
            raise RuntimeError(str(exc)) from exc
        _logger.info("QuantFuncMiniMaxH3VideoVAE native backend unsupported, falling back to Python: %s", exc)
        return None
    return _LazyNativeVaeHandle(
        lib,
        weights_path=ckpt_path,
        device_id=dev_id,
        config_dict=create_cfg,
        real_handle=real,
    )


# ── Main L2 Model: QuantFuncMiniMaxH3VideoVAE ────────────────────────────────


class QuantFuncMiniMaxH3VideoVAE(_BaseModelMixin, _BaseConfigMixin):
    """Unified MiniMax-H3 video/image VAE (lightweight & standard architectures, INT8 ConvRot & dense).

    Strictly implements the ``diffusers`` ``AutoencoderKLMiniMaxH3`` contract:
    ``encode(x)`` consumes ImageNet-normalized inputs and emits unnormalized posterior moments;
    ``decode(z)`` consumes denormalized latents and emits ImageNet-normalized samples.
    """

    config_name: str = "config.json"
    pixel_norm_type: str = "imagenet"

    def __init__(
        self,
        info: H3VAECheckpointInfo,
        *,
        attention_mode: str = "auto",
        compute_dtype: torch.dtype = torch.float32,
        tiling: bool = True,
        tile_size: int | None = None,
        tile_overlap_min: int | None = None,
        vram_budget_bytes: int | None = None,
        has_x_emb_bias: bool = True,
        has_norm_out_bias: bool = True,
        has_proj_out_bias: bool = True,
        has_pqc_bias: bool = True,
        has_qc_bias: bool = True,
        block_biases: Sequence[Mapping[str, bool]] | None = None,
        latents_mean: Sequence[float] | None = None,
        latents_std: Sequence[float] | None = None,
        native_handle: _NativeVaeHandle | _LazyNativeVaeHandle | None = None,
        native_device: torch.device | None = None,
        checkpoint_path: Path | None = None,
        defer_encoder: bool = False,
        require_native: bool = False,
    ) -> None:
        super().__init__()
        if attention_mode not in _VALID_ATTENTION_MODES:
            raise ValueError(
                f"Unsupported attention_mode {attention_mode!r}; expected one of {sorted(_VALID_ATTENTION_MODES)}"
            )
        if vram_budget_bytes is not None and (type(vram_budget_bytes) is not int or vram_budget_bytes <= 0):
            raise ValueError(f"vram_budget_bytes must be a positive int, got {vram_budget_bytes!r}")
        if info.requires_native and native_handle is None:
            raise UnsupportedError(
                "Sealed or 4-bit MiniMax-H3 VAE checkpoints require a native CUDA engine handle."
            )

        self.arch = info.arch
        self.num_layers = info.num_layers
        self.quant = info.quant
        self.convrot_groupsize = info.convrot_groupsize
        self.attention_mode = attention_mode
        self._compute_dtype = compute_dtype
        self._vram_budget_bytes = vram_budget_bytes
        self._ffn_chunk_rows_override: int | None = None
        self._tile_batch_override: int | None = None
        self._t_batch_override: int | None = None
        self._time_block = 1 if info.vae_ratio_t == 1 else _DEFAULT_SOL_TIME_BLOCK

        self._native_handle: _NativeVaeHandle | _LazyNativeVaeHandle | None = native_handle
        self._native_device: torch.device | None = native_device
        self._checkpoint_path: Path | None = checkpoint_path
        self._checkpoint_info: H3VAECheckpointInfo | None = info
        self._has_encoder: bool = bool(info.has_encoder)
        self._has_qc_bias: bool = bool(has_qc_bias)
        self._encoder_lock = threading.Lock()
        self._fallback_lock = threading.RLock()
        self._require_native: bool = bool(require_native or info.requires_native)
        self._parallel_rank_pin: int | None = None
        self._qf_is_native_vae: bool = native_handle is not None
        self.backend: str = "native" if native_handle is not None else "python"

        self.in_channels = info.in_channels
        self.out_channels = info.out_channels
        self.latent_channels = info.latent_channels
        self.vae_ratio = info.vae_ratio
        self.vae_ratio_t = info.vae_ratio_t
        self.spatial_compression_ratio = info.vae_ratio
        self.temporal_compression_ratio = info.vae_ratio_t

        if self.vae_ratio_t == 1:
            self.clip_length = 1
            self.token_drop = 0
            self.frame_pre_padding = 0
            self.tokens_chunk_size = 1
            self.token_overlap = 0
            self.frame_overlap = 0
        else:
            self.clip_length = info.clip_length
            self.token_drop = info.token_drop
            self.frame_pre_padding = (-self.clip_length) % self.vae_ratio_t
            self.tokens_chunk_size = math.ceil(self.clip_length / self.vae_ratio_t)
            self.token_overlap = (-self.token_drop) % self.tokens_chunk_size
            self.frame_overlap = max(self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0)

        self.tiling = bool(tiling)
        self.tile_size = _DEFAULT_TILE_SIZE if tile_size is None else int(tile_size)
        self.tile_overlap_min = (
            _DEFAULT_TILE_OVERLAP_MIN if tile_overlap_min is None else int(tile_overlap_min)
        )

        # Encoder, quant_conv, post_quant_conv & Python decoder core (skipped when native handle owns decode)
        if native_handle is not None:
            self.encoder: EncoderFCN3D | None = None
            self.quant_conv: nn.Conv3d | None = None
            self.post_quant_conv: nn.Conv3d | None = None
            self.decoder: _H3DecoderCore | None = None
        else:
            if info.has_encoder and not defer_encoder:
                self.encoder = EncoderFCN3D(
                    ch=info.encoder_ch,
                    ch_mult=info.encoder_ch_mult,
                    space_down=info.encoder_space_down,
                    time_down=info.encoder_time_down,
                    num_res_blocks=info.encoder_num_res_blocks,
                    in_channels=info.in_channels,
                    z_channels=info.latent_channels,
                    double_z=True,
                )
                self.quant_conv = nn.Conv3d(
                    2 * info.latent_channels,
                    2 * info.latent_channels,
                    kernel_size=1,
                    bias=has_qc_bias,
                )
            else:
                self.encoder = None
                self.quant_conv = None

            if info.post_quant_conv_key is not None:
                self.post_quant_conv = nn.Conv3d(
                    info.latent_channels,
                    info.latent_channels,
                    kernel_size=1,
                    bias=has_pqc_bias,
                )
            else:
                self.post_quant_conv = None

            self.decoder = _H3DecoderCore(
                info,
                has_x_emb_bias=has_x_emb_bias,
                has_norm_out_bias=has_norm_out_bias,
                has_proj_out_bias=has_proj_out_bias,
                block_biases=block_biases,
            )

        # Resolve 1D [C] FP32 latents_mean / latents_std
        lm_vals, ls_vals = _resolve_latents_stats(info, latents_mean, latents_std)
        lm_t, ls_t = _validate_fp32_latents_stats(info.latent_channels, lm_vals, ls_vals)

        self.register_buffer("latents_mean", lm_t)
        self.register_buffer("latents_std", ls_t)
        self.register_buffer(
            "pixel_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )

        self.register_to_config(
            arch=info.arch,
            num_layers=info.num_layers,
            quant=info.quant,
            convrot_groupsize=info.convrot_groupsize,
            latent_channels=info.latent_channels,
            in_channels=info.in_channels,
            out_channels=info.out_channels,
            clip_length=self.clip_length,
            token_drop=self.token_drop,
            vae_ratio=info.vae_ratio,
            vae_ratio_t=info.vae_ratio_t,
            spatial_compression_ratio=info.vae_ratio,
            temporal_compression_ratio=info.vae_ratio_t,
            pixel_norm_type=self.pixel_norm_type,
            latents_mean=list(lm_vals),
            latents_std=list(ls_vals),
            scaling_factor=1.0,
            shift_factor=0.0,
        )

    @property
    def _is_image_vae(self) -> bool:
        return self.vae_ratio_t == 1 or self.arch in _IMAGE_VAE_ARCHES

    @property
    def device(self) -> torch.device:
        """Execution device of the VAE (works with or without ``diffusers``)."""
        if self.decoder is not None:
            return self.decoder.x_embedder.weight.device
        if self._native_device is not None:
            return self._native_device
        return self.latents_mean.device

    @property
    def dtype(self) -> torch.dtype:
        """Compute floating dtype of the VAE (works with or without ``diffusers``)."""
        return self._compute_dtype

    @property
    def materialized(self) -> bool:
        """Whether a lazy native VAE handle has materialized its ``qf_vae_t``."""
        nh = self._native_handle
        if nh is None:
            return False
        if isinstance(nh, _LazyNativeVaeHandle):
            return nh.materialized
        return nh.vae is not None

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        """Release up to ``bytes_requested`` bytes of native VAE VRAM via ``qf_vae_unload_vram``."""
        req = _validate_uint64_bytes(bytes_requested)
        if self._native_handle is None:
            return 0
        return self._native_handle.unload_vram(req)

    def resident_vram_bytes(self) -> int:
        """Query currently resident native VAE VRAM bytes via ``qf_vae_resident_vram_bytes``."""
        if self._native_handle is None:
            return 0
        return self._native_handle.resident_vram_bytes()

    def estimate_vram(self) -> ColdNeed:
        """Run header-only cold VRAM estimation via ``qf_vae_estimate_vram``."""
        if self._native_handle is None:
            return ColdNeed(None, "not backed by native handle")
        return self._native_handle.estimate_vram()

    def close(self) -> None:
        """Explicitly destroy the native VAE handle and free its VRAM."""
        nh = getattr(self, "_native_handle", None)
        if nh is not None:
            nh.destroy()

    def __del__(self, _sys: Any = sys) -> None:
        try:
            if _sys is None or getattr(_sys, "is_finalizing", lambda: True)():
                return
            nh = getattr(self, "_native_handle", None)
            if nh is not None:
                nh.destroy()
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        """Resolve PyTorch buffers/parameters/modules before diffusers ConfigMixin fallback."""
        buffers = self.__dict__.get("_buffers")
        if buffers is not None and name in buffers:
            return buffers[name]
        params = self.__dict__.get("_parameters")
        if params is not None and name in params:
            return params[name]
        modules = self.__dict__.get("_modules")
        if modules is not None and name in modules:
            return modules[name]
        return super().__getattr__(name)

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncMiniMaxH3VideoVAE:
        """Move/cast VAE while managing native handle VRAM offload and cross-GPU migration."""
        if self._native_handle is not None:
            target_dev, target_dtype = _parse_to_args(*args, **kwargs)
            if target_dtype is not None:
                _require_qf_vae_dtype(target_dtype, role="compute")
            if target_dev is not None and target_dev.type == "cpu":
                self.unload_vram(QF_UINT64_MAX)
                self._native_device = torch.device("cpu")
            elif target_dev is not None and target_dev.type == "cuda":
                if isinstance(self._native_handle, _LazyNativeVaeHandle):
                    self._native_handle._require_not_closed("to()")
                new_dev_id = (
                    int(target_dev.index)
                    if target_dev.index is not None
                    else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
                )
                if new_dev_id != self._native_handle.device_id:
                    if isinstance(self._native_handle, _LazyNativeVaeHandle):
                        self._native_handle.migrate_device(new_dev_id)
                    else:
                        old_handle = self._native_handle
                        lib = old_handle.lib
                        wpath = old_handle.weights_path
                        cfg = _build_wire_create_cfg(old_handle.create_cfg, old_handle._secret_api_key)
                        self._native_handle = None
                        old_handle.destroy()
                        self._native_handle = _NativeVaeHandle.create(
                            lib,
                            weights_path=wpath,
                            device_id=new_dev_id,
                            config_dict=cfg,
                        )
                self._native_device = torch.device("cuda", new_dev_id)
                if not _is_physical_cuda_device(self._native_device):
                    if target_dtype is not None:
                        self._compute_dtype = target_dtype
                        if (
                            isinstance(self._native_handle, _LazyNativeVaeHandle)
                            and not self._native_handle.materialized
                            and target_dtype in (torch.float16, torch.bfloat16, torch.float32)
                        ):
                            self._native_handle.create_cfg["compute_dtype"] = (
                                "fp16"
                                if target_dtype == torch.float16
                                else ("bf16" if target_dtype == torch.bfloat16 else "auto")
                            )
                        if self.encoder is not None:
                            self.encoder.to(dtype=target_dtype)
                        if self.quant_conv is not None:
                            self.quant_conv.to(dtype=target_dtype)
                    return self
        return nn.Module.to(self, *args, **kwargs)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> QuantFuncMiniMaxH3VideoVAE:
        probe_f32 = fn(torch.empty(0, dtype=torch.float32, device=self.latents_mean.device))
        probe_f16 = fn(torch.empty(0, dtype=torch.float16, device=self.latents_mean.device))
        target_device = probe_f32.device
        if probe_f32.dtype == probe_f16.dtype:
            if self._native_handle is not None:
                _require_qf_vae_dtype(probe_f32.dtype, role="compute")
                if (
                    isinstance(self._native_handle, _LazyNativeVaeHandle)
                    and not self._native_handle.materialized
                    and probe_f32.dtype in (torch.float16, torch.bfloat16, torch.float32)
                ):
                    self._native_handle.create_cfg["compute_dtype"] = (
                        "fp16"
                        if probe_f32.dtype == torch.float16
                        else ("bf16" if probe_f32.dtype == torch.bfloat16 else "auto")
                    )
            self._compute_dtype = probe_f32.dtype

        if recurse:
            for module in self.children():
                module._apply(fn)

        # Lock normalization statistics strictly to FP32 while following device migrations.
        self.latents_mean = self.latents_mean.to(device=target_device, dtype=torch.float32)
        self.latents_std = self.latents_std.to(device=target_device, dtype=torch.float32)
        self.pixel_mean = self.pixel_mean.to(device=target_device, dtype=torch.float32)
        self.pixel_std = self.pixel_std.to(device=target_device, dtype=torch.float32)
        return self

    # ── Explicit normalization convenience helpers ───────────────────────────

    def normalize_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Normalize raw VAE latents (4D or 5D): ``(z - latents_mean) / latents_std``."""
        if z.ndim == 4:
            view_shape = (1, -1, 1, 1)
        elif z.ndim == 5:
            view_shape = (1, -1, 1, 1, 1)
        else:
            raise ValueError(f"Expected 4D or 5D latent tensor, got shape {tuple(z.shape)}")
        mean = self.latents_mean.view(*view_shape).to(device=z.device, dtype=torch.float32)
        std = self.latents_std.view(*view_shape).to(device=z.device, dtype=torch.float32)
        return ((z.float() - mean) / std).to(dtype=z.dtype)

    def denormalize_latents(self, z_norm: torch.Tensor) -> torch.Tensor:
        """Denormalize normalized diffusion latents (4D or 5D): ``z_norm * latents_std + latents_mean``."""
        if z_norm.ndim == 4:
            view_shape = (1, -1, 1, 1)
        elif z_norm.ndim == 5:
            view_shape = (1, -1, 1, 1, 1)
        else:
            raise ValueError(f"Expected 4D or 5D latent tensor, got shape {tuple(z_norm.shape)}")
        mean = self.latents_mean.view(*view_shape).to(device=z_norm.device, dtype=torch.float32)
        std = self.latents_std.view(*view_shape).to(device=z_norm.device, dtype=torch.float32)
        return (z_norm.float() * std + mean).to(dtype=z_norm.dtype)

    def normalize_pixels(self, pixels_0_1: torch.Tensor) -> torch.Tensor:
        """Convert ``[0, 1]`` RGB pixels (4D or 5D) into ImageNet-normalized VAE input space."""
        if pixels_0_1.ndim == 4:
            mean = self.pixel_mean.view(1, 3, 1, 1).to(device=pixels_0_1.device, dtype=torch.float32)
            std = self.pixel_std.view(1, 3, 1, 1).to(device=pixels_0_1.device, dtype=torch.float32)
        elif pixels_0_1.ndim == 5:
            mean = self.pixel_mean.to(device=pixels_0_1.device, dtype=torch.float32)
            std = self.pixel_std.to(device=pixels_0_1.device, dtype=torch.float32)
        else:
            raise ValueError(f"Expected 4D or 5D pixel tensor, got shape {tuple(pixels_0_1.shape)}")
        return ((pixels_0_1.float() - mean) / std).to(dtype=pixels_0_1.dtype)

    def denormalize_pixels(self, sample: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
        """Convert ImageNet-normalized decoder output (4D or 5D) into FP32 ``[0, 1]`` RGB pixels."""
        if sample.ndim == 4:
            mean = self.pixel_mean.view(1, 3, 1, 1).to(device=sample.device, dtype=torch.float32)
            std = self.pixel_std.view(1, 3, 1, 1).to(device=sample.device, dtype=torch.float32)
        elif sample.ndim == 5:
            mean = self.pixel_mean.to(device=sample.device, dtype=torch.float32)
            std = self.pixel_std.to(device=sample.device, dtype=torch.float32)
        else:
            raise ValueError(f"Expected 4D or 5D sample tensor, got shape {tuple(sample.shape)}")
        out = sample.float() * std + mean
        return out.clamp(0.0, 1.0) if clamp else out

    # ── Spatial & temporal tiling helpers ────────────────────────────────────

    def decode_output_shape(self, input_shape: Sequence[int]) -> tuple[int, ...]:
        """Compute exact decoded video/image shape ``(B, C_out, [F,] H*ratio, W*ratio)``."""
        if self._is_image_vae and len(input_shape) == 4:
            b, _, h, w = (int(v) for v in input_shape)
            if b <= 0 or h <= 0 or w <= 0:
                raise ValueError(f"Latent dimensions must be positive, got {tuple(input_shape)}")
            return (b, self.out_channels, h * self.vae_ratio, w * self.vae_ratio)
        if len(input_shape) != 5:
            raise ValueError(f"Expected 5D latent shape, got {tuple(input_shape)}")
        b, _, t, h, w = (int(v) for v in input_shape)
        if b <= 0 or t <= 0 or h <= 0 or w <= 0:
            raise ValueError(f"Latent dimensions must be positive, got {tuple(input_shape)}")
        if self._is_image_vae and t != 1:
            raise ValueError(f"Image VAE requires T=1 in latent shape, got {tuple(input_shape)}")
        tb = self._time_block if self.decoder is None else self.decoder.time_block
        token_drop = 0 if self.vae_ratio_t == 1 else self.token_drop
        frames = self.vae_ratio_t * t - token_drop * ((t + tb - 1) // tb)
        return (b, self.out_channels, frames, h * self.vae_ratio, w * self.vae_ratio)

    def split_tiles(
        self,
        input_len: int,
        *,
        tile_size: int | None = None,
        overlap_min: int | None = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """Partition ``input_len`` pixels into uniform tiles aligned to ``vae_ratio``."""
        ts = self.tile_size if tile_size is None else int(tile_size)
        ov_min = self.tile_overlap_min if overlap_min is None else int(overlap_min)
        if ts <= 0 or (ts % self.vae_ratio) != 0:
            raise ValueError(f"tile_size ({ts}) must be a positive multiple of vae_ratio ({self.vae_ratio})")
        if ov_min < 0 or (ov_min % self.vae_ratio) != 0 or ov_min >= ts:
            raise ValueError(
                f"overlap_min ({ov_min}) must be in [0, tile_size) and a multiple of vae_ratio ({self.vae_ratio})"
            )
        if ts >= input_len:
            return [0], [input_len], []

        num_tiles = math.ceil(input_len / ts)
        while True:
            overlaps = [ov_min] * (num_tiles - 1)
            remaining = ts * num_tiles - sum(overlaps) - input_len
            if remaining < 0:
                num_tiles += 1
            else:
                break

        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (num_tiles - 1)] += self.vae_ratio

        starts = [0]
        for i in range(num_tiles - 1):
            starts.append(starts[-1] + ts - overlaps[i])
        return starts, [ts] * num_tiles, overlaps

    def _apply_post_quant_conv(self, z: torch.Tensor) -> torch.Tensor:
        if self.post_quant_conv is None:
            return z.to(dtype=self._compute_dtype)
        w_dt = self.post_quant_conv.weight.dtype
        return self.post_quant_conv(z.to(device=self.device, dtype=w_dt))

    def _encode_moments_direct(self, x: torch.Tensor) -> torch.Tensor:
        assert self.encoder is not None and self.quant_conv is not None
        if _is_physical_cuda_device(self.device):
            target_dev = (
                torch.device("cuda", torch.cuda.current_device())
                if self.device.index is None
                else self.device
            )
            if next(self.encoder.parameters()).device != target_dev:
                self.encoder.to(device=target_dev)
            if next(self.quant_conv.parameters()).device != target_dev:
                self.quant_conv.to(device=target_dev)
        enc_p = next(self.encoder.parameters())
        qc_p = next(self.quant_conv.parameters())
        h = self.encoder(x.to(device=enc_p.device, dtype=enc_p.dtype))
        return self.quant_conv(h.to(device=qc_p.device, dtype=qc_p.dtype))

    def _tiled_encode(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2], x.shape[-1]
        y_idx, y_len, y_overlap = self.split_tiles(height)
        x_idx, x_len, x_overlap = self.split_tiles(width)

        rows: list[list[torch.Tensor]] = []
        for i_pos, i_len in zip(y_idx, y_len, strict=True):
            row: list[torch.Tensor] = []
            for j_pos, j_len in zip(x_idx, x_len, strict=True):
                tile = x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len]
                row.append(self._encode_moments_direct(tile))
            rows.append(row)

        lat_y_idx = [p // self.vae_ratio for p in y_idx]
        lat_y_len = [length // self.vae_ratio for length in y_len]
        lat_y_ov = [o // self.vae_ratio for o in y_overlap]
        lat_x_idx = [p // self.vae_ratio for p in x_idx]
        lat_x_len = [length // self.vae_ratio for length in x_len]
        lat_x_ov = [o // self.vae_ratio for o in x_overlap]

        return _stitch_2d_tiles(
            rows,
            lat_y_idx,
            lat_y_len,
            lat_y_ov,
            lat_x_idx,
            lat_x_len,
            lat_x_ov,
            height // self.vae_ratio,
            width // self.vae_ratio,
        )

    def _adaptive_encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.tiling and (x.shape[-2] > self.tile_size or x.shape[-1] > self.tile_size):
            return self._tiled_encode(x)
        return self._encode_moments_direct(x)

    def _current_budget_bytes(self, device: torch.device) -> int:
        free_b, total_b = query_device_memory(device)
        return compute_vram_budget(
            free_b, total_b, explicit_budget_bytes=self._vram_budget_bytes
        )

    # ── Lightweight video VAE decode with strictly monotonic OOM backoff ──────

    def _decode_sol_subclip(
        self,
        z_sub: torch.Tensor,
        *,
        t_global_offset: int,
        budget_bytes: int,
        emit_t_len: int | None = None,
    ) -> torch.Tensor:
        z_pqc = self._apply_post_quant_conv(z_sub)
        return self.decoder.forward_sol(
            z_pqc,
            t_global_offset=t_global_offset,
            attention_mode=self.attention_mode,
            budget_bytes=budget_bytes,
            ffn_chunk_rows_override=self._ffn_chunk_rows_override,
            emit_t_len=emit_t_len,
        )

    def _decode_sol_spatial_tiled(
        self,
        z_chunk: torch.Tensor,
        *,
        t_global_offset: int,
        tile_h_lat: int,
        tile_w_lat: int,
        overlap_h_lat: int,
        overlap_w_lat: int,
        budget_bytes: int,
        emit_t_len: int | None = None,
    ) -> torch.Tensor:
        h_lat, w_lat = z_chunk.shape[-2], z_chunk.shape[-1]
        height = h_lat * self.vae_ratio
        width = w_lat * self.vae_ratio

        y_idx, y_len, y_ov = self.split_tiles(
            height,
            tile_size=tile_h_lat * self.vae_ratio,
            overlap_min=min(overlap_h_lat, max(0, tile_h_lat - 1)) * self.vae_ratio,
        )
        x_idx, x_len, x_ov = self.split_tiles(
            width,
            tile_size=tile_w_lat * self.vae_ratio,
            overlap_min=min(overlap_w_lat, max(0, tile_w_lat - 1)) * self.vae_ratio,
        )

        grid: list[list[torch.Tensor]] = []
        for y0, yl in zip(y_idx, y_len, strict=True):
            zi = y0 // self.vae_ratio
            zl = yl // self.vae_ratio
            row: list[torch.Tensor] = []
            for x0, xl in zip(x_idx, x_len, strict=True):
                zj = x0 // self.vae_ratio
                zw = xl // self.vae_ratio
                tile_z = z_chunk[..., zi : zi + zl, zj : zj + zw]
                row.append(
                    self._decode_sol_subclip(
                        tile_z,
                        t_global_offset=t_global_offset,
                        budget_bytes=budget_bytes,
                        emit_t_len=emit_t_len,
                    )
                )
            grid.append(row)
        return _stitch_2d_tiles(grid, y_idx, y_len, y_ov, x_idx, x_len, x_ov, height, width)

    def _decode_sol(self, z: torch.Tensor) -> torch.Tensor:
        b, _, orig_t_len, h_lat, w_lat = z.shape
        device = self.device
        time_block = self.decoder.time_block
        still_frame = orig_t_len == 1
        z_dev = z.to(device=device, dtype=self._compute_dtype)
        if still_frame:
            # Repeat a lone still latent to a full time_block so temporal attention sees
            # the full 5-latent block distribution, then emit only the first valid frame.
            z_dev = z_dev.repeat(1, 1, time_block, 1, 1)
        t_len = z_dev.shape[2]
        budget = self._current_budget_bytes(device)

        init_chunk_t = plan_temporal_chunk(
            budget,
            b,
            t_len,
            h_lat,
            w_lat,
            self.decoder.dim,
            self.decoder.ffn_dim,
            z_dev.element_size(),
            time_block=time_block,
            globals_per_block=self.decoder.globals_per_block,
            ffn_chunk_rows=self._ffn_chunk_rows_override,
        )
        initial_state: tuple[int, int, int | None, int | None] = (b, init_chunk_t, None, None)

        def _run_state(state: tuple[int, int, int | None, int | None]) -> torch.Tensor:
            cur_batch, chunk_t, tile_h, tile_w = state
            batch_outputs: list[torch.Tensor] = []
            for b0 in range(0, b, cur_batch):
                zb = z_dev[b0 : b0 + cur_batch]
                t_parts: list[torch.Tensor] = []
                for t0 in range(0, t_len, chunk_t):
                    z_chunk = zb[:, :, t0 : t0 + chunk_t, :, :]
                    emit_t = 1 if still_frame else None
                    if tile_h is None or tile_w is None:
                        part = self._decode_sol_subclip(
                            z_chunk,
                            t_global_offset=t0,
                            budget_bytes=budget,
                            emit_t_len=emit_t,
                        )
                    else:
                        ov_h = min(_DEFAULT_SOL_SPATIAL_OVERLAP_LATENT, max(0, tile_h - 1))
                        ov_w = min(_DEFAULT_SOL_SPATIAL_OVERLAP_LATENT, max(0, tile_w - 1))
                        part = self._decode_sol_spatial_tiled(
                            z_chunk,
                            t_global_offset=t0,
                            tile_h_lat=tile_h,
                            tile_w_lat=tile_w,
                            overlap_h_lat=ov_h,
                            overlap_w_lat=ov_w,
                            budget_bytes=budget,
                            emit_t_len=emit_t,
                        )
                    t_parts.append(part)
                    if still_frame:
                        break
                batch_outputs.append(torch.cat(t_parts, dim=2) if len(t_parts) > 1 else t_parts[0])
            return torch.cat(batch_outputs, dim=0) if len(batch_outputs) > 1 else batch_outputs[0]

        def _next_state(
            state: tuple[int, int, int | None, int | None],
        ) -> tuple[int, int, int | None, int | None] | None:
            cur_batch, chunk_t, tile_h, tile_w = state
            if cur_batch > 1:
                return (1, chunk_t, tile_h, tile_w)
            nxt_t = next_oom_temporal_chunk(chunk_t, time_block)
            if nxt_t is not None:
                return (cur_batch, nxt_t, tile_h, tile_w)
            if tile_h is None or tile_w is None:
                if h_lat <= 1 and w_lat <= 1:
                    return None
                init_th = max(1, (h_lat + 1) // 2)
                init_tw = max(1, (w_lat + 1) // 2)
                if init_th >= h_lat and h_lat > 1:
                    init_th = h_lat - 1
                if init_tw >= w_lat and w_lat > 1:
                    init_tw = w_lat - 1
                return (cur_batch, 1, init_th, init_tw)
            nxt_sp = next_oom_spatial_tile(tile_h, tile_w)
            if nxt_sp is None:
                return None
            return (cur_batch, 1, nxt_sp[0], nxt_sp[1])

        return run_with_oom_backoff(initial_state, _run_state, _next_state, device=device)

    # ── Standard video VAE adaptive 2D+T batch decode + OOM backoff ──────────

    def _decode_vit3d_direct(self, z_clip: torch.Tensor) -> torch.Tensor:
        z_pqc = self._apply_post_quant_conv(z_clip)
        return self.decoder.forward_vit3d(z_pqc, attention_mode=self.attention_mode)

    def _decode_temporal_chunks(self, z_len: int) -> tuple[int, int]:
        pseudo_total = z_len + self.token_drop
        pad_tokens = (-pseudo_total) % self.tokens_chunk_size
        pseudo_total += pad_tokens
        num_chunks = pseudo_total // self.tokens_chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += self.tokens_chunk_size
            num_chunks += 1
        return pad_tokens, num_chunks

    def _decode_vit3d_clip_batch(
        self,
        clips: Sequence[torch.Tensor],
        *,
        tile_size: int | None = None,
        overlap_min: int | None = None,
        force_tiling: bool | None = None,
    ) -> list[torch.Tensor]:
        """Decode one or more uniform-shape clips with adaptive 2D+T batching and OOM backoff."""
        assert len(clips) > 0
        ref = clips[0]
        b, _, t_clip, h_lat, w_lat = ref.shape
        device = self.device
        height = h_lat * self.vae_ratio
        width = w_lat * self.vae_ratio
        use_tiling = self.tiling if force_tiling is None else force_tiling

        if use_tiling:
            y_idx, y_len, y_ov = self.split_tiles(height, tile_size=tile_size, overlap_min=overlap_min)
            x_idx, x_len, x_ov = self.split_tiles(width, tile_size=tile_size, overlap_min=overlap_min)
        else:
            y_idx, y_len, y_ov = [0], [height], []
            x_idx, x_len, x_ov = [0], [width], []

        ny = len(y_idx)
        nx = len(x_idx)
        tiles_per_clip = ny * nx
        tile_h_lat = y_len[0] // self.vae_ratio
        tile_w_lat = x_len[0] // self.vae_ratio
        tokens_per_tile = t_clip * tile_h_lat * tile_w_lat + self.decoder.globals_per_block

        budget = self._current_budget_bytes(device)
        total_tiles_all = len(clips) * tiles_per_clip
        if self._tile_batch_override is not None:
            init_tile_batch = max(1, min(total_tiles_all, int(self._tile_batch_override)))
        else:
            init_tile_batch = plan_tile_batch(
                budget,
                b,
                tokens_per_tile,
                self.decoder.dim,
                self.decoder.ffn_dim,
                ref.element_size(),
                total_tiles=total_tiles_all,
                max_tile_batch=DEFAULT_MAX_TILE_BATCH,
            )

        if self._t_batch_override is not None:
            init_t_batch = max(1, min(len(clips), int(self._t_batch_override)))
        elif init_tile_batch > tiles_per_clip and len(clips) > 1:
            init_t_batch = max(1, min(len(clips), init_tile_batch // max(1, tiles_per_clip)))
        else:
            init_t_batch = 1

        def _run_group(group_clips: Sequence[torch.Tensor], tb: int) -> list[torch.Tensor]:
            flat_tiles: list[torch.Tensor] = []
            for clip_z in group_clips:
                for y0, yl in zip(y_idx, y_len, strict=True):
                    zi = y0 // self.vae_ratio
                    zl = yl // self.vae_ratio
                    for x0, xl in zip(x_idx, x_len, strict=True):
                        zj = x0 // self.vae_ratio
                        zw = xl // self.vae_ratio
                        flat_tiles.append(clip_z[..., zi : zi + zl, zj : zj + zw])

            decoded_flat: list[torch.Tensor] = []
            for k in range(0, len(flat_tiles), tb):
                batch_tiles = flat_tiles[k : k + tb]
                if len(batch_tiles) == 1:
                    decoded_flat.append(self._decode_vit3d_direct(batch_tiles[0]))
                else:
                    out_cat = self._decode_vit3d_direct(torch.cat(batch_tiles, dim=0))
                    decoded_flat.extend(out_cat.chunk(len(batch_tiles), dim=0))

            stitched_clips: list[torch.Tensor] = []
            cursor = 0
            for _ in group_clips:
                grid: list[list[torch.Tensor]] = []
                for _i in range(ny):
                    grid.append(decoded_flat[cursor : cursor + nx])
                    cursor += nx
                stitched_clips.append(
                    _stitch_2d_tiles(grid, y_idx, y_len, y_ov, x_idx, x_len, x_ov, height, width)
                )
            return stitched_clips

        def _run_state(state: tuple[int, int]) -> list[torch.Tensor]:
            t_b, tile_b = state
            results: list[torch.Tensor] = []
            for c0 in range(0, len(clips), t_b):
                results.extend(_run_group(clips[c0 : c0 + t_b], tile_b))
            return results

        def _next_state(state: tuple[int, int]) -> tuple[int, int] | None:
            t_b, tile_b = state
            if t_b > 1:
                return (1, tile_b)
            if tile_b > 1:
                return (1, max(1, tile_b // 2))
            return None

        return run_with_oom_backoff((init_t_batch, init_tile_batch), _run_state, _next_state, device=device)

    def _decode_vit3d(
        self,
        z: torch.Tensor,
        *,
        tile_size: int | None = None,
        overlap_min: int | None = None,
        force_tiling: bool | None = None,
    ) -> torch.Tensor:
        z_dev = z.to(device=self.device, dtype=self._compute_dtype)
        t_len = z_dev.shape[2]
        if t_len == 1:
            if self._is_image_vae:
                decoded_list = self._decode_vit3d_clip_batch(
                    [z_dev], tile_size=tile_size, overlap_min=overlap_min, force_tiling=force_tiling
                )
                return decoded_list[0]
            # Repeat a lone still latent to a full temporal chunk (5) matching upstream
            # MiniMax-H3 VAE, then retain only the first valid frame after pre-padding.
            z_rep = z_dev.repeat(1, 1, self.tokens_chunk_size, 1, 1)
            decoded_list = self._decode_vit3d_clip_batch(
                [z_rep], tile_size=tile_size, overlap_min=overlap_min, force_tiling=force_tiling
            )
            f0 = self.frame_pre_padding
            return decoded_list[0][:, :, f0 : f0 + 1, :, :]

        expected_frames = self.decode_output_shape(z_dev.shape)[2]
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1

        pad_tokens, num_chunks = self._decode_temporal_chunks(t_len)
        if pad_tokens > 0:
            z_pad = torch.cat((z_dev, z_dev[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)), dim=2)
        else:
            z_pad = z_dev

        clips: list[torch.Tensor] = []
        for i in range(num_chunks):
            t_start = i * self.tokens_chunk_size
            t_end = t_start + self.tokens_chunk_size + self.token_overlap
            clips.append(z_pad[:, :, t_start:t_end, :, :])

        out_parts: list[torch.Tensor] = []
        dec_overlap: torch.Tensor | None = None
        clip_idx = 0
        # Stream clip groups through adaptive 2D+T batching so completed clips are blended and freed promptly
        group_stride = (
            max(1, min(num_chunks, int(self._t_batch_override)))
            if self._t_batch_override is not None
            else min(num_chunks, DEFAULT_MAX_TILE_BATCH)
        )
        for g0 in range(0, num_chunks, group_stride):
            group_clips = clips[g0 : g0 + group_stride]
            decoded_group = self._decode_vit3d_clip_batch(
                group_clips, tile_size=tile_size, overlap_min=overlap_min, force_tiling=force_tiling
            )
            for clip_dec in decoded_group:
                for j in range(split_count):
                    f_start = j * chunk_dec
                    f_end = min(f_start + chunk_dec, clip_dec.shape[2])
                    part = clip_dec[:, :, f_start:f_end, :, :]
                    part = part[:, :, self.frame_pre_padding :, :, :]
                    if j == 0:
                        if dec_overlap is not None:
                            if self.frame_overlap > 0:
                                part = _blend_along_dim(dec_overlap, part, self.frame_overlap, dim=-3)
                            else:
                                part = torch.cat((dec_overlap, part), dim=-3)
                            dec_overlap = None
                        if part.shape[2] > 0:
                            out_parts.append(part)
                    else:
                        dec_overlap = part.contiguous()
                if clip_idx == num_chunks - 1 and dec_overlap is not None:
                    if dec_overlap.shape[2] > 0:
                        out_parts.append(dec_overlap)
                    dec_overlap = None
                clip_idx += 1
            del decoded_group

        full = torch.cat(out_parts, dim=2)
        return full[:, :, :expected_frames, :, :]

    # ── Public Diffusers-contract encode / decode / tiled decode ─────────────

    def _check_compute_supported(self, caller: str) -> None:
        if self.device.type == "cpu" and self.dtype == torch.float16:
            raise ValueError(
                f"Cannot execute {caller} on CPU with float16 compute dtype; "
                "move the VAE to CUDA with `.to('cuda')` or load with dtype='auto', 'fp32', or 'bf16'."
            )

    def _load_python_decoder_from_checkpoint(
        self,
        *,
        sf: Any | None = None,
        keys: set[str] | None = None,
    ) -> None:
        """Selectively load ONLY decoder + post_quant_conv tensors (never encoder/quant_conv/comfy_quant/mask_token)."""
        if self._checkpoint_info is not None and self._checkpoint_info.requires_native:
            raise UnsupportedError(
                "Sealed or 4-bit MiniMax-H3 VAE checkpoints cannot fall back to the Python decoder."
            )
        if sf is None:
            if self._checkpoint_path is None or self._checkpoint_info is None:
                raise RuntimeError(
                    "QuantFuncMiniMaxH3VideoVAE cannot fall back to Python without checkpoint path/info"
                )
            _validate_regular_safetensors_path(self._checkpoint_path)
            from safetensors import safe_open  # type: ignore[import-not-found]

            with safe_open(os.fspath(self._checkpoint_path), framework="pt", device="cpu") as opened_sf:
                self._load_python_decoder_from_checkpoint(sf=opened_sf, keys=set(opened_sf.keys()))
            return

        if self._checkpoint_info is None:
            raise RuntimeError("QuantFuncMiniMaxH3VideoVAE missing checkpoint metadata for decoder load")
        info = self._checkpoint_info
        prefix = info.prefix
        compute_dtype = self._compute_dtype
        avail_keys = set(sf.keys()) if keys is None else keys

        def _get(name: str) -> torch.Tensor:
            return sf.get_tensor(name)

        def _check_finite(t: torch.Tensor, name: str) -> torch.Tensor:
            if not torch.isfinite(t.float()).all():
                raise ValueError(f"Checkpoint tensor {name!r} contains non-finite (NaN/Inf) values")
            return t

        pqc_bias_key = (
            info.post_quant_conv_key[: -len(".weight")] + ".bias"
            if info.post_quant_conv_key is not None
            else None
        )
        if self.post_quant_conv is None and info.post_quant_conv_key is not None:
            self.post_quant_conv = nn.Conv3d(
                info.latent_channels,
                info.latent_channels,
                kernel_size=1,
                bias=(pqc_bias_key in avail_keys) if pqc_bias_key else False,
            )
        if self.decoder is None:
            block_biases = [
                {s: (f"{info.block_prefix}{i}.{s}.bias" in avail_keys) for s in _BLOCK_LINEAR_SUFFIXES}
                for i in range(info.num_layers)
            ]
            self.decoder = _H3DecoderCore(
                info,
                has_x_emb_bias=(f"{prefix}x_embedder.bias" in avail_keys),
                has_norm_out_bias=(f"{prefix}norm_out.bias" in avail_keys),
                has_proj_out_bias=(f"{prefix}proj_out.bias" in avail_keys),
                block_biases=block_biases,
            )

        with torch.no_grad():
            # 1. Load decoder wrapper dense weights (validated finite + aligned to compute_dtype)
            x_w = _check_finite(_get(f"{prefix}x_embedder.weight"), f"{prefix}x_embedder.weight")
            self.decoder.x_embedder.weight = nn.Parameter(
                x_w.to(dtype=compute_dtype), requires_grad=False
            )
            if self.decoder.x_embedder.bias is not None:
                x_b = _check_finite(_get(f"{prefix}x_embedder.bias"), f"{prefix}x_embedder.bias")
                self.decoder.x_embedder.bias = nn.Parameter(
                    x_b.to(dtype=compute_dtype), requires_grad=False
                )

            if self.decoder.register_tokens is not None:
                rt = _check_finite(_get(f"{prefix}register_tokens"), f"{prefix}register_tokens")
                if rt.ndim == 2:
                    rt = rt.unsqueeze(0)
                self.decoder.register_tokens = nn.Parameter(
                    rt.to(dtype=compute_dtype), requires_grad=False
                )

            no_w = _check_finite(_get(f"{prefix}norm_out.weight"), f"{prefix}norm_out.weight")
            self.decoder.norm_out.weight = nn.Parameter(
                no_w.to(dtype=compute_dtype), requires_grad=False
            )
            if self.decoder.norm_out.bias is not None:
                no_b = _check_finite(_get(f"{prefix}norm_out.bias"), f"{prefix}norm_out.bias")
                self.decoder.norm_out.bias = nn.Parameter(
                    no_b.to(dtype=compute_dtype), requires_grad=False
                )

            po_w = _check_finite(_get(f"{prefix}proj_out.weight"), f"{prefix}proj_out.weight")
            po_b = (
                _check_finite(_get(f"{prefix}proj_out.bias"), f"{prefix}proj_out.bias")
                if self.decoder.proj_out.bias is not None
                else None
            )
            keep_po_fp32 = compute_dtype == torch.float16 and (
                info.arch in _IMAGE_VAE_ARCHES
                or float(po_w.float().abs().max().item()) > _DEFAULT_PROJ_OUT_FP16_MAX
            )
            self.decoder._proj_out_keep_fp32 = keep_po_fp32
            po_dt = torch.float32 if keep_po_fp32 else compute_dtype
            self.decoder.proj_out.weight = nn.Parameter(po_w.to(dtype=po_dt), requires_grad=False)
            if po_b is not None:
                self.decoder.proj_out.bias = nn.Parameter(po_b.to(dtype=po_dt), requires_grad=False)

            # 2. Load post_quant_conv
            if self.post_quant_conv is not None and info.post_quant_conv_key is not None:
                pqc_w = _check_finite(_get(info.post_quant_conv_key), info.post_quant_conv_key)
                if pqc_w.ndim == 2:
                    pqc_w = pqc_w.view(info.latent_channels, info.latent_channels, 1, 1, 1)
                elif pqc_w.ndim == 4:
                    pqc_w = pqc_w.unsqueeze(2)
                self.post_quant_conv.weight = nn.Parameter(
                    pqc_w.to(dtype=compute_dtype), requires_grad=False
                )
                if self.post_quant_conv.bias is not None and pqc_bias_key is not None:
                    pqc_b = _check_finite(_get(pqc_bias_key), pqc_bias_key)
                    self.post_quant_conv.bias = nn.Parameter(
                        pqc_b.to(dtype=compute_dtype), requires_grad=False
                    )

            # 3. Load transformer blocks (INT8 ConvRot/plain or dense)
            def _load_linear(mod: nn.Module, base_k: str) -> None:
                w_t = _get(f"{base_k}.weight")
                b_key = f"{base_k}.bias"
                if isinstance(mod, Int8ConvRotLinear):
                    if w_t.dtype != torch.int8:
                        raise ValueError(f"Expected int8 weight for {base_k}.weight, got {w_t.dtype}")
                    if tuple(w_t.shape) != (mod.out_features, mod.in_features):
                        raise ValueError(
                            f"Weight shape mismatch for {base_k}.weight: "
                            f"got {tuple(w_t.shape)}, expected {(mod.out_features, mod.in_features)}"
                        )
                    ws_t = _check_finite(_get(f"{base_k}.weight_scale"), f"{base_k}.weight_scale").float()
                    if not (ws_t > 0).all():
                        raise ValueError(f"Non-positive weight_scale in {base_k}.weight_scale")
                    if ws_t.numel() == mod.out_features:
                        ws_t = ws_t.reshape(mod.out_features, 1)
                    elif ws_t.numel() == 1:
                        ws_t = ws_t.reshape(1)
                    else:
                        raise ValueError(
                            f"weight_scale numel mismatch in {base_k}.weight_scale: {ws_t.numel()}"
                        )
                    mod.weight = w_t.contiguous()
                    mod.weight_scale = ws_t.contiguous()
                    if mod.bias is not None:
                        b_t = _check_finite(_get(b_key), b_key)
                        if tuple(b_t.shape) != (mod.out_features,):
                            raise ValueError(
                                f"Bias shape mismatch for {b_key}: "
                                f"got {tuple(b_t.shape)}, expected {(mod.out_features,)}"
                            )
                        mod.bias = nn.Parameter(b_t.to(dtype=compute_dtype), requires_grad=False)
                elif isinstance(mod, nn.Linear):
                    if tuple(w_t.shape) != (mod.out_features, mod.in_features):
                        raise ValueError(
                            f"Weight shape mismatch for {base_k}.weight: "
                            f"got {tuple(w_t.shape)}, expected {(mod.out_features, mod.in_features)}"
                        )
                    w_f = _check_finite(w_t, f"{base_k}.weight")
                    mod.weight = nn.Parameter(w_f.to(dtype=compute_dtype), requires_grad=False)
                    if mod.bias is not None:
                        b_t = _check_finite(_get(b_key), b_key)
                        if tuple(b_t.shape) != (mod.out_features,):
                            raise ValueError(
                                f"Bias shape mismatch for {b_key}: "
                                f"got {tuple(b_t.shape)}, expected {(mod.out_features,)}"
                            )
                        mod.bias = nn.Parameter(b_t.to(dtype=compute_dtype), requires_grad=False)

            for i, blk in enumerate(self.decoder.blocks):
                b_pfx = f"{info.block_prefix}{i}."
                blk.norm1.weight = nn.Parameter(
                    _check_finite(_get(f"{b_pfx}norm1.weight"), f"{b_pfx}norm1.weight").to(dtype=compute_dtype),
                    requires_grad=False,
                )
                blk.norm2.weight = nn.Parameter(
                    _check_finite(_get(f"{b_pfx}norm2.weight"), f"{b_pfx}norm2.weight").to(dtype=compute_dtype),
                    requires_grad=False,
                )
                blk.scale1 = nn.Parameter(
                    _check_finite(_get(f"{b_pfx}scale1"), f"{b_pfx}scale1").to(dtype=compute_dtype),
                    requires_grad=False,
                )
                blk.scale2 = nn.Parameter(
                    _check_finite(_get(f"{b_pfx}scale2"), f"{b_pfx}scale2").to(dtype=compute_dtype),
                    requires_grad=False,
                )
                blk.attn.qk_norm_scale = blk.attn.qk_norm_scale.to(dtype=compute_dtype)
                _load_linear(blk.attn.to_qkv, f"{b_pfx}attn.to_qkv")
                _load_linear(blk.attn.to_out, f"{b_pfx}attn.to_out")
                _load_linear(blk.ff.w1, f"{b_pfx}ff.w1")
                _load_linear(blk.ff.w2, f"{b_pfx}ff.w2")

    def _ensure_native_or_fallback(self) -> bool:
        if self._native_handle is None:
            return False
        with self._fallback_lock:
            nh = self._native_handle
            if nh is None:
                return False
            if isinstance(nh, _LazyNativeVaeHandle):
                nh._require_not_closed("ensure()")
            if self.device.type != "cuda":
                raise RuntimeError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.ensure() requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            if isinstance(nh, _NativeVaeHandle):
                nh._require_live("ensure()")
                return True
            try:
                nh.ensure()
                return True
            except UnsupportedError as exc:
                if self._checkpoint_info is not None and self._checkpoint_info.requires_native:
                    raise
                if self._require_native:
                    raise RuntimeError(str(exc)) from exc
                _logger.info(
                    "QuantFuncMiniMaxH3VideoVAE native backend unsupported during lazy init, falling back to Python: %s",
                    exc,
                )
                target_dev = self.device
                try:
                    self._load_python_decoder_from_checkpoint()
                except BaseException:
                    self.decoder = None
                    self.post_quant_conv = None
                    raise
                self._native_handle = None
                self._native_device = None
                self._qf_is_native_vae = False
                self.backend = "python"
                eff_dev = target_dev if _is_physical_cuda_device(target_dev) else torch.device("cpu")
                nn.Module.to(self, device=eff_dev, dtype=self._compute_dtype)
                return False

    def ensure(self) -> bool:
        """Materialize the lazy native VAE handle, or transparently fall back to Python in ``auto`` mode."""
        return self._ensure_native_or_fallback()

    def _ensure_encoder(self) -> None:
        if self._checkpoint_info is not None and self._checkpoint_info.requires_native:
            raise UnsupportedError(
                "Sealed or 4-bit MiniMax-H3 VAE checkpoints require native qf_vae_encode and cannot fall back to the Python encoder."
            )
        if not self._has_encoder or (self.encoder is not None and self.quant_conv is not None):
            return
        if self._checkpoint_path is None or self._checkpoint_info is None:
            return
        with self._encoder_lock:
            if self.encoder is not None and self.quant_conv is not None:
                return
            _validate_regular_safetensors_path(self._checkpoint_path)
            from safetensors import safe_open  # type: ignore[import-not-found]

            info = self._checkpoint_info
            enc = EncoderFCN3D(
                ch=info.encoder_ch,
                ch_mult=info.encoder_ch_mult,
                space_down=info.encoder_space_down,
                time_down=info.encoder_time_down,
                num_res_blocks=info.encoder_num_res_blocks,
                in_channels=info.in_channels,
                z_channels=info.latent_channels,
                double_z=True,
            )
            qc = nn.Conv3d(
                2 * info.latent_channels,
                2 * info.latent_channels,
                kernel_size=1,
                bias=self._has_qc_bias,
            )
            with safe_open(os.fspath(self._checkpoint_path), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                if info.quant_conv_key is not None:
                    qc_w = sf.get_tensor(info.quant_conv_key)
                    if not torch.isfinite(qc_w.float()).all():
                        raise ValueError(f"Checkpoint tensor {info.quant_conv_key!r} contains non-finite values")
                    if qc_w.ndim == 2:
                        qc_w = qc_w.view(2 * info.latent_channels, 2 * info.latent_channels, 1, 1, 1)
                    elif qc_w.ndim == 4:
                        qc_w = qc_w.unsqueeze(2)
                    if tuple(qc_w.shape) != tuple(qc.weight.shape):
                        raise ValueError(
                            f"Checkpoint tensor {info.quant_conv_key!r} shape {tuple(qc_w.shape)} does not match "
                            f"expected {tuple(qc.weight.shape)}"
                        )
                    qc.weight = nn.Parameter(qc_w.to(dtype=self._compute_dtype), requires_grad=False)
                    qc_bias_key = info.quant_conv_key[: -len(".weight")] + ".bias"
                    if qc.bias is not None and qc_bias_key in keys:
                        qc_b = sf.get_tensor(qc_bias_key)
                        if not torch.isfinite(qc_b.float()).all():
                            raise ValueError(f"Checkpoint tensor {qc_bias_key!r} contains non-finite values")
                        if tuple(qc_b.shape) != tuple(qc.bias.shape):
                            raise ValueError(
                                f"Checkpoint tensor {qc_bias_key!r} shape {tuple(qc_b.shape)} does not match "
                                f"expected {tuple(qc.bias.shape)}"
                            )
                        qc.bias = nn.Parameter(qc_b.to(dtype=self._compute_dtype), requires_grad=False)
                enc_sd = _build_encoder_state_dict(
                    enc,
                    sf.get_tensor,
                    keys,
                    self._checkpoint_path,
                    self._compute_dtype,
                )
                enc.load_state_dict(enc_sd, strict=True)
            eff_dev = self.device if _is_physical_cuda_device(self.device) or self.device.type != "cuda" else torch.device("cpu")
            self.encoder = enc.to(device=eff_dev, dtype=self._compute_dtype).eval()
            self.quant_conv = qc.to(device=eff_dev, dtype=self._compute_dtype).eval()

    def _encode_native(
        self,
        x_5d: torch.Tensor,
        *,
        caller: str = "encode()",
        apply_norm: bool = False,
    ) -> torch.Tensor:
        """Run native ``qf_vae_encode`` returning unnormalized posterior moments (or normalized latents when ``apply_norm=True``)."""
        if self._native_handle is None:
            raise UnsupportedError(f"QuantFuncMiniMaxH3VideoVAE.{caller}: no native handle bound")
        if isinstance(self._native_handle, _LazyNativeVaeHandle):
            self._native_handle._require_not_closed(caller)
        if self.device.type != "cuda":
            raise UnsupportedError(
                f"Native QuantFuncMiniMaxH3VideoVAE.{caller} requires a CUDA device, got {self.device}; "
                "move back with `.to('cuda')`."
            )
        if not self._ensure_native_or_fallback():
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE.{caller}: native VAE backend is unavailable"
            )
        nh = self._native_handle
        assert nh is not None
        bind_optional_vae_encode(nh.lib)
        if not has_native_vae_encode_api(nh.lib):
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: loaded QuantFunc engine does not expose native qf_vae_encode C-API "
                "(requires Engine >= 0.0.28); run `quantfunc update`."
            )
        if not nh.has_encoder():
            raise RuntimeError(
                "Cannot call encode() on a decoder-only MiniMax-H3 VAE checkpoint (native handle reports no encoder)."
            )

        in_qf_dt = _TORCH_TO_QF_VAE_DTYPE.get(x_5d.dtype)
        if in_qf_dt is None:
            x_in = x_5d.to(dtype=self._compute_dtype)
            in_qf_dt = _require_qf_vae_dtype(x_in.dtype, role="pixels")
        else:
            x_in = x_5d
        if x_in.is_cuda and int(x_in.device.index or 0) != nh.device_id:
            x_in = x_in.to(device=torch.device("cuda", nh.device_id))
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()

        out_torch_dtype = self._compute_dtype
        out_qf_dt = _require_qf_vae_dtype(out_torch_dtype, role="latent")
        is_real_cdll = isinstance(nh.lib, ctypes.CDLL)
        if x_in.is_cuda or (is_real_cdll and torch.cuda.is_available()):
            out_dev = torch.device("cuda", nh.device_id)
        else:
            out_dev = torch.device("cpu")

        params = nh.new_encode_params()
        if apply_norm:
            flags = (int(params.flags) & ~QF_VAE_ENC_FLAG_RETURN_MOMENTS) | QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
        else:
            # Explicitly clear APPLY_LATENT_NORM (defaulted by qf_default_vae_encode_params) before setting RETURN_MOMENTS.
            flags = (int(params.flags) & ~QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) | QF_VAE_ENC_FLAG_RETURN_MOMENTS
        if not x_in.is_cuda:
            flags |= QF_VAE_ENC_FLAG_PIXELS_IS_HOST
        else:
            flags &= ~QF_VAE_ENC_FLAG_PIXELS_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
        else:
            flags &= ~QF_VAE_ENC_FLAG_OUTPUT_IS_HOST

        params.pixels_in = int(x_in.data_ptr())
        params.latent_out = None
        params.latent_out_capacity = 0
        params.dims = (ctypes.c_int32 * 5)(*(int(d) for d in x_in.shape))
        params.pixels_dtype = int(in_qf_dt)
        params.out_dtype = int(out_qf_dt)
        params.in_layout = QF_VAE_LAYOUT_BCTHW
        params.color_space = QF_VAE_COLOR_RAW
        params.flags = int(flags)
        params.tile_h = 0
        params.tile_w = 0
        params.tile_overlap = 0
        params.producer_stream = _resolve_vae_producer_stream(x_in)
        opts_bytes = self._build_native_options_bytes()
        params._opts = opts_bytes
        params.options_json = opts_bytes

        queried_dims, queried_bytes = nh.query_encode_output_shape(params)
        if not all(d > 0 for d in queried_dims):
            raise RuntimeError(
                f"QuantFuncMiniMaxH3VideoVAE.{caller}: qf_vae_query_encode_output_shape returned invalid dims {queried_dims!r}"
            )
        if apply_norm:
            expected_norm_c = int(self.latent_channels)
            if int(queried_dims[1]) != expected_norm_c:
                raise RuntimeError(
                    f"QuantFuncMiniMaxH3VideoVAE.{caller}: expected {expected_norm_c} normalized latent channels "
                    f"(latent_channels={self.latent_channels}), got shape {queried_dims!r}"
                )
        else:
            expected_moments_c = 2 * int(self.latent_channels)
            if int(queried_dims[1]) != expected_moments_c:
                raise RuntimeError(
                    f"QuantFuncMiniMaxH3VideoVAE.{caller}: expected {expected_moments_c} posterior moment channels "
                    f"(2 * latent_channels={self.latent_channels}), got shape {queried_dims!r}"
                )
        out_buf = torch.empty(queried_dims, dtype=out_torch_dtype, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"Allocated encode output buffer ({buf_bytes} B) smaller than native required size ({queried_bytes} B)"
            )
        params.latent_out = int(out_buf.data_ptr())
        params.latent_out_capacity = buf_bytes
        nh.encode(params)
        return out_buf

    def encode(
        self,
        x: torch.Tensor,
        return_dict: bool = True,
    ) -> AutoencoderKLOutput | tuple[DiagonalGaussianDistribution]:
        """Encode ImageNet-normalized pixels ``[B, 3, (T,) H, W]`` into unnormalized posterior moments."""
        requires_native_enc = self._checkpoint_info is not None and self._checkpoint_info.requires_native
        if not requires_native_enc:
            self._ensure_encoder()
            if self.encoder is None or self.quant_conv is None:
                raise RuntimeError(
                    "Cannot call encode() on a decoder-only MiniMax-H3 VAE checkpoint (missing encoder weights)."
                )
        self._check_compute_supported("encode()")
        if x.ndim == 4:
            x = x.unsqueeze(2)
        elif x.ndim != 5:
            raise ValueError(f"Expected 4D or 5D input tensor to encode(), got shape {tuple(x.shape)}")
        if x.shape[0] <= 0 or x.shape[1] != self.in_channels or x.shape[2] <= 0:
            raise ValueError(
                f"Invalid input shape {tuple(x.shape)} for encode() (expected [B, {self.in_channels}, T, H, W])"
            )
        if self._is_image_vae and x.shape[2] != 1:
            raise ValueError(
                f"Image VAE encode() requires T=1 for 5D inputs, got shape {tuple(x.shape)}"
            )
        h, w = x.shape[-2], x.shape[-1]
        if h < self.vae_ratio or w < self.vae_ratio or (h % self.vae_ratio) != 0 or (w % self.vae_ratio) != 0:
            raise ValueError(
                f"Input spatial dimensions ({h}, {w}) must be positive multiples of "
                f"spatial_compression_ratio ({self.vae_ratio})"
            )
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor to encode() contains non-finite (NaN/Inf) values")

        if requires_native_enc:
            moments = self._encode_native(x, caller="encode()")
            posterior = DiagonalGaussianDistribution(moments)
            if not return_dict:
                return (posterior,)
            return AutoencoderKLOutput(latent_dist=posterior)

        if x.shape[2] == 1:
            moments = self._adaptive_encode(x)[:, :, -1:, :, :]
        else:
            z_list: list[torch.Tensor] = []
            num_clips = math.ceil(x.shape[2] / self.clip_length)
            for i in range(num_clips):
                clip_x = x[:, :, i * self.clip_length : (i + 1) * self.clip_length, :, :]
                if clip_x.shape[2] < self.clip_length:
                    pad_f = clip_x[:, :, -1:, :, :].repeat(1, 1, self.clip_length - clip_x.shape[2], 1, 1)
                    clip_x = torch.cat((clip_x, pad_f), dim=2)
                z_list.append(self._adaptive_encode(clip_x))
            moments = torch.cat(z_list, dim=2)
            if self.token_drop > 0:
                moments = moments[:, :, : -self.token_drop, :, :]

        posterior = DiagonalGaussianDistribution(moments)
        if not return_dict:
            return (posterior,)
        return AutoencoderKLOutput(latent_dist=posterior)

    def _normalize_latent_for_decode(self, z: torch.Tensor, caller: str) -> tuple[torch.Tensor, bool]:
        """Validate latent tensor and normalize image-VAE 4D ``[B, C, H, W]`` to 5D ``[B, C, 1, H, W]``."""
        if self._is_image_vae:
            if z.ndim == 4:
                z_5d = z.unsqueeze(2)
                was_4d = True
            elif z.ndim == 5:
                if int(z.shape[2]) != 1:
                    raise ValueError(
                        f"Image VAE {caller} requires T=1 for 5D latents, got shape {tuple(z.shape)}"
                    )
                z_5d = z
                was_4d = False
            else:
                raise ValueError(
                    f"Expected 4D or 5D latent tensor to {caller}, got shape {tuple(z.shape)}"
                )
        else:
            if z.ndim != 5:
                raise ValueError(f"Expected 5D latent tensor to {caller}, got shape {tuple(z.shape)}")
            z_5d = z
            was_4d = False

        if (
            z_5d.shape[0] <= 0
            or z_5d.shape[1] != self.latent_channels
            or z_5d.shape[2] <= 0
            or z_5d.shape[3] <= 0
            or z_5d.shape[4] <= 0
        ):
            raise ValueError(
                f"Invalid latent shape {tuple(z.shape)} for {caller} "
                f"(expected [B, {self.latent_channels}, T, H, W] with positive sizes)"
            )
        if not torch.isfinite(z_5d).all():
            raise ValueError(f"Input latent tensor to {caller} contains non-finite (NaN/Inf) values")
        return z_5d, was_4d

    def _validate_latent_tensor(self, z: torch.Tensor, caller: str) -> None:
        self._normalize_latent_for_decode(z, caller)

    def set_parallel_rank_pin(self, rank: int | None) -> int | None:
        """Pin native VAE decode calls to a multi-GPU rank (>= 0), or clear with None/-1."""
        if rank is None:
            prev = self._parallel_rank_pin
            self._parallel_rank_pin = None
            return prev
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < -1:
            raise ValueError(f"parallel_rank_pin must be int >= -1 or None, got {rank!r}")
        prev = self._parallel_rank_pin
        self._parallel_rank_pin = None if rank < 0 else int(rank)
        return prev

    def _build_native_options_bytes(self, *, parallel_rank_pin: int | None = None) -> bytes | None:
        pin = self._parallel_rank_pin if parallel_rank_pin is None else int(parallel_rank_pin)
        if pin is None or pin < 0:
            return None
        return json.dumps({"parallel_rank_pin": int(pin)}, separators=(",", ":")).encode("utf-8")

    def _decode_native(
        self,
        z: torch.Tensor,
        *,
        caller: str,
        apply_denorm: bool,
        color_space: int,
        out_torch_dtype: torch.dtype,
        tile_h: int = 0,
        tile_w: int = 0,
        tile_overlap: int = 0,
        tile_t: int = 0,
        _validate: bool = True,
        parallel_rank_pin: int | None = None,
    ) -> torch.Tensor:
        if self._native_handle is None:
            raise RuntimeError(f"QuantFuncMiniMaxH3VideoVAE.{caller}: no native handle bound")
        self._native_handle._require_live(caller)
        if self.device.type != "cuda":
            raise RuntimeError(
                f"Native QuantFuncMiniMaxH3VideoVAE.{caller} requires a CUDA device, got {self.device}; "
                "move back with `.to('cuda')`."
            )
        if _validate:
            z_5d, was_4d = self._normalize_latent_for_decode(z, caller)
        else:
            was_4d = self._is_image_vae and z.ndim == 4
            z_5d = z.unsqueeze(2) if was_4d else z
        self._check_compute_supported(caller)

        in_qf_dt = _TORCH_TO_QF_VAE_DTYPE.get(z_5d.dtype)
        if in_qf_dt is None:
            z_in = z_5d.to(dtype=self._compute_dtype)
            in_qf_dt = _require_qf_vae_dtype(z_in.dtype, role="latent")
        else:
            z_in = z_5d
        if z_in.is_cuda and int(z_in.device.index or 0) != self._native_handle.device_id:
            z_in = z_in.to(device=torch.device("cuda", self._native_handle.device_id))
        if not z_in.is_contiguous():
            z_in = z_in.contiguous()

        out_qf_dt = _require_qf_vae_dtype(out_torch_dtype, role="output")

        is_real_cdll = isinstance(self._native_handle.lib, ctypes.CDLL)
        if z_in.is_cuda or (is_real_cdll and torch.cuda.is_available()):
            out_dev = torch.device("cuda", self._native_handle.device_id)
        else:
            out_dev = torch.device("cpu")

        flags = 0
        if apply_denorm:
            flags |= QF_VAE_FLAG_APPLY_LATENT_DENORM
        if int(z_in.shape[2]) == 1 and not self._is_image_vae:
            flags |= QF_VAE_FLAG_STILL_FRAME_SINGLE
        if not z_in.is_cuda:
            flags |= QF_VAE_FLAG_LATENT_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_VAE_FLAG_OUTPUT_IS_HOST

        params = self._native_handle.new_decode_params()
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
        opts_bytes = self._build_native_options_bytes(parallel_rank_pin=parallel_rank_pin)
        params.producer_stream = _resolve_vae_producer_stream(z_in)
        params.options_json = opts_bytes

        queried_dims, queried_bytes = self._native_handle.query_output_shape(params)
        out_shape = (
            queried_dims
            if all(d > 0 for d in queried_dims)
            else self.decode_output_shape(z_in.shape)
        )
        out_buf = torch.empty(out_shape, dtype=out_torch_dtype, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"Allocated output buffer ({buf_bytes} B) smaller than native required size ({queried_bytes} B)"
            )
        params.pixels_out = int(out_buf.data_ptr())
        params.pixels_out_capacity = buf_bytes
        self._native_handle.decode(params)
        return out_buf.squeeze(2) if was_4d else out_buf

    def decode(
        self,
        z: torch.Tensor,
        return_dict: bool = True,
        *,
        parallel_rank_pin: int | None = None,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        """Decode already-denormalized latents ``[B, C, (T,) H, W]`` into ImageNet-normalized samples."""
        if self._native_handle is not None:
            if isinstance(self._native_handle, _LazyNativeVaeHandle):
                self._native_handle._require_not_closed("decode()")
            if self.device.type != "cuda":
                raise RuntimeError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.decode() requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            z_5d, was_4d = self._normalize_latent_for_decode(z, "decode()")
            self._check_compute_supported("decode()")
            if self._ensure_native_or_fallback():
                sample = self._decode_native(
                    z_5d,
                    caller="decode()",
                    apply_denorm=False,
                    color_space=QF_VAE_COLOR_RAW,
                    out_torch_dtype=self._compute_dtype,
                    _validate=False,
                    parallel_rank_pin=parallel_rank_pin,
                )
                if was_4d:
                    sample = sample.squeeze(2)
                if not return_dict:
                    return (sample,)
                return DecoderOutput(sample=sample)

        if self._require_native or (
            self._checkpoint_info is not None and self._checkpoint_info.requires_native
        ):
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE.decode(): native CUDA execution is required and Python fallback is disabled."
            )

        z_5d, was_4d = self._normalize_latent_for_decode(z, "decode()")
        self._check_compute_supported("decode()")

        if self.arch == "sol":
            sample = self._decode_sol(z_5d)
        else:
            sample = self._decode_vit3d(z_5d)
        if was_4d:
            sample = sample.squeeze(2)

        if not return_dict:
            return (sample,)
        return DecoderOutput(sample=sample)

    def decode_tiled(
        self,
        z: torch.Tensor,
        *,
        tile_x: int | None = None,
        tile_y: int | None = None,
        overlap: int | None = None,
        tile_t: int | None = None,
        return_dict: bool = True,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        """Tiled decode with latent-grid ``tile_x``/``tile_y``/``overlap`` (supports ``overlap == 0``)."""
        if self._native_handle is not None:
            if isinstance(self._native_handle, _LazyNativeVaeHandle):
                self._native_handle._require_not_closed("decode_tiled()")
            if self.device.type != "cuda":
                raise RuntimeError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.decode_tiled() requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            z_5d, was_4d = self._normalize_latent_for_decode(z, "decode_tiled()")
            for name, val, min_val in (
                ("tile_x", tile_x, 1),
                ("tile_y", tile_y, 1),
                ("overlap", overlap, 0),
                ("tile_t", tile_t, 0),
            ):
                if val is not None:
                    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                        raise ValueError(f"{name} must be an int >= {min_val}, got {val!r}")
            self._check_compute_supported("decode_tiled()")
            if self._ensure_native_or_fallback():
                _b, _c, t_lat, h_lat, w_lat = (int(v) for v in z_5d.shape)
                if tile_x is not None or tile_y is not None:
                    th_lat = h_lat if tile_y is None else min(h_lat, int(tile_y))
                    tw_lat = w_lat if tile_x is None else min(w_lat, int(tile_x))
                    ov_lat = 0 if overlap is None else min(int(overlap), max(0, min(th_lat, tw_lat) - 1))
                else:
                    th_lat = 0
                    tw_lat = 0
                    ov_lat = 0
                tt_lat = 0 if (t_lat == 1 or tile_t is None or int(tile_t) == 0) else min(t_lat, int(tile_t))
                sample = self._decode_native(
                    z_5d,
                    caller="decode_tiled()",
                    apply_denorm=False,
                    color_space=QF_VAE_COLOR_RAW,
                    out_torch_dtype=self._compute_dtype,
                    tile_h=th_lat,
                    tile_w=tw_lat,
                    tile_overlap=ov_lat,
                    tile_t=tt_lat,
                    _validate=False,
                )
                if was_4d:
                    sample = sample.squeeze(2)
                if not return_dict:
                    return (sample,)
                return DecoderOutput(sample=sample)

        if self._require_native or (
            self._checkpoint_info is not None and self._checkpoint_info.requires_native
        ):
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE.decode_tiled(): native CUDA execution is required and Python fallback is disabled."
            )

        z_5d, was_4d = self._normalize_latent_for_decode(z, "decode_tiled()")
        self._check_compute_supported("decode_tiled()")

        if self.arch == "sol":
            h_lat, w_lat = z_5d.shape[-2], z_5d.shape[-1]
            th = h_lat if tile_y is None else max(1, min(h_lat, int(tile_y)))
            tw = w_lat if tile_x is None else max(1, min(w_lat, int(tile_x)))
            ov = 0 if overlap is None else max(0, int(overlap))
            ov_h = min(ov, max(0, th - 1))
            ov_w = min(ov, max(0, tw - 1))
            still_frame = z_5d.shape[2] == 1
            z_dev = z_5d.to(device=self.device, dtype=self._compute_dtype)
            budget = self._current_budget_bytes(self.device)
            if still_frame:
                z_rep = z_dev.repeat(1, 1, self.decoder.time_block, 1, 1)
                sample = self._decode_sol_spatial_tiled(
                    z_rep,
                    t_global_offset=0,
                    tile_h_lat=th,
                    tile_w_lat=tw,
                    overlap_h_lat=ov_h,
                    overlap_w_lat=ov_w,
                    budget_bytes=budget,
                    emit_t_len=1,
                )
            else:
                t_len = z_dev.shape[2]
                ct = t_len if tile_t is None else max(1, int(tile_t))
                parts: list[torch.Tensor] = []
                for t0 in range(0, t_len, ct):
                    parts.append(
                        self._decode_sol_spatial_tiled(
                            z_dev[:, :, t0 : t0 + ct, :, :],
                            t_global_offset=t0,
                            tile_h_lat=th,
                            tile_w_lat=tw,
                            overlap_h_lat=ov_h,
                            overlap_w_lat=ov_w,
                            budget_bytes=budget,
                        )
                    )
                sample = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
        else:
            ts_lat = tile_x if tile_x is not None else tile_y
            ts_px = self.tile_size if ts_lat is None else max(1, int(ts_lat)) * self.vae_ratio
            ov_px = (
                self.tile_overlap_min
                if overlap is None
                else min(max(0, int(overlap)) * self.vae_ratio, max(0, ts_px - self.vae_ratio))
            )
            sample = self._decode_vit3d(z_5d, tile_size=ts_px, overlap_min=ov_px, force_tiling=True)
        if was_4d:
            sample = sample.squeeze(2)

        if not return_dict:
            return (sample,)
        return DecoderOutput(sample=sample)

    def decode_normalized_latents_to_pixels(
        self,
        z_norm: torch.Tensor,
        *,
        clamp: bool = True,
        parallel_rank_pin: int | None = None,
    ) -> torch.Tensor:
        """End-to-end standalone decode: normalized latents -> FP32 ``[0, 1]`` RGB pixels."""
        z_5d, was_4d = self._normalize_latent_for_decode(z_norm, "decode_normalized_latents_to_pixels()")
        if self._native_handle is not None:
            if isinstance(self._native_handle, _LazyNativeVaeHandle):
                self._native_handle._require_not_closed("decode_normalized_latents_to_pixels()")
            if self.device.type != "cuda":
                raise RuntimeError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.decode_normalized_latents_to_pixels() requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            self._check_compute_supported("decode_normalized_latents_to_pixels()")
            if self._ensure_native_or_fallback():
                if clamp:
                    px = self._decode_native(
                        z_5d,
                        caller="decode_normalized_latents_to_pixels()",
                        apply_denorm=True,
                        color_space=QF_VAE_COLOR_RGB_01,
                        out_torch_dtype=torch.float32,
                        _validate=False,
                        parallel_rank_pin=parallel_rank_pin,
                    )
                else:
                    raw = self._decode_native(
                        z_5d,
                        caller="decode_normalized_latents_to_pixels()",
                        apply_denorm=True,
                        color_space=QF_VAE_COLOR_RAW,
                        out_torch_dtype=torch.float32,
                        _validate=False,
                        parallel_rank_pin=parallel_rank_pin,
                    )
                    px = self.denormalize_pixels(raw, clamp=False)
                return px.squeeze(2) if was_4d else px

        z_denorm = self.denormalize_latents(z_5d)
        raw = self.decode(z_denorm, return_dict=True).sample
        px = self.denormalize_pixels(raw, clamp=clamp)
        return px.squeeze(2) if was_4d else px

    def encode_pixels_to_normalized_latents(
        self,
        pixels_0_1: torch.Tensor,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """End-to-end standalone encode: ``[0, 1]`` RGB pixels -> normalized latents."""
        if not torch.isfinite(pixels_0_1).all():
            raise ValueError("Input pixel tensor contains non-finite (NaN/Inf) values")
        if (
            not sample
            and self._native_handle is not None
            and self._checkpoint_info is not None
            and self._checkpoint_info.requires_native
        ):
            self._check_compute_supported("encode_pixels_to_normalized_latents()")
            was_4d = pixels_0_1.ndim == 4
            x_5d = pixels_0_1.unsqueeze(2) if was_4d else pixels_0_1
            if x_5d.ndim != 5 or int(x_5d.shape[1]) != 3:
                raise ValueError(
                    f"Expected 4D [B, 3, H, W] or 5D [B, 3, T, H, W] pixels, got shape {tuple(pixels_0_1.shape)}"
                )
            x_norm = self.normalize_pixels(x_5d)
            lat = self._encode_native(
                x_norm,
                caller="encode_pixels_to_normalized_latents()",
                apply_norm=True,
            )
            return lat.squeeze(2) if was_4d else lat
        x_norm = self.normalize_pixels(pixels_0_1)
        posterior = self.encode(x_norm, return_dict=True).latent_dist
        raw_lat = posterior.sample(generator=generator) if sample else posterior.mode()
        return self.normalize_latents(raw_lat)

    # ── Checkpoint loading factory ───────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        torch_dtype: torch.dtype | str | None = None,
        dtype: torch.dtype | str | None = "auto",
        device: torch.device | str | None = None,
        attention_mode: str = "auto",
        vram_budget_bytes: int | None = None,
        pinned_memory: bool = False,
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        lazy: bool = True,
        tiling: bool = True,
        tile_size: int | None = None,
        tile_overlap_min: int | None = None,
        filename: str | None = None,
        source: str = "auto",
        revision: str | None = None,
        subfolder: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
        api_key: str | None = None,
        server_url: str | None = None,
        license_path: str | os.PathLike[str] | None = None,
        backend: str = "auto",
        parallel: ParallelConfig | Mapping[str, Any] | None = None,
        devices: Sequence[int] | None = None,
    ) -> QuantFuncMiniMaxH3VideoVAE:
        """Load a MiniMax-H3 Video/Image VAE from a ``.safetensors`` file or Hub repository."""
        eff_backend = resolve_vae_backend(backend)
        eff_par = normalize_parallel_config(parallel, devices=devices)
        if attention_mode not in _VALID_ATTENTION_MODES:
            raise ValueError(
                f"Unsupported attention_mode {attention_mode!r}; expected one of {sorted(_VALID_ATTENTION_MODES)}"
            )
        if not isinstance(lazy, bool):
            raise ValueError(f"lazy must be bool, got {lazy!r}")
        pinned_memory, offload_mode, vram_budget_mb = validate_runtime_memory_options(
            pinned_memory=pinned_memory,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
        )
        eff_budget_mb = _resolve_vae_vram_budget_mb(vram_budget_bytes, vram_budget_mb)
        eff_vram_budget_bytes = (
            vram_budget_bytes
            if vram_budget_bytes is not None
            else (vram_budget_mb << 20 if vram_budget_mb > 0 else None)
        )

        raw_path = Path(os.path.expanduser(os.fspath(pretrained_model_name_or_path)))
        if (raw_path.exists() or raw_path.is_symlink()) and not raw_path.is_dir():
            ckpt_path = raw_path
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

        info = detect_minimax_h3_vae_checkpoint(ckpt_path)

        if device is not None:
            target_device = torch.device(device)
            if (
                target_device.type == "cuda"
                and target_device.index is None
                and eff_par is not None
                and eff_par.devices
            ):
                target_device = torch.device("cuda", eff_par.primary_device)
        elif eff_par is not None and eff_par.devices and (torch.cuda.is_available() or eff_backend == "native"):
            target_device = torch.device("cuda", eff_par.primary_device)
        elif info.requires_native and torch.cuda.is_available():
            target_device = torch.device("cuda")
        else:
            target_device = torch.device("cpu")

        if torch_dtype is not None and dtype not in (None, "auto"):
            dt_a = resolve_vae_compute_dtype(torch_dtype, target_device)
            dt_b = resolve_vae_compute_dtype(dtype, target_device)
            if dt_a != dt_b:
                raise ValueError(f"Conflicting torch_dtype={torch_dtype!r} and dtype={dtype!r}")
            compute_dtype = dt_a
        else:
            compute_dtype = resolve_vae_compute_dtype(
                torch_dtype if torch_dtype is not None else dtype,
                target_device,
            )

        try:
            from safetensors import safe_open  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Loading MiniMax-H3 VAE checkpoints requires `safetensors`. "
                "Install `quantfunc[vae-fast]` or `pip install safetensors`."
            ) from exc

        _validate_regular_safetensors_path(ckpt_path)
        with safe_open(os.fspath(ckpt_path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())

            def _get(name: str) -> torch.Tensor:
                return sf.get_tensor(name)

            def _check_finite(t: torch.Tensor, name: str) -> torch.Tensor:
                if not torch.isfinite(t.float()).all():
                    raise ValueError(f"Checkpoint tensor {name!r} contains non-finite (NaN/Inf) values")
                return t

            prefix = info.prefix
            pqc_bias_key = (
                info.post_quant_conv_key[: -len(".weight")] + ".bias"
                if info.post_quant_conv_key is not None
                else None
            )
            qc_bias_key = (
                info.quant_conv_key[: -len(".weight")] + ".bias"
                if info.quant_conv_key is not None
                else None
            )

            # Resolve latents_mean / latents_std (priority: checkpoint tensor -> metadata -> default)
            lat_mean_list: list[float] | None = None
            lat_std_list: list[float] | None = None
            if "latents_mean" in keys:
                lm_raw = _check_finite(_get("latents_mean"), "latents_mean").float().reshape(-1)
                if lm_raw.numel() != info.latent_channels:
                    raise ValueError(
                        f"latents_mean length {lm_raw.numel()} != latent_channels {info.latent_channels}"
                    )
                lat_mean_list = lm_raw.tolist()
            if "latents_std" in keys:
                ls_raw = _check_finite(_get("latents_std"), "latents_std").float().reshape(-1)
                if ls_raw.numel() != info.latent_channels:
                    raise ValueError(
                        f"latents_std length {ls_raw.numel()} != latent_channels {info.latent_channels}"
                    )
                if not (ls_raw > 0).all():
                    raise ValueError("Checkpoint latents_std contains non-positive values")
                lat_std_list = ls_raw.tolist()

            eff_lm, eff_ls = _resolve_latents_stats(info, lat_mean_list, lat_std_list)
            _validate_fp32_latents_stats(info.latent_channels, eff_lm, eff_ls)
            native_handle = _try_load_native_vae_handle(
                info,
                ckpt_path,
                target_device,
                compute_dtype,
                dtype_arg=torch_dtype if torch_dtype is not None else dtype,
                attention_mode=attention_mode,
                eff_backend=eff_backend,
                vram_budget_bytes=None,
                latents_mean=eff_lm,
                latents_std=eff_ls,
                pinned_memory=pinned_memory,
                offload_mode=offload_mode,
                vram_budget_mb=eff_budget_mb,
                lazy=lazy,
                parallel_cfg=eff_par,
                cache_dir=cache_dir,
                api_key=api_key,
                server_url=server_url,
                license_path=license_path,
            )
            if native_handle is not None:
                try:
                    model = cls(
                        info,
                        attention_mode=attention_mode,
                        compute_dtype=compute_dtype,
                        tiling=tiling,
                        tile_size=tile_size,
                        tile_overlap_min=tile_overlap_min,
                        vram_budget_bytes=eff_vram_budget_bytes,
                        has_qc_bias=(qc_bias_key in keys) if qc_bias_key else False,
                        latents_mean=eff_lm,
                        latents_std=eff_ls,
                        native_handle=native_handle,
                        native_device=torch.device("cuda", native_handle.device_id),
                        checkpoint_path=ckpt_path,
                        require_native=((eff_backend == "native") or info.requires_native),
                    )
                    if target_device.type != "cuda" or _is_physical_cuda_device(
                        torch.device("cuda", native_handle.device_id)
                    ):
                        # Align device without overriding explicit dtype='auto' on lazy native handles
                        model.to(device=target_device)
                    model.eval()
                    return model
                except BaseException:
                    try:
                        native_handle.destroy()
                    except Exception:
                        pass
                    raise

            if info.requires_native:
                raise UnsupportedError(
                    "QuantFuncMiniMaxH3VideoVAE: sealed or 4-bit checkpoints require the native QuantFunc CUDA engine; "
                    "Python fallback is not supported."
                )

            block_biases = [
                {s: (f"{info.block_prefix}{i}.{s}.bias" in keys) for s in _BLOCK_LINEAR_SUFFIXES}
                for i in range(info.num_layers)
            ]

            model = cls(
                info,
                attention_mode=attention_mode,
                compute_dtype=compute_dtype,
                tiling=tiling,
                tile_size=tile_size,
                tile_overlap_min=tile_overlap_min,
                vram_budget_bytes=eff_vram_budget_bytes,
                has_x_emb_bias=(f"{prefix}x_embedder.bias" in keys),
                has_norm_out_bias=(f"{prefix}norm_out.bias" in keys),
                has_proj_out_bias=(f"{prefix}proj_out.bias" in keys),
                has_pqc_bias=(pqc_bias_key in keys) if pqc_bias_key else False,
                has_qc_bias=(qc_bias_key in keys) if qc_bias_key else False,
                block_biases=block_biases,
                latents_mean=lat_mean_list,
                latents_std=lat_std_list,
                checkpoint_path=ckpt_path,
                defer_encoder=True,
            )
            model._load_python_decoder_from_checkpoint(sf=sf, keys=keys)

        # Align remaining dense parameters/buffers uniformly to compute_dtype (INT8 & FP32 buffers locked)
        model.to(device=target_device, dtype=compute_dtype)
        model.eval()
        return model


__all__ = [
    "AutoencoderKLOutput",
    "CausalConv3d",
    "DEFAULT_LATENTS_MEAN",
    "DEFAULT_LATENTS_STD",
    "DecoderOutput",
    "DiagonalGaussianDistribution",
    "EncoderFCN3D",
    "H3VAECheckpointInfo",
    "H3VaeSpec",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "QuantFuncMiniMaxH3VideoVAE",
    "TemporalIsolatedGroupNorm",
    "detect_minimax_h3_vae_checkpoint",
    "resolve_vae_backend",
    "resolve_vae_compute_dtype",
]
