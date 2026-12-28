"""MiniMax-H3 VAE header probing, checkpoint detection, and constants."""

from __future__ import annotations

import copy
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

from quantfunc.core import memory as _memory
from quantfunc.core.checkpoint import (
    estimate_object_bytes,
    open_safetensors_header_with_slices,
    stat_identity_key,
)
from quantfunc.core.quant_ops import (
    DEFAULT_MAX_TILE_BATCH,
    MAX_CHECKPOINT_HEADER_BYTES,
    MAX_COMFY_QUANT_BYTES,
    Int8ConvRotLinear,
    QuantLinearMeta,
    ShiftedWindow3DPlan,
    parse_comfy_quant_entry,
    parse_global_fp8_quant_config,
    parse_quantization_metadata_map,
)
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


_logger = logging.getLogger(__name__)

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
    "crisp": "minimax_h3_crisp",
    "vit3d": "minimax_h3_native",
    "image_2d": "minimax_h3_image",
    "ph3_image": "minimax_ph3_image",
    "sealed_h3": "auto",
}

_DENSE_ST_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32"})

_FLOAT_ST_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32", "F64"})

_VALID_ATTENTION_MODES: frozenset[str] = frozenset(
    {"auto", "sdpa", "fp16", "bf16", "int8", "i4xi8", "int4_pv8", "int4", "sparse"}
)

_NATIVE_ONLY_ATTENTION_MODES: frozenset[str] = frozenset({"int8", "i4xi8", "int4_pv8", "int4"})

_H3_FP8_SCALE_SUFFIXES: tuple[str, ...] = (
    ".weight_scale",
    ".scale_weight",
    ".weight_scales",
    ".scales",
    ".weight_scale_inv",
    ".scale_inv",
)

_FP8_SCALE_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32"})

_FP8_SCALE_TORCH_DTYPES: dict[str, torch.dtype] = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
}

_FP8_MAX_BLOCK_SIZE: int = 4096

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

_UINT8_MAX: float = 255.0

_STRICT_ASCII_INT_RE = re.compile(r"[ ]*[+-]?[0-9]+[ ]*", flags=re.ASCII)

_SEALED_H3_VALID_RATIOS: frozenset[int] = frozenset({1, 4})

_SEALED_H3_VAE_ARCH_ALIASES: Mapping[str, tuple[int, str]] = {
    "minimax_h3_image": (1, "minimax_h3_image"),
    "vit2d": (1, "minimax_h3_image"),
    "image_2d": (1, "minimax_h3_image"),
    "minimax_ph3_image": (1, "minimax_ph3_image"),
    "ph3_vit": (1, "minimax_ph3_image"),
    "ph3_image": (1, "minimax_ph3_image"),
    "minimax_h3_native": (4, "minimax_h3_native"),
    "vit3d": (4, "minimax_h3_native"),
    "minimax_h3_sol": (4, "minimax_h3_sol"),
    "sol": (4, "minimax_h3_sol"),
    "minimax_h3_crisp": (4, "minimax_h3_crisp"),
    "crisp": (4, "minimax_h3_crisp"),
    "minimax_h3_dwd": (4, "minimax_h3_dwd"),
}

# Wire-protocol safetensors __metadata__ namespace prefix for CrispVAE BYOW checkpoints.
_CRISP_META_NS: str = "te" + "la" + "."
_CRISP_HEAD_PREFIXES: tuple[str, ...] = ("anchor.", "detail.", "tap_gate.", "tap_up.")
_CRISP_FORBIDDEN_QUANT_SUFFIXES: tuple[str, ...] = (
    ".comfy_quant",
    ".weight_scale",
    ".qweight",
    ".weight_scale_2",
    ".input_scale",
)


def _build_crisp_expected_tensors() -> dict[str, list[int]]:
    exp: dict[str, list[int]] = {
        "anchor.k_proj.weight": [256, 2048],
        "anchor.query": [4, 64],
        "anchor.proj.weight": [512, 6144],
        "anchor.proj.bias": [512],
        "detail.detail_in.weight": [3072, 2048],
        "detail.detail_in.bias": [3072],
        "detail.rgb_q_proj.weight": [48, 3, 1, 1],
        "detail.rgb_q_proj.bias": [48],
        "detail.up_h.weight": [96, 48, 1, 1],
        "detail.up_h.bias": [96],
        "detail.rgb_h_proj.weight": [24, 3, 1, 1],
        "detail.rgb_h_proj.bias": [24],
        "detail.up_f.weight": [64, 24, 1, 1],
        "detail.up_f.bias": [64],
        "detail.rgb_f_proj.weight": [16, 3, 1, 1],
        "detail.rgb_f_proj.bias": [16],
        "detail.f_blocks.0.dw.weight": [16, 1, 3, 3],
        "detail.f_blocks.0.dw.bias": [16],
        "detail.f_blocks.0.tdw.w": [3, 16, 1, 1],
        "detail.f_blocks.0.pw1.weight": [32, 16, 1, 1],
        "detail.f_blocks.0.pw1.bias": [32],
        "detail.f_blocks.0.pw2.weight": [16, 32, 1, 1],
        "detail.f_blocks.0.pw2.bias": [16],
        "detail.out_conv.weight": [3, 16, 3, 3],
        "detail.out_conv.bias": [3],
    }
    for i in range(3):
        exp[f"anchor.convs.{i}.weight"] = [512, 512, 3, 3]
        exp[f"anchor.convs.{i}.bias"] = [512]
        exp[f"anchor.norms.{i}.weight"] = [512]
        exp[f"anchor.norms.{i}.bias"] = [512]
    for i in range(2):
        exp[f"tap_gate.{i}.weight"] = [512, 2560]
        exp[f"tap_gate.{i}.bias"] = [512]
        exp[f"tap_up.{i}.weight"] = [2048, 512]
        exp[f"tap_up.{i}.bias"] = [2048]
    for i in range(4):
        exp[f"detail.q_blocks.{i}.conv.weight"] = [48, 48, 3, 3]
        exp[f"detail.q_blocks.{i}.conv.bias"] = [48]
        exp[f"detail.q_blocks.{i}.tconv.mix.weight"] = [48, 144, 1, 1]
        exp[f"detail.q_blocks.{i}.tconv.mix.bias"] = [48]
        exp[f"detail.q_blocks.{i}.norm.weight"] = [48]
        exp[f"detail.q_blocks.{i}.norm.bias"] = [48]
    for i in range(2):
        exp[f"detail.h_blocks.{i}.conv.weight"] = [24, 24, 3, 3]
        exp[f"detail.h_blocks.{i}.conv.bias"] = [24]
        exp[f"detail.h_blocks.{i}.tconv.mix.weight"] = [24, 72, 1, 1]
        exp[f"detail.h_blocks.{i}.tconv.mix.bias"] = [24]
        exp[f"detail.h_blocks.{i}.norm.weight"] = [24]
        exp[f"detail.h_blocks.{i}.norm.bias"] = [24]
    return exp


_CRISP_EXPECTED_TENSORS: dict[str, list[int]] = _build_crisp_expected_tensors()


def _parse_strict_pos_ascii_int(raw: Any, name: str) -> int:
    if not isinstance(raw, str) or not raw or not raw.isascii() or not raw.isdigit():
        raise ValueError(f"CrispVAE metadata {name!r} must be a positive ASCII integer, got {raw!r}")
    val = int(raw)
    if val <= 0:
        raise ValueError(f"CrispVAE metadata {name!r} must be > 0, got {raw!r}")
    return val


def _has_crisp_vae_signature(
    metadata: Mapping[str, Any] | None,
    tensors: Mapping[str, Any],
) -> bool:
    if isinstance(metadata, Mapping) and any(
        isinstance(k, str) and k.startswith(_CRISP_META_NS) for k in metadata
    ):
        return True
    for k in tensors:
        for pfx in ("", "decoder."):
            for cp in _CRISP_HEAD_PREFIXES:
                if k.startswith(pfx + cp):
                    return True
    return False


def _validate_crisp_vae_checkpoint(
    metadata: Mapping[str, Any] | None,
    tensors: Mapping[str, Any],
    prefix: str,
    arch: str,
    num_layers: int,
    dim: int,
    ffn_dim: int,
    latent_channels: int,
    out_channels: int,
    vae_ratio: int,
    vae_ratio_t: int,
    pqc_key: str | None,
    pqc_ndim: int,
    has_encoder: bool,
    conv_in_ndim: int,
    qc_key: str | None,
) -> None:
    if (
        "audio_vae.decoder.conv_in.conv.weight" in tensors
        or "audio_vae.decoder.conv_in.weight" in tensors
        or "vocoder.vocoder.resblocks.0.convs1.0.weight" in tensors
        or "vocoder.resblocks.0.convs1.0.weight" in tensors
        or "decoder.conv_in_x_t.weight" in tensors
        or "decoder.conv_in.conv.weight" in tensors
    ):
        raise ValueError("Mixed LTX and CrispVAE checkpoint header is not supported")
    if arch != "sol":
        raise ValueError(f"CrispVAE requires Sol backbone blocks, got arch={arch!r}")
    if (dim, ffn_dim, latent_channels, out_channels, vae_ratio, vae_ratio_t) != (2048, 8192, 24, 3, 16, 4):
        raise ValueError(
            f"CrispVAE geometry mismatch dim={dim}, ffn={ffn_dim}, z={latent_channels}, "
            f"out={out_channels}, ratio=({vae_ratio},{vae_ratio_t})"
        )
    if pqc_key is None or pqc_ndim not in (2, 5):
        raise ValueError("CrispVAE requires 2D [24,24] or 5D [24,24,1,1,1] post_quant_conv.weight")
    if qc_key is not None and tuple(tensors[qc_key]["shape"]) not in ((48, 48), (48, 48, 1, 1, 1)):
        raise ValueError("CrispVAE requires 2D [48,48] or 5D [48,48,1,1,1] quant_conv.weight")
    if not isinstance(metadata, Mapping):
        raise ValueError("CrispVAE requires __metadata__ dictionary")

    def _mget(field: str) -> Any:
        return metadata.get(f"{_CRISP_META_NS}{field}")

    arch_val = _mget("arch")
    if arch_val != "h3_perceiver_fast_vae":
        raise ValueError(f"Invalid CrispVAE metadata 'arch'={arch_val!r}")
    nl_key = f"{_CRISP_META_NS}num_layers"
    if nl_key in metadata:
        meta_nl = _parse_strict_pos_ascii_int(metadata[nl_key], "num_layers")
        if meta_nl != num_layers:
            raise ValueError(f"CrispVAE metadata 'num_layers'={meta_nl} != actual blocks {num_layers}")
    tap_at = _parse_strict_pos_ascii_int(_mget("tap_at"), "tap_at")
    if tap_at != 20 or not (1 <= tap_at < num_layers):
        raise ValueError(f"Unsupported CrispVAE metadata 'tap_at'={tap_at} (num_layers={num_layers})")
    q_dil_val = _mget("q_dil")
    if q_dil_val != "1,1,2,4":
        raise ValueError(f"Unsupported CrispVAE metadata 'q_dil'={q_dil_val!r}")
    f_depth_val = _mget("f_depth")
    if f_depth_val != "1":
        raise ValueError(f"Unsupported CrispVAE metadata 'f_depth'={f_depth_val!r}")
    use_anchor_val = _mget("use_anchor")
    if use_anchor_val != "1":
        raise ValueError(f"CrispVAE requires metadata 'use_anchor'='1', got {use_anchor_val!r}")
    use_detail_val = _mget("use_detail")
    if use_detail_val != "1":
        raise ValueError(f"CrispVAE requires metadata 'use_detail'='1', got {use_detail_val!r}")
    he_key = f"{_CRISP_META_NS}has_encoder"
    if he_key in metadata:
        he_val = metadata[he_key]
        if he_val not in ("0", "1"):
            raise ValueError(f"Invalid CrispVAE metadata 'has_encoder'={he_val!r}")
        if he_val == "1" and (not has_encoder or conv_in_ndim != 5 or qc_key is None):
            raise ValueError("CrispVAE metadata 'has_encoder'='1' but 5D encoder/quant_conv missing")
        has_any_enc_or_qc_key = has_encoder or qc_key is not None or any(
            k.startswith(("encoder.", "quant_conv.", f"{prefix}encoder.", f"{prefix}quant_conv."))
            for k in tensors
        )
        if he_val == "0" and has_any_enc_or_qc_key:
            raise ValueError(
                "CrispVAE metadata 'has_encoder'='0' conflicts with present encoder/quant_conv weights"
            )

    crisp_keys = {
        k
        for k in tensors
        if any(k.startswith(p + cp) for p in ("", "decoder.") for cp in _CRISP_HEAD_PREFIXES)
    }
    for k in sorted(crisp_keys):
        if k.endswith(_CRISP_FORBIDDEN_QUANT_SUFFIXES):
            raise ValueError(f"CrispVAE head tensor {k!r} must not be quantized")
    expected_full = {f"{prefix}{rk}": sh for rk, sh in _CRISP_EXPECTED_TENSORS.items()}
    extra = sorted(crisp_keys - expected_full.keys())
    if extra:
        raise ValueError(f"Unexpected CrispVAE head tensor(s): {extra[:4]!r}")
    missing = sorted(expected_full.keys() - crisp_keys)
    if missing:
        raise ValueError(f"Missing required CrispVAE head tensor(s): {missing[:4]!r}")
    for k, exp_shape in expected_full.items():
        ent = tensors[k]
        if ent.get("dtype") not in _DENSE_ST_DTYPES:
            raise ValueError(f"CrispVAE head tensor {k!r} must have float dtype, got {ent.get('dtype')!r}")
        if ent.get("shape") != exp_shape:
            raise ValueError(f"CrispVAE head tensor {k!r} shape {ent.get('shape')!r} != {exp_shape!r}")

def _resolve_sealed_h3_temporal_ratio(
    metadata: Mapping[str, Any] | None,
    *,
    default_ratio_t: int = 4,
) -> tuple[int, str | None]:
    """Fail-closed 3-scope sealed MiniMax-H3 VAE temporal ratio & canonical arch hint resolver."""
    if metadata is None:
        return (int(default_ratio_t), None)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"Invalid sealed H3 VAE metadata: expected mapping, got {type(metadata).__name__}")

    scopes: list[tuple[str, Mapping[str, Any]]] = [("metadata", metadata)]
    if "minimax_h3_video_vae" in metadata:
        raw_h3 = metadata["minimax_h3_video_vae"]
        if isinstance(raw_h3, str):
            try:
                parsed_h3 = json.loads(raw_h3, parse_constant=_reject_json_constant)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"Malformed minimax_h3_video_vae metadata: {exc}") from exc
            if not isinstance(parsed_h3, dict):
                raise ValueError("minimax_h3_video_vae metadata must be a JSON object")
            meta_cfg: dict[str, Any] = parsed_h3
        elif isinstance(raw_h3, dict):
            meta_cfg = raw_h3
        else:
            raise ValueError(
                f"Invalid minimax_h3_video_vae metadata type: expected str or dict, got {type(raw_h3).__name__}"
            )
        scopes.append(("minimax_h3_video_vae", meta_cfg))
        if "source_config" in meta_cfg:
            src_cfg = meta_cfg["source_config"]
            if not isinstance(src_cfg, dict):
                raise ValueError(
                    f"Invalid minimax_h3_video_vae.source_config: expected dict, got {type(src_cfg).__name__}"
                )
            scopes.append(("source_config", src_cfg))

    derived_ratios: set[int] = set()
    canonical_arches: set[str] = set()

    for scope_name, scope_map in scopes:
        if "vae_arch" in scope_map:
            raw_arch = scope_map["vae_arch"]
            if not isinstance(raw_arch, str) or not raw_arch.strip():
                raise ValueError(
                    f"Invalid vae_arch in sealed H3 VAE {scope_name}: expected non-empty string, got {raw_arch!r}"
                )
            norm_arch = raw_arch.strip().lower()
            resolved = _SEALED_H3_VAE_ARCH_ALIASES.get(norm_arch)
            if resolved is None:
                raise ValueError(
                    f"Unknown sealed H3 VAE vae_arch {raw_arch!r} in {scope_name}"
                )
            ratio_from_arch, canon_arch = resolved
            derived_ratios.add(ratio_from_arch)
            canonical_arches.add(canon_arch)

        if "vae_ratio_t" in scope_map:
            raw_rt = scope_map["vae_ratio_t"]
            if type(raw_rt) is int:
                parsed_rt = raw_rt
            elif isinstance(raw_rt, str) and _STRICT_ASCII_INT_RE.fullmatch(raw_rt) is not None:
                parsed_rt = int(raw_rt.strip())
            else:
                raise ValueError(
                    f"Invalid vae_ratio_t in sealed H3 VAE {scope_name}: expected strict int or ASCII int string, got {raw_rt!r}"
                )
            if parsed_rt not in _SEALED_H3_VALID_RATIOS:
                raise ValueError(
                    f"Unsupported vae_ratio_t={parsed_rt!r} in sealed H3 VAE {scope_name}; expected one of {sorted(_SEALED_H3_VALID_RATIOS)}"
                )
            derived_ratios.add(parsed_rt)

        if "not_video" in scope_map:
            raw_nv = scope_map["not_video"]
            if isinstance(raw_nv, bool):
                nv_flag = raw_nv
            elif isinstance(raw_nv, str) and raw_nv.strip().lower() in ("true", "false", "1", "0"):
                nv_flag = raw_nv.strip().lower() in ("true", "1")
            else:
                raise ValueError(
                    f"Invalid not_video in sealed H3 VAE {scope_name}: expected bool or 'true'/'false'/'1'/'0', got {raw_nv!r}"
                )
            derived_ratios.add(1 if nv_flag else 4)

    if len(canonical_arches) > 1:
        raise ValueError(
            f"Conflicting sealed H3 VAE architecture hints across metadata scopes: {sorted(canonical_arches)}"
        )
    if len(derived_ratios) > 1:
        raise ValueError(
            f"Conflicting sealed H3 VAE metadata hints for vae_ratio_t across metadata scopes: {sorted(derived_ratios)}"
        )
    if len(derived_ratios) == 1:
        return (next(iter(derived_ratios)), next(iter(canonical_arches)) if canonical_arches else None)
    return (int(default_ratio_t), None)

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
    is_fp8: bool = False
    encoder_conv_in_ndim: int = 5
    sealed_arch_hint: str | None = None

    @property
    def requires_native(self) -> bool:
        return bool(self.is_sealed or self.is_4bit or self.is_fp8 or self.arch == "crisp")

def _normalize_sparse_attention(value: Any) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm == "auto":
            return "auto"
        if norm in ("on", "true"):
            return "on"
        if norm in ("off", "false"):
            return "off"
    raise ValueError(
        f"Unsupported sparse_attention {value!r}; expected bool or one of 'auto', 'on', 'off', 'true', 'false'"
    )

def _validate_attention_and_sparse(attention_mode: Any, sparse_attention: Any) -> tuple[str, str]:
    if not isinstance(attention_mode, str) or attention_mode not in _VALID_ATTENTION_MODES:
        raise ValueError(
            f"Unsupported attention_mode {attention_mode!r}; expected one of {sorted(_VALID_ATTENTION_MODES)}"
        )
    norm_sparse = _normalize_sparse_attention(sparse_attention)
    if attention_mode == "sparse" and norm_sparse == "off":
        raise ValueError(
            "Conflicting VAE options: attention_mode='sparse' cannot be combined with sparse_attention='off'/False"
        )
    return attention_mode, norm_sparse

def _options_require_native(attention_mode: str, sparse_attention: str) -> bool:
    return (attention_mode in _NATIVE_ONLY_ATTENTION_MODES) or (sparse_attention == "on")

def _validate_fp8_scale_shape(
    shape: Sequence[int],
    out_f: int,
    in_f: int,
    *,
    block_size_n: int = 0,
    block_size_k: int = 0,
    group_size: int = 0,
    key: str = "",
) -> None:
    sh = tuple(shape)
    for d in sh:
        if type(d) is not int or d <= 0:
            raise ValueError(f"Invalid FP8 scale shape {list(sh)!r} for {key!r}")
    if block_size_n != 0 or block_size_k != 0:
        if (
            type(block_size_n) is not int
            or type(block_size_k) is not int
            or not (1 <= block_size_n <= _FP8_MAX_BLOCK_SIZE)
            or not (1 <= block_size_k <= _FP8_MAX_BLOCK_SIZE)
        ):
            raise ValueError(
                f"Invalid FP8 weight_block_size [{block_size_n!r}, {block_size_k!r}] for {key!r}"
            )
        exp_sn = (out_f + block_size_n - 1) // block_size_n
        exp_sk = (in_f + block_size_k - 1) // block_size_k
        if sh != (exp_sn, exp_sk):
            raise ValueError(
                f"Invalid blockwise FP8 scale shape {list(sh)!r} for {key!r}; "
                f"expected [{exp_sn}, {exp_sk}] for weight [{out_f}, {in_f}] and block [{block_size_n}, {block_size_k}]"
            )
        return
    if group_size != 0:
        if type(group_size) is not int or not (1 <= group_size <= _FP8_MAX_BLOCK_SIZE):
            raise ValueError(f"Invalid FP8 group_size {group_size!r} for {key!r}")
        exp_sk_row = (in_f + group_size - 1) // group_size
        if len(sh) == 2 and sh[0] == out_f and sh[1] == exp_sk_row:
            bn, bk = 1, group_size
        else:
            bn, bk = group_size, group_size
        exp_sn = (out_f + bn - 1) // bn
        exp_sk = (in_f + bk - 1) // bk
        if sh != (exp_sn, exp_sk):
            raise ValueError(
                f"Invalid grouped FP8 scale shape {list(sh)!r} for {key!r}; "
                f"expected [{exp_sn}, {exp_sk}] for weight [{out_f}, {in_f}] and group_size={group_size}"
            )
        return
    ndim = len(sh)
    if ndim == 0:
        return
    if ndim == 1:
        if sh[0] in (1, out_f):
            return
        raise ValueError(f"Invalid 1D FP8 scale shape {list(sh)!r} for {key!r} (out_features={out_f})")
    if ndim == 2:
        sn, sk = sh
        if (sn == 1 and sk == 1) or (sn == out_f and sk == 1) or (sn == 1 and sk == in_f):
            return
        if sn == out_f and sk > 1:
            if (in_f % sk) == 0 and 1 <= (in_f // sk) <= _FP8_MAX_BLOCK_SIZE:
                return
            raise ValueError(
                f"Invalid PerKGroup FP8 scale shape {list(sh)!r} for {key!r} (weight [{out_f}, {in_f}])"
            )
        if sn > 1 and sk > 1:
            if (
                (out_f % sn) == 0
                and (in_f % sk) == 0
                and 1 <= (out_f // sn) <= _FP8_MAX_BLOCK_SIZE
                and 1 <= (in_f // sk) <= _FP8_MAX_BLOCK_SIZE
            ):
                return
            raise ValueError(
                f"Invalid Block2D FP8 scale shape {list(sh)!r} for {key!r} (weight [{out_f}, {in_f}])"
            )
        raise ValueError(f"Invalid 2D FP8 scale shape {list(sh)!r} for {key!r} (weight [{out_f}, {in_f}])")
    raise ValueError(f"Invalid rank-{ndim} FP8 scale shape {list(sh)!r} for {key!r}")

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

_H3_VAE_SPEC_CACHE_MAX_ENTRIES: int = 16
_H3_VAE_SPEC_CACHE_MAX_BYTES: int = 10 << 20  # 10 MiB
_H3_VAE_SPEC_CACHE: OrderedDict[
    tuple[str, int, int, int, int],
    tuple[H3VAECheckpointInfo, bool, int],
] = OrderedDict()
_H3_VAE_SPEC_CACHE_CUR_BYTES: int = 0
_H3_VAE_SPEC_CACHE_LOCK = threading.Lock()


def clear_h3_vae_spec_cache() -> None:
    """Clear the bounded ``stat4``-keyed MiniMax-H3 VAE checkpoint spec LRU."""
    global _H3_VAE_SPEC_CACHE_CUR_BYTES
    with _H3_VAE_SPEC_CACHE_LOCK:
        _H3_VAE_SPEC_CACHE.clear()
        _H3_VAE_SPEC_CACHE_CUR_BYTES = 0


if __name__ == "quantfunc.models._h3_vae.header_probe":
    _memory.register_vram_cache_cleaner(
        "h3_vae_spec_cache",
        lambda mode, dev_id: clear_h3_vae_spec_cache() if (mode == "release_all" and dev_id is None) else None,
    )


def _get_cached_h3_vae_spec(
    key: tuple[str, int, int, int, int],
    *,
    require_validated_scales: bool,
) -> H3VAECheckpointInfo | None:
    with _H3_VAE_SPEC_CACHE_LOCK:
        entry = _H3_VAE_SPEC_CACHE.get(key)
        if entry is None:
            return None
        cached_info, cached_validated, _est_bytes = entry
        # Weak (validate_scales=False) entry MUST NEVER satisfy strong (validate_scales=True) lookup.
        if require_validated_scales and not cached_validated:
            return None
        _H3_VAE_SPEC_CACHE.move_to_end(key)
        return copy.deepcopy(cached_info)


def _put_cached_h3_vae_spec(
    key: tuple[str, int, int, int, int],
    info: H3VAECheckpointInfo,
    *,
    validated_scales: bool,
) -> None:
    global _H3_VAE_SPEC_CACHE_CUR_BYTES
    cloned = copy.deepcopy(info)
    est_bytes = estimate_object_bytes(cloned)
    if est_bytes <= 0 or est_bytes > _H3_VAE_SPEC_CACHE_MAX_BYTES:
        return
    with _H3_VAE_SPEC_CACHE_LOCK:
        old = _H3_VAE_SPEC_CACHE.pop(key, None)
        if old is not None:
            _H3_VAE_SPEC_CACHE_CUR_BYTES -= old[2]
            if old[1] and not validated_scales:
                # Preserve stronger validated_scales=True entry instead of downgrading.
                validated_scales = True
                cloned = old[0]
                est_bytes = old[2]
        while _H3_VAE_SPEC_CACHE and (
            len(_H3_VAE_SPEC_CACHE) >= _H3_VAE_SPEC_CACHE_MAX_ENTRIES
            or _H3_VAE_SPEC_CACHE_CUR_BYTES + est_bytes > _H3_VAE_SPEC_CACHE_MAX_BYTES
        ):
            _, evicted = _H3_VAE_SPEC_CACHE.popitem(last=False)
            _H3_VAE_SPEC_CACHE_CUR_BYTES -= evicted[2]
        _H3_VAE_SPEC_CACHE[key] = (cloned, bool(validated_scales), est_bytes)
        _H3_VAE_SPEC_CACHE_CUR_BYTES += est_bytes


def detect_minimax_h3_vae_checkpoint(
    path: str | os.PathLike[str],
    *,
    validate_scales: bool = True,
) -> H3VAECheckpointInfo:
    """Strictly inspect a MiniMax-H3 VAE ``.safetensors`` header and validate trust boundaries.

    Architecture and layer count are derived exclusively from actual contiguous tensor keys
    (never trusting ``__metadata__["minimax_h3_video_vae"]`` ``num_layers``).
    """
    p = os.fspath(path)
    pre_key = stat_identity_key(p, follow_symlinks=True)
    if pre_key is not None:
        cached = _get_cached_h3_vae_spec(pre_key, require_validated_scales=bool(validate_scales))
        if cached is not None:
            return cached

    fd_id_box: list[tuple[str, int, int, int, int] | None] = []

    def _detect_open() -> H3VAECheckpointInfo:
        with open_safetensors_header_with_slices(
            p,
            slice_predicate=lambda k: k.endswith(".comfy_quant"),
            max_header_bytes=MAX_CHECKPOINT_HEADER_BYTES,
            max_slice_bytes=MAX_COMFY_QUANT_BYTES,
            validate_offsets=True,
            _fd_identity_out=fd_id_box,
        ) as (header, cq_raw_map, read_tensors):
            metadata = header.get("__metadata__")
            if metadata is not None and not isinstance(metadata, dict):
                raise ValueError(f"Invalid __metadata__ in {p!r}")

            tensors: dict[str, dict[str, Any]] = {
                k: v for k, v in header.items() if k != "__metadata__"
            }
            if not tensors:
                raise ValueError(f"Safetensors checkpoint {p!r} contains no tensors")

            # Never let sealed-header detection preempt a Crisp signature (force fail-closed Crisp validation!).
            if _is_sealed_h3_video_vae_header(metadata, tensors) and not _has_crisp_vae_signature(metadata, tensors):
                enc_in_sh = tensors["encoder.conv_in.weight"]["shape"]
                enc_out_sh = tensors["encoder.conv_out.weight"]["shape"]
                in_channels = int(enc_in_sh[1])
                latent_channels = int(enc_out_sh[0]) // 2
                vae_ratio = math.prod(_DEFAULT_ENCODER_SPACE_DOWN)
                ratio_t, _sealed_arch_hint = _resolve_sealed_h3_temporal_ratio(
                    metadata,
                    default_ratio_t=math.prod(_DEFAULT_ENCODER_TIME_DOWN),
                )
                vae_ratio_t = int(ratio_t)
                try:
                    in_channels, enc_ch, enc_mult, enc_sd, enc_td, enc_res = _probe_encoder_config(
                        tensors, {}, vae_ratio, vae_ratio_t
                    )
                except ValueError:
                    enc_ch = int(enc_in_sh[0])
                    enc_mult = _DEFAULT_ENCODER_CH_MULT
                    enc_sd = _DEFAULT_ENCODER_SPACE_DOWN
                    enc_td = (1,) * len(enc_mult) if vae_ratio_t == 1 else _DEFAULT_ENCODER_TIME_DOWN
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
                    clip_length=1 if vae_ratio_t == 1 else _DEFAULT_CLIP_LENGTH,
                    token_drop=0 if vae_ratio_t == 1 else _DEFAULT_TOKEN_DROP,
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
                    encoder_conv_in_ndim=len(enc_in_sh),
                    sealed_arch_hint=_sealed_arch_hint,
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
            conv_in_ndim = 5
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

            if _has_crisp_vae_signature(metadata, tensors):
                _validate_crisp_vae_checkpoint(
                    metadata,
                    tensors,
                    prefix,
                    arch,
                    num_layers,
                    dim,
                    ffn_dim,
                    latent_channels,
                    out_channels,
                    vae_ratio,
                    vae_ratio_t,
                    pqc_key,
                    pqc_ndim,
                    has_encoder,
                    conv_in_ndim,
                    qc_key,
                )
                arch = "crisp"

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
            global_fp8_bn, global_fp8_bk = parse_global_fp8_quant_config(metadata)
            quant_meta_map = parse_quantization_metadata_map(metadata, allow_4bit=True, allow_fp8=True)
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
                parsed_cq_map[layer_base] = parse_comfy_quant_entry(
                    raw_b, in_features=in_f, allow_4bit=True, allow_fp8=True
                )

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
            any_fp8 = False
            any_i8 = False
            any_convrot = False
            convrot_gs_set: set[int] = set()
            dense_dtypes_seen: list[str] = []
            fp8_scale_checks: list[tuple[str, str, tuple[int, ...]]] = []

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
                        if qmeta is not None and qmeta.is_fp8:
                            raise ValueError(
                                f"Unsupported FP8 quantization format {qmeta.fmt!r} for INT8 weight {w_key!r} in {p!r}"
                            )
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
                    elif w_dt == "F8_E4M3":
                        if qmeta is not None and not qmeta.is_fp8:
                            raise ValueError(
                                f"Unsupported quantization format {qmeta.fmt!r} for FP8 weight {w_key!r} in {p!r}"
                            )
                        any_fp8 = True
                        eff_bn = qmeta.block_size_n if qmeta is not None else 0
                        eff_bk = qmeta.block_size_k if qmeta is not None else 0
                        eff_gs = qmeta.group_size if qmeta is not None else 0
                        # Match native engine loader precedence: global weight_block_size fills missing per-layer
                        # block_size_n/block_size_k even when per-layer group_size is set, and block_size takes precedence.
                        if eff_bn == 0 and eff_bk == 0 and global_fp8_bn > 0 and global_fp8_bk > 0:
                            eff_bn = global_fp8_bn
                            eff_bk = global_fp8_bk
                        candidate_scale_keys = [
                            *(f"{base_k}{suf}" for suf in _H3_FP8_SCALE_SUFFIXES),
                            *(f"{base_k}.weight{suf}" for suf in _H3_FP8_SCALE_SUFFIXES),
                        ]
                        found_fp8_scale = False
                        for sc_key in candidate_scale_keys:
                            sc_entry = tensors.get(sc_key)
                            if sc_entry is None:
                                continue
                            sc_dt = str(sc_entry["dtype"])
                            if sc_dt not in _FP8_SCALE_DTYPES:
                                raise ValueError(
                                    f"Invalid FP8 scale dtype {sc_dt!r} for {sc_key!r}; expected one of {sorted(_FP8_SCALE_DTYPES)}"
                                )
                            sc_sh = tuple(sc_entry["shape"])
                            _validate_fp8_scale_shape(
                                sc_sh,
                                out_f,
                                in_f,
                                block_size_n=eff_bn,
                                block_size_k=eff_bk,
                                group_size=eff_gs,
                                key=sc_key,
                            )
                            fp8_scale_checks.append((sc_key, sc_dt, tuple(int(d) for d in sc_sh)))
                            found_fp8_scale = True
                        if not found_fp8_scale and (eff_bn != 0 or eff_bk != 0 or eff_gs != 0):
                            raise ValueError(
                                f"FP8 layer {base_k!r} specifies block/group size without a companion scale tensor in {p!r}"
                            )
                        if qmeta is None:
                            qmeta = QuantLinearMeta(
                                fmt="float8_e4m3fn",
                                convrot=False,
                                convrot_groupsize=0,
                                block_size_n=eff_bn,
                                block_size_k=eff_bk,
                                group_size=eff_gs,
                            )
                        elif eff_bn != qmeta.block_size_n or eff_bk != qmeta.block_size_k:
                            qmeta = QuantLinearMeta(
                                fmt=qmeta.fmt,
                                convrot=False,
                                convrot_groupsize=0,
                                block_size_n=eff_bn,
                                block_size_k=eff_bk,
                                group_size=qmeta.group_size,
                            )
                        layer_quant[base_k] = qmeta
                    elif w_dt in _DENSE_ST_DTYPES:
                        if qmeta is not None and qmeta.is_fp8:
                            raise ValueError(
                                f"Unsupported FP8 quantization format {qmeta.fmt!r} for dense {w_dt} weight {w_key!r} in {p!r}"
                            )
                        dense_dtypes_seen.append(w_dt)
                    else:
                        raise ValueError(f"Unsupported weight dtype {w_dt!r} for {w_key} in {p!r}")

            if validate_scales and fp8_scale_checks:
                raw_scales = read_tensors([sc_key for sc_key, _sc_dt, _sc_sh in fp8_scale_checks])
                for sc_key, sc_dt, sc_sh in fp8_scale_checks:
                    raw_b = raw_scales[sc_key]
                    tdt = _FP8_SCALE_TORCH_DTYPES[sc_dt]
                    sc_t = torch.frombuffer(bytearray(raw_b), dtype=tdt)
                    exp_numel = math.prod(sc_sh) if sc_sh else 1
                    if sc_t.numel() <= 0 or sc_t.numel() != exp_numel:
                        raise ValueError(
                            f"Invalid FP8 scale payload size for {sc_key!r}: got {sc_t.numel()}, expected {exp_numel}"
                        )
                    if not bool(torch.isfinite(sc_t).all().item()) or not bool((sc_t > 0).all().item()):
                        raise ValueError(
                            f"Invalid FP8 scale values for {sc_key!r}: all scale entries must be finite and > 0"
                        )

        if any_4bit:
            quant = "nvfp4" if any_nvfp4 else "int4"
            convrot_groupsize = next(iter(sorted(convrot_gs_set))) if convrot_gs_set else 0
        elif any_fp8 and not any_i8:
            quant = "fp8"
            convrot_groupsize = 0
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
            is_fp8=any_fp8,
            encoder_conv_in_ndim=conv_in_ndim,
        )

    info = _detect_open()
    fd_key = fd_id_box[-1] if fd_id_box else None
    if pre_key is not None and fd_key is not None and pre_key == fd_key:
        post_key = stat_identity_key(p, follow_symlinks=True)
        if post_key == pre_key:
            _put_cached_h3_vae_spec(pre_key, info, validated_scales=bool(validate_scales))
    return copy.deepcopy(info)
