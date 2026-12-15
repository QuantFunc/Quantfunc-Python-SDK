#!/usr/bin/env python3
"""Offline streaming non-NVFP4 converter for QuantFunc Fast CLIP checkpoints.

Supports ``int8_convrot`` and ``a8w4`` targets using 4-stage radix-4 ConvRot-256
orthogonal rotation and streaming safetensors I/O. Rejects ``nvfp4`` fail-closed
with exit code 2.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import struct
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from quantfunc.core import checkpoint_convert as _cc

SUPPORTED_CLIP_TARGETS: tuple[str, str] = ("int8_convrot", "a8w4")
QUANT_EMBED_MODES: tuple[str, str, str] = ("none", "int8_per_row", "int8_h256")

_A8W4_GROUP_SIZE: int = 16
_CONVROT_GROUP_SIZE: int = _cc.CONVROT_GROUPSIZE
_MIN_CHUNK_ROWS: int = 256
_DEFAULT_CHUNK_ROWS: int = 2048
_MAX_INDEX_DEPTH: int = 8
_MIN_SCALE_CLAMP: float = 1e-12
_MAX_CODEBOOK_SAMPLES: int = 4_000_000
_LLOYD_MAX_ROUNDS: int = 12
_VERIFY_MAX_LAYERS: int = 8

_INT8_COS_MIN: float = 0.9990
_INT8_SQNR_MIN_DB: float = 30.0
_A8W4_COS_MIN: float = 0.9920
_A8W4_SQNR_MIN_DB: float = 18.0

_CANONICAL_A8W4_FMT: str = "asym_w4a8_int8"
_S_REL_SUFFIX: str = ".weight_s_rel"
_S_CH_SUFFIX: str = ".weight_s_channel"
_CB_SUFFIX: str = ".weight_codebook"

_COMFY_QUANT_INT8_CONVROT_BYTES: bytes = json.dumps(
    {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": _CONVROT_GROUP_SIZE},
    separators=(",", ":"),
).encode("utf-8")
_COMFY_QUANT_INT8_PER_ROW_BYTES: bytes = json.dumps(
    {"format": "int8_tensorwise", "convrot": False},
    separators=(",", ":"),
).encode("utf-8")
_COMFY_QUANT_A8W4_BYTES: bytes = json.dumps(
    {
        "format": _CANONICAL_A8W4_FMT,
        "group_size": _A8W4_GROUP_SIZE,
        "convrot": True,
        "convrot_groupsize": _CONVROT_GROUP_SIZE,
    },
    separators=(",", ":"),
).encode("utf-8")

# Symmetric 16-entry optimal Gaussian centroids in [-1.0, +1.0] for group-16 normalized weights
_DEFAULT_A8W4_CODEBOOK: tuple[float, ...] = (
    -0.980636,
    -0.794702,
    -0.638559,
    -0.501811,
    -0.378427,
    -0.264235,
    -0.156098,
    -0.051630,
    0.051630,
    0.156098,
    0.264235,
    0.378427,
    0.501811,
    0.638559,
    0.794702,
    0.980636,
)

_EMBED_COMPONENTS: frozenset[str] = frozenset(
    {"embed_tokens", "embed_tokens_per_layer", "shared", "wte", "token_embedding", "word_embeddings"}
)
_PROTECTED_PREFIXES_AND_SEGMENTS: frozenset[str] = frozenset(
    {
        "lm_head",
        "output",
        "layer_scalar",
        "relative_attention_bias",
        "visual",
        "vision_model",
        "vision_tower",
        "audio_tower",
        "audio_model",
        "audio_decoder",
        "mask_decoder",
        "embed_audio",
        "embed_vision",
        "per_layer_input_gate",
        "per_layer_projection",
        "per_layer_model_projection",
        "linear_attn",
        "position_embedding",
        "merger",
        "deepstack_merger_list",
        "multi_modal_projector",
        "mm_projector",
        "text_embedding_projection",
        "audio_projector",
        "text_connector",
    }
)
_PROTECTED_NESTED_SUBSTRS: tuple[str, ...] = (
    ".audio_tower.",
    ".audio_model.",
    ".mm_projector.",
    ".vision_model.",
    ".vision_tower.",
    ".multi_modal_projector.",
    ".audio_projector.",
    "per_layer_model_projection",
    "per_layer_input_gate",
    "per_layer_projection",
    "embed_audio",
    "embed_vision",
    "linear_attn",
)
_AUX_SCALE_SUFFIXES: tuple[str, ...] = (
    ".scale_weight",
    ".weight_scale",
    ".weight_scales",
    ".scales",
    ".weight_scale_inv",
    ".scale_inv",
    ".scale",
    ".input_scale",
    ".scale_input",
    ".scaled_fp8",
    ".comfy_quant",
)


_FORBIDDEN_COMPANION_SUFFIXES: tuple[str, ...] = (
    ".weight_s_rel",
    ".weight_s_channel",
    ".weight_scale_2",
    ".absmax",
    ".quant_map",
    ".nested_absmax",
    ".nested_quant_map",
)


@dataclass(frozen=True)
class ClipConvertConfig:
    """Configuration for offline Fast CLIP checkpoint conversion."""

    input_path: str
    output_path: str | None = None
    target_format: str = "int8_convrot"
    quant_embed: str = "none"
    per_tensor_codebook: bool = False
    chunk_rows: int = _DEFAULT_CHUNK_ROWS
    device: str = "auto"
    verify: bool = False
    inspect: bool = False
    overwrite: bool = False
    seed: int = 42


@dataclass
class _SourceShard:
    path: str
    real_path: str
    fh: Any
    file_size: int
    tensors: dict[str, _cc.TensorInfo]
    metadata: dict[str, str]
    data_start: int


@dataclass
class _SourceIndex:
    shards: list[_SourceShard]
    tensors: dict[str, tuple[int, _cc.TensorInfo]]
    metadata: dict[str, str]

    def close(self) -> None:
        for shard in self.shards:
            try:
                shard.fh.close()
            except OSError:
                pass


def _require_torch() -> Any:
    return _cc._require_torch()


def _check_json_depth(obj: Any, max_depth: int, depth: int = 1) -> None:
    if depth > max_depth:
        raise _cc.DataIntegrityError(f"JSON nesting depth exceeds limit {max_depth}")
    if isinstance(obj, dict):
        for val in obj.values():
            if isinstance(val, dict | list):
                _check_json_depth(val, max_depth, depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict | list):
                _check_json_depth(item, max_depth, depth + 1)


def _validate_target_format(target_format: str) -> str:
    fmt = str(target_format or "").strip().lower()
    if fmt == "nvfp4":
        raise _cc.UsageError(
            "Target format 'nvfp4' is excluded from offline conversion; use 'int8_convrot' or 'a8w4' instead."
        )
    if fmt not in SUPPORTED_CLIP_TARGETS:
        raise _cc.UsageError(
            f"Unsupported target format {target_format!r}; supported formats are {SUPPORTED_CLIP_TARGETS}."
        )
    return fmt


def _validate_chunk_rows(chunk_rows: int) -> int:
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int):
        raise _cc.UsageError(f"--chunk-rows must be an integer, got {chunk_rows!r}")
    if chunk_rows < _MIN_CHUNK_ROWS or (chunk_rows % _CONVROT_GROUP_SIZE) != 0:
        raise _cc.UsageError(
            f"--chunk-rows must be >= {_MIN_CHUNK_ROWS} and a multiple of {_CONVROT_GROUP_SIZE}, got {chunk_rows}"
        )
    return int(chunk_rows)


def _validate_shard_rel_path(input_dir_real: str, shard_rel: str) -> str:
    if not isinstance(shard_rel, str) or not shard_rel or "\x00" in shard_rel:
        raise _cc.DataIntegrityError(f"invalid shard filename in index JSON: {shard_rel!r}")
    norm_rel = shard_rel.replace("\\", "/")
    if os.path.isabs(shard_rel) or norm_rel.startswith("/") or (len(norm_rel) >= 2 and norm_rel[1] == ":"):
        raise _cc.DataIntegrityError(f"index JSON shard path must be relative: {shard_rel!r}")
    posix_parts = PurePosixPath(norm_rel).parts
    if any(part in ("..", "") for part in posix_parts):
        raise _cc.DataIntegrityError(f"index JSON shard path traversal rejected: {shard_rel!r}")
    joined = os.path.join(input_dir_real, *posix_parts)
    canon_shard = os.path.realpath(joined)
    try:
        common = os.path.commonpath([input_dir_real, canon_shard])
    except ValueError as exc:
        raise _cc.DataIntegrityError(f"index JSON shard escapes input directory: {shard_rel!r}") from exc
    if common != input_dir_real or canon_shard == input_dir_real:
        raise _cc.DataIntegrityError(f"index JSON shard escapes input directory: {shard_rel!r}")
    return canon_shard


def _open_single_shard(path: str) -> _SourceShard:
    fh, st = _cc.open_regular_file_nonblock(path)
    try:
        tensors, metadata, data_start = _cc.read_safetensors_header(
            fh,
            st.st_size,
            path=path,
            max_bytes=_cc.MAX_SAFETENSORS_HEADER_BYTES,
        )
    except BaseException:
        fh.close()
        raise
    return _SourceShard(
        path=path,
        real_path=os.path.realpath(path),
        fh=fh,
        file_size=int(st.st_size),
        tensors=tensors,
        metadata=metadata,
        data_start=data_start,
    )


def _open_source_index(input_path: str) -> _SourceIndex:
    if not input_path or not isinstance(input_path, str):
        raise _cc.UsageError(f"invalid input path: {input_path!r}")
    if os.path.islink(input_path) and not os.path.exists(input_path):
        raise _cc.IoEnvError(f"input symlink is broken or circular: {input_path!r}")

    if os.path.isdir(input_path):
        input_dir_real = os.path.realpath(input_path)
        index_json_path = os.path.join(input_dir_real, "model.safetensors.index.json")
        if os.path.lexists(index_json_path):
            fh, st = _cc.open_regular_file_nonblock(index_json_path)
            try:
                if st.st_size == 0 or st.st_size > _cc.MAX_INDEX_JSON_BYTES:
                    raise _cc.DataIntegrityError(
                        f"model.safetensors.index.json size {st.st_size} exceeds bounds [1, {_cc.MAX_INDEX_JSON_BYTES}]"
                    )
                raw = fh.read(st.st_size)
                if len(raw) != st.st_size:
                    raise _cc.DataIntegrityError("truncated read on model.safetensors.index.json")
            finally:
                fh.close()
            if b"\x00" in raw:
                raise _cc.DataIntegrityError("model.safetensors.index.json contains NUL byte")
            try:
                idx_text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _cc.DataIntegrityError(f"invalid UTF-8 in model.safetensors.index.json: {exc}") from exc
            idx_obj = _cc._strict_json_loads(idx_text, "model.safetensors.index.json")
            if not isinstance(idx_obj, dict):
                raise _cc.DataIntegrityError("model.safetensors.index.json must be a JSON object")
            _cc._reject_nul_in_json_strings(idx_obj, "model.safetensors.index.json")
            _check_json_depth(idx_obj, _MAX_INDEX_DEPTH)
            weight_map = idx_obj.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise _cc.DataIntegrityError("model.safetensors.index.json missing non-empty 'weight_map'")

            shard_paths_map: dict[str, int] = {}
            shards: list[_SourceShard] = []
            tensor_map: dict[str, tuple[int, _cc.TensorInfo]] = {}
            merged_meta: dict[str, str] = {}
            try:
                for t_name, shard_rel in weight_map.items():
                    if not isinstance(t_name, str) or not t_name:
                        raise _cc.DataIntegrityError(f"invalid tensor key in weight_map: {t_name!r}")
                    canon_shard = _validate_shard_rel_path(input_dir_real, shard_rel)
                    if canon_shard not in shard_paths_map:
                        shard_paths_map[canon_shard] = len(shards)
                        shards.append(_open_single_shard(canon_shard))
                        for mk, mv in shards[-1].metadata.items():
                            merged_meta.setdefault(mk, mv)
                    shard_idx = shard_paths_map[canon_shard]
                    shard = shards[shard_idx]
                    if t_name not in shard.tensors:
                        raise _cc.DataIntegrityError(
                            f"tensor {t_name!r} listed in index.json missing from shard {shard_rel!r}"
                        )
                    tensor_map[t_name] = (shard_idx, shard.tensors[t_name])
                # Also index unmapped companion metadata tensors (e.g., .comfy_quant/.scale_weight) in shards
                for s_idx, shard in enumerate(shards):
                    for k, info in shard.tensors.items():
                        if k not in tensor_map and k.endswith(_AUX_SCALE_SUFFIXES):
                            tensor_map[k] = (s_idx, info)
            except BaseException:
                for s in shards:
                    try:
                        s.fh.close()
                    except OSError:
                        pass
                raise
            return _SourceIndex(shards=shards, tensors=tensor_map, metadata=merged_meta)

        st_files = sorted(
            os.path.join(input_dir_real, fn)
            for fn in os.listdir(input_dir_real)
            if fn.endswith(".safetensors")
        )
        if len(st_files) != 1:
            raise _cc.UsageError(
                f"Input directory {input_path!r} must contain model.safetensors.index.json or a single .safetensors file"
            )
        shard = _open_single_shard(st_files[0])
        return _SourceIndex(
            shards=[shard],
            tensors={k: (0, v) for k, v in shard.tensors.items()},
            metadata=dict(shard.metadata),
        )

    shard = _open_single_shard(input_path)
    return _SourceIndex(
        shards=[shard],
        tensors={k: (0, v) for k, v in shard.tensors.items()},
        metadata=dict(shard.metadata),
    )


def _validate_output_destination(
    out_path: str,
    src_index: _SourceIndex,
    *,
    overwrite: bool,
) -> tuple[str, str]:
    if not out_path or not isinstance(out_path, str):
        raise _cc.UsageError(f"invalid output path: {out_path!r}")
    abs_out = os.path.abspath(out_path)
    out_dir = os.path.dirname(abs_out) or "."
    if not os.path.isdir(out_dir):
        raise _cc.IoEnvError(f"output parent directory does not exist: {out_dir!r}")

    out_dir_real = os.path.realpath(out_dir)
    out_canon_candidate = os.path.join(out_dir_real, os.path.basename(abs_out))
    for shard in src_index.shards:
        if shard.real_path == out_canon_candidate or shard.real_path == os.path.realpath(abs_out):
            raise _cc.IoEnvError("--output refers to an input or shard file")

    try:
        st_out = os.lstat(abs_out)
    except FileNotFoundError:
        st_out = None
    except OSError as exc:
        raise _cc.IoEnvError(f"cannot inspect output path {out_path!r}: {exc}") from exc

    if st_out is not None:
        if stat.S_ISLNK(st_out.st_mode):
            raise _cc.IoEnvError(f"refusing symlink output target: {out_path!r}")
        if not stat.S_ISREG(st_out.st_mode):
            raise _cc.IoEnvError(f"output target exists and is not a regular file: {out_path!r}")
        for shard in src_index.shards:
            try:
                if os.path.samefile(abs_out, shard.path):
                    raise _cc.IoEnvError("--output matches input/shard file via samefile")
            except OSError:
                pass
        if not overwrite:
            raise _cc.IoEnvError(f"output file already exists: {out_path!r}; pass --overwrite to replace")

    return out_dir_real, abs_out


def _classify_tensor_role(name: str, info: _cc.TensorInfo) -> str:
    """Return 'embed', 'linear', or 'protect' based on §3.4 protection rules."""
    nl = name.lower()
    if any(sub in nl for sub in _PROTECTED_NESTED_SUBSTRS):
        return "protect"
    parts = [p for p in name.split(".") if p]
    for p in parts:
        pl = p.lower()
        if pl in _PROTECTED_PREFIXES_AND_SEGMENTS or "norm" in pl:
            return "protect"
    for p in parts:
        if p.lower() in _EMBED_COMPONENTS:
            if name.endswith(".weight") and len(info.shape) == 2:
                return "embed"
            return "protect"
    if not name.endswith(".weight"):
        return "protect"
    if len(info.shape) != 2:
        return "protect"
    n_out, k_in = info.shape
    if n_out <= 0 or k_in <= 0 or (k_in % _CONVROT_GROUP_SIZE) != 0:
        return "protect"
    return "linear"


def _find_companion_scale(src_index: _SourceIndex, prefix: str) -> tuple[str | None, str | None]:
    for suf in (".weight_scale", ".scale_weight", ".weight_scales", ".scales", ".weight_scale_inv", ".scale_inv", ".scale"):
        cand = prefix + suf
        if cand in src_index.tensors:
            return cand, suf
    return None, None


def _validate_source_descriptors(
    src_index: _SourceIndex,
    cq_by_prefix: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, _cc.QuantDescriptor]]:
    """Fail-closed global/per-tensor source format validation before passthrough planning."""
    if src_index.metadata.get("quantfunc_metadata_kv") == "1":
        raise _cc.UnsupportedFormatError("sealed QuantFunc checkpoint is not supported")
    qcfg_raw = src_index.metadata.get("quantization_config")
    if qcfg_raw is not None:
        qcfg_txt = str(qcfg_raw).strip()
        if qcfg_txt:
            qcfg_obj = _cc._strict_json_loads(qcfg_txt, "__metadata__.quantization_config")
            if not isinstance(qcfg_obj, dict) or bool(qcfg_obj):
                raise _cc.UnsupportedFormatError(
                    "Source checkpoint contains unsupported non-empty __metadata__['quantization_config']"
                )
    qmeta_layers, _ = _cc._parse_metadata_quant_layers(src_index.metadata)
    parsed_descs: dict[str, _cc.QuantDescriptor] = dict(qmeta_layers)
    for pfx, cq_obj in sorted(cq_by_prefix.items()):
        parsed_descs[pfx] = _cc._parse_quant_descriptor(cq_obj, pfx + ".comfy_quant")
    for name, (_sidx, info) in sorted(src_index.tensors.items()):
        if name.endswith(_FORBIDDEN_COMPANION_SUFFIXES):
            raise _cc.UnsupportedFormatError(f"Source checkpoint already contains packed 4-bit tensor {name!r}")
        if name.endswith(".weight") and len(info.shape) == 2:
            pfx = name[: -len(".weight")]
            if info.dtype == "U8":
                raise _cc.UnsupportedFormatError(f"Unsupported packed uint8 weight tensor {name!r}")
            if info.dtype == "I8" and pfx not in parsed_descs:
                raise _cc.UnsupportedFormatError(f"Source INT8 layer {pfx!r} lacks supported metadata")
    return cq_by_prefix, parsed_descs


def _collect_comfy_quant_by_prefix(src_index: _SourceIndex) -> dict[str, dict[str, Any]]:
    cq_by_prefix: dict[str, dict[str, Any]] = {}
    for shard in src_index.shards:
        payloads = _cc.read_comfy_quant_payloads(shard.fh, shard.tensors, shard.data_start)
        for cq_key, (_raw_b, cq_obj) in payloads.items():
            if cq_key.endswith(".comfy_quant"):
                cq_by_prefix[cq_key[: -len(".comfy_quant")]] = cq_obj
    return cq_by_prefix


def _load_weight_rows_f32(
    src_index: _SourceIndex,
    shard: _SourceShard,
    w_info: _cc.TensorInfo,
    prefix: str,
    r0: int,
    r1: int,
    *,
    fp8_state: tuple[str, tuple[int, int] | None, Any | None] | None,
    int8_scale_f32: Any | None,
    int8_convrot_gs: int,
    device: Any,
) -> Any:
    torch = _require_torch()
    w_chunk = _cc._read_2d_row_chunk(shard.fh, shard.data_start, w_info, r0, r1)
    if w_info.dtype in _cc.FP8_DTYPES:
        assert fp8_state is not None
        layout, block_hw, s_eff = fp8_state
        return _cc.dequantize_fp8_chunk(
            w_chunk,
            s_eff,
            w_full_shape=(w_info.shape[0], w_info.shape[1]),
            r0=r0,
            r1=r1,
            layout=layout,
            block_hw=block_hw,
            device=device,
            layer_name=w_info.name,
        )
    if w_info.dtype == "I8" and int8_scale_f32 is not None:
        s_slice = int8_scale_f32[r0:r1].to(device=device, dtype=torch.float32).unsqueeze(-1)
        w_rot = w_chunk.to(device=device, dtype=torch.float32) * s_slice
        if int8_convrot_gs > 0:
            return _cc.unrotate_chunk(w_rot, int8_convrot_gs, device)
        return w_rot
    if w_info.dtype in _cc.FLOAT_DTYPES:
        w_f32 = w_chunk.to(device=device, dtype=torch.float32)
        if not torch.isfinite(w_f32).all():
            raise _cc.DataIntegrityError(f"non-finite float weights in {prefix!r} rows [{r0}:{r1}]")
        return w_f32
    raise _cc.UnsupportedFormatError(f"unsupported source weight dtype {w_info.dtype!r} in {w_info.name!r}")


def _prepare_source_layer_dequant(
    src_index: _SourceIndex,
    shard: _SourceShard,
    w_info: _cc.TensorInfo,
    prefix: str,
    *,
    chunk_rows: int,
    cq_obj: dict[str, Any] | None,
    desc: _cc.QuantDescriptor | None = None,
    global_block_size: tuple[int, int] | None = None,
) -> tuple[
    tuple[str, tuple[int, int] | None, Any | None] | None,
    Any | None,
    int,
    int,
]:
    torch = _require_torch()
    if desc is None and cq_obj is not None:
        desc = _cc._parse_quant_descriptor(cq_obj, prefix + ".comfy_quant")
    if w_info.dtype in _cc.FP8_DTYPES:
        scale_key, scale_suf = _find_companion_scale(src_index, prefix)
        if scale_key is not None:
            sc_sidx, sc_info = src_index.tensors[scale_key]
            sc_shard = src_index.shards[sc_sidx]
            eff_bs = desc.block_size if (desc is not None and desc.block_size is not None) else global_block_size
            layout, block_hw, s_eff, eff_chunk = _cc._setup_fp8_2d_dequant(
                sc_shard.fh,
                sc_shard.data_start,
                (w_info.shape[0], w_info.shape[1]),
                sc_info,
                scale_suffix=scale_suf,
                explicit_block_size=eff_bs,
                layer_explicit=desc is not None and desc.block_size is not None,
                layer_name=prefix,
                chunk_rows=chunk_rows,
                scale_semantics="auto",
            )
            return (layout, block_hw, s_eff), None, 0, eff_chunk
        return ("scalar", None, None), None, 0, chunk_rows

    if w_info.dtype == "I8":
        if desc is None or desc.kind != "int8":
            raise _cc.UnsupportedFormatError(f"Source INT8 layer {prefix!r} lacks supported metadata")
        scale_key, scale_suf = _find_companion_scale(src_index, prefix)
        if scale_key is None:
            raise _cc.UnsupportedFormatError(f"Source INT8 layer {prefix!r} lacks scale tensor")
        sc_sidx, sc_info = src_index.tensors[scale_key]
        sc_shard = src_index.shards[sc_sidx]
        s_raw = _cc._read_full_tensor(sc_shard.fh, sc_shard.data_start, sc_info)
        s_norm = _cc.normalize_scale_tensor(
            s_raw,
            w_info.shape[0],
            scale_suffix=scale_suf,
            scale_semantics="auto",
            layer_name=prefix,
            enforce_positive=True,
        ).reshape(w_info.shape[0]).to(dtype=torch.float32)
        rot_gs = 0
        if desc.convrot:
            rot_gs = int(desc.convrot_groupsize or _CONVROT_GROUP_SIZE)
            if (w_info.shape[1] % rot_gs) != 0:
                raise _cc.UnsupportedFormatError(
                    f"ConvRot group_size={rot_gs} does not divide trailing dim {w_info.shape[1]} on {prefix!r}"
                )
        return None, s_norm, rot_gs, chunk_rows

    if w_info.dtype not in _cc.FLOAT_DTYPES:
        raise _cc.UnsupportedFormatError(
            f"Unsupported source tensor dtype {w_info.dtype!r} for {w_info.name!r}"
        )
    return None, None, 0, chunk_rows


def _fit_per_tensor_a8w4_codebook(
    src_index: _SourceIndex,
    shard: _SourceShard,
    w_info: _cc.TensorInfo,
    prefix: str,
    *,
    fp8_state: tuple[str, tuple[int, int] | None, Any | None] | None,
    int8_scale_f32: Any | None,
    int8_convrot_gs: int,
    device: Any,
) -> Any:
    """Fit a deterministic [16] ascending codebook independent of ``chunk_rows``."""
    torch = _require_torch()
    n_out, k_in = w_info.shape
    num_sample_rows = max(1, min(n_out, _MAX_CODEBOOK_SAMPLES // max(1, k_in)))
    row_indices = sorted({(i * n_out) // num_sample_rows for i in range(num_sample_rows)})

    sampled_norm_chunks: list[Any] = []
    for r_idx in row_indices:
        w_row = _load_weight_rows_f32(
            src_index,
            shard,
            w_info,
            prefix,
            r_idx,
            r_idx + 1,
            fp8_state=fp8_state,
            int8_scale_f32=int8_scale_f32,
            int8_convrot_gs=int8_convrot_gs,
            device=device,
        )
        w_rot = _cc._apply_convrot_transform_f32(w_row, _CONVROT_GROUP_SIZE)
        wg = w_rot.reshape(1, k_in // _A8W4_GROUP_SIZE, _A8W4_GROUP_SIZE)
        a = wg.abs().amax(dim=-1, keepdim=True).clamp(min=_MIN_SCALE_CLAMP)
        sampled_norm_chunks.append((wg / a).reshape(-1))

    vals = torch.cat(sampled_norm_chunks, dim=0)
    if vals.numel() > _MAX_CODEBOOK_SAMPLES:
        step = math.ceil(vals.numel() / _MAX_CODEBOOK_SAMPLES)
        vals = vals[::step][:_MAX_CODEBOOK_SAMPLES]

    cb = torch.tensor(_DEFAULT_A8W4_CODEBOOK, dtype=torch.float32, device=device)
    for _ in range(_LLOYD_MAX_ROUNDS):
        # Assign in batches to keep memory small
        assigns: list[Any] = []
        batch_sz = 262144
        for pos in range(0, vals.numel(), batch_sz):
            seg = vals[pos : pos + batch_sz]
            assigns.append((seg.unsqueeze(-1) - cb.unsqueeze(0)).abs().argmin(dim=-1))
        labels = torch.cat(assigns, dim=0)
        new_cb = cb.clone()
        for k_idx in range(16):
            mask = labels == k_idx
            if bool(mask.any()):
                new_cb[k_idx] = vals[mask].mean()
        cb = torch.sort(new_cb.clamp(-1.0, 1.0)).values
    return cb.detach().cpu().contiguous()


def _quantize_a8w4_chunk(
    w_chunk_f32: Any,
    codebook_f32: Any,
    device: Any,
) -> tuple[Any, Any, Any]:
    """Quantize FP32 [rows, K] chunk into (packed_i8 [rows, K/2], s_ch_f32 [rows], s_rel_f8 [rows, K/16])."""
    torch = _require_torch()
    w_f32 = w_chunk_f32.to(device=device, dtype=torch.float32)
    if not torch.isfinite(w_f32).all():
        raise _cc.DataIntegrityError("non-finite weight values before A8W4 ConvRot quantization")
    rows, k_in = w_f32.shape
    groups = k_in // _A8W4_GROUP_SIZE
    w_rot = _cc._apply_convrot_transform_f32(w_f32, _CONVROT_GROUP_SIZE)
    wg = w_rot.reshape(rows, groups, _A8W4_GROUP_SIZE)
    a = wg.abs().amax(dim=-1)
    s_ch = (a.amax(dim=-1) / 127.0).clamp(min=_MIN_SCALE_CLAMP)
    s_rel_f32 = (a / s_ch.unsqueeze(-1)).clamp(0.0, 127.0)
    s_rel_f8 = s_rel_f32.to(torch.float8_e4m3fn)
    s_rel_u8 = s_rel_f8.view(torch.uint8)
    # Hard guarantee zero 0x7F/0xFF NaN bytes in FP8-E4M3 relative scales
    if bool(((s_rel_u8 == 0x7F) | (s_rel_u8 == 0xFF)).any()):
        raise _cc.DataIntegrityError("produced NaN byte in FP8-E4M3 group relative scale")
    s_rel_deq = s_rel_f8.to(torch.float32)

    cb_dev = codebook_f32.to(device=device, dtype=torch.float32).reshape(1, 1, 16)
    idx_chunks: list[Any] = []
    sub_batch = max(1, min(rows, (1 << 24) // max(1, groups * 256)))
    for r0 in range(0, rows, sub_batch):
        r1 = min(rows, r0 + sub_batch)
        sr_sub = s_rel_deq[r0:r1].unsqueeze(-1)
        cand_i8 = (sr_sub * cb_dev).round().clamp(-127.0, 127.0)
        target = wg[r0:r1] / s_ch[r0:r1].reshape(-1, 1, 1)
        idx_sub = (target.unsqueeze(-1) - cand_i8.unsqueeze(-2)).abs().argmin(dim=-1)
        idx_chunks.append(idx_sub.reshape(r1 - r0, k_in))

    idx_full = torch.cat(idx_chunks, dim=0)
    even = idx_full[:, 0::2] & 0x0F
    odd = (idx_full[:, 1::2] & 0x0F) << 4
    packed = (even | odd).to(torch.uint8).view(torch.int8)
    return (
        packed.detach().cpu().contiguous(),
        s_ch.detach().cpu().contiguous(),
        s_rel_f8.detach().cpu().contiguous(),
    )


def _dequantize_a8w4_rows(
    packed_i8: Any,
    s_ch_f32: Any,
    s_rel_f8: Any,
    codebook_f32: Any,
    device: Any,
) -> Any:
    """Dequantize A8W4 rows using the exact Engine 4 KB LUT byte semantics + inverse ConvRot-256."""
    torch = _require_torch()
    rows, half_k = packed_i8.shape
    k_in = half_k * 2
    groups = k_in // _A8W4_GROUP_SIZE

    u8 = packed_i8.to(device=device).view(torch.uint8)
    lo = (u8 & 0x0F).to(torch.int64)
    hi = ((u8 >> 4) & 0x0F).to(torch.int64)
    idx = torch.empty((rows, k_in), dtype=torch.int64, device=device)
    idx[:, 0::2] = lo
    idx[:, 1::2] = hi
    idx_g = idx.reshape(rows, groups, _A8W4_GROUP_SIZE)

    cb_vals = codebook_f32.to(device=device, dtype=torch.float32)[idx_g]
    sr_vals = s_rel_f8.to(device=device, dtype=torch.float32).unsqueeze(-1)
    # Match Engine 4-bit LUT decode semantics: round-to-even(rel_scale * codebook[code]) clamped to [-127, 127]
    int8_q = (sr_vals * cb_vals).round().clamp(-127.0, 127.0).reshape(rows, k_in)
    w_rot = int8_q * s_ch_f32.to(device=device, dtype=torch.float32).reshape(rows, 1)
    return _cc.unrotate_chunk(w_rot, _CONVROT_GROUP_SIZE, device)


def _serialize_header(entries: list[tuple[str, str, tuple[int, ...], int]], metadata: dict[str, str]) -> tuple[bytes, int]:
    hdr_dict: dict[str, Any] = {}
    if metadata:
        hdr_dict["__metadata__"] = dict(metadata)
    offset = 0
    for name, dtype, shape, nbytes in entries:
        hdr_dict[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = json.dumps(hdr_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    if len(hdr_bytes) > _cc.MAX_SAFETENSORS_HEADER_BYTES:
        raise _cc.DataIntegrityError(
            f"output safetensors header length {len(hdr_bytes)} exceeds {_cc.MAX_SAFETENSORS_HEADER_BYTES}"
        )
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes, offset


def inspect_clip_checkpoint(input_path: str) -> dict[str, Any]:
    """Perform header-only inspection of a single or sharded Fast CLIP checkpoint."""
    src = _open_source_index(input_path)
    try:
        cq_by_prefix = _collect_comfy_quant_by_prefix(src)
        quant_layers: list[str] = []
        protected_layers: list[str] = []
        embed_prefixes: list[str] = []
        formats: set[str] = set()
        for name, (_sidx, info) in sorted(src.tensors.items()):
            role = _classify_tensor_role(name, info)
            if role == "linear":
                pfx = name[: -len(".weight")]
                quant_layers.append(pfx)
                cq = cq_by_prefix.get(pfx)
                formats.add(str(cq.get("format", info.dtype)) if cq else info.dtype)
            elif role == "embed":
                pfx = name[: -len(".weight")]
                embed_prefixes.append(pfx)
                cq = cq_by_prefix.get(pfx)
                formats.add(str(cq.get("format", info.dtype)) if cq else info.dtype)
            else:
                if name.endswith(".weight"):
                    protected_layers.append(name[: -len(".weight")])
        return {
            "input": input_path,
            "shard_count": len(src.shards),
            "tensor_count": len(src.tensors),
            "quantizable_linear_count": len(quant_layers),
            "protected_weight_count": len(protected_layers),
            "embed_prefixes": embed_prefixes,
            "detected_formats": sorted(formats),
            "metadata_keys": sorted(src.metadata.keys()),
        }
    finally:
        src.close()


def _verify_converted_tmp_file(
    tmp_path: str,
    src_index: _SourceIndex,
    quantized_prefixes: list[tuple[str, str]],
    cq_by_prefix: dict[str, dict[str, Any]],
    *,
    seed: int,
    device: Any,
    desc_map: dict[str, _cc.QuantDescriptor] | None = None,
    global_block_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    torch = _require_torch()
    out_fh, st = _cc.open_regular_file_nonblock(tmp_path)
    try:
        out_tensors, _out_meta, out_data_start = _cc.read_safetensors_header(
            out_fh,
            st.st_size,
            path=tmp_path,
            max_bytes=_cc.MAX_SAFETENSORS_HEADER_BYTES,
        )
        quantized_prefix_set = {pfx for pfx, _ in quantized_prefixes}
        # Global .comfy_quant whitelist check (converted vs protected passthrough)
        for tname, tinfo in out_tensors.items():
            if not tname.endswith(".comfy_quant"):
                continue
            raw_cq = _cc._read_full_tensor(out_fh, out_data_start, tinfo)
            cq_bytes = bytes(raw_cq.tolist()).rstrip(b"\x00")
            cq_obj = _cc._strict_json_loads(cq_bytes.decode("utf-8"), tname)
            pfx = tname[: -len(".comfy_quant")]
            if pfx in quantized_prefix_set:
                fmt = cq_obj.get("format")
                if fmt not in ("int8_tensorwise", _CANONICAL_A8W4_FMT):
                    raise _cc.DataIntegrityError(f"verification failed: unexpected format {fmt!r} in {tname!r}")
            else:
                _cc._parse_quant_descriptor(cq_obj, tname)

        # Deterministic sample of up to 8 quantized layers (plus any int8/a8w4 linear layers)
        if not quantized_prefixes:
            return {"checked_layers": 0, "min_cosine": 1.0, "min_sqnr_db": 99.0}

        if len(quantized_prefixes) <= _VERIFY_MAX_LAYERS:
            sampled = list(quantized_prefixes)
        else:
            step = len(quantized_prefixes) / float(_VERIFY_MAX_LAYERS)
            indices = sorted({min(len(quantized_prefixes) - 1, int((i * step + (seed % 7)) % len(quantized_prefixes))) for i in range(_VERIFY_MAX_LAYERS)})
            while len(indices) < _VERIFY_MAX_LAYERS:
                for cand in range(len(quantized_prefixes)):
                    if cand not in indices:
                        indices.append(cand)
                        break
            sampled = [quantized_prefixes[i] for i in sorted(indices)]

        min_cos = 1.0
        min_sqnr = 100.0
        for prefix, target_mode in sampled:
            w_src_sidx, w_src_info = src_index.tensors[prefix + ".weight"]
            w_src_shard = src_index.shards[w_src_sidx]
            src_cq = cq_by_prefix.get(prefix)
            src_desc = desc_map.get(prefix) if desc_map is not None else None
            fp8_st, i8_sc, i8_rot_gs, _ = _prepare_source_layer_dequant(
                src_index,
                w_src_shard,
                w_src_info,
                prefix,
                chunk_rows=w_src_info.shape[0],
                cq_obj=src_cq,
                desc=src_desc,
                global_block_size=global_block_size,
            )
            n_out = w_src_info.shape[0]
            r_end = min(n_out, 256)
            w_ref = _load_weight_rows_f32(
                src_index,
                w_src_shard,
                w_src_info,
                prefix,
                0,
                r_end,
                fp8_state=fp8_st,
                int8_scale_f32=i8_sc,
                int8_convrot_gs=i8_rot_gs,
                device=device,
            )

            w_out_info = out_tensors[prefix + ".weight"]
            cq_out_info = out_tensors[prefix + ".comfy_quant"]
            cq_bytes = bytes(_cc._read_full_tensor(out_fh, out_data_start, cq_out_info).tolist()).rstrip(b"\x00")
            cq_dict = _cc._strict_json_loads(cq_bytes.decode("utf-8"), prefix + ".comfy_quant")

            if target_mode == "a8w4":
                sc_info = out_tensors[prefix + _S_CH_SUFFIX]
                sr_info = out_tensors[prefix + _S_REL_SUFFIX]
                cb_info = out_tensors[prefix + _CB_SUFFIX]
                if len(sc_info.shape) != 1 or sc_info.shape[0] != n_out or sc_info.dtype != "F32":
                    raise _cc.DataIntegrityError(
                        f"a8w4 channel scale must be 1D F32 [{n_out}], got {sc_info.dtype} {sc_info.shape}"
                    )
                if sr_info.dtype != "F8_E4M3" or sr_info.shape != (n_out, w_src_info.shape[1] // _A8W4_GROUP_SIZE):
                    raise _cc.DataIntegrityError(f"a8w4 relative scale mismatch on {prefix!r}")
                if cb_info.dtype != "F32" or cb_info.shape != (16,):
                    raise _cc.DataIntegrityError(f"a8w4 codebook mismatch on {prefix!r}")
                if not (
                    cq_dict.get("format") == _CANONICAL_A8W4_FMT
                    and cq_dict.get("group_size") == _A8W4_GROUP_SIZE
                    and cq_dict.get("convrot") is True
                    and cq_dict.get("convrot_groupsize") == _CONVROT_GROUP_SIZE
                ):
                    raise _cc.DataIntegrityError(f"a8w4 .comfy_quant mismatch on {prefix!r}: {cq_dict!r}")

                packed_rows = _cc._read_2d_row_chunk(out_fh, out_data_start, w_out_info, 0, r_end)
                sc_full = _cc._read_full_tensor(out_fh, out_data_start, sc_info)
                sr_rows = _cc._read_2d_row_chunk(out_fh, out_data_start, sr_info, 0, r_end)
                cb_vec = _cc._read_full_tensor(out_fh, out_data_start, cb_info)

                if not torch.isfinite(sc_full).all() or not torch.isfinite(cb_vec).all():
                    raise _cc.DataIntegrityError(f"non-finite a8w4 scale/codebook on {prefix!r}")
                sr_u8 = sr_rows.view(torch.uint8)
                if bool(((sr_u8 == 0x7F) | (sr_u8 == 0xFF)).any()):
                    raise _cc.DataIntegrityError(f"NaN FP8 byte found in relative scales on {prefix!r}")

                w_deq = _dequantize_a8w4_rows(packed_rows, sc_full[:r_end], sr_rows, cb_vec, device)
                cos_thresh, sqnr_thresh = _A8W4_COS_MIN, _A8W4_SQNR_MIN_DB
            else:
                ws_info = out_tensors[prefix + ".weight_scale"]
                if tuple(ws_info.shape) != (n_out, 1) or ws_info.dtype != "F32":
                    raise _cc.DataIntegrityError(
                        f"int8 weight_scale must be 2D F32 ({n_out}, 1), got {ws_info.dtype} {ws_info.shape}"
                    )
                use_rot = target_mode in ("int8_convrot", "int8_h256")
                if cq_dict.get("format") != "int8_tensorwise" or bool(cq_dict.get("convrot", False)) != use_rot:
                    raise _cc.DataIntegrityError(f"int8 .comfy_quant mismatch on {prefix!r}: {cq_dict!r}")
                q_rows = _cc._read_2d_row_chunk(out_fh, out_data_start, w_out_info, 0, r_end)
                ws_full = _cc._read_full_tensor(out_fh, out_data_start, ws_info)
                if not torch.isfinite(ws_full).all() or not (ws_full > 0.0).all():
                    raise _cc.DataIntegrityError(f"invalid INT8 scale values on {prefix!r}")
                w_rot = q_rows.to(device=device, dtype=torch.float32) * ws_full[:r_end].to(
                    device=device, dtype=torch.float32
                ).reshape(-1, 1)
                w_deq = _cc.unrotate_chunk(w_rot, _CONVROT_GROUP_SIZE, device) if use_rot else w_rot
                cos_thresh, sqnr_thresh = _INT8_COS_MIN, _INT8_SQNR_MIN_DB

            if not torch.isfinite(w_deq).all():
                raise _cc.DataIntegrityError(f"non-finite dequantized values on {prefix!r}")
            ref_norm2 = float((w_ref * w_ref).sum().item())
            if ref_norm2 > 1e-12:
                err_norm2 = float(((w_ref - w_deq) ** 2).sum().item())
                cos = float(
                    torch.nn.functional.cosine_similarity(w_ref.reshape(-1), w_deq.reshape(-1), dim=0).item()
                )
                sqnr = 10.0 * math.log10(ref_norm2 / max(err_norm2, 1e-24))
                min_cos = min(min_cos, cos)
                min_sqnr = min(min_sqnr, sqnr)
                if cos < cos_thresh or sqnr < sqnr_thresh:
                    raise _cc.DataIntegrityError(
                        f"--verify threshold failed on {prefix!r} ({target_mode}): "
                        f"cos={cos:.5f} (<{cos_thresh}), sqnr={sqnr:.2f}dB (<{sqnr_thresh})"
                    )
        return {"checked_layers": len(sampled), "min_cosine": min_cos, "min_sqnr_db": min_sqnr}
    finally:
        out_fh.close()


def convert_clip_checkpoint(cfg: ClipConvertConfig) -> dict[str, Any]:
    """Stream-convert a Fast CLIP checkpoint to ``int8_convrot`` or ``a8w4``."""
    fmt = _validate_target_format(cfg.target_format)
    if cfg.quant_embed not in QUANT_EMBED_MODES:
        raise _cc.UsageError(f"Unsupported --quant-embed {cfg.quant_embed!r}; expected {QUANT_EMBED_MODES}")
    chunk_rows = _validate_chunk_rows(cfg.chunk_rows)
    if not cfg.output_path:
        raise _cc.UsageError("--output is required unless --inspect is specified")

    torch = _require_torch()
    device = _cc.resolve_device(cfg.device)
    src_index = _open_source_index(cfg.input_path)
    tmp_path: str | None = None
    try:
        out_dir, abs_out = _validate_output_destination(cfg.output_path, src_index, overwrite=cfg.overwrite)
        cq_by_prefix = _collect_comfy_quant_by_prefix(src_index)
        _, src_descs = _validate_source_descriptors(src_index, cq_by_prefix)
        _, global_block_size = _cc._parse_metadata_quant_layers(src_index.metadata)
        out_metadata = {k: v for k, v in src_index.metadata.items() if k not in _cc.STRIP_META_KEYS}

        # Build operation plan and exact output tensor layout before streaming
        consumed_aux_keys: set[str] = set()
        if "scaled_fp8" in src_index.tensors:
            consumed_aux_keys.add("scaled_fp8")
        quantized_prefixes: list[tuple[str, str]] = []
        layer_plans: list[tuple[str, str, int, _cc.TensorInfo]] = []

        for name, (sidx, info) in sorted(src_index.tensors.items()):
            role = _classify_tensor_role(name, info)
            if role == "linear" or (role == "embed" and cfg.quant_embed != "none"):
                pfx = name[: -len(".weight")]
                mode = fmt if role == "linear" else cfg.quant_embed
                layer_plans.append((pfx, mode, sidx, info))
                quantized_prefixes.append((pfx, mode))
                for suf in _AUX_SCALE_SUFFIXES:
                    cand = pfx + suf
                    if cand in src_index.tensors:
                        consumed_aux_keys.add(cand)
            else:
                if info.dtype in _cc.FP8_DTYPES:
                    pfx = name[: -len(".weight")] if name.endswith(".weight") else name
                    scale_key, _ = _find_companion_scale(src_index, pfx)
                    if scale_key is not None:
                        layer_plans.append((name, "dequant_fp8_bf16", sidx, info))
                        for suf in _AUX_SCALE_SUFFIXES:
                            cand = pfx + suf
                            if cand in src_index.tensors:
                                consumed_aux_keys.add(cand)
                        continue
                layer_plans.append((name, "passthrough", sidx, info))

        out_entries: list[tuple[str, str, tuple[int, ...], int]] = []
        plan_exec: list[tuple[str, str, int, _cc.TensorInfo]] = []
        for ident, mode, sidx, info in layer_plans:
            if mode == "passthrough":
                if ident in consumed_aux_keys:
                    continue
                out_entries.append((ident, info.dtype, info.shape, info.nbytes))
                plan_exec.append((ident, "passthrough", sidx, info))
                continue
            if mode == "dequant_fp8_bf16":
                bf16_bytes = int(info.nbytes) * 2
                out_entries.append((ident, "BF16", info.shape, bf16_bytes))
                plan_exec.append((ident, "dequant_fp8_bf16", sidx, info))
                continue

            n_out, k_in = info.shape
            if mode in ("int8_convrot", "int8_h256", "int8_per_row"):
                cq_bytes = (
                    _COMFY_QUANT_INT8_PER_ROW_BYTES
                    if mode == "int8_per_row"
                    else _COMFY_QUANT_INT8_CONVROT_BYTES
                )
                out_entries.append((ident + ".weight", "I8", (n_out, k_in), n_out * k_in))
                out_entries.append((ident + ".weight_scale", "F32", (n_out, 1), n_out * 4))
                out_entries.append((ident + ".comfy_quant", "U8", (len(cq_bytes),), len(cq_bytes)))
                plan_exec.append((ident, mode, sidx, info))
            else:  # a8w4
                groups = k_in // _A8W4_GROUP_SIZE
                out_entries.append((ident + ".weight", "I8", (n_out, k_in // 2), n_out * (k_in // 2)))
                out_entries.append((ident + _S_CH_SUFFIX, "F32", (n_out,), n_out * 4))
                out_entries.append((ident + _S_REL_SUFFIX, "F8_E4M3", (n_out, groups), n_out * groups))
                out_entries.append((ident + _CB_SUFFIX, "F32", (16,), 16 * 4))
                out_entries.append(
                    (ident + ".comfy_quant", "U8", (len(_COMFY_QUANT_A8W4_BYTES),), len(_COMFY_QUANT_A8W4_BYTES))
                )
                plan_exec.append((ident, "a8w4", sidx, info))

        hdr_bytes, _payload_bytes = _serialize_header(out_entries, out_metadata)
        default_cb = torch.tensor(_DEFAULT_A8W4_CODEBOOK, dtype=torch.float32)

        with tempfile.NamedTemporaryFile(
            mode="wb", dir=out_dir, prefix=".qf_clip_", suffix=".tmp", delete=False
        ) as tmp_fh:
            tmp_path = tmp_fh.name
            tmp_fh.write(hdr_bytes)

            for ident, mode, sidx, info in plan_exec:
                shard = src_index.shards[sidx]
                if mode == "passthrough":
                    _cc._stream_copy_passthrough(
                        shard.fh,
                        tmp_fh,
                        shard.data_start,
                        info,
                        check_float_finite=(info.dtype in _cc.FLOAT_DTYPES),
                    )
                    continue

                if mode == "dequant_fp8_bf16":
                    pfx = ident[: -len(".weight")] if ident.endswith(".weight") else ident
                    if len(info.shape) == 2:
                        fp8_st, _i8_sc, _i8_rot_gs, eff_chunk = _prepare_source_layer_dequant(
                            src_index,
                            shard,
                            info,
                            pfx,
                            chunk_rows=chunk_rows,
                            cq_obj=cq_by_prefix.get(pfx),
                            desc=src_descs.get(pfx),
                            global_block_size=global_block_size,
                        )
                        n_out = info.shape[0]
                        for r0 in range(0, n_out, eff_chunk):
                            r1 = min(n_out, r0 + eff_chunk)
                            w_f32 = _load_weight_rows_f32(
                                src_index,
                                shard,
                                info,
                                pfx,
                                r0,
                                r1,
                                fp8_state=fp8_st,
                                int8_scale_f32=None,
                                int8_convrot_gs=0,
                                device=device,
                            )
                            tmp_fh.write(_cc.tensor_to_bytes(w_f32.to(dtype=torch.bfloat16).contiguous()))
                    else:
                        scale_key, _ = _find_companion_scale(src_index, pfx)
                        if scale_key is None:
                            raise _cc.UnsupportedFormatError(f"Protected FP8 tensor {ident!r} lacks scale tensor")
                        sc_sidx, sc_info = src_index.tensors[scale_key]
                        sc_shard = src_index.shards[sc_sidx]
                        w_t = _cc._read_full_tensor(shard.fh, shard.data_start, info).to(
                            device=device, dtype=torch.float32
                        )
                        s_t = _cc._read_full_tensor(sc_shard.fh, sc_shard.data_start, sc_info).to(
                            device=device, dtype=torch.float32
                        )
                        if not torch.isfinite(s_t).all():
                            raise _cc.DataIntegrityError(f"non-finite FP8 scale in {scale_key!r}")
                        if int(s_t.numel()) == 1:
                            w_deq = w_t * s_t.reshape(())
                        elif s_t.ndim == 1 and w_t.ndim >= 1 and int(s_t.shape[0]) == int(w_t.shape[0]):
                            w_deq = w_t * s_t.reshape((int(w_t.shape[0]),) + (1,) * (w_t.ndim - 1))
                        elif tuple(s_t.shape) == tuple(w_t.shape):
                            w_deq = w_t * s_t
                        else:
                            raise _cc.UnsupportedFormatError(
                                f"Unsupported scale shape {tuple(s_t.shape)} for protected FP8 {ident!r} {tuple(w_t.shape)}"
                            )
                        if not torch.isfinite(w_deq).all():
                            raise _cc.DataIntegrityError(f"non-finite values after FP8 dequantization on {ident!r}")
                        tmp_fh.write(_cc.tensor_to_bytes(w_deq.to(dtype=torch.bfloat16).contiguous()))
                    continue

                cq_src = cq_by_prefix.get(ident)
                fp8_st, i8_sc, i8_rot_gs, eff_chunk = _prepare_source_layer_dequant(
                    src_index,
                    shard,
                    info,
                    ident,
                    chunk_rows=chunk_rows,
                    cq_obj=cq_src,
                    desc=src_descs.get(ident),
                    global_block_size=global_block_size,
                )
                n_out, k_in = info.shape

                if mode in ("int8_convrot", "int8_h256", "int8_per_row"):
                    use_rot = mode != "int8_per_row"
                    scale_parts: list[Any] = []
                    for r0 in range(0, n_out, eff_chunk):
                        r1 = min(n_out, r0 + eff_chunk)
                        w_f32 = _load_weight_rows_f32(
                            src_index,
                            shard,
                            info,
                            ident,
                            r0,
                            r1,
                            fp8_state=fp8_st,
                            int8_scale_f32=i8_sc,
                            int8_convrot_gs=i8_rot_gs,
                            device=device,
                        )
                        if use_rot:
                            if (k_in % _CONVROT_GROUP_SIZE) != 0:
                                raise _cc.UnsupportedFormatError(
                                    f"ConvRot-256 requires trailing dim % {_CONVROT_GROUP_SIZE} == 0 on {ident!r} (got {k_in})"
                                )
                            q_blk, s_blk_2d = _cc.quantize_convrot256_chunk(w_f32, device)
                            s_blk_2d = s_blk_2d.reshape(-1, 1)
                        else:
                            s_blk_2d = (w_f32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=_MIN_SCALE_CLAMP)
                            q_blk = (w_f32 / s_blk_2d).round().clamp(-127.0, 127.0).to(torch.int8)
                        q_blk = q_blk.detach().cpu().contiguous()
                        s_blk_2d = s_blk_2d.detach().cpu().contiguous()
                        tmp_fh.write(_cc.tensor_to_bytes(q_blk))
                        scale_parts.append(s_blk_2d)

                    tmp_fh.write(_cc.tensor_to_bytes(torch.cat(scale_parts, dim=0).contiguous()))
                    cq_out = (
                        _COMFY_QUANT_INT8_PER_ROW_BYTES
                        if mode == "int8_per_row"
                        else _COMFY_QUANT_INT8_CONVROT_BYTES
                    )
                    tmp_fh.write(cq_out)
                else:  # a8w4
                    cb = (
                        _fit_per_tensor_a8w4_codebook(
                            src_index,
                            shard,
                            info,
                            ident,
                            fp8_state=fp8_st,
                            int8_scale_f32=i8_sc,
                            int8_convrot_gs=i8_rot_gs,
                            device=device,
                        )
                        if cfg.per_tensor_codebook
                        else default_cb
                    )
                    s_ch_parts: list[Any] = []
                    # Seek/buffer relative scales only for current tensor [N, K/16] (~3 MB/layer at 32B)
                    s_rel_parts: list[Any] = []
                    for r0 in range(0, n_out, eff_chunk):
                        r1 = min(n_out, r0 + eff_chunk)
                        w_f32 = _load_weight_rows_f32(
                            src_index,
                            shard,
                            info,
                            ident,
                            r0,
                            r1,
                            fp8_state=fp8_st,
                            int8_scale_f32=i8_sc,
                            int8_convrot_gs=i8_rot_gs,
                            device=device,
                        )
                        q_blk, sc_blk, sr_blk = _quantize_a8w4_chunk(w_f32, cb, device)
                        tmp_fh.write(_cc.tensor_to_bytes(q_blk))
                        s_ch_parts.append(sc_blk)
                        s_rel_parts.append(sr_blk)

                    tmp_fh.write(_cc.tensor_to_bytes(torch.cat(s_ch_parts, dim=0).contiguous()))
                    tmp_fh.write(_cc.tensor_to_bytes(torch.cat(s_rel_parts, dim=0).contiguous()))
                    tmp_fh.write(_cc.tensor_to_bytes(cb.to(dtype=torch.float32).contiguous()))
                    tmp_fh.write(_COMFY_QUANT_A8W4_BYTES)

            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())

        verify_summary: dict[str, Any] | None = None
        if cfg.verify:
            verify_summary = _verify_converted_tmp_file(
                tmp_path,
                src_index,
                quantized_prefixes,
                cq_by_prefix,
                seed=cfg.seed,
                device=device,
                desc_map=src_descs,
                global_block_size=global_block_size,
            )

        _cc.atomic_publish(tmp_path, abs_out, overwrite=cfg.overwrite)
        tmp_path = None
        return {
            "status": "ok",
            "input": cfg.input_path,
            "output": abs_out,
            "format": fmt,
            "quant_embed": cfg.quant_embed,
            "quantized_layers": len(quantized_prefixes),
            "output_tensors": len(out_entries),
            "verified": verify_summary,
        }
    finally:
        src_index.close()
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def add_clip_convert_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags for ``quantfunc clip-convert``."""
    parser.add_argument("--input", "-i", required=True, help="Input .safetensors file or sharded directory.")
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output .safetensors checkpoint path (required unless --inspect).",
    )
    parser.add_argument(
        "--format",
        "-f",
        dest="target_format",
        default=None,
        help="Target non-NVFP4 format: int8_convrot or a8w4 (required unless --inspect).",
    )
    parser.add_argument(
        "--quant-embed",
        choices=QUANT_EMBED_MODES,
        default="none",
        help="Embedding table handling mode (default: none).",
    )
    parser.add_argument(
        "--per-tensor-codebook",
        action="store_true",
        default=False,
        help="Fit a per-layer 16-entry codebook via deterministic sampling (default: shared Gaussian codebook).",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=_DEFAULT_CHUNK_ROWS,
        help="Row streaming chunk size (>= 256 and multiple of 256, default: 2048).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device for per-tensor math (default: auto).",
    )
    parser.add_argument("--verify", action="store_true", default=False, help="Run post-write dequantization self-check.")
    parser.add_argument("--inspect", action="store_true", default=False, help="Header-only diagnostic JSON output.")
    parser.add_argument("--overwrite", action="store_true", default=False, help="Replace existing output file.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    parser.add_argument("--json", dest="as_json", action="store_true", default=False, help="Emit JSON output.")


def run_clip_convert_args(args: argparse.Namespace) -> int:
    """Execute parsed ``clip-convert`` CLI arguments; return exit code 0 or 2."""
    try:
        if getattr(args, "inspect", False):
            report = inspect_clip_checkpoint(str(args.input))
            print(json.dumps(report, indent=2, ensure_ascii=True))
            return 0
        if not getattr(args, "target_format", None):
            raise _cc.UsageError("--format (-f) is required unless --inspect is specified (int8_convrot or a8w4)")
        if not getattr(args, "output", None):
            raise _cc.UsageError("--output (-o) is required unless --inspect is specified")
        cfg = ClipConvertConfig(
            input_path=str(args.input),
            output_path=str(args.output),
            target_format=str(args.target_format),
            quant_embed=str(getattr(args, "quant_embed", "none")),
            per_tensor_codebook=bool(getattr(args, "per_tensor_codebook", False)),
            chunk_rows=int(getattr(args, "chunk_rows", _DEFAULT_CHUNK_ROWS)),
            device=str(getattr(args, "device", "auto")),
            verify=bool(getattr(args, "verify", False)),
            inspect=False,
            overwrite=bool(getattr(args, "overwrite", False)),
            seed=int(getattr(args, "seed", 42)),
        )
        res = convert_clip_checkpoint(cfg)
        if getattr(args, "as_json", False):
            print(json.dumps(res, indent=2, ensure_ascii=True))
        else:
            print(f"Converted CLIP checkpoint ({res['format']}, {res['quantized_layers']} layers) -> {res['output']}")
        return 0
    except (_cc.ConvertError, ValueError, OSError) as exc:
        print(f"clip-convert failed: {exc}", file=sys.stderr)
        return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = _cc._StrictArgumentParser(
        prog="python3 -m quantfunc.tools.clip_convert",
        description="QuantFunc Fast CLIP offline streaming converter (int8_convrot / a8w4).",
    )
    add_clip_convert_arguments(parser)
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except _cc.UsageError as exc:
        print(f"clip-convert usage error: {exc}", file=sys.stderr)
        return 2
    return run_clip_convert_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
