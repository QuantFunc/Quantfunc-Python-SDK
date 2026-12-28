"""L2 Universal Fast CLIP / causal text encoder wrapper over C-API #86..#94."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import os
import re
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Any

from quantfunc.core.checkpoint import (
    is_sealed_quantfunc_stub,
    sniff_safetensors_header,
    stat_identity_key,
)
from quantfunc.core.config import sync_native_auth_config
from quantfunc.core.memory import (
    register_vram_cache_cleaner,
    validate_unload_bytes,
    validate_unload_mode,
)
from quantfunc.native import capi, errors, handle, loader

_logger = logging.getLogger(__name__)

CLIP_ATTN_BACKENDS: dict[str, int] = {
    "auto": capi.QF_CLIP_ATTN_AUTO,
    "int8": capi.QF_CLIP_ATTN_INT8,
    "fp16": capi.QF_CLIP_ATTN_FP16,
    "int4": capi.QF_CLIP_ATTN_INT4,
}

CLIP_SPARSE_MODES: dict[str, int] = {
    "off": capi.QF_CLIP_SPARSE_OFF,
    "balanced": capi.QF_CLIP_SPARSE_BALANCED,
    "fast": capi.QF_CLIP_SPARSE_FAST,
}

CLIP_GRAPH_MODES: dict[str, int] = {
    "auto": 0,
    "off": 1,
    "on": 2,
}

CLIP_OFFLOAD_MODES: frozenset[str] = frozenset({"auto", "none", "resident", "unload"})
_CUDA_STREAM_LEGACY: int = 1

CLIP_ARCH_MAP: dict[str, int] = {
    "auto": capi.QF_CLIP_ARCH_UNKNOWN,
    "unknown": capi.QF_CLIP_ARCH_UNKNOWN,
    "qwen3": capi.QF_CLIP_ARCH_QWEN3,
    "qwen25_vl": capi.QF_CLIP_ARCH_QWEN25_VL,
    "qwen2.5_vl": capi.QF_CLIP_ARCH_QWEN25_VL,
    "qwen_2.5_vl": capi.QF_CLIP_ARCH_QWEN25_VL,
    "mistral": capi.QF_CLIP_ARCH_MISTRAL,
    "llama": capi.QF_CLIP_ARCH_LLAMA,
    "gemma4": capi.QF_CLIP_ARCH_GEMMA4,
    "umt5": capi.QF_CLIP_ARCH_UMT5,
    "gemma3": capi.QF_CLIP_ARCH_GEMMA3,
}

_CLIP_ARCH_NAMES: dict[int, str] = {
    capi.QF_CLIP_ARCH_UNKNOWN: "unknown",
    capi.QF_CLIP_ARCH_QWEN3: "qwen3",
    capi.QF_CLIP_ARCH_QWEN25_VL: "qwen25_vl",
    capi.QF_CLIP_ARCH_MISTRAL: "mistral",
    capi.QF_CLIP_ARCH_LLAMA: "llama",
    capi.QF_CLIP_ARCH_GEMMA4: "gemma4",
    capi.QF_CLIP_ARCH_UMT5: "umt5",
    capi.QF_CLIP_ARCH_GEMMA3: "gemma3",
}

CLIP_WEIGHT_FMT_NAMES: dict[int, str] = {
    capi.QF_CLIP_FMT_UNKNOWN: "unknown",
    capi.QF_CLIP_FMT_NVFP4: "nvfp4",
    capi.QF_CLIP_FMT_INT8_CONVROT: "int8_convrot",
    capi.QF_CLIP_FMT_A8W4: "a8w4",
    capi.QF_CLIP_FMT_MIXED: "mixed",
    capi.QF_CLIP_FMT_CONVROT_W4A8: "convrot_w4a8",
    capi.QF_CLIP_FMT_SYM_INT4: "sym_int4",
    capi.QF_CLIP_FMT_FP8: "fp8",
    capi.QF_CLIP_FMT_DENSE: "dense",
}

CLIP_NVFP4_EXEC_MODES: dict[str, int] = {
    "auto": 0,
    "fp4": 0,
    "mxfp8": capi.QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC,
    "w4a16": capi.QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC,
    "respect_full_prec_mm": capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM,
}

_MAX_CONFIG_JSON_BYTES: int = 1 << 20
_MAX_ST_HEADER_BYTES: int = 1 << 26
_DEFAULT_CLIP_ATTN_BACKEND: str = "int8"
_SM89_ARCH_CODE: int = 89
_INT8_ATTN_MAX_HEAD_DIM: int = 128
_INT8_UNSUPPORTED_ARCH_IDS: frozenset[int] = frozenset(
    {
        capi.QF_CLIP_ARCH_GEMMA3,
        capi.QF_CLIP_ARCH_GEMMA4,
        capi.QF_CLIP_ARCH_UMT5,
    }
)
_INT8_UNSUPPORTED_ARCH_NAMES: frozenset[str] = frozenset({"gemma3", "gemma4", "umt5"})
_VISION_KEY_PREFIXES: tuple[str, ...] = (
    "visual.",
    "model.visual.",
    "vision_model.",
    "model.vision_model.",
    "vision_tower.",
    "model.vision_tower.",
)
_MAX_DEEPSTACK_LEVELS: int = 3
_MAX_MROPE_AXES: int = 3


@dataclass(frozen=True)
class ClipInfo:
    """Immutable metadata decoded from ``qf_clip_info_t``."""

    arch: str
    arch_id: int
    weight_format: str
    weight_format_id: int
    hidden_size: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    act_dtype_id: int
    has_vision_tower: bool
    supports_current_sm: bool
    estimated_weight_bytes: int


def _require_torch() -> Any:
    import torch  # noqa: PLC0415

    return torch


def _resolve_clip_lib(lib: Any) -> Any:
    target = loader.load_lib() if lib is None else lib
    loader.bind_optional_clip(target)
    if not loader.has_native_clip_api(target):
        raise errors.UnsupportedError(
            "Loaded QuantFunc native library lacks optional Fast CLIP C-API (#86..#94); "
            "upgrade Engine to >= 0.0.28",
            status_code=capi.QF_ERR_UNSUPPORTED,
        )
    return target


def _normalize_attn_backend(value: str) -> int:
    key = str(value).strip().lower()
    if key not in CLIP_ATTN_BACKENDS:
        raise ValueError(
            f"Unsupported attention_backend={value!r}; expected one of {tuple(CLIP_ATTN_BACKENDS)}"
        )
    return CLIP_ATTN_BACKENDS[key]


def _resolve_device_sm_arch(lib: Any, device_id: int) -> int:
    if lib is not None:
        for fn_name in ("qf_query_device_caps", "qf_device_query_caps"):
            qfn = getattr(lib, fn_name, None)
            if callable(qfn):
                caps = capi.QFDeviceCaps()
                ctypes.memset(ctypes.byref(caps), 0, ctypes.sizeof(caps))
                caps.struct_size = ctypes.sizeof(capi.QFDeviceCaps)
                try:
                    st = int(qfn(int(device_id), ctypes.byref(caps)))
                except Exception:  # noqa: BLE001
                    st = -1
                if st == capi.QF_OK and int(caps.arch_code) > 0:
                    return int(caps.arch_code)
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(int(device_id))
            return int(major) * 10 + int(minor)
    except Exception:  # noqa: BLE001
        pass
    return 0


_UNSUP_INT8_DIAG_RE = re.compile(
    r"(?:^|QF:|[^A-Z0-9_])(TE_ATTN_D|TE_ATTN_BIAS)(?:$|[^A-Z0-9_])"
)


def _is_unsupported_int8_attn_diag(status: int, detail: str) -> bool:
    return int(status) == capi.QF_ERR_UNSUPPORTED and bool(
        _UNSUP_INT8_DIAG_RE.search(str(detail or ""))
    )


_CLIP_HEADER_CACHE_MAX_ENTRIES: int = 64
_CLIP_HEADER_CACHE_LOCK = threading.Lock()
_CLIP_HEADER_CACHE: OrderedDict[tuple[str, int, int, int, int], dict[str, Any]] = OrderedDict()

_CLIP_EMBED_CACHE_MAX_ENTRIES: int = 16
_CLIP_EMBED_CACHE_MAX_BYTES: int = 128 << 20
_CLIP_INSTANCES_LOCK = threading.Lock()
_CLIP_INSTANCES: weakref.WeakSet[FastClipEncoder] = weakref.WeakSet()


def clear_clip_header_cache() -> None:
    """Clear the stat4-keyed CLIP safetensors header inspect LRU."""
    with _CLIP_HEADER_CACHE_LOCK:
        _CLIP_HEADER_CACHE.clear()


def _clean_fast_clip_caches(mode: str, device_id: int | None) -> int:
    if mode != "release_all":
        return 0
    if device_id is None:
        clear_clip_header_cache()
    with _CLIP_INSTANCES_LOCK:
        instances = list(_CLIP_INSTANCES)
    for inst in instances:
        if device_id is not None and int(getattr(inst, "_device_id", -1)) != int(device_id):
            continue
        try:
            inst.clear_embed_cache()
        except Exception:  # noqa: BLE001
            pass
    return 0


register_vram_cache_cleaner("fast_clip_embed", _clean_fast_clip_caches)


def _hash_tensor_into(hasher: Any, tag: bytes, tensor: Any | None, *, max_bytes: int) -> bool:
    hasher.update(tag)
    if tensor is None:
        hasher.update(b"\x00")
        return True
    raw_nbytes = int(tensor.numel()) * int(tensor.element_size())
    if raw_nbytes > max_bytes:
        return False
    tc = tensor.detach().to(device="cpu").contiguous()
    nbytes = int(tc.numel()) * int(tc.element_size())
    if nbytes > max_bytes:
        return False
    meta = f"{tc.dtype}|{tuple(int(d) for d in tc.shape)}|{nbytes}".encode("ascii")
    hasher.update(b"\x01")
    hasher.update(len(meta).to_bytes(4, "little"))
    hasher.update(meta)
    if nbytes > 0:
        hasher.update(ctypes.string_at(int(tc.data_ptr()), nbytes))
    return True


def _inspect_clip_header_for_attn(weights_path: str | None) -> dict[str, Any]:
    if not weights_path:
        return {}
    pre_key = stat_identity_key(weights_path, follow_symlinks=True)
    if pre_key is not None:
        with _CLIP_HEADER_CACHE_LOCK:
            cached = _CLIP_HEADER_CACHE.get(pre_key)
            if cached is not None:
                _CLIP_HEADER_CACHE.move_to_end(pre_key)
                return dict(cached)
    try:
        hdr = sniff_safetensors_header(
            weights_path,
            max_header_bytes=_MAX_ST_HEADER_BYTES,
            validate_offsets=False,
        )
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(hdr, dict):
        return {}
    meta = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else None
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    if is_sealed_quantfunc_stub(meta, tensors):
        result: dict[str, Any] = {"is_sealed": True}
    else:
        is_umt5 = "shared.weight" in hdr and (
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight" in hdr
            or "encoder.block.23.layer.1.DenseReluDense.wi_1.weight" in hdr
        )
        is_gemma = (
            "model.layers.0.post_feedforward_layernorm.weight" in hdr
            or "model.language_model.layers.0.post_feedforward_layernorm.weight" in hdr
            or any(k.endswith(".layer_scalar") for k in hdr if isinstance(k, str))
        )
        max_qk_norm_dim = 0
        for k, meta_val in hdr.items():
            if not isinstance(k, str) or not k.endswith(".self_attn.q_norm.weight"):
                continue
            if k.startswith(_VISION_KEY_PREFIXES) or ".vision_tower." in k or ".vision_model." in k or ".visual." in k:
                continue
            shape = meta_val.get("shape") if isinstance(meta_val, dict) else None
            if isinstance(shape, list) and shape and isinstance(shape[0], int) and not isinstance(shape[0], bool):
                if shape[0] > max_qk_norm_dim:
                    max_qk_norm_dim = shape[0]
        result = {
            "is_sealed": False,
            "is_umt5": is_umt5,
            "is_gemma": is_gemma,
            "max_qk_norm_dim": max_qk_norm_dim,
        }
    if pre_key is not None and stat_identity_key(weights_path, follow_symlinks=True) == pre_key:
        with _CLIP_HEADER_CACHE_LOCK:
            _CLIP_HEADER_CACHE[pre_key] = dict(result)
            _CLIP_HEADER_CACHE.move_to_end(pre_key)
            while len(_CLIP_HEADER_CACHE) > _CLIP_HEADER_CACHE_MAX_ENTRIES:
                _CLIP_HEADER_CACHE.popitem(last=False)
    return dict(result)


def _parse_config_json_dict(config_json: str | dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(config_json, dict):
        return config_json
    if isinstance(config_json, str):
        try:
            obj = json.loads(config_json)
        except (ValueError, TypeError, RecursionError):
            return None
        return obj if isinstance(obj, dict) else None
    return None


def _resolve_effective_clip_attn_backend(
    attention_backend: str,
    *,
    arch: str = "auto",
    weights_path: str | None = None,
    config_json: str | dict[str, Any] | None = None,
    device_id: int = 0,
    lib: Any = None,
    info: ClipInfo | None = None,
) -> str:
    _normalize_attn_backend(attention_backend)
    norm_backend = str(attention_backend).strip().lower()
    if norm_backend != "int8":
        return norm_backend

    arch_key = str(arch or "auto").strip().lower()
    arch_hint_id = CLIP_ARCH_MAP.get(arch_key, capi.QF_CLIP_ARCH_UNKNOWN)
    info_arch_id = int(info.arch_id) if info is not None else capi.QF_CLIP_ARCH_UNKNOWN
    info_head_dim = int(info.head_dim) if info is not None else 0

    downgrade_reason: str | None = None
    if (
        arch_key in _INT8_UNSUPPORTED_ARCH_NAMES
        or arch_hint_id in _INT8_UNSUPPORTED_ARCH_IDS
        or info_arch_id in _INT8_UNSUPPORTED_ARCH_IDS
    ):
        downgrade_reason = f"architecture {arch_key}/{info.arch if info is not None else arch_hint_id}"
    elif info_head_dim > _INT8_ATTN_MAX_HEAD_DIM:
        downgrade_reason = f"head_dim={info_head_dim} > {_INT8_ATTN_MAX_HEAD_DIM}"

    if downgrade_reason is None:
        cfg_obj = _parse_config_json_dict(config_json)
        if cfg_obj is not None:
            text_cfg = cfg_obj.get("text_config")
            cfg_dicts = (cfg_obj, text_cfg) if isinstance(text_cfg, dict) else (cfg_obj,)
            for sub_cfg in cfg_dicts:
                model_type = str(sub_cfg.get("model_type") or "").strip().lower()
                if any(tok in model_type for tok in ("gemma3", "gemma4", "umt5")):
                    downgrade_reason = f"model_type={model_type!r}"
                    break
                for dim_key in ("head_dim", "global_head_dim"):
                    raw_d = sub_cfg.get(dim_key)
                    if isinstance(raw_d, int) and not isinstance(raw_d, bool) and raw_d > _INT8_ATTN_MAX_HEAD_DIM:
                        downgrade_reason = f"{dim_key}={raw_d} > {_INT8_ATTN_MAX_HEAD_DIM}"
                        break
                if downgrade_reason is not None:
                    break

    if downgrade_reason is None and weights_path and lib is not None:
        try:
            probed = handle.probe_checkpoint_capabilities(lib, weights_path)
        except Exception:  # noqa: BLE001
            probed = None
        if isinstance(probed, dict):
            default_clip = str(probed.get("default_clip_attn_backend") or "").strip().lower()
            if default_clip == "auto":
                downgrade_reason = "engine #95 capability reports default_clip_attn_backend='auto'"

    hdr_info = _inspect_clip_header_for_attn(weights_path) if downgrade_reason is None else {}
    if downgrade_reason is None and hdr_info and not hdr_info.get("is_sealed"):
        if hdr_info.get("is_gemma"):
            downgrade_reason = "Gemma checkpoint structure"
        elif hdr_info.get("is_umt5"):
            downgrade_reason = "UMT5 checkpoint structure"
        elif int(hdr_info.get("max_qk_norm_dim") or 0) > _INT8_ATTN_MAX_HEAD_DIM:
            downgrade_reason = f"q_norm head_dim={hdr_info['max_qk_norm_dim']} > {_INT8_ATTN_MAX_HEAD_DIM}"

    _ = device_id
    if downgrade_reason is not None:
        _logger.info(
            "FastClipEncoder: downgrading attention_backend 'int8' -> 'auto' (%s)",
            downgrade_reason,
        )
        return "auto"
    return "int8"


def _normalize_sparse_mode(value: str) -> int:
    key = str(value).strip().lower()
    if key not in CLIP_SPARSE_MODES:
        raise ValueError(
            f"Unsupported sparse_attn={value!r}; expected one of {tuple(CLIP_SPARSE_MODES)}"
        )
    return CLIP_SPARSE_MODES[key]


def _normalize_graph_mode(value: str | bool | int) -> int:
    if isinstance(value, bool):
        return CLIP_GRAPH_MODES["on" if value else "off"]
    if isinstance(value, int):
        if value in (0, 1, 2):
            return int(value)
        raise ValueError(f"Unsupported graph_mode={value!r}; expected 'auto', 'off', or 'on'")
    key = str(value).strip().lower()
    if key not in CLIP_GRAPH_MODES:
        raise ValueError(f"Unsupported graph_mode={value!r}; expected 'auto', 'off', or 'on'")
    return CLIP_GRAPH_MODES[key]


def _normalize_arch_hint(value: str) -> int:
    key = str(value).strip().lower()
    if key not in CLIP_ARCH_MAP:
        raise ValueError(f"Unsupported arch={value!r}; expected one of {tuple(CLIP_ARCH_MAP)}")
    return CLIP_ARCH_MAP[key]


def _has_nul(obj: Any) -> bool:
    if isinstance(obj, str):
        return "\x00" in obj
    if isinstance(obj, dict):
        return any(_has_nul(k) or _has_nul(v) for k, v in obj.items())
    if isinstance(obj, list | tuple):
        return any(_has_nul(item) for item in obj)
    return False


_DEEPSTACK_MERGER_IDX_RE = re.compile(r"(?:^|\.)deepstack_merger_list\.(\d+)\.")
_MINIMAX_H3_DEFAULT_DEEPSTACK_INDEXES: tuple[int, ...] = (8, 16, 24)
_MAX_DEEPSTACK_INDEXES = 3
_MAX_VISION_DEPTH = 128
_VISION_FALSY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


def _native_vision_tower_env_disabled() -> bool:
    raw = (os.environ.get("QF_NATIVE_VISION_TOWER") or "").strip().lower()
    return raw in _VISION_FALSY_ENV_VALUES


def _normalize_deepstack_indexes(raw: Any) -> tuple[int, ...] | None:
    """Validate 1..3 strictly increasing vision layer indexes in [0, 128)."""
    if raw is None or isinstance(raw, (str, bytes, bytearray, Mapping)):
        return None
    if not isinstance(raw, (list, tuple)):
        return None
    if not (1 <= len(raw) <= _MAX_DEEPSTACK_INDEXES):
        return None
    vals: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        if not (0 <= item < _MAX_VISION_DEPTH):
            return None
        if vals and item <= vals[-1]:
            return None
        vals.append(int(item))
    return tuple(vals)


def _extract_deepstack_indexes_from_obj(obj: Any) -> tuple[int, ...] | None:
    if isinstance(obj, str):
        if len(obj.encode("utf-8")) > _MAX_CONFIG_JSON_BYTES:
            return None
        try:
            obj = json.loads(obj)
        except Exception:  # noqa: BLE001
            return None
    if isinstance(obj, (list, tuple)):
        return _normalize_deepstack_indexes(obj)
    if not isinstance(obj, Mapping):
        return None
    vc = obj.get("vision_config")
    if isinstance(vc, str):
        res_vc = _extract_deepstack_indexes_from_obj(vc)
        if res_vc is not None:
            return res_vc
    elif isinstance(vc, Mapping):
        res_vc = _normalize_deepstack_indexes(vc.get("deepstack_visual_indexes"))
        if res_vc is not None:
            return res_vc
    return _normalize_deepstack_indexes(obj.get("deepstack_visual_indexes"))


def _read_sibling_config_deepstack_indexes(weights_path: str | None) -> tuple[int, ...] | None:
    if not weights_path or not isinstance(weights_path, str):
        return None
    cfg_path = os.path.join(os.path.dirname(weights_path), "config.json")
    try:
        if not os.path.isfile(cfg_path) or os.path.getsize(cfg_path) > _MAX_CONFIG_JSON_BYTES:
            return None
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw_obj = json.load(fh)
    except Exception:  # noqa: BLE001
        return None
    return _extract_deepstack_indexes_from_obj(raw_obj)


def _count_header_deepstack_mergers(weights_path: str | None) -> tuple[int, bool]:
    if not weights_path:
        return 0, False
    try:
        hdr = sniff_safetensors_header(weights_path)
    except Exception:  # noqa: BLE001
        return 0, False
    if not isinstance(hdr, Mapping):
        return 0, False
    meta = hdr.get("__metadata__")
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    try:
        sealed = bool(is_sealed_quantfunc_stub(meta if isinstance(meta, Mapping) else None, tensors))
    except Exception:  # noqa: BLE001
        sealed = False
    seen: set[int] = set()
    for key in tensors:
        if not isinstance(key, str):
            continue
        m = _DEEPSTACK_MERGER_IDX_RE.search(key)
        if m is not None:
            seen.add(int(m.group(1)))
    return len(seen), sealed


def _resolve_sdk_vision_deepstack_indexes(
    weights_path: str | None,
    *,
    config_json: str | dict[str, Any] | None = None,
    vision_config: Mapping[str, Any] | None = None,
    allow_minimax_fallback: bool = False,
) -> tuple[tuple[int, ...] | None, str]:
    """4-tier SDK resolution: caller config_json -> sibling config.json -> explicit vision_config -> MiniMax-H3 fallback."""
    if config_json is not None:
        from_caller = _extract_deepstack_indexes_from_obj(config_json)
        if from_caller is not None:
            return from_caller, "caller_config_json"
    from_sib = _read_sibling_config_deepstack_indexes(weights_path)
    if from_sib is not None:
        return from_sib, "sibling_config"
    if vision_config is not None:
        from_hf = _extract_deepstack_indexes_from_obj(vision_config)
        if from_hf is not None:
            return from_hf, "hf_vision_config"
    if allow_minimax_fallback:
        n_mergers, sealed = _count_header_deepstack_mergers(weights_path)
        if n_mergers == len(_MINIMAX_H3_DEFAULT_DEEPSTACK_INDEXES) or sealed:
            return _MINIMAX_H3_DEFAULT_DEEPSTACK_INDEXES, "minimax_fallback"
    return None, ""


def _merge_vision_config_into_config_json(
    config_json: str | dict[str, Any] | None,
    *,
    weights_path: str | None,
    vision_config: Mapping[str, Any] | None = None,
    allow_minimax_fallback: bool = False,
) -> str | dict[str, Any] | None:
    """Return effective config_json with resolved `vision_config.deepstack_visual_indexes` merged without mutating caller."""
    ds_idxs, src = _resolve_sdk_vision_deepstack_indexes(
        weights_path,
        config_json=config_json,
        vision_config=vision_config,
        allow_minimax_fallback=allow_minimax_fallback,
    )
    if ds_idxs is None or src == "caller_config_json":
        return config_json
    if config_json is None:
        return {"vision_config": {"deepstack_visual_indexes": list(ds_idxs)}}
    base_dict: dict[str, Any]
    if isinstance(config_json, dict):
        base_dict = dict(config_json)
    elif isinstance(config_json, str):
        parsed = _parse_config_json_dict(config_json)
        if parsed is None:
            return config_json
        base_dict = dict(parsed)
    else:
        return config_json
    existing_vc = base_dict.get("vision_config")
    merged_vc = dict(existing_vc) if isinstance(existing_vc, Mapping) else {}
    merged_vc["deepstack_visual_indexes"] = list(ds_idxs)
    base_dict["vision_config"] = merged_vc
    return base_dict


def _encode_config_json(config_json: str | dict[str, Any] | None) -> bytes | None:
    if config_json is None:
        return None
    if isinstance(config_json, dict):
        if _has_nul(config_json):
            raise ValueError("config_json must not contain NUL bytes")
        raw_str = json.dumps(config_json, allow_nan=False, separators=(",", ":"))
    elif isinstance(config_json, str):
        raw_str = config_json
    else:
        raise TypeError("config_json must be str, dict, or None")
    if "\x00" in raw_str:
        raise ValueError("config_json must not contain NUL bytes")
    raw = raw_str.encode("utf-8")
    if len(raw) > _MAX_CONFIG_JSON_BYTES:
        raise ValueError(f"config_json exceeds 1 MiB limit ({len(raw)} bytes)")
    return raw


def _validate_weights_path(weights_path: str | PathLike[str]) -> str:
    if not weights_path:
        raise ValueError("weights_path must not be empty")
    raw_path = os.fspath(weights_path)
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
        raise ValueError("weights_path must be a non-empty string without NUL bytes")
    return raw_path


def _normalize_nvfp4_exec_mode(value: str) -> int:
    if not isinstance(value, str):
        raise ValueError(
            f"Unsupported nvfp4_exec_mode={value!r}; expected one of {tuple(sorted(CLIP_NVFP4_EXEC_MODES))}"
        )
    key = value.strip().lower()
    if key not in CLIP_NVFP4_EXEC_MODES:
        raise ValueError(
            f"Unsupported nvfp4_exec_mode={value!r}; expected one of {tuple(sorted(CLIP_NVFP4_EXEC_MODES))}"
        )
    return CLIP_NVFP4_EXEC_MODES[key]


def _build_clip_config(
    *,
    device_id: int,
    attention_backend: str,
    sparse_attn: str,
    vram_budget_mb: int,
    graph_mode: str | bool | int,
    arch: str,
    respect_full_prec_mm: bool,
    nvfp4_exec_mode: str = "auto",
    config_json: str | dict[str, Any] | None,
) -> tuple[capi.QFClipConfig, bytes | None]:
    if isinstance(device_id, bool) or int(device_id) < 0:
        raise ValueError(f"device_id must be >= 0, got {device_id!r}")
    if isinstance(vram_budget_mb, bool) or int(vram_budget_mb) < 0:
        raise ValueError(f"vram_budget_mb must be >= 0, got {vram_budget_mb!r}")
    if not isinstance(respect_full_prec_mm, bool):
        raise ValueError(f"respect_full_prec_mm must be bool, got {respect_full_prec_mm!r}")
    exec_flags = _normalize_nvfp4_exec_mode(nvfp4_exec_mode)
    cfg_flags = exec_flags | (capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM if respect_full_prec_mm else 0)
    cfg_bytes = _encode_config_json(config_json)
    cfg = capi.QFClipConfig(
        struct_size=ctypes.sizeof(capi.QFClipConfig),
        device_id=int(device_id),
        attn_mode=_normalize_attn_backend(attention_backend),
        sparse_mode=_normalize_sparse_mode(sparse_attn),
        vram_budget_mb=int(vram_budget_mb),
        graph_mode=_normalize_graph_mode(graph_mode),
        arch_hint=_normalize_arch_hint(arch),
        flags=cfg_flags,
        config_json_utf8=cfg_bytes,
    )
    return cfg, cfg_bytes


def _info_from_cstruct(raw: capi.QFClipInfo) -> ClipInfo:
    arch_id = int(raw.arch)
    fmt_id = int(raw.weight_fmt)
    return ClipInfo(
        arch=_CLIP_ARCH_NAMES.get(arch_id, f"unknown({arch_id})"),
        arch_id=arch_id,
        weight_format=CLIP_WEIGHT_FMT_NAMES.get(fmt_id, f"unknown({fmt_id})"),
        weight_format_id=fmt_id,
        hidden_size=int(raw.hidden_size),
        num_layers=int(raw.num_layers),
        num_q_heads=int(raw.num_q_heads),
        num_kv_heads=int(raw.num_kv_heads),
        head_dim=int(raw.head_dim),
        vocab_size=int(raw.vocab_size),
        act_dtype_id=int(raw.act_dtype),
        has_vision_tower=bool(raw.has_vision_tower),
        supports_current_sm=bool(raw.supports_current_sm),
        estimated_weight_bytes=int(raw.estimated_weight_bytes),
    )


def _act_torch_dtype(torch_mod: Any, qf_dtype_id: int) -> Any:
    if qf_dtype_id == capi.QF_DTYPE_FP16:
        return torch_mod.float16
    if qf_dtype_id == capi.QF_DTYPE_FP32:
        return torch_mod.float32
    return torch_mod.bfloat16


def _as_host_i32_tensor(torch_mod: Any, value: Any, name: str) -> Any:
    if isinstance(value, torch_mod.Tensor):
        t = value.detach()
        if t.dtype == torch_mod.bool or t.is_floating_point() or t.is_complex():
            raise TypeError(f"{name} must be an integer tensor, got dtype={t.dtype}")
        if t.device.type != "cpu":
            t = t.cpu()
        if t.dtype != torch_mod.int32:
            t = t.to(dtype=torch_mod.int32)
        return t.contiguous()
    # Validate non-tensor inputs (reject bool/float elements before int32 truncation)
    if isinstance(value, bool | float | complex | str | bytes | bytearray):
        raise TypeError(f"{name} must be an integer array or tensor, got {type(value).__name__}")
    raw_t = torch_mod.as_tensor(value, device="cpu")
    if not isinstance(raw_t, torch_mod.Tensor) or raw_t.dtype == torch_mod.bool or raw_t.is_floating_point() or raw_t.is_complex():
        raise TypeError(f"{name} must contain integers, got dtype={getattr(raw_t, 'dtype', type(value))}")
    return raw_t.to(dtype=torch_mod.int32).contiguous()


def _as_host_u8_tensor(torch_mod: Any, value: Any, name: str) -> Any:
    if isinstance(value, torch_mod.Tensor):
        t = value.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        if t.dtype == torch_mod.bool:
            t = t.to(dtype=torch_mod.uint8)
        elif t.dtype != torch_mod.uint8:
            t = t.to(dtype=torch_mod.uint8)
        return t.contiguous()
    t = torch_mod.as_tensor(value, dtype=torch_mod.uint8, device="cpu")
    if not isinstance(t, torch_mod.Tensor):
        raise TypeError(f"{name} must convert to uint8 tensor")
    return t.contiguous()


def _compute_effective_seq_len(
    attention_mask_host: Any,
    batch_size: int,
    seq_len: int,
    truncate_right_pad: bool,
) -> int:
    _allow, eff_len = _resolve_right_pad_truncation(
        attention_mask_host,
        None,
        batch_size,
        seq_len,
        truncate_right_pad,
    )
    return eff_len


def _resolve_right_pad_truncation(
    attention_mask_host: Any,
    visual_pos_mask_host: Any,
    batch_size: int,
    seq_len: int,
    truncate_right_pad: bool,
) -> tuple[bool, int]:
    """Return ``(enable_flag, s_eff)`` with strict left-pad / contiguous-prefix / VLM-tail safety."""
    if not truncate_right_pad or attention_mask_host is None:
        return False, seq_len
    if batch_size == 1:
        m1d = attention_mask_host[0] != 0
        nz = m1d.nonzero(as_tuple=False)
        if int(nz.numel()) == 0:
            if visual_pos_mask_host is not None and int((visual_pos_mask_host[0] != 0).sum().item()) > 0:
                return False, seq_len
            return True, 1
        s_valid_end = int(nz[-1].item()) + 1
        is_left_padded = bool(m1d[0].item() == 0)
        if is_left_padded or int((m1d[:s_valid_end] == 0).sum().item()) > 0:
            return False, seq_len
        if visual_pos_mask_host is not None:
            vis_nz = (visual_pos_mask_host[0] != 0).nonzero(as_tuple=False)
            if int(vis_nz.numel()) > 0:
                max_vis_idx = int(vis_nz[-1].item())
                if not (s_valid_end > max_vis_idx):
                    return False, seq_len
        return True, s_valid_end
    valid_cols = (attention_mask_host != 0).any(dim=0)
    nz = valid_cols.nonzero(as_tuple=False)
    if int(nz.numel()) == 0:
        if visual_pos_mask_host is not None and int((visual_pos_mask_host != 0).sum().item()) > 0:
            return False, seq_len
        return True, 1
    s_valid_end = int(nz[-1].item()) + 1
    if bool((attention_mask_host[:, 0] == 0).all().item()):
        return False, seq_len
    if visual_pos_mask_host is not None:
        vis_cols = (visual_pos_mask_host != 0).any(dim=0).nonzero(as_tuple=False)
        if int(vis_cols.numel()) > 0 and not (s_valid_end > int(vis_cols[-1].item())):
            return False, seq_len
    return True, s_valid_end


class FastClipEncoder:
    """Managed QuantFunc native Fast CLIP causal text encoder (C-API #86..#94)."""

    def __init__(
        self,
        weights_path: str | PathLike[str],
        *,
        device_id: int = 0,
        attention_backend: str = _DEFAULT_CLIP_ATTN_BACKEND,
        sparse_attn: str = "off",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        graph_mode: str | bool = "auto",
        arch: str = "auto",
        respect_full_prec_mm: bool = False,
        nvfp4_exec_mode: str = "auto",
        unload_after_encode: bool | None = None,
        config_json: str | dict[str, Any] | None = None,
        vision_config: Mapping[str, Any] | None = None,
        allow_minimax_vision_fallback: bool = False,
        lib: Any = None,
    ) -> None:
        offload_key = str(offload_mode).strip().lower()
        if offload_key not in CLIP_OFFLOAD_MODES:
            raise ValueError(
                f"Unsupported offload_mode={offload_mode!r}; expected one of {tuple(sorted(CLIP_OFFLOAD_MODES))}"
            )
        norm_path = _validate_weights_path(weights_path)
        self._lib = _resolve_clip_lib(lib)
        eff_config_json = _merge_vision_config_into_config_json(
            config_json,
            weights_path=norm_path,
            vision_config=vision_config,
            allow_minimax_fallback=allow_minimax_vision_fallback,
        )
        eff_attn_backend = _resolve_effective_clip_attn_backend(
            attention_backend,
            arch=arch,
            weights_path=norm_path,
            config_json=eff_config_json,
            device_id=device_id,
            lib=self._lib,
        )
        cfg, cfg_bytes = _build_clip_config(
            device_id=device_id,
            attention_backend=eff_attn_backend,
            sparse_attn=sparse_attn,
            vram_budget_mb=vram_budget_mb,
            graph_mode=graph_mode,
            arch=arch,
            respect_full_prec_mm=respect_full_prec_mm,
            nvfp4_exec_mode=nvfp4_exec_mode,
            config_json=eff_config_json,
        )
        self._effective_config_json_bytes = cfg_bytes

        self._weights_path = norm_path
        self._device_id = int(device_id)
        self._attn_mode = _normalize_attn_backend(eff_attn_backend)
        self._sparse_mode = _normalize_sparse_mode(sparse_attn)
        self._graph_mode = _normalize_graph_mode(graph_mode)
        self._vram_budget_mb = int(vram_budget_mb)
        self._offload_mode = offload_key
        self._unload_after_encode = bool(unload_after_encode) if unload_after_encode is not None else (offload_key == "unload")
        self._lock = threading.RLock()
        self._embed_cache_lock = threading.Lock()
        self._embed_cache: OrderedDict[tuple[Any, ...], tuple[Any, Any | None, int]] = OrderedDict()
        self._embed_cache_bytes: int = 0
        self._embed_cache_gen: int = 0
        self._closed: bool = False
        self._clip_handle: handle.NativeClipHandle | None = None
        self._raw_handle: ctypes.c_void_p | None = None

        _keepalive = cfg_bytes
        sync_native_auth_config(self._lib, device_id=self._device_id)
        handle._refresh_cache_dir_best_effort(config_json=cfg.config_json_utf8)
        out_handle = ctypes.c_void_p()
        w_bytes = self._weights_path.encode("utf-8")
        st = self._lib.qf_clip_create(w_bytes, ctypes.byref(cfg), ctypes.byref(out_handle))
        detail = loader.last_err(self._lib) if st != capi.QF_OK else ""
        if eff_attn_backend == "int8" and _is_unsupported_int8_attn_diag(st, detail):
            _logger.info(
                "FastClipEncoder: qf_clip_create rejected 'int8' (%s); retrying once with 'auto'",
                detail,
            )
            eff_attn_backend = "auto"
            cfg.attn_mode = capi.QF_CLIP_ATTN_AUTO
            self._attn_mode = capi.QF_CLIP_ATTN_AUTO
            out_handle = ctypes.c_void_p()
            st = self._lib.qf_clip_create(w_bytes, ctypes.byref(cfg), ctypes.byref(out_handle))
            detail = loader.last_err(self._lib) if st != capi.QF_OK else ""
        errors.raise_for_status(st, context="qf_clip_create", detail=detail)
        if not out_handle or not out_handle.value:
            raise errors.InternalEngineError("qf_clip_create succeeded with null handle")
        handle._maybe_emit_free_wm_notice(
            self._lib,
            device_id=self._device_id,
            config_json=cfg.config_json_utf8,
        )
        clip_hdl = handle.NativeClipHandle(self._lib, out_handle, device_id=self._device_id)
        self._clip_handle = clip_hdl
        self._lock = clip_hdl._lock
        with _CLIP_INSTANCES_LOCK:
            _CLIP_INSTANCES.add(self)
        try:
            self._info = self.get_info()
            if self._attn_mode == capi.QF_CLIP_ATTN_INT8:
                post_backend = _resolve_effective_clip_attn_backend(
                    "int8",
                    arch=arch,
                    weights_path=None,
                    config_json=config_json,
                    device_id=self._device_id,
                    lib=self._lib,
                    info=self._info,
                )
                if post_backend != "int8" and callable(getattr(self._lib, "qf_clip_set_runtime_options", None)):
                    self.set_runtime_options(attention_backend=post_backend)
        except BaseException:
            self.close()
            raise

    @classmethod
    def probe(
        cls,
        weights_path: str | PathLike[str],
        *,
        device_id: int = 0,
        attention_backend: str = _DEFAULT_CLIP_ATTN_BACKEND,
        sparse_attn: str = "off",
        vram_budget_mb: int = 0,
        graph_mode: str | bool = "auto",
        arch: str = "auto",
        respect_full_prec_mm: bool = False,
        nvfp4_exec_mode: str = "auto",
        config_json: str | dict[str, Any] | None = None,
        vision_config: Mapping[str, Any] | None = None,
        allow_minimax_vision_fallback: bool = False,
        lib: Any = None,
    ) -> ClipInfo:
        """Probe safetensors metadata header-only via ``qf_clip_probe`` (#86)."""
        norm_path = _validate_weights_path(weights_path)
        target = _resolve_clip_lib(lib)
        eff_config_json = _merge_vision_config_into_config_json(
            config_json,
            weights_path=norm_path,
            vision_config=vision_config,
            allow_minimax_fallback=allow_minimax_vision_fallback,
        )
        eff_attn_backend = _resolve_effective_clip_attn_backend(
            attention_backend,
            arch=arch,
            weights_path=norm_path,
            config_json=eff_config_json,
            device_id=device_id,
            lib=target,
        )
        cfg, cfg_bytes = _build_clip_config(
            device_id=device_id,
            attention_backend=eff_attn_backend,
            sparse_attn=sparse_attn,
            vram_budget_mb=vram_budget_mb,
            graph_mode=graph_mode,
            arch=arch,
            respect_full_prec_mm=respect_full_prec_mm,
            nvfp4_exec_mode=nvfp4_exec_mode,
            config_json=eff_config_json,
        )
        _keepalive = cfg_bytes
        sync_native_auth_config(target, device_id=int(device_id))
        handle._refresh_cache_dir_best_effort(config_json=cfg.config_json_utf8)
        c_info = capi.QFClipInfo(struct_size=ctypes.sizeof(capi.QFClipInfo))
        w_bytes = norm_path.encode("utf-8")
        st = target.qf_clip_probe(w_bytes, ctypes.byref(cfg), ctypes.byref(c_info))
        detail = loader.last_err(target) if st != capi.QF_OK else ""
        if eff_attn_backend == "int8" and _is_unsupported_int8_attn_diag(st, detail):
            _logger.info(
                "FastClipEncoder: qf_clip_probe rejected 'int8' (%s); retrying once with 'auto'",
                detail,
            )
            cfg.attn_mode = capi.QF_CLIP_ATTN_AUTO
            st = target.qf_clip_probe(w_bytes, ctypes.byref(cfg), ctypes.byref(c_info))
            detail = loader.last_err(target) if st != capi.QF_OK else ""
        errors.raise_for_status(st, context="qf_clip_probe", detail=detail)
        return _info_from_cstruct(c_info)

    @classmethod
    def from_pretrained(
        cls,
        weights_path: str | PathLike[str],
        **kwargs: Any,
    ) -> FastClipEncoder:
        """Instantiate ``FastClipEncoder`` from a converted checkpoint file."""
        return cls(weights_path, **kwargs)

    @property
    def info(self) -> ClipInfo:
        return self._info

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def _handle(self) -> ctypes.c_void_p | None:
        ch = self.__dict__.get("_clip_handle")
        if ch is not None:
            return ch.clip
        return self.__dict__.get("_raw_handle")

    @_handle.setter
    def _handle(self, value: ctypes.c_void_p | None) -> None:
        self.__dict__["_raw_handle"] = value
        ch = self.__dict__.get("_clip_handle")
        if ch is not None:
            ch.clip = value

    @property
    def is_closed(self) -> bool:
        return self._handle is None

    def _handle_lock(self) -> Any:
        ch = self.__dict__.get("_clip_handle")
        if ch is not None:
            return ch._lock
        lock = getattr(self, "_lock", None)
        return lock if lock is not None else contextlib.nullcontext()

    def _require_open_handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise RuntimeError("FastClipEncoder handle is closed")
        return self._handle

    def get_info(self) -> ClipInfo:
        """Refresh and return live checkpoint/architecture metadata (#89)."""
        ch = self.__dict__.get("_clip_handle")
        enqueued = False
        with self._handle_lock():
            hdl = ch._begin_native_call_locked() if ch is not None else self._require_open_handle()
        try:
            c_info = capi.QFClipInfo(struct_size=ctypes.sizeof(capi.QFClipInfo))
            st = self._lib.qf_clip_get_info(hdl, ctypes.byref(c_info))
            errors.raise_for_status(st, context="qf_clip_get_info", detail=loader.last_err(self._lib))
            self._info = _info_from_cstruct(c_info)
            return self._info
        finally:
            if ch is not None:
                with self._handle_lock():
                    enqueued = ch._end_native_call_locked()
                ch._post_release_dekker_drain(enqueued)

    def set_runtime_options(
        self,
        *,
        attention_backend: str | None = None,
        sparse_attn: str | None = None,
        graph_mode: str | bool | None = None,
        vram_budget_mb: int | None = None,
    ) -> None:
        """Update live attention/sparse/graph/budget settings via #91."""
        ch = self.__dict__.get("_clip_handle")
        enqueued = False
        with self._handle_lock():
            self._require_open_handle()
            if attention_backend is None:
                attn = self._attn_mode
            else:
                eff_backend = _resolve_effective_clip_attn_backend(
                    attention_backend,
                    info=getattr(self, "_info", None),
                    device_id=self._device_id,
                    lib=self._lib,
                )
                attn = _normalize_attn_backend(eff_backend)
            sparse = self._sparse_mode if sparse_attn is None else _normalize_sparse_mode(sparse_attn)
            graph = self._graph_mode if graph_mode is None else _normalize_graph_mode(graph_mode)
            if vram_budget_mb is None:
                budget = self._vram_budget_mb
            else:
                if isinstance(vram_budget_mb, bool) or int(vram_budget_mb) < 0:
                    raise ValueError(f"vram_budget_mb must be >= 0, got {vram_budget_mb!r}")
                budget = int(vram_budget_mb)
            hdl = ch._begin_native_call_locked() if ch is not None else self._require_open_handle()
        try:
            st = self._lib.qf_clip_set_runtime_options(hdl, attn, sparse, graph, budget)
            errors.raise_for_status(st, context="qf_clip_set_runtime_options", detail=loader.last_err(self._lib))
            with self._handle_lock():
                mode_changed = (int(self._attn_mode) != int(attn)) or (int(self._sparse_mode) != int(sparse))
                self._attn_mode = attn
                self._sparse_mode = sparse
                self._graph_mode = graph
                self._vram_budget_mb = budget
                if mode_changed:
                    cache_lock = self.__dict__.get("_embed_cache_lock")
                    if cache_lock is not None:
                        with cache_lock:
                            self._embed_cache_gen = int(self.__dict__.get("_embed_cache_gen", 0)) + 1
        finally:
            if ch is not None:
                with self._handle_lock():
                    enqueued = ch._end_native_call_locked()
                ch._post_release_dekker_drain(enqueued)

    def reference_audio_pending(self) -> bool:
        return False

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
    ) -> int:
        """Release resident layer weights from device memory and return freed bytes (#92)."""
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        ch = self.__dict__.get("_clip_handle")
        if eff_mode == "release_all":
            with self._handle_lock():
                if self._handle is None:
                    return 0
            try:
                before = self.resident_vram_bytes()
            except Exception:  # noqa: BLE001
                before = 0
            self.close()
            return int(before)
        enqueued = False
        freed_val = 0
        with self._handle_lock():
            if self._handle is None:
                return 0
            if req == 0:
                return 0
            hdl = ch._begin_native_call_locked() if ch is not None else self._require_open_handle()
        try:
            freed = ctypes.c_uint64(0)
            st = self._lib.qf_clip_unload_vram(hdl, ctypes.byref(freed))
            errors.raise_for_status(
                st, context="qf_clip_unload_vram", detail=loader.last_err(self._lib)
            )
            freed_val = int(freed.value)
        finally:
            if ch is not None:
                with self._handle_lock():
                    enqueued = ch._end_native_call_locked()
                ch._post_release_dekker_drain(enqueued)
        return freed_val

    def resident_vram_bytes(self) -> int:
        """Query currently resident device bytes (#93)."""
        ch = self._clip_handle
        with self._handle_lock():
            hdl = self._require_open_handle()
        if ch is not None:
            return ch.resident_vram_bytes()
        resident = ctypes.c_uint64(0)
        st = self._lib.qf_clip_resident_vram_bytes(hdl, ctypes.byref(resident))
        errors.raise_for_status(
            st, context="qf_clip_resident_vram_bytes", detail=loader.last_err(self._lib)
        )
        return int(resident.value)

    def stats(self) -> dict[str, Any]:
        """Query encoder runtime telemetry JSON via two-pass #94 size probe."""
        ch = self._clip_handle
        enqueued = False
        parsed_stats: dict[str, Any] = {}
        with self._handle_lock():
            hdl = self._require_open_handle()
            if ch is not None:
                ch._begin_native_call_locked()
        try:
            req_len = ctypes.c_size_t(0)
            st = self._lib.qf_clip_get_stats(hdl, None, 0, ctypes.byref(req_len))
            errors.raise_for_status(
                st, context="qf_clip_get_stats", detail=loader.last_err(self._lib)
            )
            buf_cap = max(1, int(req_len.value))
            buf = ctypes.create_string_buffer(buf_cap)
            written = ctypes.c_size_t(0)
            st = self._lib.qf_clip_get_stats(
                hdl, ctypes.cast(buf, ctypes.c_void_p), buf_cap, ctypes.byref(written)
            )
            errors.raise_for_status(
                st, context="qf_clip_get_stats", detail=loader.last_err(self._lib)
            )
            text = buf.value.decode("utf-8")
            parsed_stats = json.loads(text) if text else {}
        finally:
            if ch is not None:
                with self._handle_lock():
                    enqueued = ch._end_native_call_locked()
                ch._post_release_dekker_drain(enqueued)
        return parsed_stats

    def _prepare_taps(self, torch_mod: Any, tap_layers: int | str | Sequence[int] | None) -> tuple[Any, int, int, int, bool, bool]:
        """Return ``(tap_tensor, num_taps, single_int_pre_norm, num_stages, all_stack, squeeze_stage)``."""
        if tap_layers is None:
            return None, 0, 0, 1, False, True
        if isinstance(tap_layers, bytes | bytearray):
            raise TypeError("tap_layers must be None, 'all', int, or sequence of int, not bytes")
        if isinstance(tap_layers, str):
            if tap_layers.strip().lower() != "all":
                raise ValueError(f"Unsupported tap_layers string {tap_layers!r}; expected 'all'")
            return None, 0, 0, max(1, int(self._info.num_layers) + 1), True, False
        if isinstance(tap_layers, int) and not isinstance(tap_layers, bool):
            tap_t = torch_mod.tensor([int(tap_layers)], dtype=torch_mod.int32, device="cpu")
            return tap_t, 1, 1, 1, False, True
        if isinstance(tap_layers, Sequence):
            items = list(tap_layers)
            if not items:
                raise ValueError("tap_layers sequence must not be empty")
            vals: list[int] = []
            for x in items:
                if isinstance(x, bool) or not isinstance(x, int):
                    raise TypeError(f"tap_layers elements must be integers, got {x!r}")
                vals.append(int(x))
            tap_t = torch_mod.tensor(vals, dtype=torch_mod.int32, device="cpu")
            return tap_t, len(vals), 0, len(vals), False, False
        raise TypeError("tap_layers must be None, 'all', int, or sequence of int")

    def clear_embed_cache(self) -> None:
        """Clear this encoder's bounded CPU embedding cache."""
        cache_lock = self.__dict__.get("_embed_cache_lock")
        cache = self.__dict__.get("_embed_cache")
        if cache_lock is None or cache is None:
            return
        with cache_lock:
            self._embed_cache_gen = int(self.__dict__.get("_embed_cache_gen", 0)) + 1
            cache.clear()
            self._embed_cache_bytes = 0

    def _build_embed_cache_key(
        self,
        *,
        out_device: Any,
        out_dt: Any,
        attn_mode: int,
        sparse_mode: int,
        tap_key: tuple[Any, ...],
        flags: int,
        s_eff: int,
        input_ids_t: Any | None,
        inputs_embeds_t: Any | None,
        attn_mask_t: Any | None,
        pos_ids_t: Any | None,
        vis_mask_t: Any | None,
        ds_tensors: Sequence[Any],
    ) -> tuple[Any, ...] | None:
        w_stat4 = stat_identity_key(self._weights_path, follow_symlinks=True)
        if w_stat4 is None:
            return None
        hasher = hashlib.sha256()
        for tag, tensor in (
            (b"ids", input_ids_t),
            (b"emb", inputs_embeds_t),
            (b"msk", attn_mask_t),
            (b"pos", pos_ids_t),
            (b"vis", vis_mask_t),
        ):
            if not _hash_tensor_into(hasher, tag, tensor, max_bytes=_CLIP_EMBED_CACHE_MAX_BYTES):
                return None
        hasher.update(b"nds" + len(ds_tensors).to_bytes(4, "little"))
        for idx, ds_t in enumerate(ds_tensors):
            if not _hash_tensor_into(hasher, f"ds{idx}".encode("ascii"), ds_t, max_bytes=_CLIP_EMBED_CACHE_MAX_BYTES):
                return None
        return (
            w_stat4,
            (str(out_device), str(out_dt), int(self._info.hidden_size), int(self._info.act_dtype_id), int(attn_mode), int(sparse_mode)),
            tap_key,
            hasher.hexdigest(),
            (int(flags), int(s_eff)),
        )

    def _resolve_output_device(self, torch_mod: Any) -> Any:
        if (
            torch_mod.cuda.is_available()
            and not bool(getattr(self._lib, "_qf_mock_cpu", False))
        ):
            dev_cnt = int(torch_mod.cuda.device_count())
            if self._device_id >= dev_cnt:
                raise RuntimeError(
                    f"FastClipEncoder configured device_id={self._device_id} unavailable (device_count={dev_cnt})"
                )
            return torch_mod.device(f"cuda:{self._device_id}")
        if bool(getattr(self._lib, "_qf_requires_device_ptrs", False)):
            raise RuntimeError("FastClipEncoder requires a CUDA device when engine expects device pointers")
        return torch_mod.device("cpu")

    def encode(
        self,
        input_ids: Any = None,
        *,
        inputs_embeds: Any = None,
        attention_mask: Any = None,
        position_ids: Any = None,
        visual_pos_mask: Any = None,
        deepstack_embeds: Sequence[Any] | None = None,
        tap_layers: int | str | Sequence[int] | None = None,
        final_norm_taps: bool = False,
        output_fp32: bool = False,
        return_pooled: bool = False,
        force_dense: bool = False,
        truncate_right_pad: bool = False,
        has_mrope_3d: bool | None = None,
        unload_after_encode: bool | None = None,
    ) -> Any:
        """Run native text encoding via ``qf_clip_encode`` (#90)."""
        hdl = self._require_open_handle()
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Exactly one of input_ids or inputs_embeds must be provided")

        torch_mod = _require_torch()
        hidden_size = int(self._info.hidden_size)
        if hidden_size <= 0:
            raise ValueError(f"Invalid encoder hidden_size={hidden_size}")

        input_ids_t = None
        inputs_embeds_t = None
        emb_dtype_id = 0
        if input_ids is not None:
            input_ids_t = _as_host_i32_tensor(torch_mod, input_ids, "input_ids")
            if input_ids_t.ndim != 2:
                raise ValueError(f"input_ids must have shape [B, S], got {tuple(input_ids_t.shape)}")
            batch_size, seq_len = int(input_ids_t.shape[0]), int(input_ids_t.shape[1])
        else:
            if not isinstance(inputs_embeds, torch_mod.Tensor):
                raise TypeError("inputs_embeds must be a torch.Tensor of shape [B, S, H]")
            inputs_embeds_t = inputs_embeds.detach().contiguous()
            if inputs_embeds_t.ndim != 3 or int(inputs_embeds_t.shape[2]) != hidden_size:
                raise ValueError(
                    f"inputs_embeds must have shape [B, S, {hidden_size}], got {tuple(inputs_embeds_t.shape)}"
                )
            if inputs_embeds_t.dtype == torch_mod.bfloat16:
                emb_dtype_id = capi.QF_DTYPE_BF16
            elif inputs_embeds_t.dtype == torch_mod.float16:
                emb_dtype_id = capi.QF_DTYPE_FP16
            else:
                raise ValueError("inputs_embeds must have dtype torch.bfloat16 or torch.float16")
            batch_size, seq_len = int(inputs_embeds_t.shape[0]), int(inputs_embeds_t.shape[1])

        if batch_size < 1 or seq_len < 1:
            raise ValueError(f"batch_size and seq_len must be >= 1, got ({batch_size}, {seq_len})")

        attn_mask_t = None
        if attention_mask is not None:
            attn_mask_t = _as_host_i32_tensor(torch_mod, attention_mask, "attention_mask")
            if tuple(attn_mask_t.shape) != (batch_size, seq_len):
                raise ValueError(
                    f"attention_mask must have shape ({batch_size}, {seq_len}), got {tuple(attn_mask_t.shape)}"
                )

        pos_ids_t = None
        auto_mrope = False
        if position_ids is not None:
            pos_ids_t = _as_host_i32_tensor(torch_mod, position_ids, "position_ids")
            if tuple(pos_ids_t.shape) == (batch_size, seq_len):
                auto_mrope = False
            elif tuple(pos_ids_t.shape) == (_MAX_MROPE_AXES, batch_size, seq_len):
                auto_mrope = True
            else:
                raise ValueError(
                    f"position_ids must have shape ({batch_size}, {seq_len}) or (3, {batch_size}, {seq_len}), "
                    f"got {tuple(pos_ids_t.shape)}"
                )

        if has_mrope_3d is None:
            use_mrope_3d = auto_mrope
        else:
            use_mrope_3d = bool(has_mrope_3d)
            if use_mrope_3d and (pos_ids_t is None or tuple(pos_ids_t.shape) != (_MAX_MROPE_AXES, batch_size, seq_len)):
                raise ValueError(f"has_mrope_3d=True requires position_ids of shape (3, {batch_size}, {seq_len})")
            if not use_mrope_3d and auto_mrope:
                raise ValueError("has_mrope_3d=False conflicts with 3D [3, B, S] position_ids")

        vis_mask_t = None
        ds_tensors: list[Any] = []
        ds_ptr_arr = None
        num_vis_tokens = 0
        if visual_pos_mask is not None:
            vis_mask_t = _as_host_u8_tensor(torch_mod, visual_pos_mask, "visual_pos_mask")
            if tuple(vis_mask_t.shape) != (batch_size, seq_len):
                raise ValueError(
                    f"visual_pos_mask must have shape ({batch_size}, {seq_len}), got {tuple(vis_mask_t.shape)}"
                )
            num_vis_tokens = int((vis_mask_t != 0).sum().item())

        if deepstack_embeds is not None:
            ds_seq = list(deepstack_embeds)
            if len(ds_seq) > _MAX_DEEPSTACK_LEVELS:
                raise ValueError(f"deepstack_embeds supports at most {_MAX_DEEPSTACK_LEVELS} levels")
            if ds_seq:
                if vis_mask_t is None:
                    raise ValueError("visual_pos_mask is required when deepstack_embeds is provided")
                for idx, item in enumerate(ds_seq):
                    if not isinstance(item, torch_mod.Tensor):
                        raise TypeError(f"deepstack_embeds[{idx}] must be a torch.Tensor")
                    if not item.is_floating_point():
                        raise ValueError(
                            f"deepstack_embeds[{idx}] must have a floating-point dtype, got {item.dtype}"
                        )
                    t_ds = item.detach()
                    if t_ds.ndim != 2 or int(t_ds.shape[0]) != num_vis_tokens or int(t_ds.shape[1]) != hidden_size:
                        raise ValueError(
                            f"deepstack_embeds[{idx}] must have shape ({num_vis_tokens}, {hidden_size}), "
                            f"got {tuple(t_ds.shape)}"
                        )
                    ds_tensors.append(t_ds)

        tap_t, num_taps, single_pre_norm, num_stages, output_all_stack, squeeze_stage = self._prepare_taps(
            torch_mod, tap_layers
        )
        eff_truncate, s_eff = _resolve_right_pad_truncation(
            attn_mask_t,
            vis_mask_t,
            batch_size,
            seq_len,
            bool(truncate_right_pad),
        )

        out_device = self._resolve_output_device(torch_mod)
        act_dt = _act_torch_dtype(torch_mod, self._info.act_dtype_id)
        if inputs_embeds_t is not None and inputs_embeds_t.device != out_device:
            inputs_embeds_t = inputs_embeds_t.to(device=out_device).contiguous()
        if ds_tensors:
            ds_tensors = [
                t.to(device=out_device, dtype=act_dt).contiguous()
                if (t.device != out_device or t.dtype != act_dt or not t.is_contiguous())
                else t
                for t in ds_tensors
            ]
            ds_ptr_arr = (ctypes.c_void_p * len(ds_tensors))(*[int(t.data_ptr()) for t in ds_tensors])
        out_dt = torch_mod.float32 if output_fp32 else act_dt

        flags = 0
        if final_norm_taps:
            flags |= capi.QF_CLIP_FLAG_FINAL_NORM_TAPS
        if output_fp32:
            flags |= capi.QF_CLIP_FLAG_OUTPUT_FP32
        if return_pooled:
            flags |= capi.QF_CLIP_FLAG_RETURN_POOLED
        if force_dense:
            flags |= capi.QF_CLIP_FLAG_FORCE_DENSE
        if use_mrope_3d:
            flags |= capi.QF_CLIP_FLAG_HAS_MROPE_3D
        if output_all_stack:
            flags |= capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK
        if eff_truncate:
            flags |= capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD

        tap_key: tuple[Any, ...] = (
            int(num_taps),
            int(single_pre_norm),
            int(num_stages),
            bool(output_all_stack),
            bool(squeeze_stage),
            tuple(int(x) for x in tap_t.tolist()) if tap_t is not None else (),
        )
        with self._handle_lock():
            snap_attn = int(self._attn_mode)
            snap_sparse = int(self._sparse_mode)
        cache_key = self._build_embed_cache_key(
            out_device=out_device,
            out_dt=out_dt,
            attn_mode=snap_attn,
            sparse_mode=snap_sparse,
            tap_key=tap_key,
            flags=flags,
            s_eff=s_eff,
            input_ids_t=input_ids_t,
            inputs_embeds_t=inputs_embeds_t,
            attn_mask_t=attn_mask_t,
            pos_ids_t=pos_ids_t,
            vis_mask_t=vis_mask_t,
            ds_tensors=ds_tensors,
        )
        should_unload = self._unload_after_encode if unload_after_encode is None else bool(unload_after_encode)
        if cache_key is not None:
            with self._embed_cache_lock:
                cached_entry = self._embed_cache.get(cache_key)
                if cached_entry is not None:
                    self._embed_cache.move_to_end(cache_key)
            if cached_entry is not None:
                c_hidden_cpu, c_pooled_cpu, _c_bytes = cached_entry
                hit_hidden = c_hidden_cpu.to(device=out_device, dtype=out_dt, copy=True)
                hit_pooled = (
                    c_pooled_cpu.to(device=out_device, dtype=out_dt, copy=True)
                    if (return_pooled and c_pooled_cpu is not None)
                    else None
                )
                if should_unload and self._handle is not None:
                    self.unload_vram()
                if return_pooled:
                    assert hit_pooled is not None
                    return (hit_hidden, hit_pooled)
                return hit_hidden

        out_hidden = torch_mod.empty(
            (batch_size, num_stages, s_eff, hidden_size),
            dtype=out_dt,
            device=out_device,
        )
        out_pooled = (
            torch_mod.empty((batch_size, hidden_size), dtype=out_dt, device=out_device) if return_pooled else None
        )

        if out_device.type == "cuda":
            raw_stream = int(torch_mod.cuda.current_stream(out_device).cuda_stream)
            stream_ptr = ctypes.c_void_p(raw_stream if raw_stream != 0 else _CUDA_STREAM_LEGACY)
        else:
            stream_ptr = None
        params = capi.QFClipEncodeParams(
            struct_size=ctypes.sizeof(capi.QFClipEncodeParams),
            flags=flags,
            batch_size=batch_size,
            seq_len=seq_len,
            input_ids_host=ctypes.cast(input_ids_t.data_ptr(), ctypes.POINTER(ctypes.c_int32))
            if input_ids_t is not None
            else None,
            inputs_embeds_dev=int(inputs_embeds_t.data_ptr()) if inputs_embeds_t is not None else None,
            inputs_embeds_dtype=emb_dtype_id,
            attention_mask_host=ctypes.cast(attn_mask_t.data_ptr(), ctypes.POINTER(ctypes.c_int32))
            if attn_mask_t is not None
            else None,
            position_ids_host=ctypes.cast(pos_ids_t.data_ptr(), ctypes.POINTER(ctypes.c_int32))
            if pos_ids_t is not None
            else None,
            visual_pos_mask_host=ctypes.cast(vis_mask_t.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
            if vis_mask_t is not None
            else None,
            deepstack_embeds_dev=ctypes.cast(ds_ptr_arr, ctypes.POINTER(ctypes.c_void_p))
            if ds_ptr_arr is not None
            else None,
            num_deepstack=len(ds_tensors),
            num_visual_tokens=num_vis_tokens,
            tap_layers_host=ctypes.cast(tap_t.data_ptr(), ctypes.POINTER(ctypes.c_int32))
            if tap_t is not None
            else None,
            num_taps=num_taps,
            single_int_pre_norm=single_pre_norm,
            out_hidden_dev=int(out_hidden.data_ptr()),
            out_hidden_bytes=int(out_hidden.numel() * out_hidden.element_size()),
            out_pooled_dev=int(out_pooled.data_ptr()) if out_pooled is not None else None,
            out_pooled_bytes=int(out_pooled.numel() * out_pooled.element_size()) if out_pooled is not None else 0,
            stream_native=stream_ptr,
        )
        _keepalive = (
            input_ids_t,
            inputs_embeds_t,
            attn_mask_t,
            pos_ids_t,
            vis_mask_t,
            ds_tensors,
            ds_ptr_arr,
            tap_t,
        )
        enc_exc: BaseException | None = None
        ch = self.__dict__.get("_clip_handle")
        enqueued = False
        with self._handle_lock():
            hdl = ch._begin_native_call_locked() if ch is not None else self._require_open_handle()
            cur_attn = self._attn_mode
            cur_sparse = self._sparse_mode
            cur_graph = self._graph_mode
            cur_budget = self._vram_budget_mb
            with self._embed_cache_lock:
                exec_gen = int(self._embed_cache_gen)
        actual_attn = int(cur_attn)
        actual_sparse = int(cur_sparse)
        try:
            st = self._lib.qf_clip_encode(hdl, ctypes.byref(params))
            detail = loader.last_err(self._lib) if st != capi.QF_OK else ""
            if (
                cur_attn == capi.QF_CLIP_ATTN_INT8
                and _is_unsupported_int8_attn_diag(st, detail)
                and callable(getattr(self._lib, "qf_clip_set_runtime_options", None))
            ):
                st_opt = int(
                    self._lib.qf_clip_set_runtime_options(
                        hdl,
                        capi.QF_CLIP_ATTN_AUTO,
                        cur_sparse,
                        cur_graph,
                        cur_budget,
                    )
                )
                if st_opt == capi.QF_OK:
                    _logger.info(
                        "FastClipEncoder: qf_clip_encode rejected 'int8' (%s); downgrading to 'auto' and retrying once",
                        detail,
                    )
                    with self._handle_lock():
                        self._attn_mode = capi.QF_CLIP_ATTN_AUTO
                    actual_attn = int(capi.QF_CLIP_ATTN_AUTO)
                    st = self._lib.qf_clip_encode(hdl, ctypes.byref(params))
                    detail = loader.last_err(self._lib) if st != capi.QF_OK else ""
            errors.raise_for_status(st, context="qf_clip_encode", detail=detail)
        except BaseException as exc:
            enc_exc = exc
            raise
        finally:
            if ch is not None:
                with self._handle_lock():
                    enqueued = ch._end_native_call_locked()
                ch._post_release_dekker_drain(enqueued)
            is_oom = False
            if enc_exc is not None:
                if isinstance(enc_exc, errors.OutOfMemoryError):
                    is_oom = True
                else:
                    cuda_oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
                    if cuda_oom_cls is not None and isinstance(enc_exc, cuda_oom_cls):
                        is_oom = True
            if (should_unload or is_oom) and self._handle is not None:
                try:
                    self.unload_vram()
                except Exception as ul_exc:  # noqa: BLE001
                    if enc_exc is not None:
                        _logger.warning(
                            "FastClipEncoder.encode: unload_vram failed during error cleanup: %s",
                            ul_exc,
                        )
                    else:
                        raise

        hidden_res = out_hidden.squeeze(1) if squeeze_stage else out_hidden
        if cache_key is not None:
            h_bytes = int(hidden_res.numel()) * int(hidden_res.element_size())
            p_bytes = int(out_pooled.numel()) * int(out_pooled.element_size()) if out_pooled is not None else 0
            entry_bytes = h_bytes + p_bytes
            if entry_bytes <= _CLIP_EMBED_CACHE_MAX_BYTES:
                write_key = (
                    cache_key[0],
                    (
                        str(out_device),
                        str(out_dt),
                        int(self._info.hidden_size),
                        int(self._info.act_dtype_id),
                        actual_attn,
                        actual_sparse,
                    ),
                    cache_key[2],
                    cache_key[3],
                    cache_key[4],
                )
                with self._handle_lock():
                    can_store = (
                        not bool(self.__dict__.get("_closed", False))
                        and self._handle is not None
                        and int(self._attn_mode) == actual_attn
                        and int(self._sparse_mode) == actual_sparse
                    )
                    if can_store:
                        with self._embed_cache_lock:
                            can_store = (
                                not bool(self.__dict__.get("_closed", False))
                                and int(self._embed_cache_gen) == exec_gen
                            )
                if can_store:
                    h_cpu = hidden_res.detach().to(device="cpu", copy=True).contiguous()
                    p_cpu = (
                        out_pooled.detach().to(device="cpu", copy=True).contiguous()
                        if out_pooled is not None
                        else None
                    )
                    with self._handle_lock():
                        if (
                            not bool(self.__dict__.get("_closed", False))
                            and self._handle is not None
                            and int(self._attn_mode) == actual_attn
                            and int(self._sparse_mode) == actual_sparse
                        ):
                            with self._embed_cache_lock:
                                if (
                                    not bool(self.__dict__.get("_closed", False))
                                    and int(self._embed_cache_gen) == exec_gen
                                ):
                                    old = self._embed_cache.pop(write_key, None)
                                    if old is not None:
                                        self._embed_cache_bytes = max(0, self._embed_cache_bytes - int(old[2]))
                                    while self._embed_cache and (
                                        len(self._embed_cache) >= _CLIP_EMBED_CACHE_MAX_ENTRIES
                                        or (self._embed_cache_bytes + entry_bytes) > _CLIP_EMBED_CACHE_MAX_BYTES
                                    ):
                                        _, evicted = self._embed_cache.popitem(last=False)
                                        self._embed_cache_bytes = max(0, self._embed_cache_bytes - int(evicted[2]))
                                    self._embed_cache[write_key] = (h_cpu, p_cpu, entry_bytes)
                                    self._embed_cache_bytes += entry_bytes
        return (hidden_res, out_pooled) if out_pooled is not None else hidden_res

    @classmethod
    def probe_vision_capability(
        cls,
        weights_path: str | PathLike[str],
        *,
        lib: Any = None,
    ) -> dict[str, Any]:
        """Static `#95` vision capability probe preserving exact 3-state semantics (True/False/missing None)."""
        if _native_vision_tower_env_disabled():
            return {
                "vision_tower_native_supported": False,
                "vision_tower_requires_config": False,
                "vision_weight_bytes": 0,
                "disabled_by_env": True,
            }
        norm_path = _validate_weights_path(weights_path)
        target = lib if lib is not None else getattr(loader, "_LIB", None)
        if target is None:
            return {}
        try:
            cap = handle.probe_checkpoint_capabilities(target, norm_path)
        except Exception:  # noqa: BLE001
            return {}
        if not isinstance(cap, Mapping):
            return {}
        out: dict[str, Any] = {}
        if "vision_tower_native_supported" in cap and isinstance(cap["vision_tower_native_supported"], bool):
            out["vision_tower_native_supported"] = cap["vision_tower_native_supported"]
        if "vision_tower_requires_config" in cap and isinstance(cap["vision_tower_requires_config"], bool):
            out["vision_tower_requires_config"] = cap["vision_tower_requires_config"]
        wb = cap.get("vision_weight_bytes")
        if isinstance(wb, int) and not isinstance(wb, bool) and wb >= 0:
            out["vision_weight_bytes"] = int(wb)
        return out

    def vision_capability(self) -> dict[str, Any]:
        """Return `#95` static vision capability for this encoder's checkpoint."""
        return type(self).probe_vision_capability(self._weights_path, lib=self._lib)

    def encode_vision(
        self,
        *,
        vision_patches: Any,
        grid_thw: Any,
        num_deepstack: int | None = None,
        spatial_merge_size: int | None = None,
        out_fp32: bool = False,
        out_dtype: Any = None,
        unload_after_encode: bool | None = None,
    ) -> tuple[Any, list[Any]]:
        """Encode vision patches through Engine C++ Vision Tower via V2 QFClipEncodeParamsV2 (200 B)."""
        if _native_vision_tower_env_disabled():
            raise errors.UnsupportedError("QF_NATIVE_VISION_TOWER is disabled")
        torch_mod = _require_torch()
        stats_obj: dict[str, Any] = {}
        try:
            stats_obj = self.stats()
        except Exception:  # noqa: BLE001
            stats_obj = {}
        if stats_obj.get("vision_tower_native_supported") is False:
            raise errors.UnsupportedError("Native vision tower is unsupported for this checkpoint")

        stat_merge = stats_obj.get("vision_spatial_merge_size")
        if isinstance(stat_merge, int) and not isinstance(stat_merge, bool) and stat_merge > 0:
            eff_merge = int(stat_merge)
        elif isinstance(spatial_merge_size, int) and not isinstance(spatial_merge_size, bool) and spatial_merge_size > 0:
            eff_merge = int(spatial_merge_size)
        else:
            eff_merge = 2

        if num_deepstack is not None:
            if isinstance(num_deepstack, bool) or not isinstance(num_deepstack, int) or not (0 <= num_deepstack <= 3):
                raise ValueError(f"num_deepstack must be in [0, 3], got {num_deepstack!r}")
            k_req = int(num_deepstack)
        else:
            stat_ds = stats_obj.get("vision_num_deepstack")
            k_req = int(stat_ds) if (isinstance(stat_ds, int) and not isinstance(stat_ds, bool) and 0 <= stat_ds <= 3) else 0

        grid_cpu = _as_host_i32_tensor(torch_mod, grid_thw, "grid_thw")
        if grid_cpu.ndim == 1 and int(grid_cpu.shape[0]) == 3:
            grid_cpu = grid_cpu.unsqueeze(0)
        if grid_cpu.ndim != 2 or int(grid_cpu.shape[1]) != 3:
            raise ValueError(f"grid_thw must have shape [G, 3], got {tuple(grid_cpu.shape)}")
        num_grids = int(grid_cpu.shape[0])
        if not (1 <= num_grids <= 256):
            raise ValueError(f"num_vision_grids must be in [1, 256], got {num_grids}")

        expected_patches = 0
        total_merged = 0
        for row in grid_cpu.tolist():
            t_i, h_i, w_i = int(row[0]), int(row[1]), int(row[2])
            if t_i < 1 or h_i < eff_merge or w_i < eff_merge or (h_i % eff_merge) != 0 or (w_i % eff_merge) != 0:
                raise ValueError(
                    f"invalid vision grid_thw entry ({t_i}, {h_i}, {w_i}) for merge_size={eff_merge}"
                )
            expected_patches += t_i * h_i * w_i
            total_merged += t_i * (h_i // eff_merge) * (w_i // eff_merge)
        if not (1 <= expected_patches <= 65536):
            raise ValueError(f"vision_patches_count must be in [1, 65536], got {expected_patches}")

        patches_t = vision_patches.detach().contiguous()
        if patches_t.ndim != 2 or int(patches_t.shape[0]) != expected_patches:
            raise ValueError(
                f"vision_patches shape {tuple(patches_t.shape)} does not match sum(t*h*w)={expected_patches}"
            )
        dt_map = {
            torch_mod.float32: capi.QF_DTYPE_FP32,
            torch_mod.bfloat16: capi.QF_DTYPE_BF16,
            torch_mod.float16: capi.QF_DTYPE_FP16,
        }
        qf_patch_dt = dt_map.get(patches_t.dtype)
        if qf_patch_dt is None:
            patches_t = patches_t.to(dtype=torch_mod.float32).contiguous()
            qf_patch_dt = capi.QF_DTYPE_FP32

        out_device = self._resolve_output_device(torch_mod)
        if getattr(out_device, "type", None) == "cuda":
            if getattr(patches_t.device, "type", None) != "cpu" and patches_t.device != out_device:
                patches_t = patches_t.to(device=out_device).contiguous()
        elif getattr(patches_t.device, "type", None) != "cpu":
            patches_t = patches_t.to(device="cpu").contiguous()
        patches_is_host = 0 if getattr(patches_t.device, "type", None) == "cuda" else 1

        hidden_size = int(self._info.hidden_size)
        buf_dt = torch_mod.float32 if out_fp32 else _act_torch_dtype(torch_mod, int(self._info.act_dtype_id))
        out_hidden = torch_mod.empty((total_merged, hidden_size), dtype=buf_dt, device=out_device)
        ds_bufs = [torch_mod.empty((total_merged, hidden_size), dtype=buf_dt, device=out_device) for _ in range(k_req)]
        ds_ptr_arr = (ctypes.c_void_p * k_req)(*[int(t.data_ptr()) for t in ds_bufs]) if k_req > 0 else None
        ds_bytes_each = int(ds_bufs[0].numel() * ds_bufs[0].element_size()) if k_req > 0 else 0

        if out_device.type == "cuda":
            raw_stream = int(torch_mod.cuda.current_stream(out_device).cuda_stream)
            stream_ptr = ctypes.c_void_p(raw_stream if raw_stream != 0 else _CUDA_STREAM_LEGACY)
        else:
            stream_ptr = None

        flags = capi.QF_CLIP_FLAG_VISION_ENCODE | (capi.QF_CLIP_FLAG_OUTPUT_FP32 if out_fp32 else 0)
        params_v2 = capi.QFClipEncodeParamsV2()
        params_v2.base.struct_size = ctypes.sizeof(capi.QFClipEncodeParamsV2)
        params_v2.base.flags = int(flags)
        params_v2.base.out_hidden_dev = int(out_hidden.data_ptr())
        params_v2.base.out_hidden_bytes = int(out_hidden.numel() * out_hidden.element_size())
        params_v2.base.stream_native = stream_ptr
        params_v2.vision_patches_ptr = int(patches_t.data_ptr())
        params_v2.vision_patches_bytes = int(patches_t.numel() * patches_t.element_size())
        params_v2.vision_patches_count = int(expected_patches)
        params_v2.vision_patches_dtype = int(qf_patch_dt)
        params_v2.vision_patches_is_host = int(patches_is_host)
        params_v2.num_vision_grids = int(num_grids)
        params_v2.vision_grid_thw_host = ctypes.cast(int(grid_cpu.data_ptr()), ctypes.POINTER(ctypes.c_int32))
        params_v2.vision_out_deepstack_dev = (
            ctypes.cast(ds_ptr_arr, ctypes.POINTER(ctypes.c_void_p)) if ds_ptr_arr is not None else None
        )
        params_v2.vision_out_deepstack_bytes_each = int(ds_bytes_each)
        params_v2.vision_out_num_deepstack = int(k_req)
        params_v2.vision_flags = 0

        _keepalive = (patches_t, grid_cpu, out_hidden, ds_bufs, ds_ptr_arr, params_v2)
        should_unload = self._unload_after_encode if unload_after_encode is None else bool(unload_after_encode)
        enc_exc: BaseException | None = None
        ch = self.__dict__.get("_clip_handle")
        enqueued = False
        with self._handle_lock():
            hdl = ch._begin_native_call_locked() if ch is not None else self._require_open_handle()
        try:
            st = int(self._lib.qf_clip_encode(hdl, ctypes.byref(params_v2.base)))
            detail = loader.last_err(self._lib) if st != capi.QF_OK else ""
            errors.raise_for_status(st, context="qf_clip_encode", detail=detail)
        except BaseException as exc:
            enc_exc = exc
            raise
        finally:
            if ch is not None:
                with self._handle_lock():
                    enqueued = ch._end_native_call_locked()
                ch._post_release_dekker_drain(enqueued)
            if should_unload or isinstance(enc_exc, errors.OutOfMemoryError):
                with contextlib.suppress(Exception):
                    self.unload_vram()

        if out_dtype is not None and out_hidden.dtype != out_dtype:
            out_hidden = out_hidden.to(dtype=out_dtype)
            ds_bufs = [d.to(dtype=out_dtype) for d in ds_bufs]
        return out_hidden, ds_bufs

    def __call__(self, input_ids: Any = None, **kwargs: Any) -> Any:
        return self.encode(input_ids, **kwargs)

    def _destroy_for_shutdown(self) -> None:
        ch = self.__dict__.get("_clip_handle")
        if ch is not None:
            ch.destroy_nonblocking()
            return
        lock = getattr(self, "_lock", None)
        acquired = False
        if lock is not None:
            acquired = lock.acquire(blocking=False)
            if not acquired:
                return
        try:
            try:
                self.close()
            except Exception:  # noqa: BLE001
                pass
        finally:
            if acquired and lock is not None:
                lock.release()

    def close(self) -> None:
        """Destroy native CLIP encoder handle idempotently (#88)."""
        cache_lock = self.__dict__.get("_embed_cache_lock")
        if cache_lock is not None:
            with cache_lock:
                self._closed = True
                self._embed_cache_gen = int(self.__dict__.get("_embed_cache_gen", 0)) + 1
                cache = self.__dict__.get("_embed_cache")
                if cache is not None:
                    cache.clear()
                self._embed_cache_bytes = 0
        else:
            self._closed = True
            self.clear_embed_cache()
        ch = self.__dict__.get("_clip_handle")
        if ch is not None:
            try:
                ch.destroy()
            finally:
                handle.discard_live_handle(self)
            return
        destroyed = False
        hdl: Any = None
        destroy_fn: Any = None
        try:
            with self._handle_lock():
                hdl = self._handle
                if hdl is None:
                    return
                self._handle = None
                destroyed = True
                destroy_fn = getattr(self._lib, "qf_clip_destroy", None)
            if callable(destroy_fn):
                destroy_fn(hdl)
        finally:
            if destroyed:
                handle.discard_live_handle(self)

    def __enter__(self) -> FastClipEncoder:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            sys_mod = globals().get("sys")
            if sys_mod is None or sys_mod.is_finalizing():
                return
            ch = getattr(self, "_clip_handle", None)
            if ch is not None:
                ch.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass


def load_fast_clip(
    weights_path: str | PathLike[str],
    *,
    device_id: int = 0,
    attention_backend: str = _DEFAULT_CLIP_ATTN_BACKEND,
    sparse_attn: str = "off",
    offload_mode: str = "auto",
    vram_budget_mb: int = 0,
    graph_mode: str | bool = "auto",
    arch: str = "auto",
    respect_full_prec_mm: bool = False,
    nvfp4_exec_mode: str = "auto",
    unload_after_encode: bool | None = None,
    config_json: str | dict[str, Any] | None = None,
    vision_config: Mapping[str, Any] | None = None,
    allow_minimax_vision_fallback: bool = False,
    lib: Any = None,
) -> FastClipEncoder:
    """Create and return a ``FastClipEncoder`` wrapping native #86..#94."""
    return FastClipEncoder(
        weights_path,
        device_id=device_id,
        attention_backend=attention_backend,
        sparse_attn=sparse_attn,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
        graph_mode=graph_mode,
        arch=arch,
        respect_full_prec_mm=respect_full_prec_mm,
        nvfp4_exec_mode=nvfp4_exec_mode,
        unload_after_encode=unload_after_encode,
        config_json=config_json,
        vision_config=vision_config,
        allow_minimax_vision_fallback=allow_minimax_vision_fallback,
        lib=lib,
    )


__all__ = [
    "CLIP_ARCH_MAP",
    "CLIP_ATTN_BACKENDS",
    "CLIP_GRAPH_MODES",
    "CLIP_NVFP4_EXEC_MODES",
    "CLIP_OFFLOAD_MODES",
    "CLIP_SPARSE_MODES",
    "CLIP_WEIGHT_FMT_NAMES",
    "ClipInfo",
    "FastClipEncoder",
    "load_fast_clip",
]
