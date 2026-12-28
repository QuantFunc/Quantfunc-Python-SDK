"""Model-agnostic quantized linear, 3D rotary/window geometry, and VRAM-adaptive OOM helpers.

100% model-agnostic L1 runtime primitives with zero eager optional dependencies
(``comfy_kitchen`` is imported lazily on demand; pure PyTorch fallbacks cover
all CUDA and CPU execution paths).
"""

from __future__ import annotations

import functools
import gc
import json
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantfunc.core import memory as _memory

MAX_CHECKPOINT_HEADER_BYTES: int = 64 * 1024 * 1024
MAX_COMFY_QUANT_BYTES: int = 64 * 1024
SUPPORTED_INT8_FORMATS: frozenset[str] = frozenset({"int8_tensorwise", "int8"})
SUPPORTED_4BIT_FORMATS: frozenset[str] = frozenset(
    {
        "w4a4_bfly2_sym7",
        "nvfp4",
        "w4a4_nvfp4_h256",
        "asym_w4a8_int8",
        "convrot_w4a4",
    }
)
SUPPORTED_FP8_FORMATS: frozenset[str] = frozenset(
    {
        "float8_e4m3fn",
        "float8_e4m3fn_scaled",
        "float8_e4m3fn_rowwise",
        "float8_e4m3fn_blockwise",
        "fp8_e4m3fn",
    }
)
_FP8_MAX_BLOCK_SIZE: int = 4096
_FP8_QUANT_CONFIG_MAX_BYTES: int = 16 * 1024 * 1024
_FP8_QUANT_CONFIG_MAX_DEPTH: int = 16
_CONVROT_4BIT_FORMAT: str = "convrot_w4a4"
_VALID_CONVROT_4BIT_LINEAR_DTYPES: frozenset[str] = frozenset({"", "int8", "int4"})
DEFAULT_MIN_SQ_FOR_INT8_ATTN: int = 64
DEFAULT_MAX_TILE_BATCH: int = 64
DEFAULT_MIN_FFN_CHUNK_ROWS: int = 1024
DEFAULT_MAX_FFN_CHUNK_ROWS: int = 32768

_VRAM_HEADROOM_MIN_BYTES: int = 384 * 1024 * 1024
_VRAM_HEADROOM_MAX_BYTES: int = 1024 * 1024 * 1024
_VRAM_HEADROOM_FRAC: float = 0.12
_VRAM_BUDGET_FRAC: float = 0.80
_FFN_WORKSPACE_MIN_BYTES: int = 64 * 1024 * 1024
_FFN_WORKSPACE_MAX_BYTES: int = 512 * 1024 * 1024
_INT_MM_MIN_ROWS: int = 17
_INT_MM_ALIGN: int = 8
_INT_MM_DEQUANT_CHUNK_BYTES: int = 64 * 1024 * 1024
_ORTHOGONAL_CACHE_MAX_ENTRIES: int = 64
_ROPE_LUT_CACHE_MAX_ENTRIES: int = 32

_CACHE_LOCK = threading.Lock()
_ORTHOGONAL_CACHE: OrderedDict[tuple[int, tuple[str, int | None], torch.dtype], torch.Tensor] = OrderedDict()
_ROPE_LUT_CACHE: OrderedDict[
    tuple[int, int, int, int, float, tuple[str, int | None], torch.dtype], torch.Tensor
] = OrderedDict()


def _canonical_device_key(dev: torch.device) -> tuple[str, int | None]:
    """Normalize a ``torch.device`` to a canonical ``(type, resolved_index)`` cache key."""
    if dev.type == "cuda":
        idx = dev.index
        if idx is None and torch.cuda.is_available():
            idx = int(torch.cuda.current_device())
        return ("cuda", idx)
    return (dev.type, dev.index)


def clear_caches(device_id: int | None = None, *, cuda_only: bool = False) -> int:
    """Clear cached orthogonal matrices and RoPE LUT tensors, returning evicted entry count."""
    eff_dev = _memory._validate_device_id(device_id)

    def _matches(dev_key: Any, val: Any) -> bool:
        if eff_dev is not None:
            return (
                isinstance(dev_key, tuple)
                and len(dev_key) == 2
                and dev_key[0] == "cuda"
                and dev_key[1] == eff_dev
            )
        if cuda_only:
            return (
                isinstance(dev_key, tuple) and len(dev_key) >= 1 and dev_key[0] == "cuda"
            ) or bool(getattr(val, "is_cuda", False))
        return True

    removed = 0
    with _CACHE_LOCK:
        for key in [k for k, v in _ORTHOGONAL_CACHE.items() if _matches(k[1], v)]:
            _ORTHOGONAL_CACHE.pop(key, None)
            removed += 1
        for key in [k for k, v in _ROPE_LUT_CACHE.items() if _matches(k[5], v)]:
            _ROPE_LUT_CACHE.pop(key, None)
            removed += 1
    return removed


def _clean_quant_ops_vram_cache(mode: str, dev_id: int | None) -> int:
    # clear_caches returns evicted entry count (not GPU bytes); report 0 GPU bytes so
    # unload_vram never confuses cache entry counts with reclaimed VRAM bytes.
    clear_caches(
        device_id=dev_id,
        cuda_only=(dev_id is None and mode != "release_all"),
    )
    return 0


_memory.register_vram_cache_cleaner("quant_ops", _clean_quant_ops_vram_cache)

_StateT = TypeVar("_StateT")
_ResultT = TypeVar("_ResultT")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} in quantization descriptor")


def _is_cuda_tensor(tensor: torch.Tensor) -> bool:
    """Return True when ``tensor`` resides on a CUDA device."""
    return bool(tensor.is_cuda)


def _get_comfy_kitchen() -> Any | None:
    """Lazily import ``comfy_kitchen`` if installed."""
    try:
        import comfy_kitchen as ck  # type: ignore[import-not-found]
    except Exception:
        return None
    return ck


def has_comfy_kitchen() -> bool:
    """Return True when ``comfy_kitchen`` is importable and exposes ``int8_linear``."""
    ck = _get_comfy_kitchen()
    return ck is not None and callable(getattr(ck, "int8_linear", None))


def has_comfy_kitchen_int8_attention(device: torch.device | None = None) -> bool:
    """Return True when ``comfy_kitchen`` INT8 attention is available for ``device``."""
    if device is not None and device.type != "cuda":
        return False
    ck = _get_comfy_kitchen()
    if ck is None or not callable(getattr(ck, "int8_attention", None)):
        return False
    avail_fn = getattr(ck, "int8_attention_is_available", None)
    if callable(avail_fn):
        try:
            return bool(avail_fn(device)) if device is not None else bool(avail_fn())
        except TypeError:
            return bool(avail_fn())
    try:
        from comfy_kitchen import sage_attention as ck_sa  # type: ignore[import-not-found]

        is_avail = getattr(ck_sa, "is_available", None)
        if callable(is_avail):
            return bool(is_avail(device))
    except Exception:
        return False
    return False


def can_use_kitchen_conv3d_ndhwc(x: torch.Tensor) -> bool:
    """Return True when fused 3D GroupNorm+SiLU+pad NDHWC conv acceleration can run on ``x``."""
    if not _is_cuda_tensor(x):
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if x.ndim != 5 or (x.shape[1] % _INT_MM_ALIGN) != 0:
        return False
    ck = _get_comfy_kitchen()
    return ck is not None and callable(getattr(ck, "group_norm_silu_pad3d", None))


def fused_group_norm_silu_pad3d(
    x: torch.Tensor,
    norm: nn.GroupNorm | None,
    spatial_pad: tuple[int, int, int, int],
    front: int,
) -> torch.Tensor | None:
    """Optionally run fused per-frame GroupNorm + SiLU + 3D pad via ``comfy_kitchen``."""
    if not can_use_kitchen_conv3d_ndhwc(x):
        return None
    if any(spatial_pad):
        pl, pr, pt_s, pb = spatial_pad
        # Reflect padding requires spatial H > max(pt_s, pb) and W > max(pl, pr);
        # small spatial grids (e.g. 1x1) fall back cleanly to replicate padding.
        if x.shape[-1] <= max(pl, pr) or x.shape[-2] <= max(pt_s, pb):
            return None
    ck = _get_comfy_kitchen()
    if ck is None:
        return None
    pad5 = (*spatial_pad, int(front))
    if norm is None:
        return ck.group_norm_silu_pad3d(x, None, None, 1, 0.0, pad5, silu=False)
    w = norm.weight.to(device=x.device, dtype=x.dtype) if norm.weight is not None else None
    b = norm.bias.to(device=x.device, dtype=x.dtype) if norm.bias is not None else None
    return ck.group_norm_silu_pad3d(x, w, b, norm.num_groups, norm.eps, pad5, silu=True)


def fused_fp16_conv3d(
    x: torch.Tensor,
    weight_cl: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    stride: int | tuple[int, int, int],
) -> torch.Tensor | None:
    """Optionally run ``comfy_kitchen.fp16_conv3d`` on CUDA FP16 tensors."""
    if not _is_cuda_tensor(x) or x.dtype != torch.float16:
        return None
    ck = _get_comfy_kitchen()
    if ck is None or not callable(getattr(ck, "fp16_conv3d", None)):
        return None
    try:
        return ck.fp16_conv3d(x, weight_cl, bias, residual, stride)
    except Exception:
        return None


# ── Quantization descriptor parsing ──────────────────────────────────────────


def is_power_of_four(value: Any) -> bool:
    """Return True iff ``value`` is a strict ``int`` (non-bool) >= 4 and a power of 4."""
    return (
        type(value) is int
        and value >= 4
        and (value & (value - 1)) == 0
        and (value.bit_length() & 1) == 1
    )


@dataclass(frozen=True)
class QuantLinearMeta:
    """Validated per-layer quantized linear descriptor."""

    fmt: str = "int8_tensorwise"
    convrot: bool = False
    convrot_groupsize: int = 256
    block_size_n: int = 0
    block_size_k: int = 0
    group_size: int = 0

    @property
    def is_4bit(self) -> bool:
        return self.fmt in SUPPORTED_4BIT_FORMATS

    @property
    def is_fp8(self) -> bool:
        return self.fmt in SUPPORTED_FP8_FORMATS


def _validate_fp8_block_dim(val: Any, label: str) -> int:
    if type(val) is not int or not (1 <= val <= _FP8_MAX_BLOCK_SIZE):
        raise ValueError(f"Invalid {label} {val!r}; expected int in [1, {_FP8_MAX_BLOCK_SIZE}]")
    return val


def _json_depth_within(obj: Any, max_depth: int) -> bool:
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if isinstance(cur, dict):
            nd = depth + 1
            if nd > max_depth:
                return False
            for v in cur.values():
                if isinstance(v, dict | list):
                    stack.append((v, nd))
        elif isinstance(cur, list):
            nd = depth + 1
            if nd > max_depth:
                return False
            for item in cur:
                if isinstance(item, dict | list):
                    stack.append((item, nd))
    return True


def _json_lexical_depth_within(raw: str, max_depth: int) -> bool:
    """O(N) string-aware lexical bracket-depth pre-scan before ``json.loads``."""
    depth = 0
    in_str = False
    escaped = False
    for ch in raw:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                return False
        elif ch in "}]":
            depth -= 1
            if depth < 0:
                return False
    return not in_str and depth == 0


def parse_global_fp8_quant_config(
    metadata: Mapping[str, Any] | None,
    *,
    max_bytes: int = _FP8_QUANT_CONFIG_MAX_BYTES,
    max_depth: int = _FP8_QUANT_CONFIG_MAX_DEPTH,
) -> tuple[int, int]:
    """Parse optional ``__metadata__['quantization_config']`` global FP8 ``weight_block_size``."""
    if not metadata or "quantization_config" not in metadata:
        return (0, 0)
    raw = metadata["quantization_config"]
    if raw is None:
        return (0, 0)
    parsed: Any
    if isinstance(raw, str):
        if not raw or len(raw) > max_bytes or "\x00" in raw:
            return (0, 0)
        if len(raw.encode("utf-8")) > max_bytes:
            return (0, 0)
        if not _json_lexical_depth_within(raw, max_depth):
            return (0, 0)
        try:
            parsed = json.loads(raw, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            return (0, 0)
    elif isinstance(raw, Mapping):
        parsed = dict(raw)
    else:
        return (0, 0)
    if not isinstance(parsed, dict) or not _json_depth_within(parsed, max_depth):
        return (0, 0)
    if parsed.get("quant_method") != "fp8":
        return (0, 0)
    wbs = parsed.get("weight_block_size")
    if wbs is None:
        return (0, 0)
    if not isinstance(wbs, list) or len(wbs) != 2:
        raise ValueError(
            f"Invalid quantization_config weight_block_size {wbs!r}; expected [block_n, block_k]"
        )
    bn = _validate_fp8_block_dim(wbs[0], "quantization_config.weight_block_size[0]")
    bk = _validate_fp8_block_dim(wbs[1], "quantization_config.weight_block_size[1]")
    return (bn, bk)


def parse_comfy_quant_entry(
    raw_entry: bytes | bytearray | memoryview | torch.Tensor | Mapping[str, Any],
    *,
    in_features: int | None = None,
    max_bytes: int = MAX_COMFY_QUANT_BYTES,
    allow_4bit: bool = False,
    allow_fp8: bool = False,
) -> QuantLinearMeta:
    """Parse and strictly validate a ``.comfy_quant`` tensor/bytes or metadata dict entry."""
    data: dict[str, Any]
    if isinstance(raw_entry, Mapping):
        data = dict(raw_entry)
    else:
        if isinstance(raw_entry, torch.Tensor):
            if raw_entry.dtype != torch.uint8 or raw_entry.ndim != 1:
                raise ValueError(
                    f"Invalid .comfy_quant tensor: expected 1D uint8, got "
                    f"dtype={raw_entry.dtype}, shape={tuple(raw_entry.shape)}"
                )
            if raw_entry.numel() > max_bytes:
                raise ValueError(
                    f".comfy_quant payload exceeds {max_bytes} bytes: {raw_entry.numel()}"
                )
            raw_bytes = bytes(raw_entry.detach().cpu().contiguous().tolist())
        elif isinstance(raw_entry, bytes | bytearray | memoryview):
            if len(raw_entry) > max_bytes:
                raise ValueError(
                    f".comfy_quant payload exceeds {max_bytes} bytes: {len(raw_entry)}"
                )
            raw_bytes = bytes(raw_entry)
        else:
            raise ValueError(
                f"Unsupported .comfy_quant entry type {type(raw_entry).__name__}"
            )
        if not raw_bytes:
            raise ValueError("Empty .comfy_quant payload")
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise ValueError(f"Malformed .comfy_quant UTF-8 JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Invalid .comfy_quant payload: expected JSON object")
        data = parsed

    allowed_formats_set = set(SUPPORTED_INT8_FORMATS)
    if allow_4bit:
        allowed_formats_set.update(SUPPORTED_4BIT_FORMATS)
    if allow_fp8:
        allowed_formats_set.update(SUPPORTED_FP8_FORMATS)
    fmt = data.get("format")
    if not isinstance(fmt, str) or fmt not in allowed_formats_set:
        raise ValueError(
            f"Unsupported quantization format {fmt!r}; expected one of {sorted(allowed_formats_set)}"
        )

    if fmt == _CONVROT_4BIT_FORMAT:
        raw_ldtype = data.get("linear_dtype", "")
        if raw_ldtype is None:
            raw_ldtype = ""
        if not isinstance(raw_ldtype, str) or raw_ldtype.strip().lower() not in _VALID_CONVROT_4BIT_LINEAR_DTYPES:
            raise ValueError(
                f"Unsupported linear_dtype {raw_ldtype!r} for quantization format {fmt!r}; "
                f"expected one of {sorted(_VALID_CONVROT_4BIT_LINEAR_DTYPES)}"
            )

    convrot = data.get("convrot", False)
    if type(convrot) is not bool:
        raise ValueError(f"Invalid convrot flag {convrot!r}; expected bool")

    if fmt in SUPPORTED_FP8_FORMATS:
        if convrot:
            raise ValueError(f"Unsupported convrot=True for FP8 quantization format {fmt!r}")
        bn = 0
        bk = 0
        gs_fp8 = 0
        raw_wbs = data.get("weight_block_size")
        if raw_wbs is not None:
            if not isinstance(raw_wbs, list | tuple) or len(raw_wbs) != 2:
                raise ValueError(
                    f"Invalid weight_block_size {raw_wbs!r} for {fmt!r}; expected [block_n, block_k]"
                )
            bn = _validate_fp8_block_dim(raw_wbs[0], "weight_block_size[0]")
            bk = _validate_fp8_block_dim(raw_wbs[1], "weight_block_size[1]")
        raw_gs = data.get("group_size")
        if raw_gs is not None:
            gs_fp8 = _validate_fp8_block_dim(raw_gs, "group_size")
        return QuantLinearMeta(
            fmt=fmt,
            convrot=False,
            convrot_groupsize=0,
            block_size_n=bn,
            block_size_k=bk,
            group_size=gs_fp8,
        )

    has_gs = "convrot_groupsize" in data
    gs = data.get("convrot_groupsize", 256)
    if convrot or has_gs:
        if not is_power_of_four(gs):
            raise ValueError(
                f"Invalid convrot_groupsize {gs!r}; expected int power of 4 >= 4"
            )
        if (convrot or fmt == _CONVROT_4BIT_FORMAT) and in_features is not None and (in_features % gs) != 0:
            raise ValueError(
                f"convrot_groupsize {gs} does not divide in_features {in_features}"
            )
    else:
        gs = 256

    return QuantLinearMeta(fmt=fmt, convrot=convrot, convrot_groupsize=gs)


def parse_quantization_metadata_map(
    metadata: Mapping[str, Any] | None,
    *,
    allow_4bit: bool = False,
    allow_fp8: bool = False,
) -> dict[str, QuantLinearMeta]:
    """Parse optional ``__metadata__['_quantization_metadata']`` (Comfy v2 format)."""
    if not metadata or "_quantization_metadata" not in metadata:
        return {}
    raw = metadata["_quantization_metadata"]
    if isinstance(raw, str):
        if len(raw.encode("utf-8")) > MAX_CHECKPOINT_HEADER_BYTES:
            raise ValueError("_quantization_metadata exceeds maximum header size")
        try:
            parsed = json.loads(raw, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Malformed _quantization_metadata JSON: {exc}") from exc
    elif isinstance(raw, Mapping):
        parsed = dict(raw)
    else:
        raise ValueError("Invalid _quantization_metadata entry: expected JSON string or object")

    if not isinstance(parsed, dict):
        raise ValueError("Invalid _quantization_metadata: expected JSON object")
    layers = parsed.get("layers")
    if layers is None:
        return {}
    if not isinstance(layers, dict):
        raise ValueError("Invalid _quantization_metadata.layers: expected JSON object")

    out: dict[str, QuantLinearMeta] = {}
    for layer_name, entry in layers.items():
        if not isinstance(layer_name, str) or not isinstance(entry, Mapping):
            raise ValueError(f"Invalid quantization metadata entry for layer {layer_name!r}")
        out[layer_name] = parse_comfy_quant_entry(entry, allow_4bit=allow_4bit, allow_fp8=allow_fp8)
    return out


# ── Orthogonal transform & INT8 linear primitives ────────────────────────────


def regular_orthogonal_matrix(
    group_size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a normalized symmetric regular orthogonal matrix of power-of-4 order ``group_size``."""
    if not is_power_of_four(group_size):
        raise ValueError(f"Regular orthogonal matrix size must be a power of 4 >= 4, got {group_size!r}")

    dev = torch.device(device)
    cache_key = (group_size, _canonical_device_key(dev), dtype)
    with _CACHE_LOCK:
        cached = _ORTHOGONAL_CACHE.get(cache_key)
        if cached is not None:
            _ORTHOGONAL_CACHE.move_to_end(cache_key)
            return cached

    base = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=dev,
    )
    mat = base
    cur = 4
    while cur < group_size:
        mat = torch.kron(mat, base)
        cur *= 4
    mat = (mat / math.sqrt(float(group_size))).to(dtype=dtype)

    with _CACHE_LOCK:
        existing = _ORTHOGONAL_CACHE.get(cache_key)
        if existing is not None:
            _ORTHOGONAL_CACHE.move_to_end(cache_key)
            return existing
        _ORTHOGONAL_CACHE[cache_key] = mat
        while len(_ORTHOGONAL_CACHE) > _ORTHOGONAL_CACHE_MAX_ENTRIES:
            _ORTHOGONAL_CACHE.popitem(last=False)
    return mat


def rotate_activation(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply online block-diagonal orthogonal transform along the last dimension of ``x``."""
    if not is_power_of_four(group_size):
        raise ValueError(f"Rotation group_size must be a power of 4 >= 4, got {group_size!r}")
    features = x.shape[-1]
    if features % group_size != 0:
        raise ValueError(f"Feature dimension {features} is not divisible by group_size {group_size}")
    n_groups = features // group_size
    ortho = regular_orthogonal_matrix(group_size, device=x.device, dtype=x.dtype)
    return torch.matmul(x.reshape(-1, n_groups, group_size), ortho).reshape(x.shape)


def rotate_weight(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply offline block-diagonal orthogonal transform ``W @ H_block^T`` to a 2D weight matrix."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    if not is_power_of_four(group_size):
        raise ValueError(f"Rotation group_size must be a power of 4 >= 4, got {group_size!r}")
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} is not divisible by group_size {group_size}")
    n_groups = in_f // group_size
    ortho_t = regular_orthogonal_matrix(group_size, device=weight.device, dtype=weight.dtype).t()
    return torch.matmul(weight.reshape(out_f, n_groups, group_size), ortho_t).reshape(out_f, in_f)


def apply_input_act(
    x: torch.Tensor,
    input_act: str | None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
) -> torch.Tensor:
    """Apply pre-linear activation eagerly (matches fused CUDA kernel semantics)."""
    if input_act in (None, "none"):
        return x
    if input_act == "rms_norm":
        if input_act_weight is None:
            raise ValueError("input_act 'rms_norm' requires input_act_weight")
        w = input_act_weight.to(device=x.device, dtype=x.dtype)
        return F.rms_norm(x, (x.shape[-1],), weight=w, eps=float(input_act_eps))
    if input_act == "swiglu":
        if (x.shape[-1] % 2) != 0:
            raise ValueError(f"input_act 'swiglu' requires even last dimension, got {x.shape[-1]}")
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
    if input_act == "gelu_tanh":
        return F.gelu(x, approximate="tanh")
    raise ValueError(f"Unsupported input_act {input_act!r}")


def apply_residual(
    out: torch.Tensor,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``residual + residual_scale * out`` in ``out.dtype``."""
    if residual is None:
        return out
    if residual_scale is None:
        raise ValueError("residual requires residual_scale")
    return torch.addcmul(
        residual.to(device=out.device, dtype=out.dtype),
        out,
        residual_scale.to(device=out.device, dtype=out.dtype),
    )


def fused_int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """INT8 linear layer with fused CUDA acceleration and pure-PyTorch fallbacks.

    Routes:
      0) CUDA + ``comfy_kitchen``: calls ``ck.int8_linear(..., out_dtype=target_dtype)``
         (never passes ``out_dtype=None``).
      A) CUDA without ``comfy_kitchen`` when ``M > 0 and N % 8 == 0 and K % 8 == 0``:
         dynamic per-row INT8 quantization + ``torch._int_mm`` with column-major
         transposed view ``weight.t()`` (never ``.contiguous()`` after ``.t()``) and
         row padding to 17 when ``M <= 16``.
      B) CPU or unaligned shapes: fallback dequantize + ``F.linear``.
    """
    if weight.dtype != torch.int8 or weight.ndim != 2:
        raise ValueError(
            f"INT8 linear expects 2D int8 weight, got dtype={weight.dtype}, shape={tuple(weight.shape)}"
        )
    if residual is not None and residual_scale is None:
        raise ValueError("residual requires residual_scale")

    target_dtype = x.dtype if out_dtype is None else out_dtype
    n, k = weight.shape

    if _is_cuda_tensor(x) and has_comfy_kitchen():
        ck = _get_comfy_kitchen()
        if ck is not None:
            w_dev = weight if weight.device == x.device else weight.to(device=x.device)
            ws_dev = (
                weight_scale
                if (weight_scale.device == x.device and weight_scale.dtype == torch.float32)
                else weight_scale.to(device=x.device, dtype=torch.float32)
            )
            b_dev = (
                None
                if bias is None
                else (
                    bias
                    if (bias.device == x.device and bias.dtype == target_dtype)
                    else bias.to(device=x.device, dtype=target_dtype)
                )
            )
            act_w_dev = (
                None
                if input_act_weight is None
                else (
                    input_act_weight
                    if (input_act_weight.device == x.device and input_act_weight.dtype == x.dtype)
                    else input_act_weight.to(device=x.device, dtype=x.dtype)
                )
            )
            res_dev = (
                None
                if residual is None
                else (
                    residual
                    if (residual.device == x.device and residual.dtype == target_dtype)
                    else residual.to(device=x.device, dtype=target_dtype)
                )
            )
            rs_dev = (
                None
                if residual_scale is None
                else (
                    residual_scale
                    if (residual_scale.device == x.device and residual_scale.dtype == target_dtype)
                    else residual_scale.to(device=x.device, dtype=target_dtype)
                )
            )
            return ck.int8_linear(
                x,
                w_dev,
                ws_dev,
                bias=b_dev,
                out_dtype=target_dtype,
                convrot=convrot,
                convrot_groupsize=convrot_groupsize,
                input_act=input_act,
                input_act_weight=act_w_dev,
                input_act_eps=input_act_eps,
                residual=res_dev,
                residual_scale=rs_dev,
            )

    # Pure-PyTorch fallback (Path A: CUDA torch._int_mm; Path B: CPU / unaligned F.linear)
    x_act = apply_input_act(x, input_act, input_act_weight, input_act_eps)
    if x_act.shape[-1] != k:
        raise ValueError(
            f"Input inner dimension {x_act.shape[-1]} does not match weight in_features {k}"
        )
    if convrot:
        x_act = rotate_activation(x_act, convrot_groupsize)

    orig_shape = x_act.shape
    x_2d = x_act.reshape(-1, k)
    m = x_2d.shape[0]

    w_dev = weight if weight.device == x_2d.device else weight.to(device=x_2d.device)
    ws_flat = weight_scale.to(device=x_2d.device, dtype=torch.float32).reshape(-1)
    if ws_flat.numel() not in (1, n):
        raise ValueError(
            f"weight_scale numel must be 1 or {n}, got shape {tuple(weight_scale.shape)}"
        )

    use_int_mm = (
        _is_cuda_tensor(x_2d)
        and m > 0
        and (n % _INT_MM_ALIGN) == 0
        and (k % _INT_MM_ALIGN) == 0
        and callable(getattr(torch, "_int_mm", None))
    )
    if use_int_mm:
        x_f = x_2d.float()
        x_scale = x_f.abs().max(dim=-1, keepdim=True).values.clamp_min(1e-30) / 127.0
        x_q = (x_f / x_scale).round().clamp(-128, 127).to(torch.int8)
        if m < _INT_MM_MIN_ROWS:
            x_q_mm = F.pad(x_q, (0, 0, 0, _INT_MM_MIN_ROWS - m)).contiguous()
        else:
            x_q_mm = x_q.contiguous()
        # Preserve column-major view weight.t() (stride (1, K)); never .contiguous() after .t()!
        w_col = w_dev.contiguous().t()
        acc = torch._int_mm(x_q_mm, w_col)[:m]

        ws_row = ws_flat.reshape(1, -1)
        b_row = (
            None
            if bias is None
            else bias.to(device=x_2d.device, dtype=torch.float32).reshape(1, -1)
        )
        chunk_rows = max(1, min(m, _INT_MM_DEQUANT_CHUNK_BYTES // max(1, n * 4)))
        if chunk_rows >= m:
            scaled = acc.float() * (x_scale * ws_row)
            if b_row is not None:
                scaled = scaled + b_row
            out_2d = scaled.to(dtype=target_dtype)
        else:
            parts: list[torch.Tensor] = []
            for r0 in range(0, m, chunk_rows):
                r1 = min(r0 + chunk_rows, m)
                chunk = acc[r0:r1].float() * (x_scale[r0:r1] * ws_row)
                if b_row is not None:
                    chunk = chunk + b_row
                parts.append(chunk.to(dtype=target_dtype))
            out_2d = torch.cat(parts, dim=0)
    else:
        work_dtype = torch.float32 if not _is_cuda_tensor(x_2d) else target_dtype
        ws_col = ws_flat.reshape(-1, 1).to(dtype=work_dtype) if ws_flat.numel() == n else ws_flat.to(dtype=work_dtype)
        w_deq = w_dev.to(dtype=work_dtype) * ws_col
        b_work = None if bias is None else bias.to(device=x_2d.device, dtype=work_dtype)
        out_2d = F.linear(x_2d.to(dtype=work_dtype), w_deq, b_work).to(dtype=target_dtype)

    out = out_2d.reshape(*orig_shape[:-1], n)
    return apply_residual(out, residual, residual_scale)


class Int8ConvRotLinear(nn.Module):
    """INT8 linear layer with optional online orthogonal transform and locked buffer dtypes.

    Overrides ``_apply`` so ``.half()``, ``.bfloat16()``, and ``.to(dtype)`` never
    downcast ``weight`` (locked ``torch.int8``) or ``weight_scale`` (locked ``torch.float32``),
    while migrating both buffers cleanly across devices.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        convrot: bool = False,
        convrot_groupsize: int = 256,
        weight: torch.Tensor | None = None,
        weight_scale: torch.Tensor | None = None,
        bias_tensor: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if type(in_features) is not int or in_features <= 0:
            raise ValueError(f"in_features must be a positive int, got {in_features!r}")
        if type(out_features) is not int or out_features <= 0:
            raise ValueError(f"out_features must be a positive int, got {out_features!r}")
        if convrot:
            if not is_power_of_four(convrot_groupsize):
                raise ValueError(
                    f"convrot_groupsize must be a power of 4 >= 4, got {convrot_groupsize!r}"
                )
            if in_features % convrot_groupsize != 0:
                raise ValueError(
                    f"convrot_groupsize {convrot_groupsize} does not divide in_features {in_features}"
                )

        self.in_features = in_features
        self.out_features = out_features
        self.convrot = bool(convrot)
        self.convrot_groupsize = int(convrot_groupsize)

        if weight is None:
            w_init = torch.zeros((out_features, in_features), dtype=torch.int8)
        else:
            if weight.dtype != torch.int8 or tuple(weight.shape) != (out_features, in_features):
                raise ValueError(
                    f"Expected int8 weight of shape {(out_features, in_features)}, "
                    f"got dtype={weight.dtype}, shape={tuple(weight.shape)}"
                )
            w_init = weight.detach().contiguous()
        self.register_buffer("weight", w_init)

        if weight_scale is None:
            ws_init = torch.ones((out_features, 1), dtype=torch.float32)
        else:
            ws_f = weight_scale.detach().to(dtype=torch.float32)
            if ws_f.numel() not in (1, out_features):
                raise ValueError(
                    f"weight_scale numel must be 1 or {out_features}, got shape {tuple(ws_f.shape)}"
                )
            if not torch.isfinite(ws_f).all() or not (ws_f > 0).all():
                raise ValueError("weight_scale must be finite and strictly positive")
            ws_init = ws_f.reshape(out_features, 1) if ws_f.numel() == out_features else ws_f.reshape(1)
        self.register_buffer("weight_scale", ws_init)

        if bias_tensor is not None:
            if tuple(bias_tensor.shape) != (out_features,):
                raise ValueError(
                    f"Expected bias shape {(out_features,)}, got {tuple(bias_tensor.shape)}"
                )
            self.bias: nn.Parameter | None = nn.Parameter(bias_tensor.detach().clone(), requires_grad=False)
        elif bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Int8ConvRotLinear:
        probe = fn(torch.empty(0, dtype=torch.float32, device=self.weight.device))
        target_device = probe.device
        self.weight = self.weight.to(device=target_device)
        self.weight_scale = self.weight_scale.to(device=target_device, dtype=torch.float32)
        if self.bias is not None:
            with torch.no_grad():
                b_new = fn(self.bias.detach())
            self.bias = nn.Parameter(b_new.detach(), requires_grad=self.bias.requires_grad)
        if recurse:
            for module in self.children():
                module._apply(fn)
        return self

    def forward(
        self,
        x: torch.Tensor,
        *,
        input_act: str | None = None,
        input_act_weight: torch.Tensor | None = None,
        input_act_eps: float = 0.0,
        residual: torch.Tensor | None = None,
        residual_scale: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return fused_int8_linear(
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            out_dtype=x.dtype if out_dtype is None else out_dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
            input_act=input_act,
            input_act_weight=input_act_weight,
            input_act_eps=input_act_eps,
            residual=residual,
            residual_scale=residual_scale,
        )


def linear_with_fused_act(
    layer: nn.Module,
    x: torch.Tensor,
    *,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Uniform fused-activation linear dispatch across ``Int8ConvRotLinear`` and dense ``nn.Linear``."""
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if isinstance(layer, Int8ConvRotLinear):
        return layer(
            x,
            input_act=input_act,
            input_act_weight=input_act_weight,
            input_act_eps=input_act_eps,
            residual=residual,
            residual_scale=residual_scale,
            out_dtype=target_dtype,
        )
    x_act = apply_input_act(x, input_act, input_act_weight, input_act_eps)
    w = getattr(layer, "weight", None)
    if isinstance(w, torch.Tensor) and x_act.dtype != w.dtype:
        x_act = x_act.to(dtype=w.dtype)
    out = layer(x_act)
    if out.dtype != target_dtype:
        out = out.to(dtype=target_dtype)
    return apply_residual(out, residual, residual_scale)


# ── Periodic 3D RoPE, N-D RoPE, Shifted 3D Window Plan, and Attention ────────


def build_periodic_3d_rope_table(
    time_block: int,
    window_h: int,
    window_w: int,
    rot_dim: int,
    theta: float,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the ``[T*H*W, 1, rot_dim//2, 2, 2]`` periodic 3D split-half RoPE base lookup table."""
    if time_block <= 0 or window_h <= 0 or window_w <= 0:
        raise ValueError(
            f"time_block/window_h/window_w must be positive, got ({time_block}, {window_h}, {window_w})"
        )
    if rot_dim <= 0 or (rot_dim % 6) != 0:
        raise ValueError(f"rot_dim must be a positive multiple of 6, got {rot_dim}")
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"theta must be finite and positive, got {theta!r}")

    dev = torch.device(device)
    cache_key = (time_block, window_h, window_w, rot_dim, float(theta), _canonical_device_key(dev), dtype)
    with _CACHE_LOCK:
        cached = _ROPE_LUT_CACHE.get(cache_key)
        if cached is not None:
            _ROPE_LUT_CACHE.move_to_end(cache_key)
            return cached

    freq_dim = rot_dim // 6
    pairs = rot_dim // 2
    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(freq_dim, dtype=torch.float64) / float(freq_dim))
    )

    def _norm_coords(size: int) -> torch.Tensor:
        return ((torch.arange(size, dtype=torch.float64) + 0.5) / float(size)) * 2.0 - 1.0

    ct = _norm_coords(time_block)
    cy = _norm_coords(window_h)
    cx = _norm_coords(window_w)
    gt, gy, gx = torch.meshgrid(ct, cy, cx, indexing="ij")
    coords = torch.stack((gt, gy, gx), dim=-1).reshape(-1, 3)  # [entries, 3]
    angles = (2.0 * math.pi) * coords[:, :, None] * inv_freq[None, None, :]  # [entries, 3, freq_dim]
    angles = angles.reshape(-1, pairs)
    c = torch.cos(angles)
    s = torch.sin(angles)
    table = (
        torch.stack((c, -s, s, c), dim=-1)
        .reshape(-1, 1, pairs, 2, 2)
        .to(device=dev, dtype=dtype)
    )

    with _CACHE_LOCK:
        existing = _ROPE_LUT_CACHE.get(cache_key)
        if existing is not None:
            _ROPE_LUT_CACHE.move_to_end(cache_key)
            return existing
        _ROPE_LUT_CACHE[cache_key] = table
        while len(_ROPE_LUT_CACHE) > _ROPE_LUT_CACHE_MAX_ENTRIES:
            _ROPE_LUT_CACHE.popitem(last=False)
    return table


def build_periodic_3d_rope_for_grid(
    t_len: int,
    h_len: int,
    w_len: int,
    *,
    time_block: int,
    window_h: int,
    window_w: int,
    time_shift: int,
    space_shift: int,
    rot_dim: int,
    theta: float,
    parity: int,
    t_global_offset: int = 0,
    num_globals: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Assemble ``[1, T*H*W + num_globals, 1, rot_dim//2, 2, 2]`` RoPE table with identity global rows."""
    if t_len <= 0 or h_len <= 0 or w_len <= 0 or t_global_offset < 0 or num_globals < 0:
        raise ValueError("Grid dimensions must be positive and offsets/num_globals non-negative")
    dev = torch.device(device)
    base_lut = build_periodic_3d_rope_table(
        time_block, window_h, window_w, rot_dim, theta, device=dev, dtype=dtype
    )
    st = time_shift if parity else 0
    sp = space_shift if parity else 0
    t_idx = (torch.arange(t_len, device=dev, dtype=torch.long) + t_global_offset + st) % time_block
    y_idx = (torch.arange(h_len, device=dev, dtype=torch.long) + sp) % window_h
    x_idx = (torch.arange(w_len, device=dev, dtype=torch.long) + sp) % window_w
    lut_idx = (
        t_idx[:, None, None] * (window_h * window_w)
        + y_idx[None, :, None] * window_w
        + x_idx[None, None, :]
    ).reshape(-1)
    pix_freqs = base_lut.index_select(0, lut_idx)  # [N, 1, pairs, 2, 2]
    if num_globals > 0:
        pairs = rot_dim // 2
        eye = torch.eye(2, device=dev, dtype=dtype).view(1, 1, 1, 2, 2).expand(
            num_globals, 1, pairs, 2, 2
        )
        full = torch.cat((pix_freqs, eye), dim=0)
    else:
        full = pix_freqs
    return full.unsqueeze(0)


def build_nd_rope_table(
    coords: torch.Tensor,
    *,
    rot_dim: int,
    theta: float = 100.0,
    n_dim: int = 3,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute N-D split-half RoPE rotation matrices ``[B, S, 1, rot_dim//2, 2, 2]`` from coords."""
    if rot_dim <= 0 or (rot_dim % (2 * n_dim)) != 0:
        raise ValueError(f"rot_dim {rot_dim} must be a positive multiple of {2 * n_dim}")
    freq_dim = rot_dim // (2 * n_dim)
    inv_freq = 1.0 / (
        float(theta)
        ** (torch.arange(freq_dim, device=coords.device, dtype=torch.float32) / float(freq_dim))
    )
    angles = (2.0 * math.pi) * coords[:, :, :, None].float() * inv_freq[None, None, None, :]
    angles = angles.flatten(2, 3)
    c = torch.cos(angles)
    s = torch.sin(angles)
    out_dt = coords.dtype if dtype is None else dtype
    return (
        torch.stack((c, -s, s, c), dim=-1)
        .reshape(coords.shape[0], coords.shape[1], 1, angles.shape[-1], 2, 2)
        .to(dtype=out_dt)
    )


@dataclass(frozen=True)
class WindowAttnBucket:
    """Batched attention index bucket sharing identical ``(query_length, key_length)``."""

    query_length: int
    key_length: int
    sequences: int
    q_rows: tuple[int, ...]
    k_rows: tuple[int, ...]


@dataclass(frozen=True)
class ShiftedWindow3DPlan:
    """Precomputed 3D shifted-window local + global attention schedule and frame-drop plan."""

    t_len: int
    h_len: int
    w_len: int
    t_global_offset: int
    time_block: int
    window_h: int
    window_w: int
    time_shift: int
    space_shift: int
    globals_per_block: int
    pixels: int
    num_blocks: int
    globals: int
    rows: int
    local_buckets: tuple[tuple[WindowAttnBucket, ...], tuple[WindowAttnBucket, ...]]
    global_buckets: tuple[WindowAttnBucket, ...]
    frame_patches: tuple[int, ...]
    frames: int


@functools.lru_cache(maxsize=32)
def build_shifted_window_3d_plan(
    t_len: int,
    h_len: int,
    w_len: int,
    t_global_offset: int = 0,
    time_block: int = 5,
    window_h: int = 16,
    window_w: int = 16,
    time_shift: int = 2,
    space_shift: int = 8,
    globals_per_block: int = 5,
    *,
    patch_t: int = 4,
    drop_first_frame_patches: int = 3,
) -> ShiftedWindow3DPlan:
    """Build exact 3D shifted-window local buckets (parity 0 & 1), global buckets, and frame indices."""
    if t_len <= 0 or h_len <= 0 or w_len <= 0:
        raise ValueError(f"t_len/h_len/w_len must be positive, got ({t_len}, {h_len}, {w_len})")
    if t_global_offset < 0 or time_block <= 0 or window_h <= 0 or window_w <= 0:
        raise ValueError("Window sizes/time_block must be positive and t_global_offset non-negative")
    if globals_per_block < 1 or patch_t <= 0 or not (0 <= drop_first_frame_patches < patch_t):
        raise ValueError("Invalid globals_per_block or temporal patch parameters")

    hw = h_len * w_len
    pixels = t_len * hw
    num_blocks = (t_len + time_block - 1) // time_block
    num_globals = num_blocks * globals_per_block
    rows = pixels + num_globals

    frame_patches: list[int] = []
    for tt in range(t_len):
        tg = t_global_offset + tt
        is_block_start = (tg % time_block) == 0
        for pt in range(patch_t):
            if (not is_block_start) or pt >= drop_first_frame_patches:
                frame_patches.append(tt * patch_t + pt)

    def _finish_buckets(
        bmap: dict[tuple[int, int], tuple[list[int], list[int], int]],
        *,
        sort_desc: bool,
    ) -> tuple[WindowAttnBucket, ...]:
        items = [
            WindowAttnBucket(
                query_length=sq,
                key_length=sk,
                sequences=seqs,
                q_rows=tuple(qr),
                k_rows=tuple(kr),
            )
            for (sq, sk), (qr, kr, seqs) in bmap.items()
        ]
        if sort_desc:
            items.sort(
                key=lambda b: (b.query_length * b.key_length, b.query_length, b.key_length),
                reverse=True,
            )
        return tuple(items)

    local_by_parity: list[tuple[WindowAttnBucket, ...]] = []
    for parity in (0, 1):
        sh = space_shift if parity else 0
        sw = space_shift if parity else 0
        st = time_shift if parity else 0
        nt = (t_len + st + time_block - 1) // time_block
        nh = (h_len + sh + window_h - 1) // window_h
        nw = (w_len + sw + window_w - 1) // window_w
        bmap: dict[tuple[int, int], tuple[list[int], list[int], int]] = {}
        for tw in range(nt):
            t0 = max(0, tw * time_block - st)
            t1 = min(t_len, (tw + 1) * time_block - st)
            if t0 >= t1:
                continue
            for yw in range(nh):
                y0 = max(0, yw * window_h - sh)
                y1 = min(h_len, (yw + 1) * window_h - sh)
                if y0 >= y1:
                    continue
                for xw in range(nw):
                    x0 = max(0, xw * window_w - sw)
                    x1 = min(w_len, (xw + 1) * window_w - sw)
                    if x0 >= x1:
                        continue
                    q_list = [
                        (tt * h_len + yy) * w_len + xx
                        for tt in range(t0, t1)
                        for yy in range(y0, y1)
                        for xx in range(x0, x1)
                    ]
                    b0 = (q_list[0] // hw) // time_block
                    b1 = (q_list[-1] // hw) // time_block
                    k_list = list(q_list)
                    for blk in range(b0, b1 + 1):
                        g_base = pixels + blk * globals_per_block
                        k_list.extend(range(g_base, g_base + globals_per_block))
                    key = (len(q_list), len(k_list))
                    entry = bmap.get(key)
                    if entry is None:
                        bmap[key] = (q_list, k_list, 1)
                    else:
                        entry[0].extend(q_list)
                        entry[1].extend(k_list)
                        bmap[key] = (entry[0], entry[1], entry[2] + 1)
        local_by_parity.append(_finish_buckets(bmap, sort_desc=True))

    gbmap: dict[tuple[int, int], tuple[list[int], list[int], int]] = {}
    for blk in range(num_blocks):
        g_base = pixels + blk * globals_per_block
        q_list = list(range(g_base, g_base + globals_per_block))
        first_pix = blk * time_block * hw
        last_pix = min((blk + 1) * time_block, t_len) * hw
        k_list = list(range(first_pix, last_pix)) + q_list
        key = (len(q_list), len(k_list))
        entry = gbmap.get(key)
        if entry is None:
            gbmap[key] = (q_list, k_list, 1)
        else:
            entry[0].extend(q_list)
            entry[1].extend(k_list)
            gbmap[key] = (entry[0], entry[1], entry[2] + 1)
    global_buckets = _finish_buckets(gbmap, sort_desc=False)

    return ShiftedWindow3DPlan(
        t_len=t_len,
        h_len=h_len,
        w_len=w_len,
        t_global_offset=t_global_offset,
        time_block=time_block,
        window_h=window_h,
        window_w=window_w,
        time_shift=time_shift,
        space_shift=space_shift,
        globals_per_block=globals_per_block,
        pixels=pixels,
        num_blocks=num_blocks,
        globals=num_globals,
        rows=rows,
        local_buckets=(local_by_parity[0], local_by_parity[1]),
        global_buckets=global_buckets,
        frame_patches=tuple(frame_patches),
        frames=len(frame_patches),
    )


def _rms_rope_split_half_eager_one(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    rot_dim: int,
) -> torch.Tensor:
    head_dim = x.shape[-1]
    x_norm = F.rms_norm(
        x,
        (head_dim,),
        weight=scale.to(device=x.device, dtype=x.dtype),
        eps=float(epsilon),
    )
    rot = rot_dim if rot_dim else head_dim
    if rot <= 0 or rot > head_dim or (rot % 2) != 0:
        raise ValueError(f"Invalid rot_dim={rot_dim} for head_dim={head_dim}")
    half = rot // 2
    part = x_norm[..., :rot]
    f = freqs_cis.to(device=x.device)
    work_dt = torch.promote_types(part.dtype, f.dtype)
    t = part.to(dtype=work_dt)
    f = f.to(dtype=work_dt)
    x0 = t[..., :half]
    x1 = t[..., half:]
    out0 = x0 * f[..., 0, 0] + x1 * f[..., 0, 1]
    out1 = x0 * f[..., 1, 0] + x1 * f[..., 1, 1]
    rotated = torch.cat((out0, out1), dim=-1).to(dtype=x_norm.dtype)
    if rot == head_dim:
        return rotated
    return torch.cat((rotated, x_norm[..., rot:]), dim=-1)


def fused_rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    qk_scale: torch.Tensor,
    *,
    epsilon: float = 1e-5,
    rot_dim: int = 0,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head rms_norm + partial split-half RoPE with optional ``comfy_kitchen`` acceleration."""
    if _is_cuda_tensor(q) and _is_cuda_tensor(k):
        ck = _get_comfy_kitchen()
        if ck is not None:
            can_inplace = (
                inplace
                and not torch.is_grad_enabled()
                and not q.requires_grad
                and not k.requires_grad
            )
            fn_name = "rms_rope_split_half_" if can_inplace else "rms_rope_split_half"
            fn = getattr(ck, fn_name, None)
            if callable(fn):
                scale_dev = qk_scale.to(device=q.device, dtype=q.dtype)
                freqs_dev = freqs_cis.to(device=q.device, dtype=q.dtype)
                return fn(q, k, freqs_dev, scale_dev, epsilon=float(epsilon), rot_dim=int(rot_dim))

    q_out = _rms_rope_split_half_eager_one(q, freqs_cis, qk_scale, epsilon, rot_dim)
    k_out = _rms_rope_split_half_eager_one(k, freqs_cis, qk_scale, epsilon, rot_dim)
    if inplace and not torch.is_grad_enabled() and not q.requires_grad and not k.requires_grad:
        q.copy_(q_out)
        k.copy_(k_out)
        return q, k
    return q_out, k_out


def fused_rms_rope_split_half_(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    qk_scale: torch.Tensor,
    *,
    epsilon: float = 1e-5,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place variant of :func:`fused_rms_rope_split_half`."""
    return fused_rms_rope_split_half(
        q,
        k,
        freqs_cis,
        qk_scale,
        epsilon=epsilon,
        rot_dim=rot_dim,
        inplace=True,
    )


def fused_int8_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    use_int8: bool = True,
    min_sq_for_int8: int = DEFAULT_MIN_SQ_FOR_INT8_ATTN,
    scale: float | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention with optional ``comfy_kitchen.int8_attention`` acceleration."""
    if (
        use_int8
        and _is_cuda_tensor(q)
        and q.shape[2] >= min_sq_for_int8
        and has_comfy_kitchen_int8_attention(q.device)
    ):
        ck = _get_comfy_kitchen()
        if ck is not None:
            return ck.int8_attention(q, k, v, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


# ── VRAM-adaptive planning & strictly monotonic OOM backoff ──────────────────


def query_device_memory(device: torch.device) -> tuple[int, int]:
    """Return ``(free_bytes, total_bytes)`` on CUDA or ``(0, 0)`` on CPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(device)
        return int(free_b), int(total_b)
    return 0, 0


def compute_vram_budget(
    free_bytes: int,
    total_bytes: int,
    *,
    explicit_budget_bytes: int | None = None,
) -> int:
    """Compute usable working-set budget in bytes (``0`` means unconstrained)."""
    if explicit_budget_bytes is not None:
        if type(explicit_budget_bytes) is not int or explicit_budget_bytes <= 0:
            raise ValueError(
                f"explicit_budget_bytes must be a positive int, got {explicit_budget_bytes!r}"
            )
        return explicit_budget_bytes
    if free_bytes <= 0:
        return 0
    headroom = min(
        _VRAM_HEADROOM_MAX_BYTES,
        max(_VRAM_HEADROOM_MIN_BYTES, int(total_bytes * _VRAM_HEADROOM_FRAC)),
    )
    return max(1, int(max(0, free_bytes - headroom) * _VRAM_BUDGET_FRAC))


def plan_ffn_chunk_rows(
    budget_bytes: int,
    total_rows: int,
    dim: int,
    ffn_dim: int,
    elem_bytes: int,
    *,
    max_chunk_rows: int = DEFAULT_MAX_FFN_CHUNK_ROWS,
    min_chunk_rows: int = DEFAULT_MIN_FFN_CHUNK_ROWS,
) -> int:
    """Choose row-chunk length for ``to_out`` + FFN to cap temporary activation peak."""
    if total_rows <= 0 or dim <= 0 or ffn_dim <= 0 or elem_bytes <= 0:
        raise ValueError("total_rows/dim/ffn_dim/elem_bytes must be positive")
    upper = min(total_rows, max(1, max_chunk_rows))
    if budget_bytes <= 0:
        return upper
    bytes_per_row = max(1, 2 * ffn_dim * elem_bytes + ffn_dim + dim * elem_bytes)
    ffn_cap = min(_FFN_WORKSPACE_MAX_BYTES, max(_FFN_WORKSPACE_MIN_BYTES, budget_bytes // 4))
    rows = ffn_cap // bytes_per_row
    lower = min(upper, max(1, min_chunk_rows))
    return max(1, min(upper, max(lower, rows)))


def plan_temporal_chunk(
    budget_bytes: int,
    batch_size: int,
    t_len: int,
    h_len: int,
    w_len: int,
    dim: int,
    ffn_dim: int,
    elem_bytes: int,
    *,
    time_block: int = 5,
    globals_per_block: int = 5,
    ffn_chunk_rows: int | None = None,
) -> int:
    """Select initial temporal chunk length aligned to ``time_block`` when VRAM-constrained."""
    if batch_size <= 0 or t_len <= 0 or h_len <= 0 or w_len <= 0:
        raise ValueError("batch_size/t_len/h_len/w_len must be positive")
    if dim <= 0 or ffn_dim <= 0 or elem_bytes <= 0 or time_block <= 0:
        raise ValueError("dim/ffn_dim/elem_bytes/time_block must be positive")
    if budget_bytes <= 0:
        return t_len

    nb = (t_len + time_block - 1) // time_block
    total_rows = t_len * h_len * w_len + nb * globals_per_block
    m_seq_full = int(batch_size * total_rows * dim * elem_bytes * 6.5)
    cr = (
        ffn_chunk_rows
        if ffn_chunk_rows is not None
        else plan_ffn_chunk_rows(budget_bytes, total_rows, dim, ffn_dim, elem_bytes)
    )
    m_ffn = cr * (2 * ffn_dim * elem_bytes + ffn_dim + dim * elem_bytes)
    if m_seq_full + m_ffn <= budget_bytes:
        return t_len
    avail = max(0, budget_bytes - m_ffn)
    raw_t = int((t_len * avail) // max(1, m_seq_full))
    if raw_t >= time_block:
        chunk_t = (raw_t // time_block) * time_block
    else:
        chunk_t = max(1, raw_t)
    return max(1, min(t_len, chunk_t))


def next_oom_temporal_chunk(cur_chunk_t: int, time_block: int = 5) -> int | None:
    """Strictly monotonic temporal chunk reduction on OOM; returns ``None`` once ``cur_chunk_t == 1``."""
    if cur_chunk_t < 1 or time_block < 1:
        raise ValueError(f"Invalid cur_chunk_t={cur_chunk_t}, time_block={time_block}")
    if cur_chunk_t > time_block:
        nxt = max(time_block, ((cur_chunk_t // 2) // time_block) * time_block)
        if nxt >= cur_chunk_t:
            nxt = cur_chunk_t - 1
        return nxt
    if cur_chunk_t > 1:
        return 1
    return None


def next_oom_spatial_tile(tile_h: int, tile_w: int) -> tuple[int, int] | None:
    """Strictly monotonic spatial tile halving on OOM; returns ``None`` at ``(1, 1)``."""
    if tile_h < 1 or tile_w < 1:
        raise ValueError(f"Invalid tile shape ({tile_h}, {tile_w})")
    if tile_h == 1 and tile_w == 1:
        return None

    def _shrink(dim_len: int) -> int:
        nxt = max(1, (dim_len + 1) // 2)
        return dim_len - 1 if nxt >= dim_len else nxt

    if tile_h >= tile_w:
        return (_shrink(tile_h), tile_w)
    return (tile_h, _shrink(tile_w))


def plan_tile_batch(
    budget_bytes: int,
    batch_size: int,
    tokens_per_tile: int,
    dim: int,
    ffn_dim: int,
    elem_bytes: int,
    *,
    total_tiles: int,
    max_tile_batch: int = DEFAULT_MAX_TILE_BATCH,
) -> int:
    """Compute adaptive tile batch size for uniform-grid tiled transformer decoding."""
    if batch_size <= 0 or tokens_per_tile <= 0 or dim <= 0 or ffn_dim <= 0 or elem_bytes <= 0:
        raise ValueError("Tile batch planning inputs must be positive")
    if total_tiles <= 0:
        return 1
    cap = max(1, min(total_tiles, max_tile_batch))
    if budget_bytes <= 0:
        return cap
    bytes_per_tile = max(
        1,
        int(batch_size * tokens_per_tile * (22 * dim * elem_bytes + int(1.5 * ffn_dim))),
    )
    return max(1, min(cap, budget_bytes // bytes_per_tile))


plan_adaptive_temporal_chunk = plan_temporal_chunk
plan_adaptive_tile_batch = plan_tile_batch


def is_oom_error(exc: BaseException) -> bool:
    """Return True strictly for CUDA / host OOM exceptions (never swallows generic errors)."""
    cuda_oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom_cls is not None and isinstance(exc, cuda_oom_cls):
        return True
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return (
            "out of memory" in msg
            or "cublas_status_alloc_failed" in msg
            or "cudaerrormemoryallocation" in msg
        )
    return False


def release_device_memory(device: torch.device | None = None) -> None:
    """Run GC and release cached device allocator blocks (call strictly outside ``except``)."""
    gc.collect()
    if device is None or device.type == "cuda":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_with_oom_backoff(
    initial_state: _StateT,
    run_fn: Callable[[_StateT], _ResultT],
    next_state_fn: Callable[[_StateT], _StateT | None],
    *,
    device: torch.device | None = None,
) -> _ResultT:
    """Execute ``run_fn(state)`` with monotonic OOM backoff and post-``except`` memory release.

    Non-OOM exceptions propagate immediately. On OOM, traceback references are released by
    exiting the ``except`` block before invoking :func:`release_device_memory`.
    """
    state = initial_state
    while True:
        oom_hit = False
        oom_type: type[BaseException] = RuntimeError
        oom_msg = ""
        try:
            return run_fn(state)
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            oom_hit = True
            oom_type = type(exc)
            oom_msg = str(exc)
        if oom_hit:
            release_device_memory(device)
            nxt = next_state_fn(state)
            if nxt is None:
                raise oom_type(oom_msg)
            state = nxt


__all__ = [
    "DEFAULT_MAX_FFN_CHUNK_ROWS",
    "DEFAULT_MAX_TILE_BATCH",
    "DEFAULT_MIN_FFN_CHUNK_ROWS",
    "DEFAULT_MIN_SQ_FOR_INT8_ATTN",
    "Int8ConvRotLinear",
    "MAX_CHECKPOINT_HEADER_BYTES",
    "MAX_COMFY_QUANT_BYTES",
    "QuantLinearMeta",
    "SUPPORTED_4BIT_FORMATS",
    "SUPPORTED_INT8_FORMATS",
    "ShiftedWindow3DPlan",
    "WindowAttnBucket",
    "apply_input_act",
    "apply_residual",
    "build_nd_rope_table",
    "build_periodic_3d_rope_for_grid",
    "build_periodic_3d_rope_table",
    "build_shifted_window_3d_plan",
    "can_use_kitchen_conv3d_ndhwc",
    "clear_caches",
    "compute_vram_budget",
    "fused_fp16_conv3d",
    "fused_group_norm_silu_pad3d",
    "fused_int8_attention",
    "fused_int8_linear",
    "fused_rms_rope_split_half",
    "fused_rms_rope_split_half_",
    "has_comfy_kitchen",
    "has_comfy_kitchen_int8_attention",
    "is_oom_error",
    "is_power_of_four",
    "linear_with_fused_act",
    "next_oom_spatial_tile",
    "next_oom_temporal_chunk",
    "parse_comfy_quant_entry",
    "parse_quantization_metadata_map",
    "plan_adaptive_temporal_chunk",
    "plan_adaptive_tile_batch",
    "plan_ffn_chunk_rows",
    "plan_temporal_chunk",
    "plan_tile_batch",
    "query_device_memory",
    "regular_orthogonal_matrix",
    "release_device_memory",
    "rotate_activation",
    "rotate_weight",
    "run_with_oom_backoff",
]
