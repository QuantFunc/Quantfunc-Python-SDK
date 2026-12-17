"""L2 Universal Fast CLIP / causal text encoder wrapper over C-API #86..#94."""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Any

from quantfunc.core.config import sync_native_auth_config
from quantfunc.native import capi, errors, handle, loader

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
}

_MAX_CONFIG_JSON_BYTES: int = 1 << 20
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


def _build_clip_config(
    *,
    device_id: int,
    attention_backend: str,
    sparse_attn: str,
    vram_budget_mb: int,
    graph_mode: str | bool | int,
    arch: str,
    respect_full_prec_mm: bool,
    config_json: str | dict[str, Any] | None,
) -> tuple[capi.QFClipConfig, bytes | None]:
    if isinstance(device_id, bool) or int(device_id) < 0:
        raise ValueError(f"device_id must be >= 0, got {device_id!r}")
    if isinstance(vram_budget_mb, bool) or int(vram_budget_mb) < 0:
        raise ValueError(f"vram_budget_mb must be >= 0, got {vram_budget_mb!r}")
    cfg_bytes = _encode_config_json(config_json)
    cfg = capi.QFClipConfig(
        struct_size=ctypes.sizeof(capi.QFClipConfig),
        device_id=int(device_id),
        attn_mode=_normalize_attn_backend(attention_backend),
        sparse_mode=_normalize_sparse_mode(sparse_attn),
        vram_budget_mb=int(vram_budget_mb),
        graph_mode=_normalize_graph_mode(graph_mode),
        arch_hint=_normalize_arch_hint(arch),
        flags=capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM if respect_full_prec_mm else 0,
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
    if not truncate_right_pad or attention_mask_host is None:
        return seq_len
    valid_cols = (attention_mask_host != 0).any(dim=0)
    nz = valid_cols.nonzero(as_tuple=False)
    if int(nz.numel()) == 0:
        return 1
    _ = batch_size
    return int(nz[-1].item()) + 1


class FastClipEncoder:
    """Managed QuantFunc native Fast CLIP causal text encoder (C-API #86..#94)."""

    def __init__(
        self,
        weights_path: str | PathLike[str],
        *,
        device_id: int = 0,
        attention_backend: str = "auto",
        sparse_attn: str = "off",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        graph_mode: str | bool = "auto",
        arch: str = "auto",
        respect_full_prec_mm: bool = False,
        unload_after_encode: bool | None = None,
        config_json: str | dict[str, Any] | None = None,
        lib: Any = None,
    ) -> None:
        offload_key = str(offload_mode).strip().lower()
        if offload_key not in CLIP_OFFLOAD_MODES:
            raise ValueError(
                f"Unsupported offload_mode={offload_mode!r}; expected one of {tuple(sorted(CLIP_OFFLOAD_MODES))}"
            )
        norm_path = _validate_weights_path(weights_path)

        self._lib = _resolve_clip_lib(lib)
        self._weights_path = norm_path
        self._device_id = int(device_id)
        self._attn_mode = _normalize_attn_backend(attention_backend)
        self._sparse_mode = _normalize_sparse_mode(sparse_attn)
        self._graph_mode = _normalize_graph_mode(graph_mode)
        self._vram_budget_mb = int(vram_budget_mb)
        self._offload_mode = offload_key
        self._unload_after_encode = bool(unload_after_encode) if unload_after_encode is not None else (offload_key == "unload")
        self._handle: ctypes.c_void_p | None = None

        cfg, cfg_bytes = _build_clip_config(
            device_id=device_id,
            attention_backend=attention_backend,
            sparse_attn=sparse_attn,
            vram_budget_mb=vram_budget_mb,
            graph_mode=graph_mode,
            arch=arch,
            respect_full_prec_mm=respect_full_prec_mm,
            config_json=config_json,
        )
        _keepalive = cfg_bytes
        sync_native_auth_config(self._lib, device_id=self._device_id)
        handle._refresh_cache_dir_best_effort(config_json=cfg.config_json_utf8)
        out_handle = ctypes.c_void_p()
        w_bytes = self._weights_path.encode("utf-8")
        st = self._lib.qf_clip_create(w_bytes, ctypes.byref(cfg), ctypes.byref(out_handle))
        errors.raise_for_status(st, context="qf_clip_create", detail=loader.last_err(self._lib))
        if not out_handle or not out_handle.value:
            raise errors.InternalEngineError("qf_clip_create succeeded with null handle")
        self._handle = out_handle
        try:
            self._info = self.get_info()
        except Exception:
            self.close()
            raise

    @classmethod
    def probe(
        cls,
        weights_path: str | PathLike[str],
        *,
        device_id: int = 0,
        attention_backend: str = "auto",
        sparse_attn: str = "off",
        vram_budget_mb: int = 0,
        graph_mode: str | bool = "auto",
        arch: str = "auto",
        respect_full_prec_mm: bool = False,
        config_json: str | dict[str, Any] | None = None,
        lib: Any = None,
    ) -> ClipInfo:
        """Probe safetensors metadata header-only via ``qf_clip_probe`` (#86)."""
        norm_path = _validate_weights_path(weights_path)
        target = _resolve_clip_lib(lib)
        cfg, cfg_bytes = _build_clip_config(
            device_id=device_id,
            attention_backend=attention_backend,
            sparse_attn=sparse_attn,
            vram_budget_mb=vram_budget_mb,
            graph_mode=graph_mode,
            arch=arch,
            respect_full_prec_mm=respect_full_prec_mm,
            config_json=config_json,
        )
        _keepalive = cfg_bytes
        sync_native_auth_config(target, device_id=int(device_id))
        handle._refresh_cache_dir_best_effort(config_json=cfg.config_json_utf8)
        c_info = capi.QFClipInfo(struct_size=ctypes.sizeof(capi.QFClipInfo))
        w_bytes = norm_path.encode("utf-8")
        st = target.qf_clip_probe(w_bytes, ctypes.byref(cfg), ctypes.byref(c_info))
        errors.raise_for_status(st, context="qf_clip_probe", detail=loader.last_err(target))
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
    def is_closed(self) -> bool:
        return self._handle is None

    def _require_open_handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise RuntimeError("FastClipEncoder handle is closed")
        return self._handle

    def get_info(self) -> ClipInfo:
        """Refresh and return live checkpoint/architecture metadata (#89)."""
        hdl = self._require_open_handle()
        c_info = capi.QFClipInfo(struct_size=ctypes.sizeof(capi.QFClipInfo))
        st = self._lib.qf_clip_get_info(hdl, ctypes.byref(c_info))
        errors.raise_for_status(st, context="qf_clip_get_info", detail=loader.last_err(self._lib))
        self._info = _info_from_cstruct(c_info)
        return self._info

    def set_runtime_options(
        self,
        *,
        attention_backend: str | None = None,
        sparse_attn: str | None = None,
        graph_mode: str | bool | None = None,
        vram_budget_mb: int | None = None,
    ) -> None:
        """Update live attention/sparse/graph/budget settings via #91."""
        hdl = self._require_open_handle()
        attn = self._attn_mode if attention_backend is None else _normalize_attn_backend(attention_backend)
        sparse = self._sparse_mode if sparse_attn is None else _normalize_sparse_mode(sparse_attn)
        graph = self._graph_mode if graph_mode is None else _normalize_graph_mode(graph_mode)
        if vram_budget_mb is None:
            budget = self._vram_budget_mb
        else:
            if isinstance(vram_budget_mb, bool) or int(vram_budget_mb) < 0:
                raise ValueError(f"vram_budget_mb must be >= 0, got {vram_budget_mb!r}")
            budget = int(vram_budget_mb)
        st = self._lib.qf_clip_set_runtime_options(hdl, attn, sparse, graph, budget)
        errors.raise_for_status(st, context="qf_clip_set_runtime_options", detail=loader.last_err(self._lib))
        self._attn_mode = attn
        self._sparse_mode = sparse
        self._graph_mode = graph
        self._vram_budget_mb = budget

    def unload_vram(self) -> int:
        """Release resident layer weights from device memory and return freed bytes (#92)."""
        hdl = self._require_open_handle()
        freed = ctypes.c_uint64(0)
        st = self._lib.qf_clip_unload_vram(hdl, ctypes.byref(freed))
        errors.raise_for_status(st, context="qf_clip_unload_vram", detail=loader.last_err(self._lib))
        return int(freed.value)

    def resident_vram_bytes(self) -> int:
        """Query currently resident device bytes (#93)."""
        hdl = self._require_open_handle()
        resident = ctypes.c_uint64(0)
        st = self._lib.qf_clip_resident_vram_bytes(hdl, ctypes.byref(resident))
        errors.raise_for_status(st, context="qf_clip_resident_vram_bytes", detail=loader.last_err(self._lib))
        return int(resident.value)

    def stats(self) -> dict[str, Any]:
        """Query encoder runtime telemetry JSON via two-pass #94 size probe."""
        hdl = self._require_open_handle()
        req_len = ctypes.c_size_t(0)
        st = self._lib.qf_clip_get_stats(hdl, None, 0, ctypes.byref(req_len))
        errors.raise_for_status(st, context="qf_clip_get_stats", detail=loader.last_err(self._lib))
        buf_cap = max(1, int(req_len.value))
        buf = ctypes.create_string_buffer(buf_cap)
        written = ctypes.c_size_t(0)
        st = self._lib.qf_clip_get_stats(hdl, ctypes.cast(buf, ctypes.c_void_p), buf_cap, ctypes.byref(written))
        errors.raise_for_status(st, context="qf_clip_get_stats", detail=loader.last_err(self._lib))
        text = buf.value.decode("utf-8")
        return json.loads(text) if text else {}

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
        s_eff = _compute_effective_seq_len(attn_mask_t, batch_size, seq_len, bool(truncate_right_pad))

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
        out_hidden = torch_mod.empty(
            (batch_size, num_stages, s_eff, hidden_size),
            dtype=out_dt,
            device=out_device,
        )
        out_pooled = (
            torch_mod.empty((batch_size, hidden_size), dtype=out_dt, device=out_device) if return_pooled else None
        )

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
        if truncate_right_pad:
            flags |= capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD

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
        st = self._lib.qf_clip_encode(hdl, ctypes.byref(params))
        errors.raise_for_status(st, context="qf_clip_encode", detail=loader.last_err(self._lib))

        should_unload = self._unload_after_encode if unload_after_encode is None else bool(unload_after_encode)
        if should_unload:
            self.unload_vram()

        hidden_res = out_hidden.squeeze(1) if squeeze_stage else out_hidden
        return (hidden_res, out_pooled) if out_pooled is not None else hidden_res

    def __call__(self, input_ids: Any = None, **kwargs: Any) -> Any:
        return self.encode(input_ids, **kwargs)

    def close(self) -> None:
        """Destroy native CLIP encoder handle idempotently (#88)."""
        hdl = self._handle
        if hdl is None:
            return
        self._handle = None
        destroy_fn = getattr(self._lib, "qf_clip_destroy", None)
        if callable(destroy_fn):
            destroy_fn(hdl)

    def __enter__(self) -> FastClipEncoder:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def load_fast_clip(
    weights_path: str | PathLike[str],
    *,
    device_id: int = 0,
    attention_backend: str = "auto",
    sparse_attn: str = "off",
    offload_mode: str = "auto",
    vram_budget_mb: int = 0,
    graph_mode: str | bool = "auto",
    arch: str = "auto",
    respect_full_prec_mm: bool = False,
    unload_after_encode: bool | None = None,
    config_json: str | dict[str, Any] | None = None,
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
        unload_after_encode=unload_after_encode,
        config_json=config_json,
        lib=lib,
    )


__all__ = [
    "CLIP_ARCH_MAP",
    "CLIP_ATTN_BACKENDS",
    "CLIP_GRAPH_MODES",
    "CLIP_OFFLOAD_MODES",
    "CLIP_SPARSE_MODES",
    "CLIP_WEIGHT_FMT_NAMES",
    "ClipInfo",
    "FastClipEncoder",
    "load_fast_clip",
]
