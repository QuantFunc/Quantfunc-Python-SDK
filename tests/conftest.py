"""Shared pure-CPU pytest fixtures and full 25-symbol FakeQFLib C-API simulator."""

from __future__ import annotations

import ctypes
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

# Ensure repo root and local tests/ win over any unrelated site-packages `tests` module
_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
if "tests" not in sys.modules or not str(getattr(sys.modules["tests"], "__file__", "") or "").startswith(
    str(_TESTS_DIR)
):
    import types as _types

    _tests_pkg = _types.ModuleType("tests")
    _tests_pkg.__path__ = [str(_TESTS_DIR)]
    _tests_pkg.__package__ = "tests"
    sys.modules["tests"] = _tests_pkg

from quantfunc.native.capi import (  # noqa: E402
    QF_ATTN_CAP_FP16,
    QF_ATTN_CAP_INT4,
    QF_ATTN_CAP_INT8,
    QF_DTYPE_BF16,
    QF_DTYPE_FP8_E4M3,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_DTYPE_INT8,
    QF_DTYPE_INT32,
    QF_DTYPE_UINT8,
    QF_ERR_AUTH,
    QF_ERR_BUSY,
    QF_ERR_INVALID_ARG,
    QF_ERR_UNSUPPORTED,
    QF_MAX_STEP_REF_AREA,
    QF_MAX_STEP_REFS,
    QF_OK,
    QF_VAE_ENC_FLAG_RETURN_MOMENTS,
    QF_VAE_ENC_FLAGS_KNOWN_MASK,
    QF_VAE_LAYOUT_BTHWC,
    QFAuthConfig,
    QFDeviceCaps,
    QFSessionBeginParams,
    QFStepAvParams,
    QFStepParams,
    QFStepRefsParams,
    QFVaeEncodeParams,
    QFVramEstimate,
    QFXfmCreateParams,
)
from quantfunc.native.handle import (  # noqa: E402
    CFG_CONTEXT_PAIR_SUBKEY_ALLOWLIST,
    CREATE_CONFIG_ALLOWLIST,
    FLUX2_REF_LATENTS_METHODS,
    FLUX3_REF_LATENTS_METHODS,
    FORBIDDEN_CREATE_KEYS,
    MAX_API_JSON_DEPTH,
    MAX_CFG_CONTEXT_PAIRS,
    MAX_CREATE_JSON_BYTES,
    MAX_SESSION_JSON_BYTES,
    MIN_ENGINE_VERSION_FOR_V030_FEATURES,
    QWEN_IMAGE_REF_LATENTS_METHODS,
    REJECTED_LEGACY_OPTION_KEYS,
    SESSION_OPTIONS_ALLOWLIST,
    SPARSE_SUBKEY_ALLOWLIST,
    V030_SESSION_KEYS,
    VALID_KEEP_HOST_BACKUP_POLICIES,
    VALID_PEER_POLICIES,
    WAN_ROPE_OPTION_SUBKEYS,
)

_DTYPE_ITEMSIZE: dict[int, int] = {
    QF_DTYPE_FP32: 4,
    QF_DTYPE_FP16: 2,
    QF_DTYPE_BF16: 2,
    QF_DTYPE_INT8: 1,
    QF_DTYPE_INT32: 4,
    QF_DTYPE_FP8_E4M3: 1,
    QF_DTYPE_UINT8: 1,
}

_TRACK2_MODEL_ARCHES = frozenset({"minimax_h3_image", "moss_image"})
_VALID_MODEL_ARCHES = frozenset(
    {
        "auto",
        "krea2",
        "qwenimage21",
        "ltx25",
        "minimax_h3",
        "minimax_h3_image",
        "moss_image",
        "flux2",
        "flux3",
        "qwen_image",
        "wan",
        "scail2",
        "ideogram46",
        "zimage",
        "fibo2",
        "pssr",
        "pssr_base",
        "seedvr2",
        "relayvsr",
        "flashvsr",
        "kandinsky_imagesr",
        "kandinsky_vsr",
    }
)
_IMAGE_ONLY_MODEL_ARCHES = frozenset(
    {
        "krea2",
        "qwenimage21",
        "minimax_h3_image",
        "moss_image",
        "flux2",
        "flux3",
        "qwen_image",
        "ideogram46",
        "zimage",
        "fibo2",
        "kandinsky_imagesr",
    }
)
_AUDIO_REJECTED_MODEL_ARCHES = frozenset(
    {
        "minimax_h3_image",
        "moss_image",
        "flux2",
        "flux3",
        "qwen_image",
        "wan",
        "scail2",
        "ideogram46",
        "zimage",
        "fibo2",
    }
)
_VALID_OFFLOAD_MODES = frozenset({"auto", "resident", "block_offload"})
_VALID_ATTN_BACKENDS = frozenset({"auto", "int8", "int4_pv8", "i4xi8", "int4", "fp16"})

_TRACK2_IMAGE_SESSION_KEYS = frozenset(
    {"sample_sigmas", "rope_options", "ref_latents_method", "context_attention_biases"}
)
_COND_SELECT_SESSION_KEYS = frozenset(
    {"text_keep_plan", "step_ref_keep_masks", "cond_select_schedule"}
)
_VALID_LORA_SCOPES = frozenset({"auto", "all", "ref_only", "ref_visual_only", "ref_audio_only"})
_COND_SELECT_ARCHES = frozenset(
    {
        "minimax_h3",
        "minimax_h3_image",
        "ltx25",
        "qwenimage21",
        "moss_image",
        "flux2",
        "flux3",
        "qwen_image",
        "ideogram46",
        "zimage",
        "fibo2",
    }
)
_MAX_SAMPLE_SIGMAS_LEN = 1024
_ROPE_OPTIONS_SUBKEYS = frozenset({"scale_x", "scale_y", "shift_t", "shift_y", "shift_x"})
_ROPE_SCALE_MIN_F32 = struct.unpack("<f", struct.pack("<f", 1e-3))[0]
_ROPE_SCALE_MAX_F32 = struct.unpack("<f", struct.pack("<f", 1e3))[0]
_REF_LATENTS_METHODS = frozenset(
    {"index_timestep_zero_isolated", "index_timestep_zero_text_start", "index_timestep_zero", "index"}
)
_MAX_CONTEXT_BIAS_ENTRIES = 16
_MAX_CONTEXT_BIAS_LEN = 4096
_CONTEXT_BIAS_KEYS = frozenset({"cfg_context_key", "bias"})
_QF_UINT64_MAX = (1 << 64) - 1
_MOSS_LATENT_CHANNELS = 128
_MOSS_ALLOWED_IN_CHANNELS = frozenset({128, 256, 384, 512})
_H3_IMAGE_LATENT_CHANNELS = 24
_WAN_I2V_IN_CHANNELS = 36
_WAN_OUT_CHANNELS = 16
_PSSR_IN_CHANNELS = 32
_STEP_REFS_SUPPORTED_ARCHES = frozenset(
    {
        "ltx25",
        "qwenimage21",
        "moss_image",
        "flux2",
        "flux3",
        "qwen_image",
        "ideogram46",
        "zimage",
        "fibo2",
    }
)
_SLOTLESS_STEP_REFS_ARCHES = frozenset(
    {
        "moss_image",
        "flux2",
        "flux3",
        "qwen_image",
        "ideogram46",
        "zimage",
        "fibo2",
    }
)


def _deref(arg: Any) -> Any:
    """Unwrap ctypes.byref / ctypes.pointer arguments transparently."""
    if arg is None:
        return None
    if isinstance(arg, ctypes._Pointer):
        return arg.contents
    if hasattr(arg, "_obj"):
        return arg._obj
    return arg


def _ptr_int(val: Any) -> int:
    if val is None:
        return 0
    if isinstance(val, ctypes.c_void_p):
        return int(val.value or 0)
    return int(val)


def _decode_cstr(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", "replace")
    return str(val)


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {val!r} is forbidden")


def _to_f32_finite(val: Any) -> float | None:
    """Convert int/float (excluding bool) to IEEE-754 float32, returning None on overflow/non-finite."""
    if isinstance(val, bool) or not isinstance(val, int | float):
        return None
    try:
        d = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(d):
        return None
    try:
        packed = struct.pack("<f", d)
    except OverflowError:
        return None
    f32 = struct.unpack("<f", packed)[0]
    return f32 if math.isfinite(f32) else None


def _output_dims_for_step(model_arch: str, dims: list[int]) -> list[int]:
    """Compute velocity_out tensor shape from validated latent_in dims for the active model_arch."""
    if model_arch == "moss_image":
        return [dims[0], _MOSS_LATENT_CHANNELS, dims[2], dims[3]]
    if model_arch == "wan" and len(dims) == 5 and dims[1] == _WAN_I2V_IN_CHANNELS:
        return [dims[0], _WAN_OUT_CHANNELS, dims[2], dims[3], dims[4]]
    if model_arch in ("pssr", "pssr_base") and len(dims) == 5 and dims[1] == _PSSR_IN_CHANNELS:
        return [dims[0], _WAN_OUT_CHANNELS, dims[2], dims[3], dims[4]]
    return dims


def _json_depth(obj: Any, depth: int = 0) -> int:
    if depth > MAX_API_JSON_DEPTH:
        return depth
    if isinstance(obj, dict):
        if not obj:
            return depth + 1
        return max(_json_depth(v, depth + 1) for v in obj.values())
    if isinstance(obj, list):
        if not obj:
            return depth + 1
        return max(_json_depth(v, depth + 1) for v in obj)
    return depth


def _contains_forbidden_create_key(obj: Any) -> str | None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_CREATE_KEYS:
                return k
            hit = _contains_forbidden_create_key(v)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for item in obj:
            hit = _contains_forbidden_create_key(item)
            if hit is not None:
                return hit
    return None


def _parse_dims(dims_arr: Any, max_n: int) -> list[int] | None:
    out: list[int] = []
    seen_zero = False
    for i in range(max_n):
        d = int(dims_arr[i])
        if d < 0:
            return None
        if d == 0:
            seen_zero = True
        else:
            if seen_zero:
                return None
            out.append(d)
    return out if out else None


def _bf16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u16 << 16))[0]


def _f32_to_bf16(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return (bits >> 16) & 0xFFFF


def _echo_cpu_buffer(src_ptr: int, dst_ptr: int, numel: int, dtype: int, scale: float) -> None:
    """Deterministically copy CPU tensor bytes from src_ptr to dst_ptr, applying scale."""
    itemsize = _DTYPE_ITEMSIZE.get(dtype, 2)
    nbytes = numel * itemsize
    if nbytes <= 0 or src_ptr == 0 or dst_ptr == 0:
        return
    if scale == 1.0:
        ctypes.memmove(dst_ptr, src_ptr, nbytes)
        return
    raw = ctypes.string_at(src_ptr, nbytes)
    if dtype == QF_DTYPE_FP32:
        vals = struct.unpack(f"<{numel}f", raw)
        out = struct.pack(f"<{numel}f", *(v * scale for v in vals))
    elif dtype == QF_DTYPE_FP16:
        vals = struct.unpack(f"<{numel}e", raw)
        out = struct.pack(f"<{numel}e", *(v * scale for v in vals))
    elif dtype == QF_DTYPE_BF16:
        u16s = struct.unpack(f"<{numel}H", raw)
        out = struct.pack(f"<{numel}H", *(_f32_to_bf16(_bf16_to_f32(u) * scale) for u in u16s))
    else:
        out = raw
    ctypes.memmove(dst_ptr, out, len(out))


class _FakeSym:
    """Callable wrapper supporting ctypes ``restype`` / ``argtypes`` attribute assignment."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.restype: Any = None
        self.argtypes: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)


class FakeQFLib:
    """Complete pure-CPU simulator of the frozen 25-symbol QuantFunc PC Engine C-API."""

    def __init__(
        self,
        *,
        busy_once: bool = False,
        fail_status: int | None = None,
        fail_session_end_status: int | None = None,
        echo_scale: float = 1.0,
        initial_resident_bytes: int = 8 * (1 << 30),
        estimate_resident_bytes: int = 8 * (1 << 30),
        estimate_min_offload_bytes: int = 2 * (1 << 30),
        estimate_working_floor_bytes: int = 512 * (1 << 20),
        estimate_recommended_offload_mode: int = 0,
        legacy_v0024: bool = False,
        engine_version: tuple[int, int, int] | None = None,
        include_vae_encode: bool = True,
    ) -> None:
        self.busy_once: bool = bool(busy_once)
        self.fail_status: int | None = fail_status
        self.fail_session_end_status: int | None = fail_session_end_status
        self.echo_scale: float = float(echo_scale)
        self.initial_resident_bytes: int = int(initial_resident_bytes)
        self.estimate_resident_bytes: int = int(estimate_resident_bytes)
        self.estimate_min_offload_bytes: int = int(estimate_min_offload_bytes)
        self.estimate_working_floor_bytes: int = int(estimate_working_floor_bytes)
        self.estimate_recommended_offload_mode: int = int(estimate_recommended_offload_mode)
        self.legacy_v0024: bool = bool(legacy_v0024)
        self._qf_engine_version: tuple[int, int, int] | None = (
            (int(engine_version[0]), int(engine_version[1]), int(engine_version[2]))
            if engine_version is not None
            else None
        )

        self.resident_bytes: int = 0
        self.log_level: int = 3
        self.log_stderr: int = 0
        self._last_error: bytes = b""
        self._next_xfm_id: int = 0x1000
        self._next_session_id: int = 0x2000
        self._live_xfms: dict[int, dict[str, Any]] = {}
        self._active_sessions: dict[int, dict[str, Any]] = {}
        self._xfm_to_session: dict[int, int] = {}

        # Recorded audit trails for tests
        self.auth_configs: list[dict[str, Any]] = []
        self.api_keys: list[tuple[int, str]] = []
        self.created_configs: list[dict[str, Any]] = []
        self.sessions: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.loras_history: list[list[dict[str, Any]]] = []
        self.unloads: list[int] = []
        self.destroyed: list[int] = []
        self.vae_encode_calls: list[dict[str, Any]] = []

        # Expose all 25 core symbols + optional v0.0.27 qf_vae_encode* stubs
        self.qf_version = _FakeSym(self._qf_version)
        self.qf_last_error = _FakeSym(self._qf_last_error)
        self.qf_set_log_level = _FakeSym(self._qf_set_log_level)
        self.qf_get_log_level = _FakeSym(self._qf_get_log_level)
        self.qf_set_log_stderr = _FakeSym(self._qf_set_log_stderr)
        self.qf_auth_configure = _FakeSym(self._qf_auth_configure)
        self.qf_auth_set_api_key = _FakeSym(self._qf_auth_set_api_key)
        self.qf_device_query_caps = _FakeSym(self._qf_device_query_caps)
        self.qf_xfm_estimate_vram = _FakeSym(self._qf_xfm_estimate_vram)
        self.qf_default_xfm_create_params = _FakeSym(self._qf_default_xfm_create_params)
        self.qf_xfm_create = _FakeSym(self._qf_xfm_create)
        self.qf_xfm_destroy = _FakeSym(self._qf_xfm_destroy)
        self.qf_xfm_set_loras = _FakeSym(self._qf_xfm_set_loras)
        self.qf_xfm_unload_vram = _FakeSym(self._qf_xfm_unload_vram)
        self.qf_xfm_resident_vram_bytes = _FakeSym(self._qf_xfm_resident_vram_bytes)
        self.qf_xfm_vram_need_bytes = _FakeSym(self._qf_xfm_vram_need_bytes)
        self.qf_default_session_begin_params = _FakeSym(self._qf_default_session_begin_params)
        self.qf_default_step_params = _FakeSym(self._qf_default_step_params)
        self.qf_default_step_av_params = _FakeSym(self._qf_default_step_av_params)
        self.qf_default_step_refs_params = _FakeSym(self._qf_default_step_refs_params)
        self.qf_xfm_session_begin = _FakeSym(self._qf_xfm_session_begin)
        self.qf_xfm_step = _FakeSym(self._qf_xfm_step)
        self.qf_xfm_step_av = _FakeSym(self._qf_xfm_step_av)
        self.qf_xfm_step_refs = _FakeSym(self._qf_xfm_step_refs)
        self.qf_xfm_session_end = _FakeSym(self._qf_xfm_session_end)
        if include_vae_encode:
            self.qf_default_vae_encode_params = _FakeSym(self._qf_default_vae_encode_params)
            self.qf_vae_has_encoder = _FakeSym(self._qf_vae_has_encoder)
            self.qf_vae_query_encode_output_shape = _FakeSym(self._qf_vae_query_encode_output_shape)
            self.qf_vae_encode = _FakeSym(self._qf_vae_encode)

    def _qf_default_vae_encode_params(self) -> QFVaeEncodeParams:
        return QFVaeEncodeParams(struct_size=ctypes.sizeof(QFVaeEncodeParams))

    def _qf_vae_has_encoder(self, vae: Any, out_has_ptr: Any) -> int:
        out_has = _deref(out_has_ptr)
        if _ptr_int(vae) == 0 or out_has is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_vae_has_encoder: invalid arguments")
        out_has.value = 1
        return self._ok()

    def _qf_vae_query_encode_output_shape(
        self,
        vae: Any,
        params_ptr: Any,
        out_dims: Any,
        out_bytes_ptr: Any,
    ) -> int:
        params = _deref(params_ptr)
        if _ptr_int(vae) == 0 or params is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_vae_query_encode_output_shape: invalid arguments")
        if int(params.struct_size) != ctypes.sizeof(QFVaeEncodeParams):
            return self._fail(QF_ERR_INVALID_ARG, "qf_vae_query_encode_output_shape: struct_size mismatch")
        if int(params.flags) & ~QF_VAE_ENC_FLAGS_KNOWN_MASK:
            return self._fail(QF_ERR_INVALID_ARG, "qf_vae_query_encode_output_shape: unknown flags")
        raw_dims = [int(params.dims[i]) for i in range(5)]
        if int(params.in_layout) == QF_VAE_LAYOUT_BTHWC:
            b, t, h, w, c = raw_dims
        else:
            b, c, t, h, w = raw_dims
        if b <= 0 or c <= 0 or t <= 0 or h <= 0 or w <= 0:
            return self._fail(QF_ERR_INVALID_ARG, "qf_vae_query_encode_output_shape: non-positive dims")
        out_c = 32 if (int(params.flags) & QF_VAE_ENC_FLAG_RETURN_MOMENTS) else 16
        od = [b, out_c, max(1, (t - 1) // 4 + 1), max(1, h // 8), max(1, w // 8)]
        if out_dims is not None:
            for i, v in enumerate(od):
                out_dims[i] = v
        out_bytes = _deref(out_bytes_ptr)
        if out_bytes is not None:
            elem_size = _DTYPE_ITEMSIZE.get(int(params.out_dtype), 2)
            out_bytes.value = math.prod(od) * elem_size
        return self._ok()

    def _qf_vae_encode(self, vae: Any, params_ptr: Any) -> int:
        params = _deref(params_ptr)
        if _ptr_int(vae) == 0 or params is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_vae_encode: invalid arguments")
        if int(params.struct_size) != ctypes.sizeof(QFVaeEncodeParams):
            return self._fail(QF_ERR_INVALID_ARG, "qf_vae_encode: struct_size mismatch")
        if int(params.flags) & ~QF_VAE_ENC_FLAGS_KNOWN_MASK:
            return self._fail(QF_ERR_INVALID_ARG, "qf_vae_encode: unknown flags")
        self.vae_encode_calls.append(
            {
                "vae": _ptr_int(vae),
                "dims": [int(params.dims[i]) for i in range(5)],
                "pixels_dtype": int(params.pixels_dtype),
                "out_dtype": int(params.out_dtype),
                "in_layout": int(params.in_layout),
                "color_space": int(params.color_space),
                "flags": int(params.flags),
                "tile_h": int(params.tile_h),
                "tile_w": int(params.tile_w),
                "tile_overlap": int(params.tile_overlap),
            }
        )
        return self._ok()

    def _fail(self, code: int, msg: str) -> int:
        self._last_error = msg.encode("utf-8", "replace")
        return code

    def _ok(self) -> int:
        self._last_error = b""
        return QF_OK

    # ── 1..5: Version & Diagnostics ──

    def _qf_version(self) -> bytes:
        if self._qf_engine_version is not None:
            return ".".join(str(x) for x in self._qf_engine_version).encode("ascii")
        return b"0.0.28"

    def _qf_last_error(self) -> bytes:
        return self._last_error

    def _qf_set_log_level(self, level: int) -> None:
        self.log_level = int(level)

    def _qf_get_log_level(self) -> int:
        return self.log_level

    def _qf_set_log_stderr(self, level: int) -> None:
        self.log_stderr = int(level)

    # ── 6..7: Auth ──

    def _qf_auth_configure(self, cfg_ptr: Any) -> int:
        cfg = _deref(cfg_ptr)
        if cfg is None:
            self.auth_configs.append({"default": True})
            return self._ok()
        if int(cfg.struct_size) != ctypes.sizeof(QFAuthConfig):
            return self._fail(QF_ERR_INVALID_ARG, "qf_auth_configure: struct_size mismatch")
        if int(cfg.device_id) < 0:
            return self._fail(QF_ERR_INVALID_ARG, "qf_auth_configure: negative device_id")
        self.auth_configs.append(
            {
                "server_url": _decode_cstr(cfg.server_url),
                "api_key": _decode_cstr(cfg.api_key),
                "cache_dir": _decode_cstr(cfg.cache_dir),
                "device_id": int(cfg.device_id),
                "plugin_promo_code": _decode_cstr(cfg.plugin_promo_code),
                "fallback_endpoints": _decode_cstr(cfg.fallback_endpoints),
            }
        )
        return self._ok()

    def _qf_auth_set_api_key(self, xfm: Any, api_key: Any) -> int:
        key_str = _decode_cstr(api_key)
        if not key_str:
            return self._fail(QF_ERR_INVALID_ARG, "qf_auth_set_api_key: empty api_key")
        xfm_id = _ptr_int(xfm)
        if xfm_id != 0 and xfm_id not in self._live_xfms:
            return self._fail(QF_ERR_INVALID_ARG, "qf_auth_set_api_key: invalid or destroyed handle")
        self.api_keys.append((xfm_id, key_str))
        return self._ok()

    # ── 8..9: Device & VRAM Probe ──

    def _qf_device_query_caps(self, device_id: int, out_ptr: Any) -> int:
        out = _deref(out_ptr)
        if int(device_id) < 0 or out is None or int(out.struct_size) != ctypes.sizeof(QFDeviceCaps):
            return self._fail(QF_ERR_INVALID_ARG, "qf_device_query_caps: invalid arguments or struct_size")
        out.backend_type = 0
        out.device_id = int(device_id)
        out.arch_code = 89
        out.compute_unit_count = 142
        out.total_vram_bytes = 48 * (1 << 30)
        out.free_vram_bytes = 44 * (1 << 30)
        out.attn_caps_mask = QF_ATTN_CAP_FP16 | QF_ATTN_CAP_INT8 | QF_ATTN_CAP_INT4
        out.backend_feature_flags = 1
        out.device_name = b"Fake-GPU-SM89"
        out.uuid_hex = b"0" * 64
        out.plugin_path = b"/fake/libquantfunc_kernels.so"
        return self._ok()

    def _validate_create_json(self, raw_json: Any) -> tuple[dict[str, Any] | None, int, str]:
        if raw_json is None or raw_json == b"" or raw_json == "":
            return {}, QF_OK, ""
        raw_bytes = raw_json if isinstance(raw_json, bytes) else str(raw_json).encode("utf-8")
        if len(raw_bytes) > MAX_CREATE_JSON_BYTES:
            return None, QF_ERR_INVALID_ARG, "config_json exceeds 256 KiB limit"
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
        except Exception as exc:  # noqa: BLE001
            return None, QF_ERR_INVALID_ARG, f"config_json parse error: {exc}"
        if not isinstance(parsed, dict):
            return None, QF_ERR_INVALID_ARG, "config_json must be a JSON object"
        if _json_depth(parsed) > MAX_API_JSON_DEPTH:
            return None, QF_ERR_INVALID_ARG, "config_json exceeds max depth 16"
        bad = _contains_forbidden_create_key(parsed)
        if bad is not None:
            return None, QF_ERR_INVALID_ARG, f"forbidden key in config_json: {bad}"
        for k, v in parsed.items():
            if k not in CREATE_CONFIG_ALLOWLIST:
                return None, QF_ERR_INVALID_ARG, f"disallowed config_json key: {k}"
            if k == "model_arch":
                if v not in _VALID_MODEL_ARCHES:
                    return None, QF_ERR_INVALID_ARG, f"unsupported config_json.model_arch: {v}"
                if self.legacy_v0024 and v in _TRACK2_MODEL_ARCHES:
                    return (
                        None,
                        QF_ERR_UNSUPPORTED,
                        f"unsupported config_json.model_arch on v0.0.24 engine: {v}",
                    )
            if k == "offload_mode" and v not in _VALID_OFFLOAD_MODES:
                return None, QF_ERR_INVALID_ARG, f"invalid config_json.offload_mode: {v}"
            if k == "attention_backend" and v not in _VALID_ATTN_BACKENDS:
                return None, QF_ERR_INVALID_ARG, f"invalid config_json.attention_backend: {v}"
            if k == "vram_budget_mb" and (isinstance(v, bool) or not isinstance(v, int) or v < 0 or v > (1 << 44) - 1):
                return None, QF_ERR_INVALID_ARG, "invalid config_json.vram_budget_mb"
            if k == "keep_host_backup" and (not isinstance(v, str) or v not in VALID_KEEP_HOST_BACKUP_POLICIES):
                return None, QF_ERR_INVALID_ARG, f"invalid config_json.keep_host_backup: {v!r}"
        return parsed, QF_OK, ""

    def _qf_xfm_estimate_vram(self, params_ptr: Any, out_ptr: Any) -> int:
        params = _deref(params_ptr)
        out = _deref(out_ptr)
        if (
            params is None
            or int(params.struct_size) != ctypes.sizeof(QFXfmCreateParams)
            or out is None
            or int(out.struct_size) != ctypes.sizeof(QFVramEstimate)
            or not _decode_cstr(params.weights_path)
            or int(params.device_id) < 0
        ):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_estimate_vram: invalid arguments")
        parsed, st, err = self._validate_create_json(params.config_json)
        if st != QF_OK or parsed is None:
            return self._fail(st, err)
        out.resident_weight_bytes = self.estimate_resident_bytes
        out.min_offload_bytes = self.estimate_min_offload_bytes
        out.working_set_floor_bytes = self.estimate_working_floor_bytes
        out.recommended_offload_mode = self.estimate_recommended_offload_mode
        out.reserved = 0
        return self._ok()

    # ── 10..12: Transformer Lifecycle ──

    def _qf_default_xfm_create_params(self) -> QFXfmCreateParams:
        return QFXfmCreateParams(struct_size=ctypes.sizeof(QFXfmCreateParams))

    def _qf_xfm_create(self, params_ptr: Any, out_xfm_ptr: Any) -> int:
        if self.fail_status is not None:
            code = self.fail_status
            if code == QF_ERR_AUTH:
                return self._fail(code, "injected auth failure")
            return self._fail(code, f"injected create failure status={code}")
        params = _deref(params_ptr)
        out_xfm = _deref(out_xfm_ptr)
        if (
            params is None
            or int(params.struct_size) != ctypes.sizeof(QFXfmCreateParams)
            or out_xfm is None
            or not _decode_cstr(params.weights_path)
            or int(params.device_id) < 0
        ):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_create: invalid arguments")
        parsed, st, err = self._validate_create_json(params.config_json)
        if st != QF_OK or parsed is None:
            return self._fail(st, err)

        self._next_xfm_id += 1
        hid = self._next_xfm_id
        rec = {
            "handle_id": hid,
            "weights_path": _decode_cstr(params.weights_path),
            "device_id": int(params.device_id),
            "config": dict(parsed),
            "model_arch": str(parsed.get("model_arch", "auto")),
        }
        self._live_xfms[hid] = rec
        self.created_configs.append(rec)
        self.resident_bytes = self.initial_resident_bytes
        out_xfm.value = hid
        return self._ok()

    def _qf_xfm_destroy(self, xfm: Any) -> None:
        hid = _ptr_int(xfm)
        if hid in self._live_xfms:
            sid = self._xfm_to_session.pop(hid, None)
            if sid is not None:
                self._active_sessions.pop(sid, None)
            del self._live_xfms[hid]
            self.destroyed.append(hid)
            if not self._live_xfms:
                self.resident_bytes = 0

    # ── 13..16: LoRA & VRAM Management ──

    def _qf_xfm_set_loras(self, xfm: Any, loras_json: Any) -> int:
        hid = _ptr_int(xfm)
        if hid not in self._live_xfms:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_set_loras: invalid handle")
        raw = _decode_cstr(loras_json)
        try:
            parsed = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            return self._fail(QF_ERR_INVALID_ARG, f"qf_xfm_set_loras: invalid json: {exc}")
        if not isinstance(parsed, list):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_set_loras: expected JSON array")
        xfm_arch = str(self._live_xfms[hid].get("model_arch", "auto"))
        for item in parsed:
            if not isinstance(item, dict):
                return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_set_loras: entry must be object")
            if "scope" in item:
                sc = item["scope"]
                if not isinstance(sc, str) or sc not in _VALID_LORA_SCOPES:
                    return self._fail(QF_ERR_INVALID_ARG, f"qf_xfm_set_loras: invalid scope {sc!r}")
                if sc == "ref_audio_only" and xfm_arch not in ("minimax_h3", "auto"):
                    return self._fail(
                        QF_ERR_INVALID_ARG,
                        f"UL_SCOPE_NOAUDREF: ref_audio_only refused on {xfm_arch}",
                    )
        self.loras_history.append(parsed)
        return self._ok()

    def _qf_xfm_unload_vram(self, xfm: Any, bytes_requested: int, out_freed_ptr: Any) -> int:
        hid = _ptr_int(xfm)
        out_freed = _deref(out_freed_ptr)
        if hid not in self._live_xfms or out_freed is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_unload_vram: invalid arguments")
        req = int(bytes_requested)
        freed = min(self.resident_bytes, req)
        self.resident_bytes -= freed
        out_freed.value = freed
        self.unloads.append(req)
        return self._ok()

    def _qf_xfm_resident_vram_bytes(self, xfm: Any, out_bytes_ptr: Any) -> int:
        hid = _ptr_int(xfm)
        out_bytes = _deref(out_bytes_ptr)
        if hid not in self._live_xfms or out_bytes is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_resident_vram_bytes: invalid arguments")
        out_bytes.value = self.resident_bytes
        return self._ok()

    def _qf_xfm_vram_need_bytes(self, xfm: Any, latent_dims: Any, ndims: int, out_bytes_ptr: Any) -> int:
        hid = _ptr_int(xfm)
        out_bytes = _deref(out_bytes_ptr)
        if hid not in self._live_xfms or out_bytes is None or int(ndims) <= 0:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_vram_need_bytes: invalid arguments")
        prod = 1
        for i in range(int(ndims)):
            d = int(latent_dims[i])
            if d <= 0:
                return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_vram_need_bytes: non-positive dim")
            prod *= d
        out_bytes.value = prod * 16 + (64 * 1024 * 1024)
        return self._ok()

    # ── 17..20: Session Parameter Factories ──

    def _qf_default_session_begin_params(self) -> QFSessionBeginParams:
        return QFSessionBeginParams(struct_size=ctypes.sizeof(QFSessionBeginParams))

    def _qf_default_step_params(self) -> QFStepParams:
        return QFStepParams(struct_size=ctypes.sizeof(QFStepParams))

    def _qf_default_step_av_params(self) -> QFStepAvParams:
        p = QFStepAvParams(struct_size=ctypes.sizeof(QFStepAvParams))
        p.base.struct_size = ctypes.sizeof(QFStepParams)
        p.audio_scale = 1.0
        return p

    def _qf_default_step_refs_params(self) -> QFStepRefsParams:
        p = QFStepRefsParams(struct_size=ctypes.sizeof(QFStepRefsParams))
        p.base.struct_size = ctypes.sizeof(QFStepParams)
        return p

    # ── 21..25: Session & Denoise Steps ──

    def _effective_engine_version(self) -> tuple[int, int, int]:
        return self._qf_engine_version if self._qf_engine_version is not None else (0, 0, 28)

    def _is_v030_enabled(self) -> bool:
        return (not self.legacy_v0024) and self._effective_engine_version() >= MIN_ENGINE_VERSION_FOR_V030_FEATURES

    def _is_session_distributed(self, sess_rec: dict[str, Any]) -> bool:
        if self.legacy_v0024:
            return False
        xfm_rec = self._live_xfms.get(sess_rec["xfm"])
        par = (xfm_rec or {}).get("config", {}).get("parallel")
        return isinstance(par, dict) and len(par.get("devices") or []) >= 2

    def _is_session_cfg_parallel(self, sess_rec: dict[str, Any]) -> bool:
        return self._is_v030_enabled() and self._is_session_distributed(sess_rec)

    def _session_arch(self, sess_rec: dict[str, Any]) -> str:
        xfm_rec = self._live_xfms.get(sess_rec["xfm"])
        return str(xfm_rec["model_arch"]) if xfm_rec is not None else "auto"

    def _validate_session_json(
        self,
        raw_json: Any,
        model_arch: str,
    ) -> tuple[dict[str, Any] | None, int, str]:
        if raw_json is None or raw_json == b"" or raw_json == "":
            return {}, QF_OK, ""
        raw_bytes = raw_json if isinstance(raw_json, bytes) else str(raw_json).encode("utf-8")
        if len(raw_bytes) > MAX_SESSION_JSON_BYTES:
            return None, QF_ERR_INVALID_ARG, "options_json exceeds 1 MiB limit"
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
        except Exception as exc:  # noqa: BLE001
            return None, QF_ERR_INVALID_ARG, f"options_json parse error: {exc}"
        if not isinstance(parsed, dict):
            return None, QF_ERR_INVALID_ARG, "options_json must be a JSON object"
        if _json_depth(parsed) > MAX_API_JSON_DEPTH:
            return None, QF_ERR_INVALID_ARG, "options_json exceeds max depth 16"
        if self.legacy_v0024:
            allowed_keys = (
                SESSION_OPTIONS_ALLOWLIST
                - _TRACK2_IMAGE_SESSION_KEYS
                - _COND_SELECT_SESSION_KEYS
                - V030_SESSION_KEYS
            )
        elif not self._is_v030_enabled():
            allowed_keys = (
                SESSION_OPTIONS_ALLOWLIST | _TRACK2_IMAGE_SESSION_KEYS | _COND_SELECT_SESSION_KEYS
            ) - V030_SESSION_KEYS
        else:
            allowed_keys = (
                SESSION_OPTIONS_ALLOWLIST
                | _TRACK2_IMAGE_SESSION_KEYS
                | _COND_SELECT_SESSION_KEYS
                | V030_SESSION_KEYS
            )
        for k, v in parsed.items():
            if k in REJECTED_LEGACY_OPTION_KEYS:
                return None, QF_ERR_INVALID_ARG, f"removed legacy option key: {k}"
            if k not in allowed_keys:
                return None, QF_ERR_INVALID_ARG, f"unknown options_json key: {k}"
            if k == "audio_dims" and model_arch in _IMAGE_ONLY_MODEL_ARCHES:
                return None, QF_ERR_INVALID_ARG, f"audio_dims refused on image-only model: {model_arch}"
            if k == "sparse" and v is not None:
                if not isinstance(v, dict):
                    return None, QF_ERR_INVALID_ARG, "options_json.sparse must be object or null"
                for sk in v:
                    if sk not in SPARSE_SUBKEY_ALLOWLIST:
                        return None, QF_ERR_INVALID_ARG, f"unknown sparse key: {sk}"
            if k in ("av_sigma_shift_video", "av_sigma_shift_audio"):
                vf = _to_f32_finite(v)
                if vf is None or vf < 0.0:
                    return None, QF_ERR_INVALID_ARG, f"invalid {k}"
            if k in ("audio_ref_step_gating", "audio_cond_noise_aug", "audio_frame_t_scales") and (
                model_arch in _AUDIO_REJECTED_MODEL_ARCHES
            ):
                return None, QF_ERR_INVALID_ARG, f"{k} refused on {model_arch}"
            if k == "audio_ref_step_gating" and not isinstance(v, bool):
                return None, QF_ERR_INVALID_ARG, "audio_ref_step_gating must be boolean"
            if k == "audio_cond_noise_aug":
                if isinstance(v, bool) or not isinstance(v, int | float):
                    return None, QF_ERR_INVALID_ARG, f"invalid audio_cond_noise_aug: {v!r}"
                try:
                    vf = float(v)
                except (TypeError, ValueError, OverflowError):
                    return None, QF_ERR_INVALID_ARG, f"invalid audio_cond_noise_aug: {v!r}"
                if not math.isfinite(vf) or not (0.0 <= vf <= 1.0):
                    return None, QF_ERR_INVALID_ARG, f"invalid audio_cond_noise_aug: {v!r}"
            if k == "av_conds":
                if model_arch == "moss_image":
                    return None, QF_ERR_INVALID_ARG, "av_conds refused on moss_image"
                if not isinstance(v, list):
                    return None, QF_ERR_INVALID_ARG, "av_conds must be an array"
                if model_arch == "minimax_h3_image":
                    for item in v:
                        if not isinstance(item, dict) or item.get("kind") != "image":
                            return None, QF_ERR_INVALID_ARG, "minimax_h3_image av_conds only allows kind=='image'"
                        if any(
                            ak in item
                            for ak in (
                                "audio_latent_ptr",
                                "audio_latent_dims",
                                "audio_latent_dtype",
                                "audio_keep_mask_b64",
                            )
                        ):
                            return None, QF_ERR_INVALID_ARG, "minimax_h3_image av_conds refuses audio fields"
                for item in v:
                    if not isinstance(item, dict):
                        continue
                    if "keep_mask_b64" in item and item.get("kind") == "audio":
                        return None, QF_ERR_INVALID_ARG, "av_conds audio entry cannot have keep_mask_b64"
                    if "audio_keep_mask_b64" in item:
                        if model_arch not in ("minimax_h3", "ltx25", "auto"):
                            return (
                                None,
                                QF_ERR_INVALID_ARG,
                                f"CA_AVC_AKM_ARCH: audio_keep_mask_b64 refused on {model_arch}",
                            )
                        if model_arch == "ltx25":
                            if item.get("kind") != "audio":
                                return (
                                    None,
                                    QF_ERR_INVALID_ARG,
                                    f"CA_AVC_AKM_KIND: audio_keep_mask_b64 invalid for ltx25 kind={item.get('kind')!r}",
                                )
                        elif item.get("kind") not in ("audio", "video_audio"):
                            return (
                                None,
                                QF_ERR_INVALID_ARG,
                                f"CA_AVC_AKM_KIND: audio_keep_mask_b64 invalid for kind={item.get('kind')!r}",
                            )
                        adims = item.get("audio_latent_dims")
                        if model_arch == "ltx25":
                            dims_ok = (
                                "audio_latent_ptr" in item
                                and isinstance(adims, list)
                                and (
                                    (len(adims) == 3 and adims[0] == 1 and adims[2] == 128)
                                    or (len(adims) == 4 and adims[0] == 1 and adims[1] == 8 and adims[3] == 16)
                                )
                            )
                            if not dims_ok:
                                return (
                                    None,
                                    QF_ERR_INVALID_ARG,
                                    "CA_AVC_AKM_LAT: ltx25 audio_keep_mask_b64 requires 3D [1,R,128] or 4D [1,8,R,16] audio_latent_ptr/dims",
                                )
                        elif model_arch == "auto":
                            dims_ok = (
                                "audio_latent_ptr" in item
                                and isinstance(adims, list)
                                and len(adims) in (3, 4)
                            )
                            if not dims_ok:
                                return (
                                    None,
                                    QF_ERR_INVALID_ARG,
                                    "CA_AVC_AKM_LAT: audio_keep_mask_b64 requires 3D/4D audio_latent_ptr/dims",
                                )
                        elif (
                            "audio_latent_ptr" not in item
                            or not isinstance(adims, list)
                            or len(adims) != 4
                        ):
                            return (
                                None,
                                QF_ERR_INVALID_ARG,
                                "CA_AVC_AKM_LAT: audio_keep_mask_b64 requires 4D audio_latent_ptr/dims",
                            )
            if k == "text_keep_plan":
                if model_arch not in ("minimax_h3", "minimax_h3_image"):
                    return None, QF_ERR_INVALID_ARG, f"text_keep_plan refused on {model_arch}"
            if k == "step_ref_keep_masks":
                if model_arch not in _STEP_REFS_SUPPORTED_ARCHES:
                    return None, QF_ERR_INVALID_ARG, f"step_ref_keep_masks refused on {model_arch}"
            if k == "cond_select_schedule":
                if model_arch not in _COND_SELECT_ARCHES:
                    return None, QF_ERR_INVALID_ARG, f"cond_select_schedule refused on {model_arch}"
            if k == "text_vision_row_ranges" and model_arch == "moss_image":
                return None, QF_ERR_INVALID_ARG, "text_vision_row_ranges refused on moss_image"
            if k == "sample_sigmas":
                if model_arch not in ("minimax_h3", "minimax_h3_image", "flux3"):
                    return None, QF_ERR_INVALID_ARG, "sample_sigmas is only allowed on minimax_h3/minimax_h3_image/flux3"
                if not isinstance(v, list) or not (2 <= len(v) <= _MAX_SAMPLE_SIGMAS_LEN):
                    return None, QF_ERR_INVALID_ARG, "sample_sigmas must be array of 2..1024 numbers"
                prev_f32: float | None = None
                for el in v:
                    f32 = _to_f32_finite(el)
                    if f32 is None or f32 < 0.0:
                        return None, QF_ERR_INVALID_ARG, "sample_sigmas element must be finite >= 0"
                    if prev_f32 is not None and prev_f32 < f32:
                        return None, QF_ERR_INVALID_ARG, "sample_sigmas must be non-increasing"
                    prev_f32 = f32
            if k == "rope_options":
                if model_arch not in ("moss_image", "flux2", "wan", "fibo2"):
                    return None, QF_ERR_INVALID_ARG, f"rope_options is refused on {model_arch}"
                if not isinstance(v, dict):
                    return None, QF_ERR_INVALID_ARG, "rope_options must be JSON object"
                allowed_rope_keys = WAN_ROPE_OPTION_SUBKEYS if model_arch == "wan" else _ROPE_OPTIONS_SUBKEYS
                for rk, rv in v.items():
                    if rk not in allowed_rope_keys:
                        return None, QF_ERR_INVALID_ARG, f"unknown rope_options key: {rk}"
                    f32 = _to_f32_finite(rv)
                    if f32 is None:
                        return None, QF_ERR_INVALID_ARG, f"rope_options.{rk} value must be finite float32"
                    if model_arch == "fibo2" and rk == "shift_t" and f32 != 0.0:
                        return None, QF_ERR_INVALID_ARG, "rope_options.shift_t must be 0.0 on fibo2"
                    if rk in ("scale_x", "scale_y", "scale_t") and f32 != 0.0 and (
                        f32 < _ROPE_SCALE_MIN_F32 or f32 > _ROPE_SCALE_MAX_F32
                    ):
                        return None, QF_ERR_INVALID_ARG, f"rope_options.{rk} must be 0 or in [1e-3, 1e3]"
            if k == "ref_latents_method":
                if model_arch not in ("moss_image", "flux2", "flux3", "qwen_image"):
                    return None, QF_ERR_INVALID_ARG, f"ref_latents_method is refused on {model_arch}"
                if not isinstance(v, str):
                    return None, QF_ERR_INVALID_ARG, "ref_latents_method must be string"
                allowed_methods = (
                    FLUX2_REF_LATENTS_METHODS
                    if model_arch == "flux2"
                    else (
                        FLUX3_REF_LATENTS_METHODS
                        if model_arch == "flux3"
                        else (
                            QWEN_IMAGE_REF_LATENTS_METHODS
                            if model_arch == "qwen_image"
                            else _REF_LATENTS_METHODS
                        )
                    )
                )
                if v not in allowed_methods:
                    return None, QF_ERR_INVALID_ARG, f"unsupported ref_latents_method: {v}"
            if k == "guidance":
                if model_arch not in ("flux2", "auto"):
                    return None, QF_ERR_INVALID_ARG, f"guidance is refused on {model_arch}"
                f32 = _to_f32_finite(v)
                if f32 is None or f32 < 0.0:
                    return None, QF_ERR_INVALID_ARG, f"invalid guidance: {v!r}"
            if k == "attn_head_chunks":
                if model_arch not in ("flux2", "flux3", "auto"):
                    return None, QF_ERR_INVALID_ARG, f"attn_head_chunks is refused on {model_arch}"
                if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v > 0x7FFFFFFF:
                    return None, QF_ERR_INVALID_ARG, f"invalid attn_head_chunks: {v!r}"
            if k == "additional_t_cond":
                if model_arch not in ("qwen_image", "auto"):
                    return None, QF_ERR_INVALID_ARG, f"additional_t_cond is refused on {model_arch}"
                if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
                    return None, QF_ERR_INVALID_ARG, f"invalid additional_t_cond: {v!r}"
            if k == "release_on_last_step":
                if not isinstance(v, bool):
                    return None, QF_ERR_INVALID_ARG, "release_on_last_step must be boolean"
            if k == "peer_policy":
                if not isinstance(v, str) or v not in VALID_PEER_POLICIES:
                    return None, QF_ERR_INVALID_ARG, f"invalid peer_policy: {v!r}"
            if k == "context_attention_biases":
                if model_arch not in ("moss_image", "qwen_image"):
                    return None, QF_ERR_INVALID_ARG, f"context_attention_biases is refused on {model_arch}"
                if not isinstance(v, list) or len(v) > _MAX_CONTEXT_BIAS_ENTRIES:
                    return None, QF_ERR_INVALID_ARG, "context_attention_biases must be array of <= 16 entries"
                seen_keys: set[int] = set()
                for item in v:
                    if not isinstance(item, dict) or set(item.keys()) != _CONTEXT_BIAS_KEYS:
                        return (
                            None,
                            QF_ERR_INVALID_ARG,
                            "context_attention_biases item must be object with exact keys {cfg_context_key, bias}",
                        )
                    ck = item["cfg_context_key"]
                    if isinstance(ck, bool) or not isinstance(ck, int) or ck < 0 or ck > _QF_UINT64_MAX:
                        return None, QF_ERR_INVALID_ARG, "context_attention_biases.cfg_context_key must be uint64"
                    if ck in seen_keys:
                        return None, QF_ERR_INVALID_ARG, "duplicate cfg_context_key in context_attention_biases"
                    seen_keys.add(ck)
                    bias = item["bias"]
                    if not isinstance(bias, list) or not (1 <= len(bias) <= _MAX_CONTEXT_BIAS_LEN):
                        return (
                            None,
                            QF_ERR_INVALID_ARG,
                            "context_attention_biases.bias must be array of 1..4096 numbers",
                        )
                    for el in bias:
                        if _to_f32_finite(el) is None:
                            return (
                                None,
                                QF_ERR_INVALID_ARG,
                                "context_attention_biases.bias element must be finite float32",
                            )
            if k == "cfg_context_pairs" and v is not None:
                if not isinstance(v, list) or not (1 <= len(v) <= MAX_CFG_CONTEXT_PAIRS):
                    return (
                        None,
                        QF_ERR_INVALID_ARG,
                        f"CA_OPT_CFGPAIR: cfg_context_pairs must be array of 1..{MAX_CFG_CONTEXT_PAIRS} objects",
                    )
                seen_pair_keys: set[int] = set()
                for item in v:
                    if not isinstance(item, dict) or set(item.keys()) != CFG_CONTEXT_PAIR_SUBKEY_ALLOWLIST:
                        return (
                            None,
                            QF_ERR_INVALID_ARG,
                            "CA_OPT_CFGPAIR: cfg_context_pairs item must have exact keys "
                            "{pair_key, seq0, seq1, key_b0, key_b1}",
                        )
                    pk = item["pair_key"]
                    if isinstance(pk, bool) or not isinstance(pk, int) or pk <= 0 or pk > _QF_UINT64_MAX:
                        return None, QF_ERR_INVALID_ARG, "CA_OPT_CFGPAIR: pair_key must be uint64 > 0"
                    if pk in seen_pair_keys:
                        return None, QF_ERR_INVALID_ARG, "CA_OPT_CFGPAIR: duplicate pair_key in cfg_context_pairs"
                    seen_pair_keys.add(pk)
                    for sf in ("seq0", "seq1"):
                        sv = item[sf]
                        if isinstance(sv, bool) or not isinstance(sv, int) or sv <= 0 or sv > 0x7FFFFFFF:
                            return None, QF_ERR_INVALID_ARG, f"CA_OPT_CFGPAIR: {sf} must be int32 > 0"
                    for kf in ("key_b0", "key_b1"):
                        kv = item[kf]
                        if isinstance(kv, bool) or not isinstance(kv, int) or kv < 0 or kv > _QF_UINT64_MAX:
                            return None, QF_ERR_INVALID_ARG, f"CA_OPT_CFGPAIR: {kf} must be uint64 >= 0"
        return parsed, QF_OK, ""

    def _qf_xfm_session_begin(self, xfm: Any, params_ptr: Any, out_session_ptr: Any) -> int:
        hid = _ptr_int(xfm)
        params = _deref(params_ptr)
        out_sess = _deref(out_session_ptr)
        if hid not in self._live_xfms or params is None or out_sess is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_session_begin: invalid arguments")
        if int(params.struct_size) != ctypes.sizeof(QFSessionBeginParams):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_session_begin: struct_size mismatch")
        if self.busy_once:
            self.busy_once = False
            return self._fail(QF_ERR_BUSY, "session busy (injected busy_once)")
        if hid in self._xfm_to_session:
            return self._fail(QF_ERR_BUSY, "transformer already has an active session")
        if int(params.width) <= 0 or int(params.height) <= 0 or int(params.num_steps) <= 0:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_session_begin: width/height/num_steps must be > 0")
        if int(params.cond_dtype) not in range(8):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_session_begin: invalid cond_dtype")

        model_arch = self._live_xfms[hid]["model_arch"]
        opts, st, err = self._validate_session_json(params.options_json, model_arch)
        if st != QF_OK or opts is None:
            return self._fail(st, err)

        context_biases: dict[int, list[float]] = {}
        raw_biases = opts.get("context_attention_biases")
        if isinstance(raw_biases, list):
            for entry in raw_biases:
                ck = int(entry["cfg_context_key"])
                context_biases[ck] = [
                    f32 for el in entry["bias"] if (f32 := _to_f32_finite(el)) is not None
                ]

        cfg_pairs: dict[int, dict[str, int]] = {}
        raw_pairs = opts.get("cfg_context_pairs")
        if isinstance(raw_pairs, list):
            if int(params.max_context_dims[0]) != 1 or int(params.max_context_dims[1]) <= 0 or int(params.max_context_dims[2]) <= 0:
                return self._fail(
                    QF_ERR_INVALID_ARG,
                    "CA_SB_CTX: max_context_dims must be [1, >0, >0] when cfg_context_pairs is set",
                )
            for item in raw_pairs:
                pk = int(item["pair_key"])
                cfg_pairs[pk] = {
                    "pair_key": pk,
                    "seq0": int(item["seq0"]),
                    "seq1": int(item["seq1"]),
                    "key_b0": int(item["key_b0"]),
                    "key_b1": int(item["key_b1"]),
                }

        self._next_session_id += 1
        sid = self._next_session_id
        sess_rec = {
            "session_id": sid,
            "xfm": hid,
            "width": int(params.width),
            "height": int(params.height),
            "num_steps": int(params.num_steps),
            "max_context_dims": [int(params.max_context_dims[i]) for i in range(3)],
            "cond_dtype": int(params.cond_dtype),
            "producer_stream": int(params.producer_stream),
            "options": dict(opts),
            "context_biases": context_biases,
            "cfg_context_pairs": cfg_pairs,
            "ended": False,
        }
        self._active_sessions[sid] = sess_rec
        self._xfm_to_session[hid] = sid
        self.sessions.append(sess_rec)
        out_sess.value = sid
        return self._ok()

    def _validate_base_step(
        self,
        sess_rec: dict[str, Any],
        base: QFStepParams,
    ) -> tuple[list[int] | None, int, str]:
        if int(base.struct_size) != ctypes.sizeof(QFStepParams):
            return None, QF_ERR_INVALID_ARG, "step: base.struct_size mismatch"
        sigma = float(base.sigma)
        if not math.isfinite(sigma) or sigma < 0.0 or sigma > 100.0:
            return None, QF_ERR_INVALID_ARG, f"step: sigma out of [0, 100]: {sigma}"
        if (
            int(base.total_steps) <= 0
            or int(base.total_steps) > int(sess_rec["num_steps"])
            or int(base.step_index) < 0
            or int(base.step_index) >= int(base.total_steps)
        ):
            return None, QF_ERR_INVALID_ARG, "step: step_index/total_steps out of session bounds"
        dims = _parse_dims(base.dims, 5)
        if dims is None:
            return None, QF_ERR_INVALID_ARG, "step: invalid latent dims"
        model_arch = self._session_arch(sess_rec)
        cfg_par_ok = self._is_session_cfg_parallel(sess_rec)
        dist_ok = self._is_session_distributed(sess_rec)
        if model_arch in ("fibo2", "wan"):
            allowed_batches = (1, 2) if not self.legacy_v0024 else (1,)
        elif model_arch in ("minimax_h3", "ltx25"):
            allowed_batches = (1, 2) if (cfg_par_ok or dist_ok) else (1,)
        else:
            allowed_batches = (1, 2) if cfg_par_ok else (1,)
        if model_arch == "moss_image":
            if len(dims) != 4 or dims[0] not in allowed_batches or dims[1] not in _MOSS_ALLOWED_IN_CHANNELS:
                return (
                    None,
                    QF_ERR_INVALID_ARG,
                    f"step: moss_image latent_in must be [1|2, 128|256|384|512, H, W], got {dims}",
                )
        elif model_arch == "minimax_h3_image":
            if len(dims) != 5 or dims[0] not in allowed_batches or dims[1] != _H3_IMAGE_LATENT_CHANNELS or dims[2] != 1:
                return (
                    None,
                    QF_ERR_INVALID_ARG,
                    f"step: minimax_h3_image latent_in must be [1|2, 24, 1, H, W], got {dims}",
                )
        elif dims[0] not in allowed_batches:
            return (
                None,
                QF_ERR_INVALID_ARG,
                f"step: {model_arch} batch {dims[0]} not allowed (allowed={allowed_batches})",
            )

        out_dims = _output_dims_for_step(model_arch, dims)
        out_numel = math.prod(out_dims)
        itemsize = _DTYPE_ITEMSIZE.get(int(base.dtype))
        if itemsize is None:
            return None, QF_ERR_INVALID_ARG, f"step: unsupported dtype {base.dtype}"
        if int(base.velocity_out_capacity) < out_numel * itemsize:
            return None, QF_ERR_INVALID_ARG, "step: velocity_out_capacity too small"
        if _ptr_int(base.latent_in) == 0 or _ptr_int(base.velocity_out) == 0:
            return None, QF_ERR_INVALID_ARG, "step: null latent_in or velocity_out"

        max_ctx = sess_rec["max_context_dims"]
        expect_ctx = max_ctx[0] > 0 and max_ctx[1] > 0 and max_ctx[2] > 0
        c_dims = [int(base.context_dims[i]) for i in range(3)]
        cfg_pairs = sess_rec.get("cfg_context_pairs") or {}
        ck = int(base.cfg_context_key)
        pair = cfg_pairs.get(ck) if ck > 0 else None
        context_biases = sess_rec.get("context_biases") or {}

        if expect_ctx:
            if _ptr_int(base.context) == 0:
                return None, QF_ERR_INVALID_ARG, "step: null context when session expects conditioning"
            if int(base.context_dtype) != int(sess_rec["cond_dtype"]):
                return None, QF_ERR_INVALID_ARG, "step: context_dtype mismatch"
            allowed_ctx_b = (1, 2) if ((cfg_par_ok or self._is_session_distributed(sess_rec)) and dims[0] == 2) else (1,)
            if c_dims[0] not in allowed_ctx_b or c_dims[1] <= 0 or c_dims[1] > max_ctx[1] or c_dims[2] != max_ctx[2]:
                return None, QF_ERR_INVALID_ARG, f"step: context_dims {c_dims} exceeds max {max_ctx}"
            if pair is not None:
                seq0 = int(pair["seq0"])
                seq1 = int(pair["seq1"])
                if c_dims[0] == 2:
                    if seq0 != c_dims[1] or seq1 != c_dims[1]:
                        return None, QF_ERR_INVALID_ARG, "CA_ST_CDIM: [2, S, D] requires pair seq0 == seq1 == S"
                elif seq0 + seq1 != c_dims[1]:
                    return (
                        None,
                        QF_ERR_INVALID_ARG,
                        f"CA_ST_CDIM: [1, S0+S1, D] mismatch ({seq0} + {seq1} != {c_dims[1]})",
                    )
                for b_key, b_seq in ((int(pair["key_b0"]), seq0), (int(pair["key_b1"]), seq1)):
                    bias = context_biases.get(b_key)
                    if bias is not None and len(bias) != b_seq:
                        return None, QF_ERR_INVALID_ARG, "CA_ST_BIAS_LEN: branch bias length mismatch"
            elif dims[0] == 2 and cfg_pairs:
                return (
                    None,
                    QF_ERR_INVALID_ARG,
                    f"CA_ST_CDIM: unregistered cfg_context_key {ck} for B=2 context {c_dims}",
                )
            elif context_biases:
                bias = context_biases.get(ck)
                if bias is not None and len(bias) != c_dims[1]:
                    return (
                        None,
                        QF_ERR_INVALID_ARG,
                        "step: context_attention_bias length does not match context_dims[1]",
                    )
        else:
            if pair is not None:
                return None, QF_ERR_INVALID_ARG, "step: unexpected cfg_context_pairs when max_context_dims is zero"
            if _ptr_int(base.context) != 0 or any(d != 0 for d in c_dims):
                return None, QF_ERR_INVALID_ARG, "step: unexpected context when max_context_dims is zero"

        return dims, QF_OK, ""

    def _qf_xfm_step(self, session: Any, params_ptr: Any) -> int:
        sid = _ptr_int(session)
        params = _deref(params_ptr)
        sess_rec = self._active_sessions.get(sid)
        if sess_rec is None or params is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step: invalid or closed session")
        dims, st, err = self._validate_base_step(sess_rec, params)
        if st != QF_OK or dims is None:
            return self._fail(st, err)
        model_arch = self._session_arch(sess_rec)
        out_dims = _output_dims_for_step(model_arch, dims)
        _echo_cpu_buffer(
            _ptr_int(params.latent_in),
            _ptr_int(params.velocity_out),
            math.prod(out_dims),
            int(params.dtype),
            self.echo_scale,
        )
        self.steps.append(
            {
                "kind": "step",
                "session": sid,
                "dims": list(dims),
                "dtype": int(params.dtype),
                "sigma": float(params.sigma),
                "step_index": int(params.step_index),
                "total_steps": int(params.total_steps),
                "context_dims": [int(params.context_dims[i]) for i in range(3)],
                "context_dtype": int(params.context_dtype),
                "cfg_context_key": int(params.cfg_context_key),
                "producer_stream": int(params.producer_stream),
            }
        )
        return self._ok()

    def _qf_xfm_step_av(self, session: Any, params_ptr: Any) -> int:
        sid = _ptr_int(session)
        params = _deref(params_ptr)
        sess_rec = self._active_sessions.get(sid)
        if sess_rec is None or params is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_av: invalid or closed session")
        if int(params.struct_size) != ctypes.sizeof(QFStepAvParams):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_av: struct_size mismatch")
        model_arch = self._session_arch(sess_rec)
        if model_arch in _IMAGE_ONLY_MODEL_ARCHES:
            return self._fail(
                QF_ERR_UNSUPPORTED,
                f"qf_xfm_step_av unsupported on image model: {model_arch}",
            )
        dims, st, err = self._validate_base_step(sess_rec, params.base)
        if st != QF_OK or dims is None:
            return self._fail(st, err)
        adims = _parse_dims(params.audio_dims, 4)
        if adims is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_av: invalid audio_dims")
        aitem = _DTYPE_ITEMSIZE.get(int(params.audio_dtype))
        if aitem is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_av: invalid audio_dtype")
        anbytes = math.prod(adims) * aitem
        if int(params.audio_velocity_out_capacity) < anbytes:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_av: audio_velocity_out_capacity too small")
        if not math.isfinite(float(params.audio_scale)) or float(params.audio_scale) <= 0.0:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_av: audio_scale must be positive finite")
        if int(params.audio_reference_active) not in (0, 1):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_av: audio_reference_active must be 0 or 1")

        _echo_cpu_buffer(
            _ptr_int(params.base.latent_in),
            _ptr_int(params.base.velocity_out),
            math.prod(dims),
            int(params.base.dtype),
            self.echo_scale,
        )
        _echo_cpu_buffer(
            _ptr_int(params.audio_latent_in),
            _ptr_int(params.audio_velocity_out),
            math.prod(adims),
            int(params.audio_dtype),
            self.echo_scale,
        )
        self.steps.append(
            {
                "kind": "step_av",
                "session": sid,
                "dims": list(dims),
                "dtype": int(params.base.dtype),
                "sigma": float(params.base.sigma),
                "step_index": int(params.base.step_index),
                "total_steps": int(params.base.total_steps),
                "context_dims": [int(params.base.context_dims[i]) for i in range(3)],
                "context_dtype": int(params.base.context_dtype),
                "cfg_context_key": int(params.base.cfg_context_key),
                "producer_stream": int(params.base.producer_stream),
                "audio_dims": list(adims),
                "audio_dtype": int(params.audio_dtype),
                "audio_scale": float(params.audio_scale),
                "audio_reference_active": int(params.audio_reference_active),
            }
        )
        return self._ok()

    def _qf_xfm_step_refs(self, session: Any, params_ptr: Any) -> int:
        sid = _ptr_int(session)
        params = _deref(params_ptr)
        sess_rec = self._active_sessions.get(sid)
        if sess_rec is None or params is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_refs: invalid or closed session")
        if int(params.struct_size) != ctypes.sizeof(QFStepRefsParams):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_refs: struct_size mismatch")
        model_arch = self._session_arch(sess_rec)
        if model_arch not in _STEP_REFS_SUPPORTED_ARCHES:
            return self._fail(
                QF_ERR_UNSUPPORTED,
                f"qf_xfm_step_refs unsupported on model: {model_arch}",
            )
        is_slotless_refs = model_arch in _SLOTLESS_STEP_REFS_ARCHES
        is_moss_refs = model_arch == "moss_image"
        dims, st, err = self._validate_base_step(sess_rec, params.base)
        if st != QF_OK or dims is None:
            return self._fail(st, err)
        nrefs = int(params.num_refs)
        if not 1 <= nrefs <= QF_MAX_STEP_REFS:
            return self._fail(QF_ERR_INVALID_ARG, f"qf_xfm_step_refs: num_refs {nrefs} out of [1, {QF_MAX_STEP_REFS}]")
        if not params.ref_latents or not params.ref_dims or (not is_slotless_refs and not params.image_slots):
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_refs: null ref_latents/ref_dims/image_slots")

        cfg_par_ok = self._is_session_cfg_parallel(sess_rec)
        allowed_ref_b = (1, 2) if (cfg_par_ok and dims[0] == 2) else (1,)
        pair = (sess_rec.get("cfg_context_pairs") or {}).get(int(params.base.cfg_context_key))
        max_slot = min(int(pair["seq0"]), int(pair["seq1"])) if pair is not None else int(params.base.context_dims[1])
        ref_dims_list: list[list[int]] = []
        slots_list: list[int] = []
        total_area = 0
        prev_slot = 0
        has_slots = bool(params.image_slots)
        for i in range(nrefs):
            rptr = _ptr_int(params.ref_latents[i])
            if rptr == 0:
                return self._fail(QF_ERR_INVALID_ARG, f"qf_xfm_step_refs: null ref_latents[{i}]")
            rd = [int(params.ref_dims[4 * i + j]) for j in range(4)]
            if rd[0] not in allowed_ref_b or any(v <= 0 for v in rd):
                return self._fail(QF_ERR_INVALID_ARG, f"CA_SRF_DIM: qf_xfm_step_refs invalid ref_dims[{i}]={rd}")
            if is_moss_refs and rd[1] != dims[1]:
                return self._fail(
                    QF_ERR_INVALID_ARG,
                    f"qf_xfm_step_refs: moss_image ref_dims[{i}][1]={rd[1]} must equal in_channels={dims[1]}",
                )
            total_area += rd[2] * rd[3]
            if total_area > QF_MAX_STEP_REF_AREA:
                return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_step_refs: total ref area exceeds 2^24")
            if is_slotless_refs:
                slot = int(params.image_slots[i]) if has_slots else 0
                if slot != 0:
                    return self._fail(
                        QF_ERR_INVALID_ARG,
                        f"qf_xfm_step_refs: {model_arch} image_slots must be null or all 0, got {slot}",
                    )
            else:
                slot = int(params.image_slots[i])
                if slot < prev_slot or slot > max_slot:
                    return self._fail(QF_ERR_INVALID_ARG, f"CA_SRF_SLT: qf_xfm_step_refs invalid image_slot {slot}")
                prev_slot = slot
            ref_dims_list.append(rd)
            slots_list.append(slot)

        out_dims = _output_dims_for_step(model_arch, dims)
        _echo_cpu_buffer(
            _ptr_int(params.base.latent_in),
            _ptr_int(params.base.velocity_out),
            math.prod(out_dims),
            int(params.base.dtype),
            self.echo_scale,
        )
        self.steps.append(
            {
                "kind": "step_refs",
                "session": sid,
                "dims": list(dims),
                "dtype": int(params.base.dtype),
                "sigma": float(params.base.sigma),
                "step_index": int(params.base.step_index),
                "total_steps": int(params.base.total_steps),
                "context_dims": [int(params.base.context_dims[i]) for i in range(3)],
                "context_dtype": int(params.base.context_dtype),
                "cfg_context_key": int(params.base.cfg_context_key),
                "producer_stream": int(params.base.producer_stream),
                "num_refs": nrefs,
                "ref_dims": ref_dims_list,
                "image_slots": slots_list,
            }
        )
        return self._ok()

    def _qf_xfm_session_end(self, session: Any) -> int:
        if self.fail_session_end_status is not None:
            return self._fail(self.fail_session_end_status, "injected session_end failure")
        sid = _ptr_int(session)
        sess_rec = self._active_sessions.pop(sid, None)
        if sess_rec is None:
            return self._fail(QF_ERR_INVALID_ARG, "qf_xfm_session_end: invalid or already closed session")
        sess_rec["ended"] = True
        self._xfm_to_session.pop(sess_rec["xfm"], None)
        return self._ok()


@pytest.fixture
def fake_qf_lib() -> FakeQFLib:
    """Provide a fresh pure-CPU FakeQFLib instance per test."""
    return FakeQFLib()
