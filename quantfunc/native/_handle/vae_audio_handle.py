"""L0 RAII video/image/audio VAE handles (NativeVaeHandle, LazyNativeVaeHandle, NativeAudioVaeHandle)."""

from __future__ import annotations

import atexit
import base64
import binascii
import contextlib
import ctypes
import hashlib
import json
import math
import operator
import os
import secrets
import stat
import struct
import sys
import threading
import types
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..capi import (
    _QF_AUTH_CONFIG_V1_SIZE,
    QF_ERR_AUTH,
    QF_ERR_BUSY,
    QF_ERR_CANCELLED,
    QF_ERR_INTERNAL,
    QF_ERR_INVALID_ARG,
    QF_ERR_OOM,
    QF_MAX_STEP_REFS,
    QF_OK,
    QF_UINT64_MAX,
    QF_UPSCALE_MAX_PLANNED_TILES,
    QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD,
    QF_VAE_COLOR_RAW,
    QF_VAE_COLOR_RGB_01,
    QF_VAE_COLOR_RGB_NEG1_1,
    QF_VAE_COLOR_RGB_U8,
    QF_VAE_ENC_FLAGS_KNOWN_MASK,
    QF_VAE_LAYOUT_BCTHW,
    QF_VAE_TEMPORAL_AUTO,
    ColdNeed,
    QFAudioVaeCreateParams,
    QFAudioVaeDecodeExParams,
    QFAudioVaeEncodeExParams,
    QFAudioVaeInfo,
    QFAuthConfig,
    QFDeviceCaps,
    QFHardwareIdsInfo,
    QFLicenseTierInfo,
    QFSessionBeginParams,
    QFStepAvParams,
    QFStepParams,
    QFStepRefsParams,
    QFStepRoi,
    QFStepVsrParams,
    QFUpscalerCreateParams,
    QFUpscalerRunParams,
    QFUpscaleTilePlanParams,
    QFVaeCreateParams,
    QFVaeDecodeBatchParams,
    QFVaeDecodeParams,
    QFVaeEncodeParams,
    QFVramEstimate,
    QFXfmCreateParams,
)
from ..errors import (
    LORA_CONVERT_HINT,
    LORA_CONVERT_URL,
    LORA_DOCS_HINT,
    InvalidArgError,
    UnsupportedError,
    raise_for_status,
    status_to_exception,
)
from ..installer import _canon_cache_path, _is_reparse_point
from ..loader import (
    _bind_optional_vae_encode,
    _parse_marker_version,
    bind_optional_audio_vae,
    bind_optional_audio_vae_ex,
    bind_optional_commercial_trust,
    bind_optional_upscaler,
    bind_optional_vsr,
    describe_engine_version,
    device_supports_native_bf16,
    has_native_audio_vae_ex_api,
    has_native_hardware_ids_api,
    has_native_license_tier_api,
    has_native_upscaler_api,
    has_native_vae_api,
    has_native_vae_encode_api,
    has_native_vsr_api,
    last_err,
    resolve_effective_engine_version,
)

from . import wire_transport as _w

_UNSET = object()


def _split_sensitive_vae_cfg(
    config_dict: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    if not config_dict:
        return {}, None
    safe: dict[str, Any] = {}
    secret: str | None = None
    for k, v in config_dict.items():
        if str(k) == "api_key":
            if isinstance(v, str) and v:
                secret = v
        else:
            safe[k] = v
    return safe, secret


def _build_wire_vae_cfg(
    safe_cfg: Mapping[str, Any],
    secret_api_key: str | None,
) -> dict[str, Any] | None:
    out = dict(safe_cfg)
    if secret_api_key:
        out["api_key"] = secret_api_key
    return out or None


def _redact_secret_text(text: str, secret: str | None) -> str:
    if not secret or not text:
        return text
    return text.replace(secret, "<redacted>")


class _DualVaeEstimateVram:
    """Descriptor allowing ``NativeVaeHandle.estimate_vram(lib, ...)`` AND ``handle.estimate_vram()``."""

    def __get__(self, instance: Any, owner: type) -> Any:
        if instance is None:
            return owner._estimate_vram_static
        return instance._estimate_vram_instance


def make_vae_create_params(
    lib: Any | None = None,
    *,
    weights_path: str | os.PathLike[str],
    device_id: int = 0,
    config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
) -> QFVaeCreateParams:
    """Build a ``QFVaeCreateParams`` struct owning its UTF-8 buffers without requiring torch."""
    dev = _w._validate_nonneg_int32(device_id, field="device_id")
    wpath_bytes = _w._enc(weights_path)
    if not wpath_bytes:
        raise ValueError("weights_path must be non-empty")
    factory = getattr(lib, "qf_default_vae_create_params", None) if lib is not None else None
    params = factory() if callable(factory) else None
    if not isinstance(params, QFVaeCreateParams):
        params = QFVaeCreateParams()
    if not params.struct_size:
        params.struct_size = ctypes.sizeof(QFVaeCreateParams)
    keep: list[bytes] = [wpath_bytes]
    params.weights_path = keep[0]
    params.device_id = dev
    if config_json is not None:
        if isinstance(config_json, Mapping):
            cfg_bytes = json.dumps(dict(config_json), allow_nan=False, separators=(",", ":")).encode("utf-8")
        elif isinstance(config_json, str | bytes | bytearray):
            cfg_bytes = config_json.encode("utf-8") if isinstance(config_json, str) else bytes(config_json)
        else:
            raise InvalidArgError("VAE config_json must be a mapping, JSON string, or bytes")
        if cfg_bytes:
            keep.append(cfg_bytes)
            params.config_json = keep[-1]
        else:
            params.config_json = None
    else:
        params.config_json = None
    params._keep = keep
    return params


class NativeVaeHandle:
    """Model-agnostic L0 RAII owner of a native ``qf_vae_t`` handle (decode, decode_batch, encode)."""

    @classmethod
    def create(
        cls,
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
        config_dict: Mapping[str, Any] | None = None,
        require_v027: bool = False,
        on_before_create: Callable[[Any, int], None] | None = None,
        wire_config_resolver: Callable[[Mapping[str, Any], Any, int], Mapping[str, Any]] | None = None,
    ) -> NativeVaeHandle:
        if not has_native_vae_api(lib):
            raise UnsupportedError("Loaded QuantFunc engine library does not expose the native VAE C-API")
        if require_v027:
            eff_ver = resolve_effective_engine_version(lib)
            if eff_ver is None or eff_ver < _w.MIN_ENGINE_VERSION_FOR_V027_FEATURES:
                ver_desc = describe_engine_version(lib, eff_ver)
                min_str = ".".join(str(x) for x in _w.MIN_ENGINE_VERSION_FOR_V027_FEATURES)
                raise UnsupportedError(
                    f"QuantFunc native engine {ver_desc} does not support universal native VAE "
                    f"(requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                )
        _bind_optional_vae_encode(lib)
        eff_cfg = config_json if config_json is not None else config_dict
        safe_cfg: dict[str, Any] = {}
        secret_api_key: str | None = None
        wire_cfg: Any = eff_cfg
        if isinstance(eff_cfg, Mapping):
            safe_cfg, secret_api_key = _split_sensitive_vae_cfg(eff_cfg)
            if callable(wire_config_resolver):
                wire_cfg = wire_config_resolver(safe_cfg, lib, int(device_id))
            else:
                wire_cfg = _build_wire_vae_cfg(safe_cfg, secret_api_key)
        elif callable(wire_config_resolver):
            wire_cfg = wire_config_resolver({}, lib, int(device_id))
        wire_secret = secret_api_key
        if isinstance(wire_cfg, Mapping):
            raw_wire_key = wire_cfg.get("api_key")
            if isinstance(raw_wire_key, str) and raw_wire_key:
                wire_secret = raw_wire_key
        params = make_vae_create_params(
            lib,
            weights_path=weights_path,
            device_id=device_id,
            config_json=wire_cfg,
        )
        if callable(on_before_create):
            on_before_create(lib, device_id=int(params.device_id))
        _w._refresh_cache_dir_best_effort(config_json=params.config_json)
        handle = ctypes.c_void_p()
        st = lib.qf_vae_create(ctypes.byref(params), ctypes.byref(handle))
        if st != QF_OK or not handle:
            eff_st = st if st != QF_OK else QF_ERR_INTERNAL
            detail = _redact_secret_text(last_err(lib), wire_secret)
            raise_for_status(eff_st, context="qf_vae_create", detail=detail)
        _w._maybe_emit_free_wm_notice(lib, device_id=int(params.device_id), config_json=params.config_json)
        return cls(
            lib,
            handle,
            device_id=device_id,
            weights_path=os.fspath(weights_path),
            create_cfg=safe_cfg if isinstance(eff_cfg, Mapping) else None,
            _secret_api_key=wire_secret,
            _on_before_create=on_before_create,
            _wire_config_resolver=wire_config_resolver,
        )

    @staticmethod
    def _estimate_vram_with_params(
        lib: Any,
        params: QFVaeCreateParams,
        *,
        _secret_api_key: str | None = None,
        on_before_create: Callable[[Any, int], None] | None = None,
        raise_on_invalid_arg: bool = False,
    ) -> ColdNeed:
        fn = getattr(lib, "qf_vae_estimate_vram", None)
        if not callable(fn):
            return ColdNeed(None, "qf_vae_estimate_vram symbol unavailable")
        if callable(on_before_create):
            on_before_create(lib, device_id=int(params.device_id))
        _w._refresh_cache_dir_best_effort(config_json=params.config_json)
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
        if raise_on_invalid_arg and st == QF_ERR_INVALID_ARG:
            exc = status_to_exception(st, context="qf_vae_estimate_vram", detail=detail)
            assert exc is not None
            raise exc
        return ColdNeed(None, f"status {st}: {detail}")

    @staticmethod
    def _estimate_vram_static(
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
        _secret_api_key: str | None = None,
        on_before_create: Callable[[Any, int], None] | None = None,
        wire_config_resolver: Callable[[Mapping[str, Any], Any, int], Mapping[str, Any]] | None = None,
    ) -> ColdNeed:
        wire_cfg: Any = config_json
        if callable(wire_config_resolver):
            base_map = config_json if isinstance(config_json, Mapping) else {}
            wire_cfg = wire_config_resolver(base_map, lib, int(device_id))
        secret = _secret_api_key
        if isinstance(wire_cfg, Mapping):
            _, wire_secret = _split_sensitive_vae_cfg(wire_cfg)
            if wire_secret:
                secret = wire_secret
        params = make_vae_create_params(
            lib,
            weights_path=weights_path,
            device_id=device_id,
            config_json=wire_cfg,
        )
        return NativeVaeHandle._estimate_vram_with_params(
            lib,
            params,
            _secret_api_key=secret,
            on_before_create=on_before_create,
            raise_on_invalid_arg=True,
        )

    def _estimate_vram_instance(self) -> ColdNeed:
        resolver = getattr(self, "_wire_config_resolver", None)
        if callable(resolver):
            wire_cfg: Any = resolver(self.create_cfg, self.lib, self.device_id)
            secret = self._secret_api_key
            if isinstance(wire_cfg, Mapping):
                _, wire_secret = _split_sensitive_vae_cfg(wire_cfg)
                if wire_secret:
                    secret = wire_secret
        else:
            wire_cfg = _build_wire_vae_cfg(self.create_cfg, self._secret_api_key)
            secret = self._secret_api_key
        params = make_vae_create_params(
            self.lib,
            weights_path=self.weights_path,
            device_id=self.device_id,
            config_json=wire_cfg,
        )
        return self._estimate_vram_with_params(
            self.lib,
            params,
            _secret_api_key=secret,
            on_before_create=self._on_before_create,
            raise_on_invalid_arg=False,
        )

    estimate_vram = _DualVaeEstimateVram()

    def __init__(
        self,
        lib: Any,
        vae: ctypes.c_void_p | int | None,
        *,
        device_id: int = 0,
        weights_path: str = "",
        create_cfg: Mapping[str, Any] | None = None,
        _secret_api_key: str | None = None,
        _on_before_create: Callable[[Any, int], None] | None = None,
        _wire_config_resolver: Callable[[Mapping[str, Any], Any, int], Mapping[str, Any]] | None = None,
    ) -> None:
        self.lib = lib
        self.vae = vae
        self.device_id = _w._validate_nonneg_int32(device_id, field="device_id")
        self.weights_path = weights_path
        safe_cfg, extracted_secret = _split_sensitive_vae_cfg(create_cfg)
        self.create_cfg: dict[str, Any] = safe_cfg
        self._secret_api_key: str | None = _secret_api_key or extracted_secret
        self._on_before_create: Callable[[Any, int], None] | None = _on_before_create
        self._wire_config_resolver: Callable[[Mapping[str, Any], Any, int], Mapping[str, Any]] | None = (
            _wire_config_resolver
        )
        self._destroy_lock = threading.RLock()
        self._lock = self._destroy_lock
        self._active_native_calls: int = 0
        self._last_resident_vram_bytes: int = 0
        self._retire_when_idle: bool = False
        self._destroying: bool = False
        self._sys = sys
        if self.vae is not None:
            _w.register_live_handle(self)

    def __repr__(self) -> str:
        return (
            f"NativeVaeHandle(device_id={self.device_id}, "
            f"weights_path={self.weights_path!r}, live={self.vae is not None}, "
            f"create_cfg={self.create_cfg!r})"
        )

    def _begin_native_call_locked(self) -> None:
        if getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
            raise RuntimeError("NativeVaeHandle: native handle is retiring or closed")
        self._active_native_calls = int(getattr(self, "_active_native_calls", 0)) + 1

    def _end_native_call_locked(self) -> bool:
        self._active_native_calls = max(0, int(getattr(self, "_active_native_calls", 1)) - 1)
        if (
            self._active_native_calls == 0
            and getattr(self, "_retire_when_idle", False)
            and not getattr(self, "_destroying", False)
        ):
            return self._enqueue_raw_c_retirement_locked()
        return False

    def _enqueue_raw_c_retirement_locked(self) -> bool:
        vae = getattr(self, "vae", None)
        if vae is None or getattr(self, "_destroying", False):
            return False
        self._destroying = True
        try:
            self.vae = None
            _w._enqueue_deferred_raw_c_destroy(getattr(self, "lib", None), "qf_vae_destroy", vae)
            return True
        finally:
            self._destroying = False

    def destroy_nonblocking(self) -> None:
        """CWE-416-safe Dekker non-blocking retirement suitable for GC ``__del__``.

        Strictly enqueues raw C pointer(s) onto ``_DEFERRED_RAW_C_DESTROYS`` without
        synchronously executing C++ destructors inside ``__del__``.
        """
        if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
            return
        self._retire_when_idle = True
        lock = getattr(self, "_destroy_lock", None)
        acquired = lock.acquire(blocking=False) if lock is not None else True
        if not acquired:
            return
        try:
            if getattr(self, "_destroying", False) or int(getattr(self, "_active_native_calls", 0)) > 0:
                return
            if getattr(self, "vae", None) is None:
                self._retire_when_idle = False
                return
            self._enqueue_raw_c_retirement_locked()
        finally:
            if acquired and lock is not None:
                lock.release()

    @contextlib.contextmanager
    def _native_call_guard(self):
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        with lock if lock is not None else contextlib.nullcontext():
            self._begin_native_call_locked()
        try:
            yield
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = self._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(self, "_retire_when_idle", False) and not getattr(self, "_destroying", False):
                self.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def __enter__(self) -> NativeVaeHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()

    def __del__(self, _sys: Any = _UNSET) -> None:
        try:
            sys_mod = (getattr(self, "_sys", None) or globals().get("sys")) if _sys is _UNSET else _sys
            if sys_mod is None or sys_mod.is_finalizing():
                return
            self.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass

    def _require_live(self, op: str) -> ctypes.c_void_p | int:
        if self.vae is None:
            raise RuntimeError(f"NativeVaeHandle.{op}: native VAE handle is closed")
        return self.vae

    def _last_err_redacted(self) -> str:
        return _redact_secret_text(last_err(self.lib), getattr(self, "_secret_api_key", None))

    def new_decode_params(self) -> QFVaeDecodeParams:
        factory = getattr(self.lib, "qf_default_vae_decode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeParams):
            params = QFVaeDecodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def new_decode_batch_params(self) -> QFVaeDecodeBatchParams:
        factory = getattr(self.lib, "qf_default_vae_decode_batch_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeBatchParams):
            params = QFVaeDecodeBatchParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeBatchParams)
        if not params.base.struct_size:
            params.base.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def new_encode_params(self) -> QFVaeEncodeParams:
        factory = getattr(self.lib, "qf_default_vae_encode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeEncodeParams):
            params = QFVaeEncodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        return params

    def has_encoder(self) -> bool:
        with self._native_call_guard():
            vae = self._require_live("has_encoder")
            if not has_native_vae_encode_api(self.lib):
                return False
            out = ctypes.c_int32(0)
            st = self.lib.qf_vae_has_encoder(vae, ctypes.byref(out))
            raise_for_status(st, context="qf_vae_has_encoder", detail=self._last_err_redacted())
            return bool(out.value)

    def query_output_shape(self, params: QFVaeDecodeParams) -> tuple[tuple[int, int, int, int, int], int]:
        with self._native_call_guard():
            vae = self._require_live("query_output_shape")
            if not params.struct_size:
                params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
            dims = (ctypes.c_int32 * 5)()
            out_bytes = ctypes.c_uint64(0)
            st = self.lib.qf_vae_query_output_shape(
                vae, ctypes.byref(params), dims, ctypes.byref(out_bytes)
            )
            raise_for_status(st, context="qf_vae_query_output_shape", detail=self._last_err_redacted())
            return ((int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3]), int(dims[4])), int(out_bytes.value))

    def query_encode_output_shape(
        self, params: QFVaeEncodeParams
    ) -> tuple[tuple[int, int, int, int, int], int]:
        with self._native_call_guard():
            vae = self._require_live("query_encode_output_shape")
            if not has_native_vae_encode_api(self.lib):
                raise UnsupportedError("Loaded QuantFunc engine does not expose native VAE encode C-API")
            if not params.struct_size:
                params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
            dims = (ctypes.c_int32 * 5)()
            out_bytes = ctypes.c_uint64(0)
            st = self.lib.qf_vae_query_encode_output_shape(
                vae, ctypes.byref(params), dims, ctypes.byref(out_bytes)
            )
            raise_for_status(st, context="qf_vae_query_encode_output_shape", detail=self._last_err_redacted())
            return ((int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3]), int(dims[4])), int(out_bytes.value))

    def decode(self, params: QFVaeDecodeParams) -> None:
        with self._native_call_guard():
            vae = self._require_live("decode")
            if not params.struct_size:
                params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
            st = self.lib.qf_vae_decode(vae, ctypes.byref(params))
            raise_for_status(st, context="qf_vae_decode", detail=self._last_err_redacted())

    def decode_batch(self, params: QFVaeDecodeBatchParams) -> None:
        with self._native_call_guard():
            vae = self._require_live("decode_batch")
            if not params.struct_size:
                params.struct_size = ctypes.sizeof(QFVaeDecodeBatchParams)
            st = self.lib.qf_vae_decode_batch(vae, ctypes.byref(params))
            raise_for_status(st, context="qf_vae_decode_batch", detail=self._last_err_redacted())

    def encode(
        self,
        params: QFVaeEncodeParams | None = None,
        *,
        pixels_ptr: int | ctypes.c_void_p | None = None,
        latent_out_ptr: int | ctypes.c_void_p | None = None,
        latent_out_capacity: int = 0,
        dims: Sequence[int] | None = None,
        pixels_dtype: int = 0,
        out_dtype: int = 0,
        in_layout: int = QF_VAE_LAYOUT_BCTHW,
        color_space: int = QF_VAE_COLOR_RGB_NEG1_1,
        flags: int = 0,
        tile_h: int = 0,
        tile_w: int = 0,
        tile_overlap: int = 0,
        producer_stream: int = 0,
        options_json: Mapping[str, Any] | str | bytes | None = None,
    ) -> None:
        vae = self._require_live("encode")
        if not has_native_vae_encode_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine does not expose native VAE encode C-API")
        if params is None:
            if dims is None or len(dims) != 5:
                raise InvalidArgError("NativeVaeHandle.encode requires 5-element dims (B,C,T,H,W)")
            if flags & ~QF_VAE_ENC_FLAGS_KNOWN_MASK:
                raise InvalidArgError(f"Unknown VAE encode flag bits: 0x{flags:x}")
            if color_space not in (
                QF_VAE_COLOR_RGB_01,
                QF_VAE_COLOR_RGB_U8,
                QF_VAE_COLOR_RAW,
                QF_VAE_COLOR_RGB_NEG1_1,
            ):
                raise InvalidArgError(f"Unsupported VAE encode color_space: {color_space!r}")
            factory = getattr(self.lib, "qf_default_vae_encode_params", None)
            p = factory() if callable(factory) else None
            if not isinstance(p, QFVaeEncodeParams):
                p = QFVaeEncodeParams()
            if not p.struct_size:
                p.struct_size = ctypes.sizeof(QFVaeEncodeParams)
            p.pixels_in = pixels_ptr
            p.latent_out = latent_out_ptr
            p.latent_out_capacity = int(latent_out_capacity)
            p.dims = (ctypes.c_int32 * 5)(*(int(d) for d in dims))
            p.pixels_dtype = int(pixels_dtype)
            p.out_dtype = int(out_dtype)
            p.in_layout = int(in_layout)
            p.color_space = int(color_space)
            p.flags = int(flags)
            p.tile_h = int(tile_h)
            p.tile_w = int(tile_w)
            p.tile_overlap = int(tile_overlap)
            p.producer_stream = int(producer_stream)
            opt_bytes: bytes | None = None
            if options_json is not None:
                if isinstance(options_json, Mapping):
                    opt_bytes = json.dumps(
                        dict(options_json), allow_nan=False, separators=(",", ":")
                    ).encode("utf-8")
                elif isinstance(options_json, str):
                    opt_bytes = options_json.encode("utf-8")
                else:
                    opt_bytes = bytes(options_json)
            p._opts = opt_bytes
            p.options_json = opt_bytes
            params = p
        elif not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        with self._native_call_guard():
            vae = self._require_live("encode")
            st = self.lib.qf_vae_encode(vae, ctypes.byref(params))
            raise_for_status(st, context="qf_vae_encode", detail=self._last_err_redacted())

    def resident_vram_bytes(self) -> int:
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        res_val = 0
        with lock if lock is not None else contextlib.nullcontext():
            ptr = self.vae
            if ptr is None or getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
                return 0
            self._begin_native_call_locked()
        try:
            out = ctypes.c_uint64(0)
            st = self.lib.qf_vae_resident_vram_bytes(ptr, ctypes.byref(out))
            raise_for_status(st, context="qf_vae_resident_vram_bytes", detail=self._last_err_redacted())
            res_val = int(out.value)
            self._last_resident_vram_bytes = res_val
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = self._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(self, "_retire_when_idle", False) and not getattr(self, "_destroying", False):
                self.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
        return res_val

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        req = _w._validate_unload_bytes_uint64(bytes_requested)
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        freed_val = 0
        with lock if lock is not None else contextlib.nullcontext():
            ptr = self.vae
            if ptr is None or getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
                return 0
            self._begin_native_call_locked()
        try:
            freed = ctypes.c_uint64(0)
            st = self.lib.qf_vae_unload_vram(ptr, req, ctypes.byref(freed))
            raise_for_status(st, context="qf_vae_unload_vram", detail=self._last_err_redacted())
            freed_val = int(freed.value)
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = self._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(self, "_retire_when_idle", False) and not getattr(self, "_destroying", False):
                self.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
        return freed_val

    def _run_destroy_scope(self, *, nonblocking: bool = False, suppress_errors: bool = False) -> None:
        destroyed = False
        _w._enter_destroy_scope()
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
                if int(getattr(self, "_active_native_calls", 0)) > 0:
                    self._retire_when_idle = True
                    return
                self._destroying = True
                destroyed = True
                try:
                    vae = self.vae
                    self.vae = None
                    if vae is not None:
                        destroy_fn = getattr(getattr(self, "lib", None), "qf_vae_destroy", None)
                        if callable(destroy_fn):
                            destroy_fn(vae)
                except Exception:  # noqa: BLE001
                    if not suppress_errors:
                        raise
                finally:
                    self._destroying = False
            finally:
                if acquired and lock is not None:
                    lock.release()
        finally:
            pending_flush = _w._exit_destroy_scope()
            if destroyed:
                pending_flush.append((self, True, False))
            if pending_flush:
                _w._queue_or_flush_discards(pending_flush)
            _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def destroy(self) -> None:
        """Destroy the native ``qf_vae_t`` handle."""
        self._run_destroy_scope()

    def _destroy_for_shutdown(self) -> None:
        self._run_destroy_scope(suppress_errors=True)


class LazyNativeVaeHandle:
    """Deferred RAII owner that creates ``NativeVaeHandle`` on first native operation."""

    def __init__(
        self,
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_json: Mapping[str, Any] | None = None,
        config_dict: Mapping[str, Any] | None = None,
        require_v027: bool = False,
        real_handle: NativeVaeHandle | None = None,
        on_before_create: Callable[[Any, int], None] | None = None,
        wire_config_resolver: Callable[[Mapping[str, Any], Any, int], Mapping[str, Any]] | None = None,
    ) -> None:
        eff_cfg = config_json if config_json is not None else config_dict
        safe_cfg, secret_api_key = _split_sensitive_vae_cfg(eff_cfg)
        self.lib = lib
        self.weights_path = os.fspath(weights_path)
        self.device_id = _w._validate_nonneg_int32(device_id, field="device_id")
        self.config_json: dict[str, Any] = safe_cfg
        self._wire_config_resolver: Callable[[Mapping[str, Any], Any, int], Mapping[str, Any]] | None = (
            wire_config_resolver
            if wire_config_resolver is not None
            else (getattr(real_handle, "_wire_config_resolver", None) if real_handle is not None else None)
        )
        self._secret_api_key: str | None = (
            secret_api_key
            if secret_api_key is not None
            else (
                None
                if self._wire_config_resolver is not None
                else (getattr(real_handle, "_secret_api_key", None) if real_handle is not None else None)
            )
        )
        self._on_before_create: Callable[[Any, int], None] | None = (
            on_before_create
            if on_before_create is not None
            else (getattr(real_handle, "_on_before_create", None) if real_handle is not None else None)
        )
        self.require_v027 = bool(require_v027)
        self._handle: NativeVaeHandle | None = real_handle
        self._lock = threading.RLock()
        self._closed: bool = False
        self._temporal_mode: int = QF_VAE_TEMPORAL_AUTO
        self._sys = sys

    def __repr__(self) -> str:
        return (
            f"LazyNativeVaeHandle(device_id={self.device_id}, "
            f"weights_path={self.weights_path!r}, materialized={self.materialized}, "
            f"create_cfg={self.config_json!r})"
        )

    @property
    def _real(self) -> NativeVaeHandle | None:
        """Backward-compatible alias for the materialized inner NativeVaeHandle."""
        return self._handle

    @_real.setter
    def _real(self, value: NativeVaeHandle | None) -> None:
        self._handle = value

    @property
    def _destroyed(self) -> bool:
        return self._closed

    @_destroyed.setter
    def _destroyed(self, value: bool) -> None:
        self._closed = bool(value)

    @property
    def create_cfg(self) -> dict[str, Any]:
        return self.config_json

    @property
    def is_materialized(self) -> bool:
        return (not self._closed) and self._handle is not None and self._handle.vae is not None

    @property
    def materialized(self) -> bool:
        return self.is_materialized

    @property
    def vae(self) -> ctypes.c_void_p | int | None:
        h = self._handle
        return None if (self._closed or h is None) else h.vae

    def _is_closed(self) -> bool:
        h = self._handle
        return self._closed or (h is not None and h.vae is None)

    def _require_not_closed(self, op: str) -> None:
        if self._is_closed():
            raise RuntimeError(f"LazyNativeVaeHandle.{op}: native VAE handle has been closed")

    def _require_live(self, op: str) -> ctypes.c_void_p | int:
        self._require_not_closed(op)
        h = self._handle
        if h is None:
            raise RuntimeError(f"LazyNativeVaeHandle.{op}: native VAE handle is not materialized")
        return h._require_live(op)

    def materialize(self) -> NativeVaeHandle:
        with self._lock:
            if self._closed or (self._handle is not None and self._handle.vae is None):
                raise RuntimeError("LazyNativeVaeHandle is already closed")
            if self._handle is None:
                cfg_arg = (
                    dict(self.config_json)
                    if self._wire_config_resolver is not None
                    else _build_wire_vae_cfg(self.config_json, self._secret_api_key)
                )
                created = NativeVaeHandle.create(
                    self.lib,
                    weights_path=self.weights_path,
                    device_id=self.device_id,
                    config_json=cfg_arg,
                    require_v027=self.require_v027,
                    on_before_create=self._on_before_create,
                    wire_config_resolver=self._wire_config_resolver,
                )
                if self._closed:
                    created.destroy()
                    raise RuntimeError("LazyNativeVaeHandle is already closed")
                self._handle = created
            return self._handle

    def ensure(self) -> NativeVaeHandle:
        return self.materialize()

    def migrate_device(self, new_dev_id: int) -> None:
        dev = _w._validate_nonneg_int32(new_dev_id, field="device_id")
        with self._lock:
            if self._closed or (self._handle is not None and self._handle.vae is None):
                raise RuntimeError("LazyNativeVaeHandle.migrate_device(): native VAE handle is closed")
            if dev == self.device_id:
                return
            old_real = self._handle
            if old_real is None:
                self.device_id = dev
                return
            lib = old_real.lib
            wpath = old_real.weights_path
            if self._wire_config_resolver is not None:
                cfg: Any = dict(old_real.create_cfg)
            else:
                secret = getattr(old_real, "_secret_api_key", None) or self._secret_api_key
                cfg = _build_wire_vae_cfg(old_real.create_cfg, secret)
            self._handle = None
            old_real.destroy()
            new_real = NativeVaeHandle.create(
                lib,
                weights_path=wpath,
                device_id=dev,
                config_json=cfg,
                require_v027=self.require_v027,
                on_before_create=self._on_before_create,
                wire_config_resolver=self._wire_config_resolver,
            )
            if self._closed:
                new_real.destroy()
                raise RuntimeError("LazyNativeVaeHandle.migrate_device(): native VAE handle is closed")
            self.device_id = dev
            self._handle = new_real

    def estimate_vram(self) -> ColdNeed:
        cfg_arg = (
            dict(self.config_json)
            if self._wire_config_resolver is not None
            else _build_wire_vae_cfg(self.config_json, self._secret_api_key)
        )
        return NativeVaeHandle.estimate_vram(
            self.lib,
            weights_path=self.weights_path,
            device_id=self.device_id,
            config_json=cfg_arg,
            _secret_api_key=self._secret_api_key,
            on_before_create=self._on_before_create,
            wire_config_resolver=self._wire_config_resolver,
        )

    def resident_vram_bytes(self) -> int:
        with self._lock:
            return 0 if (self._closed or self._handle is None) else self._handle.resident_vram_bytes()

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        req = _w._validate_unload_bytes_uint64(bytes_requested)
        with self._lock:
            real = None if self._closed else self._handle
            if real is None:
                return 0
            return real.unload_vram(req)

    def new_decode_params(self) -> QFVaeDecodeParams:
        if self._handle is not None:
            return self._handle.new_decode_params()
        factory = getattr(self.lib, "qf_default_vae_decode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeParams):
            params = QFVaeDecodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def new_encode_params(self) -> QFVaeEncodeParams:
        if self._handle is not None:
            return self._handle.new_encode_params()
        factory = getattr(self.lib, "qf_default_vae_encode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeEncodeParams):
            params = QFVaeEncodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        return params

    def query_output_shape(self, params: QFVaeDecodeParams) -> tuple[tuple[int, int, int, int, int], int]:
        return self.materialize().query_output_shape(params)

    def decode(self, params: QFVaeDecodeParams) -> None:
        self.materialize().decode(params)

    def has_encoder(self) -> bool:
        return self.materialize().has_encoder()

    def query_encode_output_shape(
        self, params: QFVaeEncodeParams
    ) -> tuple[tuple[int, int, int, int, int], int]:
        return self.materialize().query_encode_output_shape(params)

    def encode(self, params: QFVaeEncodeParams | None = None, **kwargs: Any) -> None:
        self.materialize().encode(params, **kwargs)

    def destroy_nonblocking(self) -> None:
        self._closed = True
        h = self.__dict__.get("_handle")
        if h is not None:
            h.destroy_nonblocking()

    def destroy(self) -> None:
        with self._lock:
            self._closed = True
            h = self._handle
            self._handle = None
        if h is not None:
            h.destroy()

    def __del__(self, _sys: Any = _UNSET) -> None:
        try:
            sys_mod = (getattr(self, "_sys", None) or globals().get("sys")) if _sys is _UNSET else _sys
            if sys_mod is None or sys_mod.is_finalizing():
                return
            h = self.__dict__.get("_handle")
            if h is not None:
                h.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> LazyNativeVaeHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()


class NativeAudioVaeHandle:
    """Model-agnostic L0 RAII owner of a native ``qf_audio_vae_t`` handle (#43..#52, #58..#63)."""

    @classmethod
    def create(
        cls,
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
    ) -> NativeAudioVaeHandle:
        if not bind_optional_audio_vae(lib):
            raise UnsupportedError("Loaded QuantFunc engine does not expose qf_audio_vae_* C-API")
        bind_optional_audio_vae_ex(lib)
        dev = _w._validate_nonneg_int32(device_id, field="device_id")
        factory = getattr(lib, "qf_default_audio_vae_create_params", None)
        p = factory() if callable(factory) else QFAudioVaeCreateParams()
        if not isinstance(p, QFAudioVaeCreateParams):
            p = QFAudioVaeCreateParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(QFAudioVaeCreateParams)
        w_bytes = _w._enc(weights_path)
        keep = [w_bytes]
        p.weights_path = w_bytes
        p.device_id = dev
        if config_json is not None:
            if isinstance(config_json, Mapping):
                c_bytes = json.dumps(dict(config_json), allow_nan=False, separators=(",", ":")).encode("utf-8")
            else:
                c_bytes = config_json.encode("utf-8") if isinstance(config_json, str) else bytes(config_json)
            if c_bytes:
                keep.append(c_bytes)
                p.config_json = c_bytes
            else:
                p.config_json = None
        else:
            p.config_json = None
        p._keep = keep
        _w._refresh_cache_dir_best_effort(config_json=p.config_json)
        handle = ctypes.c_void_p()
        st = lib.qf_audio_vae_create(ctypes.byref(p), ctypes.byref(handle))
        if st != QF_OK or not handle:
            raise_for_status(st if st != QF_OK else QF_ERR_INTERNAL, context="qf_audio_vae_create", detail=last_err(lib))
        _w._maybe_emit_free_wm_notice(lib, device_id=dev, config_json=p.config_json)
        return cls(lib, handle, device_id=dev, weights_path=os.fspath(weights_path))

    def __init__(
        self,
        lib: Any,
        audio_vae: ctypes.c_void_p | int | None,
        *,
        device_id: int = 0,
        weights_path: str = "",
    ) -> None:
        self.lib = lib
        self.audio_vae = audio_vae
        self.device_id = _w._validate_nonneg_int32(device_id, field="device_id")
        self.weights_path = weights_path
        self._destroy_lock = threading.RLock()
        self._lock = self._destroy_lock
        self._active_native_calls: int = 0
        self._last_resident_vram_bytes: int = 0
        self._retire_when_idle: bool = False
        self._destroying = False
        self._sys = sys
        if self.audio_vae is not None:
            _w.register_live_handle(self)

    def reference_audio_pending(self) -> bool:
        return False

    def _require_live(self, op: str) -> ctypes.c_void_p | int:
        if self.audio_vae is None:
            raise RuntimeError(f"NativeAudioVaeHandle.{op}: handle is closed")
        return self.audio_vae

    @contextlib.contextmanager
    def _native_call_guard(self):
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        with lock if lock is not None else contextlib.nullcontext():
            self._begin_native_call_locked()
        try:
            yield
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = self._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(self, "_retire_when_idle", False) and not getattr(self, "_destroying", False):
                self.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def query_info(self) -> QFAudioVaeInfo:
        bind_optional_audio_vae_ex(self.lib)
        if not has_native_audio_vae_ex_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine lacks qf_audio_vae_query_info (#60)")
        with self._native_call_guard():
            h = self._require_live("query_info")
            info = QFAudioVaeInfo()
            ctypes.memset(ctypes.byref(info), 0, ctypes.sizeof(info))
            info.struct_size = ctypes.sizeof(QFAudioVaeInfo)
            st = self.lib.qf_audio_vae_query_info(h, ctypes.byref(info))
            raise_for_status(st, context="qf_audio_vae_query_info", detail=last_err(self.lib))
            return info

    def new_decode_ex_params(self) -> QFAudioVaeDecodeExParams:
        factory = getattr(self.lib, "qf_default_audio_vae_decode_ex_params", None)
        p = factory() if callable(factory) else None
        if not isinstance(p, QFAudioVaeDecodeExParams):
            p = QFAudioVaeDecodeExParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(QFAudioVaeDecodeExParams)
        return p

    def new_encode_ex_params(self) -> QFAudioVaeEncodeExParams:
        factory = getattr(self.lib, "qf_default_audio_vae_encode_ex_params", None)
        p = factory() if callable(factory) else None
        if not isinstance(p, QFAudioVaeEncodeExParams):
            p = QFAudioVaeEncodeExParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(QFAudioVaeEncodeExParams)
        return p

    def query_output_shape(self, params: QFAudioVaeDecodeExParams) -> tuple[int, int, int]:
        if not has_native_audio_vae_ex_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine lacks qf_audio_vae_query_output_shape (#61)")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFAudioVaeDecodeExParams)
        with self._native_call_guard():
            h = self._require_live("query_output_shape")
            ch = ctypes.c_int32(0)
            ns = ctypes.c_int64(0)
            ob = ctypes.c_uint64(0)
            st = self.lib.qf_audio_vae_query_output_shape(
                h, ctypes.byref(params), ctypes.byref(ch), ctypes.byref(ns), ctypes.byref(ob)
            )
            raise_for_status(st, context="qf_audio_vae_query_output_shape", detail=last_err(self.lib))
            return (int(ch.value), int(ns.value), int(ob.value))

    def decode_ex(self, params: QFAudioVaeDecodeExParams) -> None:
        if not has_native_audio_vae_ex_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine lacks qf_audio_vae_decode_ex (#62)")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFAudioVaeDecodeExParams)
        with self._native_call_guard():
            h = self._require_live("decode_ex")
            st = self.lib.qf_audio_vae_decode_ex(h, ctypes.byref(params))
            raise_for_status(st, context="qf_audio_vae_decode_ex", detail=last_err(self.lib))

    def encode_ex(self, params: QFAudioVaeEncodeExParams) -> None:
        if not has_native_audio_vae_ex_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine lacks qf_audio_vae_encode_ex (#63)")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFAudioVaeEncodeExParams)
        with self._native_call_guard():
            h = self._require_live("encode_ex")
            st = self.lib.qf_audio_vae_encode_ex(h, ctypes.byref(params))
            raise_for_status(st, context="qf_audio_vae_encode_ex", detail=last_err(self.lib))

    def resident_vram_bytes(self) -> int:
        """Query currently resident audio VAE VRAM bytes via ``qf_audio_vae_resident_vram_bytes``."""
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        res_val = 0
        with lock if lock is not None else contextlib.nullcontext():
            ptr = self.audio_vae
            if ptr is None or getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
                return 0
            fn = getattr(self.lib, "qf_audio_vae_resident_vram_bytes", None)
            if not callable(fn):
                raise UnsupportedError("Loaded QuantFunc engine lacks qf_audio_vae_resident_vram_bytes")
            self._begin_native_call_locked()
        try:
            out = ctypes.c_uint64(0)
            st = fn(ptr, ctypes.byref(out))
            raise_for_status(st, context="qf_audio_vae_resident_vram_bytes", detail=last_err(self.lib))
            res_val = int(out.value)
            self._last_resident_vram_bytes = res_val
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = self._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(self, "_retire_when_idle", False) and not getattr(self, "_destroying", False):
                self.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
        return res_val

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        """Release up to ``bytes_requested`` bytes of audio VAE VRAM via ``qf_audio_vae_unload_vram``."""
        req = _w._validate_unload_bytes_uint64(bytes_requested)
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        freed_val = 0
        with lock if lock is not None else contextlib.nullcontext():
            ptr = self.audio_vae
            if ptr is None or getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
                return 0
            fn = getattr(self.lib, "qf_audio_vae_unload_vram", None)
            if not callable(fn):
                raise UnsupportedError("Loaded QuantFunc engine lacks qf_audio_vae_unload_vram")
            self._begin_native_call_locked()
        try:
            freed = ctypes.c_uint64(0)
            st = fn(ptr, req, ctypes.byref(freed))
            raise_for_status(st, context="qf_audio_vae_unload_vram", detail=last_err(self.lib))
            freed_val = int(freed.value)
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = self._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(self, "_retire_when_idle", False) and not getattr(self, "_destroying", False):
                self.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
        return freed_val

    def destroy(self) -> None:
        self._run_destroy_scope(nonblocking=False, suppress_errors=False)

    def _destroy_for_shutdown(self) -> None:
        self._run_destroy_scope(nonblocking=False, suppress_errors=True)

    def _run_destroy_scope(self, *, nonblocking: bool = False, suppress_errors: bool = False) -> None:
        destroyed = False
        _w._enter_destroy_scope()
        try:
            acquired = self._destroy_lock.acquire(blocking=not nonblocking)
            if not acquired:
                return
            try:
                if self._destroying or self.audio_vae is None:
                    return
                if int(getattr(self, "_active_native_calls", 0)) > 0:
                    self._retire_when_idle = True
                    return
                self._destroying = True
                destroyed = True
                try:
                    h = self.audio_vae
                    self.audio_vae = None
                    destroy_fn = getattr(getattr(self, "lib", None), "qf_audio_vae_destroy", None)
                    if h is not None and callable(destroy_fn):
                        destroy_fn(h)
                except Exception:  # noqa: BLE001
                    if not suppress_errors:
                        raise
                finally:
                    self._destroying = False
            finally:
                self._destroy_lock.release()
        finally:
            pending_flush = _w._exit_destroy_scope()
            if destroyed:
                pending_flush.append((self, True, False))
            if pending_flush:
                _w._queue_or_flush_discards(pending_flush)
            _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def _begin_native_call_locked(self) -> None:
        if getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
            raise RuntimeError("NativeAudioVaeHandle: native handle is retiring or closed")
        self._active_native_calls = int(getattr(self, "_active_native_calls", 0)) + 1

    def _end_native_call_locked(self) -> bool:
        self._active_native_calls = max(0, int(getattr(self, "_active_native_calls", 1)) - 1)
        if (
            self._active_native_calls == 0
            and getattr(self, "_retire_when_idle", False)
            and not getattr(self, "_destroying", False)
        ):
            return self._enqueue_raw_c_retirement_locked()
        return False

    def _enqueue_raw_c_retirement_locked(self) -> bool:
        h = getattr(self, "audio_vae", None)
        if h is None or getattr(self, "_destroying", False):
            return False
        self._destroying = True
        try:
            self.audio_vae = None
            _w._enqueue_deferred_raw_c_destroy(getattr(self, "lib", None), "qf_audio_vae_destroy", h)
            return True
        finally:
            self._destroying = False

    def destroy_nonblocking(self) -> None:
        """CWE-416-safe Dekker non-blocking retirement suitable for GC ``__del__``.

        Strictly enqueues raw C pointer(s) onto ``_DEFERRED_RAW_C_DESTROYS`` without
        synchronously executing C++ destructors inside ``__del__``.
        """
        if getattr(self, "_destroying", False) or getattr(self, "audio_vae", None) is None:
            return
        self._retire_when_idle = True
        acquired = self._destroy_lock.acquire(blocking=False)
        if not acquired:
            return
        try:
            if getattr(self, "_destroying", False) or int(getattr(self, "_active_native_calls", 0)) > 0:
                return
            if getattr(self, "audio_vae", None) is None:
                self._retire_when_idle = False
                return
            self._enqueue_raw_c_retirement_locked()
        finally:
            self._destroy_lock.release()

    def __del__(self, _sys: Any = _UNSET) -> None:
        try:
            sys_mod = (getattr(self, "_sys", None) or globals().get("sys")) if _sys is _UNSET else _sys
            if sys_mod is None or sys_mod.is_finalizing():
                return
            self.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> NativeAudioVaeHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()

