"""L0 RAII latent upscaler handle (NativeUpscalerHandle)."""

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


class NativeUpscalerHandle:
    """Model-agnostic L0 RAII owner of a native ``qf_upscaler_t`` handle (#64..#71)."""

    @classmethod
    def create(
        cls,
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
        _pool_managed: bool = False,
    ) -> NativeUpscalerHandle:
        if not bind_optional_upscaler(lib) or not has_native_upscaler_api(lib):
            raise UnsupportedError("Loaded QuantFunc engine does not expose qf_upscaler_* C-API (#64..#71)")
        dev = _w._validate_nonneg_int32(device_id, field="device_id")
        factory = getattr(lib, "qf_default_upscaler_create_params", None)
        p = factory() if callable(factory) else None
        if not isinstance(p, QFUpscalerCreateParams):
            p = QFUpscalerCreateParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(QFUpscalerCreateParams)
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
        st = lib.qf_upscaler_create(ctypes.byref(p), ctypes.byref(handle))
        if st != QF_OK or not handle:
            raise_for_status(st if st != QF_OK else QF_ERR_INTERNAL, context="qf_upscaler_create", detail=last_err(lib))
        _w._maybe_emit_free_wm_notice(lib, device_id=dev, config_json=p.config_json)
        return cls(
            lib,
            handle,
            device_id=dev,
            weights_path=os.fspath(weights_path),
            _pool_managed=bool(_pool_managed),
        )

    def __init__(
        self,
        lib: Any,
        upscaler: ctypes.c_void_p | int | None,
        *,
        device_id: int = 0,
        weights_path: str = "",
        _pool_managed: bool = False,
    ) -> None:
        self.lib = lib
        self.upscaler = upscaler
        self.device_id = _w._validate_nonneg_int32(device_id, field="device_id")
        self.weights_path = weights_path
        self._pool_managed: bool = bool(_pool_managed)
        self._borrow_count: int = 0
        self._destroy_lock = threading.RLock()
        self._lock = self._destroy_lock
        self._active_native_calls: int = 0
        self._last_resident_vram_bytes: int = 0
        self._retire_when_idle: bool = False
        self._destroying = False
        self._sys = sys
        if self.upscaler is not None:
            _w.register_live_handle(self)

    def acquire_borrow(self) -> bool:
        """Acquire a borrow reference preventing premature destruction while in use."""
        lock = getattr(self, "_destroy_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            if (
                self.upscaler is None
                or getattr(self, "_destroying", False)
                or getattr(self, "_retire_when_idle", False)
            ):
                return False
            self._borrow_count = int(getattr(self, "_borrow_count", 0)) + 1
            return True

    def release_borrow(self) -> None:
        """Release a borrow reference and complete deferred destruction if retired."""
        lock = getattr(self, "_destroy_lock", None)
        should_destroy = False
        with lock if lock is not None else contextlib.nullcontext():
            self._borrow_count = max(0, int(getattr(self, "_borrow_count", 1)) - 1)
            if (
                self._borrow_count == 0
                and int(getattr(self, "_active_native_calls", 0)) == 0
                and getattr(self, "_retire_when_idle", False)
                and not getattr(self, "_destroying", False)
                and self.upscaler is not None
            ):
                should_destroy = True
        if should_destroy:
            self.destroy()

    def reference_audio_pending(self) -> bool:
        return False

    def new_run_params(self) -> QFUpscalerRunParams:
        factory = getattr(self.lib, "qf_default_upscaler_run_params", None)
        p = factory() if callable(factory) else None
        if not isinstance(p, QFUpscalerRunParams):
            p = QFUpscalerRunParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(QFUpscalerRunParams)
        return p

    def run(self, params: QFUpscalerRunParams) -> None:
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        with lock if lock is not None else contextlib.nullcontext():
            ptr = self.upscaler
            if ptr is None:
                raise RuntimeError("NativeUpscalerHandle.run: handle is closed")
            self._begin_native_call_locked()
        try:
            if not params.struct_size:
                params.struct_size = ctypes.sizeof(QFUpscalerRunParams)
            st = self.lib.qf_upscaler_run(ptr, ctypes.byref(params))
            raise_for_status(st, context="qf_upscaler_run", detail=last_err(self.lib))
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = self._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(self, "_retire_when_idle", False) and not getattr(self, "_destroying", False):
                self.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def resident_vram_bytes(self) -> int:
        """Query currently resident upscaler VRAM bytes via ``qf_upscaler_resident_vram_bytes``."""
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        res_val = 0
        with lock if lock is not None else contextlib.nullcontext():
            ptr = self.upscaler
            if ptr is None or getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
                return 0
            fn = getattr(self.lib, "qf_upscaler_resident_vram_bytes", None)
            if not callable(fn):
                raise UnsupportedError("Loaded QuantFunc engine lacks qf_upscaler_resident_vram_bytes")
            self._begin_native_call_locked()
        try:
            out = ctypes.c_uint64(0)
            st = fn(ptr, ctypes.byref(out))
            raise_for_status(st, context="qf_upscaler_resident_vram_bytes", detail=last_err(self.lib))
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
        """Release up to ``bytes_requested`` bytes of upscaler VRAM via ``qf_upscaler_unload_vram``."""
        req = _w._validate_unload_bytes_uint64(bytes_requested)
        lock = getattr(self, "_destroy_lock", None)
        enqueued = False
        freed_val = 0
        with lock if lock is not None else contextlib.nullcontext():
            ptr = self.upscaler
            if ptr is None or getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
                return 0
            fn = getattr(self.lib, "qf_upscaler_unload_vram", None)
            if not callable(fn):
                raise UnsupportedError("Loaded QuantFunc engine lacks qf_upscaler_unload_vram")
            self._begin_native_call_locked()
        try:
            freed = ctypes.c_uint64(0)
            st = fn(ptr, req, ctypes.byref(freed))
            raise_for_status(st, context="qf_upscaler_unload_vram", detail=last_err(self.lib))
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
                if self._destroying or self.upscaler is None:
                    return
                if (
                    int(getattr(self, "_active_native_calls", 0)) > 0
                    or int(getattr(self, "_borrow_count", 0)) > 0
                ):
                    self._retire_when_idle = True
                    return
                self._destroying = True
                destroyed = True
                try:
                    h = self.upscaler
                    self.upscaler = None
                    destroy_fn = getattr(getattr(self, "lib", None), "qf_upscaler_destroy", None)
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
            raise RuntimeError("NativeUpscalerHandle: native handle is retiring or closed")
        self._active_native_calls = int(getattr(self, "_active_native_calls", 0)) + 1

    def _end_native_call_locked(self) -> bool:
        self._active_native_calls = max(0, int(getattr(self, "_active_native_calls", 1)) - 1)
        if (
            self._active_native_calls == 0
            and int(getattr(self, "_borrow_count", 0)) == 0
            and getattr(self, "_retire_when_idle", False)
            and not getattr(self, "_destroying", False)
        ):
            return self._enqueue_raw_c_retirement_locked()
        return False

    def _enqueue_raw_c_retirement_locked(self) -> bool:
        h = getattr(self, "upscaler", None)
        if h is None or getattr(self, "_destroying", False):
            return False
        self._destroying = True
        try:
            self.upscaler = None
            _w._enqueue_deferred_raw_c_destroy(getattr(self, "lib", None), "qf_upscaler_destroy", h)
            return True
        finally:
            self._destroying = False

    def destroy_nonblocking(self) -> None:
        """CWE-416-safe Dekker non-blocking retirement suitable for GC ``__del__``.

        Strictly enqueues raw C pointer(s) onto ``_DEFERRED_RAW_C_DESTROYS`` without
        synchronously executing C++ destructors inside ``__del__``.
        """
        if getattr(self, "_destroying", False) or getattr(self, "upscaler", None) is None:
            return
        self._retire_when_idle = True
        acquired = self._destroy_lock.acquire(blocking=False)
        if not acquired:
            return
        try:
            if (
                getattr(self, "_destroying", False)
                or int(getattr(self, "_active_native_calls", 0)) > 0
                or int(getattr(self, "_borrow_count", 0)) > 0
            ):
                return
            if getattr(self, "upscaler", None) is None:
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

    def __enter__(self) -> NativeUpscalerHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()

