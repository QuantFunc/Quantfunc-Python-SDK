"""L0 RAII handle for native FastCLIP (`qf_clip_t`, #86..#94) with CWE-416-safe Dekker GC retirement."""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Any

from ..capi import QF_UINT64_MAX, QFClipEncodeParams, QFClipInfo
from ..errors import raise_for_status
from ..loader import last_err
from . import wire_transport as _w

_UNSET = object()


class NativeClipHandle:
    """Thread-safe RAII owner of a native ``qf_clip_t`` handle with UAF-free ``destroy_nonblocking()``."""

    def __init__(
        self,
        lib: Any,
        clip_ptr: ctypes.c_void_p | int | None,
        *,
        device_id: int = 0,
    ) -> None:
        self.lib = lib
        self._raw_ptr: ctypes.c_void_p | int | None = clip_ptr
        self.device_id = int(device_id)
        self._lock = threading.RLock()
        self._destroy_lock = self._lock
        self._active_native_calls: int = 0
        self._last_resident_vram_bytes: int = 0
        self._retire_when_idle: bool = False
        self._destroying: bool = False
        self._sys = sys
        if self._raw_ptr is not None:
            _w.register_live_handle(self)

    @property
    def clip(self) -> ctypes.c_void_p | int | None:
        return self._raw_ptr

    @clip.setter
    def clip(self, value: ctypes.c_void_p | int | None) -> None:
        self._raw_ptr = value

    def _begin_native_call_locked(self) -> ctypes.c_void_p | int:
        if self._destroying or self._retire_when_idle or self._raw_ptr is None:
            raise RuntimeError("NativeClipHandle: native clip handle is retiring or closed")
        self._active_native_calls += 1
        return self._raw_ptr

    def _end_native_call_locked(self) -> bool:
        self._active_native_calls = max(0, self._active_native_calls - 1)
        if self._active_native_calls == 0 and self._retire_when_idle and not self._destroying:
            return self._enqueue_raw_c_retirement_locked()
        return False

    def _enqueue_raw_c_retirement_locked(self) -> bool:
        raw = self._raw_ptr
        if raw is None or self._destroying:
            return False
        self._destroying = True
        try:
            self._raw_ptr = None
            _w._enqueue_deferred_raw_c_destroy(self.lib, "qf_clip_destroy", raw)
            return True
        finally:
            self._destroying = False

    def _post_release_dekker_drain(self, enqueued: bool) -> None:
        if enqueued:
            _w._drain_deferred_raw_c_destroys(suppress_errors=True)
        if self._retire_when_idle and not self._destroying and self._raw_ptr is not None:
            self.destroy_nonblocking()
            _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def get_info(self) -> QFClipInfo:
        enqueued = False
        info = QFClipInfo()
        with self._lock:
            ptr = self._begin_native_call_locked()
        try:
            info.struct_size = ctypes.sizeof(QFClipInfo)
            st = int(self.lib.qf_clip_get_info(ptr, ctypes.byref(info)))
            raise_for_status(st, context="qf_clip_get_info", detail=last_err(self.lib))
        finally:
            with self._lock:
                enqueued = self._end_native_call_locked()
            self._post_release_dekker_drain(enqueued)
        return info

    def encode(self, params: QFClipEncodeParams) -> None:
        enqueued = False
        with self._lock:
            ptr = self._begin_native_call_locked()
        try:
            st = int(self.lib.qf_clip_encode(ptr, ctypes.byref(params)))
            raise_for_status(st, context="qf_clip_encode", detail=last_err(self.lib))
        finally:
            with self._lock:
                enqueued = self._end_native_call_locked()
            self._post_release_dekker_drain(enqueued)

    def set_runtime_options(
        self,
        attn_mode: int,
        sparse_mode: int,
        graph_mode: int,
        vram_budget_mb: int,
    ) -> None:
        enqueued = False
        with self._lock:
            ptr = self._begin_native_call_locked()
        try:
            st = int(
                self.lib.qf_clip_set_runtime_options(
                    ptr,
                    int(attn_mode),
                    int(sparse_mode),
                    int(graph_mode),
                    int(vram_budget_mb),
                )
            )
            raise_for_status(st, context="qf_clip_set_runtime_options", detail=last_err(self.lib))
        finally:
            with self._lock:
                enqueued = self._end_native_call_locked()
            self._post_release_dekker_drain(enqueued)

    def reference_audio_pending(self) -> bool:
        return False

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
    ) -> int:
        if mode == "release_all":
            try:
                before = self.resident_vram_bytes()
            except Exception:  # noqa: BLE001
                before = 0
            self.destroy()
            return int(before)
        if bytes_requested is not None and int(bytes_requested) == 0:
            return 0
        enqueued = False
        freed_val = 0
        with self._lock:
            if self._raw_ptr is None or self._destroying or self._retire_when_idle:
                return 0
            ptr = self._begin_native_call_locked()
        try:
            freed = ctypes.c_uint64(0)
            st = int(self.lib.qf_clip_unload_vram(ptr, ctypes.byref(freed)))
            raise_for_status(st, context="qf_clip_unload_vram", detail=last_err(self.lib))
            freed_val = int(freed.value)
        finally:
            with self._lock:
                enqueued = self._end_native_call_locked()
            self._post_release_dekker_drain(enqueued)
        return freed_val

    def resident_vram_bytes(self) -> int:
        enqueued = False
        res_val = 0
        with self._lock:
            if self._raw_ptr is None or self._destroying or self._retire_when_idle:
                return 0
            ptr = self._begin_native_call_locked()
        try:
            out = ctypes.c_uint64(0)
            st = int(self.lib.qf_clip_resident_vram_bytes(ptr, ctypes.byref(out)))
            raise_for_status(st, context="qf_clip_resident_vram_bytes", detail=last_err(self.lib))
            res_val = int(out.value)
            self._last_resident_vram_bytes = res_val
        finally:
            with self._lock:
                enqueued = self._end_native_call_locked()
            self._post_release_dekker_drain(enqueued)
        return res_val

    def get_stats(self, buf_cap: int = 8192) -> str:
        enqueued = False
        out_str = ""
        with self._lock:
            if self._raw_ptr is None or self._destroying or self._retire_when_idle:
                return "{}"
            ptr = self._begin_native_call_locked()
        try:
            buf = ctypes.create_string_buffer(buf_cap)
            out_len = ctypes.c_size_t(0)
            st = int(self.lib.qf_clip_get_stats(ptr, buf, ctypes.c_size_t(buf_cap), ctypes.byref(out_len)))
            raise_for_status(st, context="qf_clip_get_stats", detail=last_err(self.lib))
            n = min(buf_cap, max(0, int(out_len.value)))
            out_str = buf.raw[:n].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        finally:
            with self._lock:
                enqueued = self._end_native_call_locked()
            self._post_release_dekker_drain(enqueued)
        return out_str

    def destroy_nonblocking(self) -> None:
        """CWE-416-safe Dekker non-blocking retirement suitable for GC ``__del__``.

        Strictly enqueues raw C pointer(s) onto ``_DEFERRED_RAW_C_DESTROYS`` without
        synchronously executing C++ destructors or acquiring ``_LIVE_HANDLES_LOCK`` inside ``__del__``.
        """
        if self._destroying:
            return
        # Dekker store-before-trylock: publish retirement intent BEFORE acquire(blocking=False)
        self._retire_when_idle = True
        acquired = self._lock.acquire(blocking=False)
        if not acquired:
            return
        try:
            if self._destroying or self._active_native_calls > 0:
                return
            if self._raw_ptr is None:
                self._retire_when_idle = False
                return
            self._enqueue_raw_c_retirement_locked()
        finally:
            self._lock.release()

    def destroy(self) -> None:
        """Blocking deterministic retirement of the native ``qf_clip_t`` handle."""
        destroyed = False
        raw: Any = None
        destroy_fn: Any = None
        _w._enter_destroy_scope()
        try:
            with self._lock:
                self._retire_when_idle = True
                if self._destroying or self._raw_ptr is None:
                    return
                if self._active_native_calls > 0:
                    return
                self._destroying = True
                destroyed = True
                raw = self._raw_ptr
                self._raw_ptr = None
                destroy_fn = getattr(self.lib, "qf_clip_destroy", None)
            try:
                if raw is not None and callable(destroy_fn):
                    destroy_fn(raw)
            finally:
                with self._lock:
                    self._destroying = False
        finally:
            pending_flush = _w._exit_destroy_scope()
            if destroyed:
                pending_flush.append((self, True, False))
            if pending_flush:
                _w._queue_or_flush_discards(pending_flush)
            _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def close(self) -> None:
        self.destroy()

    def _destroy_for_shutdown(self) -> None:
        try:
            self.destroy()
        except Exception:  # noqa: BLE001
            pass

    def __del__(self, _sys: Any = _UNSET) -> None:
        try:
            sys_mod = (getattr(self, "_sys", None) or globals().get("sys")) if _sys is _UNSET else _sys
            if sys_mod is None or sys_mod.is_finalizing():
                return
            self.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> NativeClipHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()


__all__ = ["NativeClipHandle"]
