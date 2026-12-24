"""L2 base transformer locking, 5-level lock hierarchy, non-blocking unload_vram, and auto-session abort.

Global Partial-Order Lock Hierarchy (strictly acyclic):
    ServingPipeline._lock
      < QuantFuncBaseTransformer._instance_lock (RLock)
      < handle._destroy_lock (RLock)
      < _LIVE_HANDLES_LOCK (RLock)
      < _AUTH_SYNC_LOCK (Lock)
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any

from quantfunc.core.memory import validate_unload_bytes, validate_unload_mode
from quantfunc.native.capi import QF_UINT64_MAX

logger = logging.getLogger(__name__)
_UNSET = object()


class LockingMixin:
    """Short-critical-section instance locking, non-blocking VRAM unload, and UAF-free GC retirement."""

    def _init_instance_locking(self) -> None:
        self._instance_lock: threading.RLock = threading.RLock()
        self._session_cond: threading.Condition = threading.Condition(self._instance_lock)
        self._active_session_owner_tid: int | None = None
        self._in_session_op_depth: int = 0
        self._sys = sys

    def _acquire_session_slot(self, *, timeout: float | None = None) -> bool:
        """Acquire logical ownership of the transformer's active session WITHOUT holding _instance_lock across kernels."""
        tid = threading.get_ident()
        cond = getattr(self, "_session_cond", None)
        if cond is None:
            return True
        with cond:
            while self._active_session_owner_tid not in (None, tid):
                if not cond.wait(timeout=timeout):
                    return False
            self._active_session_owner_tid = tid
            return True

    def _release_session_slot(self) -> None:
        tid = threading.get_ident()
        cond = getattr(self, "_session_cond", None)
        if cond is None:
            return
        with cond:
            if self._active_session_owner_tid == tid:
                self._active_session_owner_tid = None
                cond.notify_all()

    def _abort_auto_session_noexcept(self) -> None:
        """Abort an auto-opened session on BaseException without masking the original error."""
        try:
            self._end_session_if_open()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._release_session_slot()

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
        nonblocking: bool = False,
    ) -> int:
        """Unload up to bytes_requested of engine GPU memory, closing any open session first.

        When ``nonblocking=True``: acquires ``_instance_lock`` non-blockingly and immediately
        returns ``0`` if contended or if a native session is currently open.
        """
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        lock = getattr(self, "_instance_lock", None)
        acquired = False
        slot_owned = False
        if nonblocking:
            if lock is not None:
                acquired = lock.acquire(blocking=False)
                if not acquired:
                    return 0
        else:
            # Wait for any in-flight cross-thread session step to release its logical session slot
            # BEFORE acquiring _instance_lock to wipe scratch or close the session.
            cond = getattr(self, "_session_cond", None)
            if cond is not None and getattr(self, "_active_session_owner_tid", None) != threading.get_ident():
                self._acquire_session_slot()
                slot_owned = True
            if lock is not None:
                acquired = lock.acquire(blocking=True)
        try:
            hdl = getattr(self, "_handle", None)
            if hdl is None:
                return 0
            if nonblocking and (
                int(getattr(self, "_in_session_op_depth", 0)) > 0
                or getattr(hdl, "current_session", None) is not None
                or getattr(self, "_active_session_owner_tid", None) is not None
            ):
                return 0
            self._clear_pre_unload_transient_state()  # type: ignore[attr-defined]

            pending = False
            ref_fn = getattr(hdl, "reference_audio_pending", None)
            if callable(ref_fn):
                try:
                    pending = bool(ref_fn())
                except Exception:  # noqa: BLE001
                    pending = True
            if eff_mode == "release_all":
                if not pending:
                    try:
                        before = self.resident_vram_bytes()  # type: ignore[attr-defined]
                    except Exception:  # noqa: BLE001
                        before = 0
                    self.close()  # type: ignore[attr-defined]
                    return int(before)
                logger.warning(
                    "%s.unload_vram(mode='release_all'): skipping close because reference audio is pending; "
                    "downgrading to offload_to_ram.",
                    type(self).__name__,
                )
                req = QF_UINT64_MAX
            res = self._end_session_if_open()  # type: ignore[attr-defined]
            if isinstance(res, tuple) and len(res) >= 2 and not bool(res[1]):
                logger.warning(
                    "%s.unload_vram: _end_session_if_open() failed; skipping unload_vram to avoid BUSY/unsafe unload.",
                    type(self).__name__,
                )
                return 0
            if getattr(self, "_handle", None) is None:
                return 0
            return int(self._handle.unload_vram(req))  # type: ignore[attr-defined]
        finally:
            if acquired and lock is not None:
                lock.release()
            if slot_owned:
                self._release_session_slot()

    def __del__(self, _sys: Any = _UNSET) -> None:
        try:
            sys_mod = (getattr(self, "_sys", None) or globals().get("sys")) if _sys is _UNSET else _sys
            if sys_mod is None or sys_mod.is_finalizing():
                return
            hdl = self.__dict__.get("_handle")
            if hdl is not None:
                hdl.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass


__all__ = ["LockingMixin"]
