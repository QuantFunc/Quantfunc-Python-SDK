"""L1 model-agnostic runtime protocols decoupling L3 sampling and L3 accelerate (zero upward or peer imports).

Backed directly by L1 ``quantfunc.core._pipe_hooks`` and ``quantfunc.core._pipe_serving`` so cold imports
of ``quantfunc.sampling.runner`` are 100% thread-safe and never degrade to silent no-op fallbacks or
perform upward L1->L3 dynamic imports.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Protocol, runtime_checkable

from quantfunc.core import _pipe_hooks as _hooks
from quantfunc.core import _pipe_serving as _serving


@runtime_checkable
class StepObserverProtocol(Protocol):
    """Protocol for observing scheduler/pipeline steps and managing session hooks."""

    def get_hook_state(self, pipe: Any) -> Any: ...

    def attach_session_hooks(
        self,
        pipe: Any,
        *,
        primary_scheduler: Any | None = None,
    ) -> Any: ...

    def bind_scheduler(
        self,
        pipe: Any,
        scheduler: Any | None,
    ) -> Any: ...

    def pipe_session(
        self,
        pipe: Any,
    ) -> contextlib.AbstractContextManager[Any]: ...


@runtime_checkable
class StageResourceCoordinatorProtocol(Protocol):
    """Protocol for snapshotting, applying, and restoring per-stage runtime overrides."""

    def snapshot_cache(self, transformer: Any) -> Any: ...

    def snapshot_loras(self, transformer: Any) -> Any: ...

    def apply_runtime_overrides(
        self,
        pipe: Any,
        overrides: Any,
        **kwargs: Any,
    ) -> Any: ...

    def restore_runtime_overrides(self, saved_records: Any) -> None: ...


class _CoreStepObserver:
    """Default L1 StepObserverProtocol backed directly by ``quantfunc.core._pipe_hooks``."""

    def get_hook_state(self, pipe: Any) -> Any:
        return _hooks._get_hook_state(pipe)

    def attach_session_hooks(
        self,
        pipe: Any,
        *,
        primary_scheduler: Any | None = None,
    ) -> Any:
        return _hooks.attach_session_hooks(pipe, primary_scheduler=primary_scheduler)

    def bind_scheduler(
        self,
        pipe: Any,
        scheduler: Any | None,
    ) -> Any:
        return _hooks.bind_scheduler_to_pipe(pipe, scheduler)

    def pipe_session(self, pipe: Any) -> contextlib.AbstractContextManager[Any]:
        return _hooks.pipe_session(pipe)


class _CoreStageResourceCoordinator:
    """Default L1 StageResourceCoordinatorProtocol backed directly by ``quantfunc.core._pipe_serving``."""

    def snapshot_cache(self, transformer: Any) -> Any:
        return _serving.snapshot_cache(transformer)

    def snapshot_loras(self, transformer: Any) -> Any:
        return _serving.snapshot_loras(transformer)

    def apply_runtime_overrides(
        self,
        pipe: Any,
        overrides: Any,
        **kwargs: Any,
    ) -> Any:
        return _serving.apply_runtime_overrides(pipe, overrides, **kwargs)

    def restore_runtime_overrides(self, saved_records: Any) -> None:
        _serving.restore_runtime_overrides(saved_records)


_PROVIDER_LOCK = threading.RLock()
_STEP_OBSERVER: StepObserverProtocol = _CoreStepObserver()
_STAGE_COORDINATOR: StageResourceCoordinatorProtocol = _CoreStageResourceCoordinator()


def register_step_observer(observer: StepObserverProtocol) -> None:
    """Register a custom step/session hook observer."""
    global _STEP_OBSERVER
    with _PROVIDER_LOCK:
        _STEP_OBSERVER = observer


def get_step_observer() -> StepObserverProtocol:
    """Return the active step/session hook observer (always live, zero cold-start race)."""
    with _PROVIDER_LOCK:
        return _STEP_OBSERVER


def register_stage_resource_coordinator(coordinator: StageResourceCoordinatorProtocol) -> None:
    """Register a custom stage resource coordinator."""
    global _STAGE_COORDINATOR
    with _PROVIDER_LOCK:
        _STAGE_COORDINATOR = coordinator


def get_stage_resource_coordinator() -> StageResourceCoordinatorProtocol:
    """Return the active stage resource coordinator (always live, zero cold-start race)."""
    with _PROVIDER_LOCK:
        return _STAGE_COORDINATOR


__all__ = [
    "StepObserverProtocol",
    "StageResourceCoordinatorProtocol",
    "register_step_observer",
    "get_step_observer",
    "register_stage_resource_coordinator",
    "get_stage_resource_coordinator",
]
