"""L2 base transformer session execution & error-recovery mixin."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any


class SessionExecutionMixin:
    """Auto-session exception safety (try/except BaseException -> _abort_auto_session_noexcept)."""

    @contextlib.contextmanager
    def _guarded_auto_session_call(self) -> Iterator[None]:
        """Serialize concurrent callers via short-locked slot and abort auto-session on any BaseException."""
        self._acquire_session_slot()  # type: ignore[attr-defined]
        try:
            yield
        except BaseException:
            self._abort_auto_session_noexcept()  # type: ignore[attr-defined]
            raise
        finally:
            self._release_session_slot()  # type: ignore[attr-defined]


__all__ = ["SessionExecutionMixin"]
