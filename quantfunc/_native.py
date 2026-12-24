"""L0 native compatibility alias module (mapped to rank L0 'native' in DAG checks)."""

from __future__ import annotations

from .native import *  # noqa: F403
from .native import __all__ as _NATIVE_ALL

__all__ = list(_NATIVE_ALL)
