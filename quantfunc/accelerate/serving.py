"""Thin zero-shadow L3 facade for per-request serving lock, runtime override engine, and request scope.

Implementation lives in model-agnostic L1 ``quantfunc.core._pipe_serving`` so both L3
``quantfunc.accelerate`` and L3 ``quantfunc.sampling`` share one single source of truth
with zero L1->L3 upward imports and zero L3 peer cross-imports.
"""

from __future__ import annotations

from quantfunc.core import _pipe_serving as _impl
from quantfunc.native._facade import build_symbol_owner_map, install_facade

__all__ = [
    "get_pipeline_lock",
    "snapshot_cache",
    "snapshot_loras",
    "apply_runtime_overrides",
    "restore_runtime_overrides",
    "request_scope",
]

install_facade(__name__, build_symbol_owner_map(_impl), default_owner=_impl)
