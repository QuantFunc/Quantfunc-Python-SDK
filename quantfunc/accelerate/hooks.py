"""Thin zero-shadow L3 facade for instance-level session, cache, Sol, and offload hooks.

Implementation lives in model-agnostic L1 ``quantfunc.core._pipe_hooks`` so both L3
``quantfunc.accelerate`` and L3 ``quantfunc.sampling`` share one single source of truth
with zero L1->L3 upward imports and zero L3 peer cross-imports.
"""

from __future__ import annotations

from quantfunc.core import _pipe_hooks as _impl
from quantfunc.native._facade import build_symbol_owner_map, install_facade

__all__ = [
    "discover_transformers",
    "attach_session_hooks",
    "detach_session_hooks",
    "pipe_session",
    "apply_sol_on_pipe",
    "enable_offload",
]

install_facade(__name__, build_symbol_owner_map(_impl), default_owner=_impl)
