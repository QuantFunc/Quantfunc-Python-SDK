"""Single-source scheduler stochasticity classification facade for L3/L4 callers.

Implementation lives in model-agnostic L1 ``quantfunc.core._scheduler_policy``
so session hooks, base transformers, sampling helpers, and pipelines share one
authoritative classifier without upward layer imports.
"""

from __future__ import annotations

from quantfunc.core._scheduler_policy import is_stochastic_scheduler

__all__ = [
    "is_stochastic_scheduler",
]
