"""L0 low-level buffer and ctypes inspection helpers (zero torch import at module level).

Centralizes ctypes buffer copies and ctypes.CDLL checks so higher layers (L4 pipelines)
never import ctypes directly.
"""

from __future__ import annotations

import ctypes
from typing import Any


def is_cdll_instance(obj: Any) -> bool:
    """Return True iff *obj* is a real ctypes.CDLL instance."""
    return isinstance(obj, ctypes.CDLL)


def tensor_cpu_bytes_view(tensor: Any) -> bytes:
    """Copy raw bytes from a contiguous CPU tensor without exposing ctypes upward."""
    cpu_contig = tensor.detach().to("cpu").contiguous()
    numel = int(cpu_contig.numel())
    if numel == 0:
        return b""
    nbytes = numel * int(cpu_contig.element_size())
    return ctypes.string_at(int(cpu_contig.data_ptr()), nbytes)


__all__ = [
    "is_cdll_instance",
    "tensor_cpu_bytes_view",
]
