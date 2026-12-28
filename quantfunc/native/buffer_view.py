"""L0 low-level buffer and ctypes inspection helpers (zero torch import at module level).

Centralizes ctypes buffer copies and ctypes.CDLL checks so higher layers (L4 pipelines)
never import ctypes directly.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any


class _TensorBytesOwner:
    """Zero-copy PEP 688 readonly byte buffer owner keeping the backing CPU tensor alive."""

    __slots__ = ("_tensor", "_arr")

    def __init__(self, tensor: Any, arr: Any) -> None:
        self._tensor = tensor
        self._arr = arr

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self._arr).cast("B").toreadonly()


def is_cdll_instance(obj: Any) -> bool:
    """Return True iff *obj* is a real ctypes.CDLL instance."""
    return isinstance(obj, ctypes.CDLL)


def tensor_cpu_bytes_view(tensor: Any) -> memoryview:
    """Return a readonly 1D byte view over a contiguous CPU tensor without exposing ctypes upward."""
    cpu_contig = tensor.detach().to("cpu").contiguous()
    numel = int(cpu_contig.numel())
    if numel == 0:
        return memoryview(b"").toreadonly()
    nbytes = numel * int(cpu_contig.element_size())
    if sys.version_info >= (3, 12):
        arr = (ctypes.c_ubyte * nbytes).from_address(int(cpu_contig.data_ptr()))
        return memoryview(_TensorBytesOwner(cpu_contig, arr))
    return memoryview(ctypes.string_at(int(cpu_contig.data_ptr()), nbytes)).toreadonly()


__all__ = [
    "is_cdll_instance",
    "tensor_cpu_bytes_view",
]
