"""L1 model-agnostic tensor byte view & native library helpers re-exported from L0."""

from __future__ import annotations

from quantfunc.native.buffer_view import is_cdll_instance, tensor_cpu_bytes_view

__all__ = [
    "is_cdll_instance",
    "tensor_cpu_bytes_view",
]
