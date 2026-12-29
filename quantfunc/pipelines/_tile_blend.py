"""Pure-Python / tensor-duck-typed 1D spatial tile interval and blend-weight helpers.

Zero top-level ``torch`` or ``diffusers`` imports so cold-import hygiene stays intact.
Compatible with minimal tensor shims implementing ``__mul__``, ``__sub__``,
``__rsub__``, ``clamp``, and ``cos`` (avoids ``torch.minimum`` and ``.abs()``).
"""

from __future__ import annotations

import math
from typing import Any

VALID_BLEND_CURVES: tuple[str, ...] = ("linear", "raised_cosine")


def _elementwise_min(a: Any, b: Any) -> Any:
    return b - (b - a).clamp(min=0.0)


def axis_tile_intervals(total: int, win: int, ov: int) -> list[tuple[int, int]]:
    """Return uniformly distributed ``(start, end)`` tile intervals covering ``[0, total)``."""
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        raise ValueError(f"total must be a positive integer, got {total!r}")
    if isinstance(win, bool) or not isinstance(win, int) or win <= 0:
        raise ValueError(f"win must be a positive integer, got {win!r}")
    if isinstance(ov, bool) or not isinstance(ov, int) or ov < 0:
        raise ValueError(f"ov must be a non-negative integer, got {ov!r}")
    if ov >= win:
        raise ValueError(f"ov ({ov}) must be strictly less than win ({win})")
    if total <= win:
        return [(0, total)]
    span = total - win
    step = max(1, win - ov)
    n_tiles = 1 + ((span + step - 1) // step)
    starts = [round((span * i) / (n_tiles - 1)) for i in range(n_tiles)]
    return [(s, min(total, s + win)) for s in starts]


def make_axis_blend_weights_1d(
    length: int,
    ov_start: int,
    ov_end: int,
    *,
    blend_curve: str = "linear",
    min_weight: float = 1e-6,
    device: Any = None,
    torch_mod: Any,
) -> Any:
    """Build 1D blend weights keeping non-overlapping outer borders at ``1.0``."""
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        raise ValueError(f"length must be a positive integer, got {length!r}")
    if isinstance(ov_start, bool) or not isinstance(ov_start, int) or ov_start < 0:
        raise ValueError(f"ov_start must be a non-negative integer, got {ov_start!r}")
    if isinstance(ov_end, bool) or not isinstance(ov_end, int) or ov_end < 0:
        raise ValueError(f"ov_end must be a non-negative integer, got {ov_end!r}")
    if blend_curve not in VALID_BLEND_CURVES:
        raise ValueError(
            f"Unsupported blend_curve {blend_curve!r}; expected one of {VALID_BLEND_CURVES}"
        )
    if isinstance(min_weight, bool) or not isinstance(min_weight, int | float):
        raise ValueError(f"min_weight must be a finite float in [0.0, 1.0], got {min_weight!r}")
    min_w = float(min_weight)
    if not math.isfinite(min_w) or not (0.0 <= min_w <= 1.0):
        raise ValueError(f"min_weight must be a finite float in [0.0, 1.0], got {min_weight!r}")

    w = torch_mod.ones(length, device=device, dtype=torch_mod.float32)
    if ov_start > 0:
        n_s = min(ov_start, length)
        if blend_curve == "raised_cosine":
            t_s = (torch_mod.arange(n_s, device=device, dtype=torch_mod.float32) + 0.5) / float(n_s)
            c_s = torch_mod.cos(t_s * math.pi)
            ramp_s = ((1.0 - c_s) * 0.5).clamp(min=min_w)
        else:
            ramp_s = (
                torch_mod.arange(1, n_s + 1, device=device, dtype=torch_mod.float32)
                / float(n_s + 1)
            ).clamp(min=min_w)
        w[:n_s] = ramp_s

    if ov_end > 0:
        n_e = min(ov_end, length)
        if blend_curve == "raised_cosine":
            t_e = (torch_mod.arange(n_e, device=device, dtype=torch_mod.float32) + 0.5) / float(n_e)
            c_e = torch_mod.cos((1.0 - t_e) * math.pi)
            ramp_e = ((1.0 - c_e) * 0.5).clamp(min=min_w)
        else:
            ramp_e = (
                torch_mod.arange(n_e, 0, -1, device=device, dtype=torch_mod.float32)
                / float(n_e + 1)
            ).clamp(min=min_w)
        w[length - n_e :] = _elementwise_min(w[length - n_e :], ramp_e)

    return w


__all__ = [
    "VALID_BLEND_CURVES",
    "axis_tile_intervals",
    "make_axis_blend_weights_1d",
]
