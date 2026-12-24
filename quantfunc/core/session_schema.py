"""L1 capability-parameterized session & create schema normalization (100% model-agnostic).

Lifts condition-selection and v0.0.30 wire option validation/normalization into L1
without referencing any model family names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from quantfunc.native.errors import InvalidArgError
from quantfunc.native.handle import (
    MAX_COND_KEEP_TOKENS,
    MAX_DENSE_TAIL_STEPS,
    MAX_REFINE_STEPS,
    MAX_STEP_REF_MASK_TOKENS,
    MAX_TEXT_KEEP_TOKENS,
    VALID_CUDA_GRAPH_MODES,
    VALID_PREFIX_2X_MODES,
    VALID_WEIGHT_BIT_MODES,
)

LEGACY_FALLBACK_TOTAL_STEPS: int = 20
_VALID_SCHEDULE_MODES: frozenset[str] = frozenset({"static", "prefix_sparse_tail_full"})


@dataclass(frozen=True)
class CondSelectSchemaCaps:
    """Model-agnostic capability descriptor for validating condition-selection session options."""

    supports_text_keep_plan: bool = False
    supports_step_ref_keep_masks: bool = False
    supports_cond_select_schedule: bool = False
    supports_av_cond_keep_masks: bool = False
    max_cond_keep_tokens: int = MAX_COND_KEEP_TOKENS
    max_text_keep_tokens: int = MAX_TEXT_KEEP_TOKENS
    max_step_ref_mask_tokens: int = MAX_STEP_REF_MASK_TOKENS
    max_dense_tail_steps: int = MAX_DENSE_TAIL_STEPS


def normalize_weight_bit_mode(value: Any, *, default: str = "auto") -> str:
    """Validate and normalize ``weight_bit_mode`` against ``{"auto", "w4", "a4w3", "a4w2"}``."""
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"weight_bit_mode must be a string in {sorted(VALID_WEIGHT_BIT_MODES)}, got {value!r}")
    norm = value.strip().lower()
    if norm not in VALID_WEIGHT_BIT_MODES:
        raise ValueError(f"weight_bit_mode must be one of {sorted(VALID_WEIGHT_BIT_MODES)}, got {value!r}")
    return norm


def normalize_prefix_2x(value: Any) -> str | None:
    """Normalize ``prefix_2x`` to strict string enum ``"auto" | "on" | "off"`` (never ``bool("off")``!)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in VALID_PREFIX_2X_MODES:
            return norm
    raise ValueError(f"prefix_2x must be one of {sorted(VALID_PREFIX_2X_MODES)} or bool, got {value!r}")


def normalize_cuda_graph_mode(value: Any) -> str | None:
    """Normalize ``cuda_graph_mode`` to strict string enum ``"auto" | "on" | "off"``."""
    if value is None:
        return None
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in VALID_CUDA_GRAPH_MODES:
            return norm
    raise ValueError(f"cuda_graph_mode must be one of {sorted(VALID_CUDA_GRAPH_MODES)}, got {value!r}")


def validate_refine_steps_int(value: Any) -> int:
    """Validate integer ``refine_steps`` strictly in ``[0, 64]`` (rejects bool/float)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"refine_steps must be an int in [0, {MAX_REFINE_STEPS}], got {value!r}")
    if not (0 <= value <= MAX_REFINE_STEPS):
        raise ValueError(f"refine_steps must be in [0, {MAX_REFINE_STEPS}], got {value}")
    return int(value)


def validate_cond_select_session_schema(
    parsed: Mapping[str, Any],
    *,
    caps: CondSelectSchemaCaps,
) -> None:
    """Validate condition-selection session keys against a capability descriptor."""
    if "text_keep_plan" in parsed and parsed["text_keep_plan"] is not None:
        if not caps.supports_text_keep_plan:
            raise InvalidArgError("text_keep_plan is not supported by this model capability profile")
        plan = parsed["text_keep_plan"]
        if not isinstance(plan, Mapping):
            raise InvalidArgError("text_keep_plan must be a JSON object")
    if "step_ref_keep_masks" in parsed and parsed["step_ref_keep_masks"] is not None:
        if not caps.supports_step_ref_keep_masks:
            raise InvalidArgError("step_ref_keep_masks is not supported by this model capability profile")
        masks = parsed["step_ref_keep_masks"]
        if not isinstance(masks, list):
            raise InvalidArgError("step_ref_keep_masks must be a list")
    if "cond_select_schedule" in parsed and parsed["cond_select_schedule"] is not None:
        if not caps.supports_cond_select_schedule:
            raise InvalidArgError("cond_select_schedule is not supported by this model capability profile")
        sched = parsed["cond_select_schedule"]
        if not isinstance(sched, Mapping):
            raise InvalidArgError("cond_select_schedule must be a JSON object")
        mode = sched.get("mode")
        if mode not in _VALID_SCHEDULE_MODES:
            raise InvalidArgError(
                f"cond_select_schedule.mode must be one of {sorted(_VALID_SCHEDULE_MODES)}, got {mode!r}"
            )
        dts = sched.get("dense_tail_steps", 0)
        if isinstance(dts, bool) or not isinstance(dts, int) or not (0 <= dts <= caps.max_dense_tail_steps):
            raise InvalidArgError(
                f"cond_select_schedule.dense_tail_steps must be int in [0, {caps.max_dense_tail_steps}], got {dts!r}"
            )


__all__ = [
    "LEGACY_FALLBACK_TOTAL_STEPS",
    "MAX_REFINE_STEPS",
    "VALID_WEIGHT_BIT_MODES",
    "VALID_PREFIX_2X_MODES",
    "VALID_CUDA_GRAPH_MODES",
    "CondSelectSchemaCaps",
    "normalize_weight_bit_mode",
    "normalize_prefix_2x",
    "normalize_cuda_graph_mode",
    "validate_refine_steps_int",
    "validate_cond_select_session_schema",
]
