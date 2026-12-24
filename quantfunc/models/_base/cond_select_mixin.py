"""L2 base transformer condition-selection mixin (auto min-drop 0.10 + multi-ref fair quota)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from quantfunc.core.cond_select import ConditionKeepPlan, CondKeepEntry
from quantfunc.core.cond_select_providers import (
    AUTO_BIND_MIN_DROP_FRAC,
    apply_multi_ref_fair_quota,
    is_small_ref_exempt,
)


def apply_auto_bind_plan_guards(
    plan: ConditionKeepPlan,
    *,
    is_auto: bool,
    min_drop_frac: float = AUTO_BIND_MIN_DROP_FRAC,
) -> ConditionKeepPlan | None:
    """Enforce pixel-aware small-ref exemption, score-ranked multi-ref >= 35% fair quota,
    and universal >= 10% min-drop gate on auto-bound plans.

    Returns ``None`` when ``is_auto`` is True and the aggregate dropped fraction is below
    *min_drop_frac* (default ``0.10``), avoiding overhead when pruning saves < 10% of tokens.
    """
    entries: list[CondKeepEntry] = list(plan.entries)
    if not entries:
        return None
    if is_auto:
        exempted: list[CondKeepEntry] = []
        for e in entries:
            hw = getattr(e, "_orig_hw", None)
            px_h = int(hw[0]) if isinstance(hw, tuple) and len(hw) == 2 and hw[0] > 0 else None
            px_w = int(hw[1]) if isinstance(hw, tuple) and len(hw) == 2 and hw[1] > 0 else None
            if is_small_ref_exempt(e.orig_tokens, t_tok=e.orig_grid[0], px_h=px_h, px_w=px_w):
                full_keep = (True,) * e.orig_tokens
                new_e = CondKeepEntry(
                    cond_index=e.cond_index,
                    orig_grid=e.orig_grid,
                    keep_mask=full_keep,
                    vlm_keep_mask=full_keep if e.vlm_keep_mask is not None else None,
                    vis_slot=e.vis_slot,
                )
                scores = getattr(e, "_token_scores", None)
                if scores is not None:
                    object.__setattr__(new_e, "_token_scores", scores)
                if hw is not None:
                    object.__setattr__(new_e, "_orig_hw", hw)
                exempted.append(new_e)
            else:
                exempted.append(e)
        entries = exempted
    if is_auto and len(entries) >= 2:
        score_arrays = [getattr(e, "_token_scores", None) for e in entries]
        entries = apply_multi_ref_fair_quota(
            entries,
            score_arrays=score_arrays if any(s is not None for s in score_arrays) else None,
        )
    if is_auto:
        total_orig = sum(e.orig_tokens for e in entries)
        total_kept = sum(e.kept_tokens for e in entries)
        if total_orig <= 0:
            return None
        drop_frac = 1.0 - (float(total_kept) / float(total_orig))
        if drop_frac < float(min_drop_frac):
            return None
    if entries != list(plan.entries):
        return replace(plan, entries=tuple(entries))
    return plan


def check_auto_entries_min_drop(
    entries: Sequence[CondKeepEntry],
    *,
    is_auto: bool,
    min_drop_frac: float = AUTO_BIND_MIN_DROP_FRAC,
) -> bool:
    """Return True iff *entries* should be emitted (always True for explicit user configs; >= 10% drop for auto)."""
    if not entries:
        return False
    if not is_auto:
        return True
    total_orig = sum(e.orig_tokens for e in entries)
    total_kept = sum(e.kept_tokens for e in entries)
    if total_orig <= 0:
        return False
    return (1.0 - float(total_kept) / float(total_orig)) >= float(min_drop_frac)


class CondSelectMixin:
    """Reusable helpers for step-reference condition selection guards on L2 transformers."""

    @staticmethod
    def _apply_auto_bind_plan_guards(
        plan: ConditionKeepPlan,
        *,
        is_auto: bool,
        min_drop_frac: float = AUTO_BIND_MIN_DROP_FRAC,
    ) -> ConditionKeepPlan | None:
        return apply_auto_bind_plan_guards(plan, is_auto=is_auto, min_drop_frac=min_drop_frac)


__all__ = [
    "AUTO_BIND_MIN_DROP_FRAC",
    "apply_auto_bind_plan_guards",
    "check_auto_entries_min_drop",
    "CondSelectMixin",
]
