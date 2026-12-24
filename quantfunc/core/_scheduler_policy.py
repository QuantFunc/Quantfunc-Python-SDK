"""Model-agnostic single-source stochastic scheduler classification policy.

Placed in L1 ``quantfunc.core`` so L1 session hooks, L2 model adapters, L3
``quantfunc.sampling.policy``, and L4 pipelines all share one classifier with
zero upward imports and zero duplicate regex rules.
"""

from __future__ import annotations

import collections
import math
import re
from collections.abc import Mapping
from typing import Any

_STOCHASTIC_SCHEDULER_CLASS_RE = re.compile(
    r"(?:lcm|ddpm|ancestral|sde|er_sde|ersde|sa_?solver|renoise)",
    re.IGNORECASE,
)
_STOCHASTIC_MODE_RE = re.compile(
    r"(?:lcm|ddpm|ancestral|sde|er_sde|ersde|sa_?solver|renoise)",
    re.IGNORECASE,
)
_MAX_UNWRAP_HOPS: int = 8


def _safe_has_direct_attr(obj: Any, name: str) -> tuple[bool, bool]:
    """Return ``(ok, present)`` without invoking ``ConfigMixin.__getattr__`` or raising."""
    try:
        inst_dict = object.__getattribute__(obj, "__dict__")
        if type(inst_dict) is dict and name in inst_dict:
            return (True, True)
    except AttributeError:
        pass
    except Exception:
        return (False, False)
    try:
        for cls in type(obj).__mro__:
            if name in cls.__dict__:
                return (True, True)
        return (True, False)
    except Exception:
        return (False, False)


def _safe_getattr(obj: Any, name: str) -> tuple[bool, Any]:
    try:
        return (True, getattr(obj, name))
    except Exception:
        return (False, None)


def _read_cfg_attr(cfg: Any, name: str) -> tuple[bool, Any]:
    if cfg is None:
        return (True, None)
    try:
        is_mapping = isinstance(cfg, Mapping)
    except Exception:
        return (False, None)
    if is_mapping:
        try:
            return (True, cfg.get(name))
        except Exception:
            return (False, None)
    ok, present = _safe_has_direct_attr(cfg, name)
    if not ok:
        return (False, None)
    if present:
        return _safe_getattr(cfg, name)
    return (True, None)


def _resolve_sched_attr(obj: Any, cfg: Any, name: str) -> tuple[bool, Any]:
    """Read direct attribute first, falling through to ``config`` when absent or ``None``."""
    ok, present = _safe_has_direct_attr(obj, name)
    if not ok:
        return (False, None)
    if present:
        ok_val, val = _safe_getattr(obj, name)
        if not ok_val:
            return (False, None)
        if val is not None:
            return (True, val)
    return _read_cfg_attr(cfg, name)


def _check_zero_numeric_knob(name: str, value: Any) -> tuple[bool, str] | None:
    """Return a fail-closed stochastic verdict when a noise dial is non-zero, non-finite, or malformed."""
    if value is None:
        return None
    if type(value) is bool:
        return (True, f"{name}:invalid_bool")
    if type(value) not in (int, float):
        return (True, f"{name}:invalid_type")
    try:
        fval = float(value)
    except Exception:
        return (True, f"{name}:invalid_float")
    if not math.isfinite(fval):
        return (True, f"{name}:nonfinite")
    if fval != 0.0:
        return (True, f"{name}:{fval}")
    return None


def _check_string_mode_knob(name: str, value: Any) -> tuple[bool, str] | None:
    if value is None:
        return None
    if type(value) is not str:
        return (True, f"{name}:invalid_type")
    mode_l = value.strip().lower()
    if _STOCHASTIC_MODE_RE.search(mode_l):
        return (True, f"{name}:{mode_l}")
    return None


def _classify_single_scheduler(scheduler: Any) -> tuple[bool, str]:
    ok_has_cfg, has_cfg = _safe_has_direct_attr(scheduler, "config")
    if not ok_has_cfg:
        return (True, "invalid_attr:config")
    if has_cfg:
        ok_cfg, cfg = _safe_getattr(scheduler, "config")
        if not ok_cfg:
            return (True, "invalid_attr:config")
    else:
        cfg = None

    ok_orig, orig_name = _resolve_sched_attr(scheduler, cfg, "_qf_orig_sampler_name")
    if not ok_orig:
        return (True, "invalid_attr:_qf_orig_sampler_name")
    orig_verdict = _check_string_mode_knob("orig_sampler_name", orig_name)
    if orig_verdict is not None:
        return orig_verdict

    ok_mode, sampler_mode = _resolve_sched_attr(scheduler, cfg, "sampler_mode")
    if not ok_mode:
        return (True, "invalid_attr:sampler_mode")
    mode_verdict = _check_string_mode_knob("sampler_mode", sampler_mode)
    if mode_verdict is not None:
        return mode_verdict

    try:
        mro = type(scheduler).__mro__
    except Exception:
        return (True, "invalid_attr:__mro__")
    for cls in mro:
        try:
            cls_name = cls.__name__
        except Exception:
            return (True, "invalid_attr:__name__")
        if type(cls_name) is not str:
            return (True, "invalid_attr:__name__")
        if cls_name == "object":
            break
        if _STOCHASTIC_SCHEDULER_CLASS_RE.search(cls_name):
            return (True, f"class:{cls_name}")

    ok_algo, algo_type = _resolve_sched_attr(scheduler, cfg, "algorithm_type")
    if not ok_algo:
        return (True, "invalid_attr:algorithm_type")
    algo_verdict = _check_string_mode_knob("algorithm_type", algo_type)
    if algo_verdict is not None:
        return algo_verdict

    ok_stoch, stoch_flag = _resolve_sched_attr(scheduler, cfg, "stochastic_sampling")
    if not ok_stoch:
        return (True, "invalid_attr:stochastic_sampling")
    if stoch_flag is not None:
        stoch_type = type(stoch_flag)
        if stoch_type is bool:
            if stoch_flag is True:
                return (True, "stochastic_sampling:True")
        elif stoch_type is int:
            if stoch_flag != 0:
                return (True, "stochastic_sampling:invalid")
        elif stoch_type is float:
            if not math.isfinite(stoch_flag) or stoch_flag != 0.0:
                return (True, "stochastic_sampling:invalid")
        else:
            return (True, "stochastic_sampling:invalid")

    for attr_name in ("eta", "s_churn"):
        ok_has, present = _safe_has_direct_attr(scheduler, attr_name)
        if not ok_has:
            return (True, f"invalid_attr:{attr_name}")
        if present:
            ok_val, direct_val = _safe_getattr(scheduler, attr_name)
            if not ok_val:
                return (True, f"invalid_attr:{attr_name}")
            verdict = _check_zero_numeric_knob(attr_name, direct_val)
            if verdict is not None:
                return verdict
        ok_cfg_val, cfg_val = _read_cfg_attr(cfg, attr_name)
        if not ok_cfg_val:
            return (True, f"invalid_attr:{attr_name}")
        cfg_verdict = _check_zero_numeric_knob(attr_name, cfg_val)
        if cfg_verdict is not None:
            return cfg_verdict

    return (False, "")


def is_stochastic_scheduler(scheduler: Any) -> tuple[bool, str]:
    """Classify whether ``scheduler`` (or any bounded ``__wrapped__`` target) injects per-step stochastic noise.

    Returns ``(is_stochastic, reason)``. Non-finite, boolean, subclass-spoofed,
    or raising attributes fail closed as stochastic without raising.
    """
    if scheduler is None:
        return (False, "")

    queue: collections.deque[tuple[Any, int]] = collections.deque([(scheduler, 0)])
    seen: set[int] = {id(scheduler)}
    seen_objs: list[Any] = [scheduler]
    while queue:
        cur, depth = queue.popleft()

        verdict = _classify_single_scheduler(cur)
        if verdict[0]:
            return verdict

        ok_has_wrap, has_wrap = _safe_has_direct_attr(cur, "__wrapped__")
        if not ok_has_wrap:
            return (True, "invalid_attr:__wrapped__")
        if has_wrap:
            ok_wrap, inner = _safe_getattr(cur, "__wrapped__")
            if not ok_wrap:
                return (True, "invalid_attr:__wrapped__")
            if inner is not None and id(inner) not in seen:
                if depth >= _MAX_UNWRAP_HOPS:
                    return (True, "invalid_attr:__wrapped_depth__")
                seen.add(id(inner))
                seen_objs.append(inner)
                queue.append((inner, depth + 1))

    return (False, "")


__all__ = [
    "is_stochastic_scheduler",
]
