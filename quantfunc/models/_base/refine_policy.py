"""L2 base transformer step-refinement policy mixin (native integer refine_steps 0..64 on >=0.0.30)."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Sequence
from typing import Any, NoReturn

from quantfunc.core.config import refine_steps_to_pct, validate_refine_options
from quantfunc.core.session import DEFAULT_AUTO_SESSION_MAX_STEPS
from quantfunc.core.session_schema import LEGACY_FALLBACK_TOTAL_STEPS
from quantfunc.native.errors import UnsupportedError
from quantfunc.native.handle import (
    MIN_ENGINE_VERSION_FOR_V028_FEATURES,
    MIN_ENGINE_VERSION_FOR_V030_FEATURES,
    query_model_runtime_policy,
)
from quantfunc.native.loader import describe_engine_version, resolve_effective_engine_version

_UNSET = object()


class RefinePolicyMixin:
    """Native integer ``refine_steps`` (0..64) and legacy ``< 0.0.30`` ``refine_step_pct`` policy."""

    def _has_engine_default_refine(self) -> bool:
        """Query #96 runtime policy once per ``(id(lib), arch)``; fall back to ``_ENGINE_HAS_DEFAULT_REFINE``."""
        lib = getattr(self, "_lib", None) or getattr(getattr(self, "_handle", None), "lib", None)
        arch = getattr(self, "model_arch", "") or ""
        fallback = bool(getattr(self, "_ENGINE_HAS_DEFAULT_REFINE", False))
        cache_key = (id(lib) if lib is not None else 0, arch, fallback)
        cached = getattr(self, "_cached_engine_default_refine", None)
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == cache_key:
            return bool(cached[1])
        res = fallback
        if lib is not None and arch:
            try:
                pol = query_model_runtime_policy(lib, arch, sm_arch=0)
                if isinstance(pol, dict) and "default_refine_steps" in pol:
                    res = int(pol["default_refine_steps"]) > 0
            except Exception:  # noqa: BLE001
                pass
        self._cached_engine_default_refine = (cache_key, res)
        return res

    def _snapshot_refine_options(self) -> tuple[float | None, str | None]:
        return (
            getattr(self, "_refine_step_pct", None),
            getattr(self, "_refine_step_anchor", None),
        )

    def _snapshot_refine_state(self) -> tuple[int | None, float | None, str | None]:
        return (
            getattr(self, "_refine_steps", None),
            getattr(self, "_refine_step_pct", None),
            getattr(self, "_refine_step_anchor", None),
        )

    def _merge_refine_options(
        self,
        *,
        refine_steps: Any = _UNSET,
        refine_step_pct: Any = _UNSET,
        refine_step_anchor: Any = _UNSET,
    ) -> tuple[int | None, float | None, str | None]:
        """Merge non-unset overrides onto current refine options without clobbering siblings."""
        prev = self._snapshot_refine_state()
        prev_steps, prev_pct, prev_anchor = prev
        if refine_steps is not _UNSET and refine_steps is not None and refine_step_pct is _UNSET:
            new_steps = refine_steps
            new_pct = None
        elif refine_step_pct is not _UNSET and refine_step_pct is not None and refine_steps is _UNSET:
            new_steps = None
            new_pct = refine_step_pct
        else:
            new_steps = prev_steps if refine_steps is _UNSET else refine_steps
            new_pct = prev_pct if refine_step_pct is _UNSET else refine_step_pct
        new_anchor = prev_anchor if refine_step_anchor is _UNSET else refine_step_anchor
        self.set_refine_options(
            refine_steps=new_steps,
            refine_step_pct=new_pct,
            refine_step_anchor=new_anchor,
        )
        return prev

    def set_refine_options(
        self,
        *,
        refine_steps: int | None = None,
        refine_step_pct: float | None = None,
        refine_step_anchor: str | None = None,
    ) -> None:
        """Configure step-level activation refinement parameters for subsequent sessions."""
        validated = validate_refine_options(
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )
        self._refine_steps = validated.get("refine_steps")
        self._refine_step_pct = validated.get("refine_step_pct")
        self._refine_step_anchor = validated.get("refine_step_anchor")

    def _resolve_refine_total_steps(self, *, total_steps: int | None = None) -> int:
        if isinstance(total_steps, int) and not isinstance(total_steps, bool) and total_steps > 0:
            return int(total_steps)
        tracker = getattr(self, "_session_tracker", None)
        if tracker is not None and callable(getattr(tracker, "_active_schedule_and_total_steps", None)):
            _, planned = tracker._active_schedule_and_total_steps()
            if isinstance(planned, int) and not isinstance(planned, bool) and planned > 0:
                return int(planned)
        staged = getattr(self, "_staged_schedule", None)
        if staged is not None and getattr(staged, "num_steps", 0) > 0:
            return int(staged.num_steps)
        default_n = int(getattr(self, "_default_steps", DEFAULT_AUTO_SESSION_MAX_STEPS))
        return default_n if default_n > 0 else LEGACY_FALLBACK_TOTAL_STEPS

    def _resolve_refine_session_options(self, *, total_steps: int | None = None) -> dict[str, Any]:
        """Resolve effective step-level refinement session options with v0.0.30 native integer support.

        On Engine >= 0.0.30 (or unversioned mock lib):
        - Emits single-key ``{"refine_steps": N}`` (+ ``refine_step_anchor`` if set) — NEVER
          co-emitting ``refine_step_pct``!
        - Preserves ``refine_steps > 0`` even when ``total_steps is None`` or ``0``.
        - For explicit ``refine_steps == 0``: unconditionally emits ``{"refine_steps": 0}``
          (never swallowed by introspection heuristics and never co-emitting ``refine_step_pct``).

        On Legacy Engine < 0.0.30:
        - Strips ``refine_steps`` and converts cleanly to ``refine_step_pct``.
        """
        raw_steps, raw_pct, raw_anchor = self._snapshot_refine_state()
        if raw_steps is not None and raw_pct is not None:
            raise ValueError("Pass at most one of 'refine_steps' or 'refine_step_pct', not both")
        default_pair = getattr(self, "_DEFAULT_REFINE_OPTIONS", None)
        has_engine_default = self._has_engine_default_refine()
        has_env_pct = bool(os.environ.get("QF_REFINE_STEP_PCT", "").strip())

        _self_lib = getattr(self, "_lib", None)
        _self_handle = getattr(self, "_handle", None)
        lib = _self_lib if _self_lib is not None else getattr(_self_handle, "lib", None)
        is_real_or_versioned_lib = lib is not None and (
            isinstance(lib, ctypes.CDLL)
            or callable(getattr(lib, "qf_version", None))
            or getattr(lib, "_qf_engine_version", None) is not None
            or getattr(lib, "_qf_marker_version", None) is not None
        )
        if not is_real_or_versioned_lib:
            eff_ver: tuple[int, int, int] | None = None
            supports_v028 = True
            supports_v030 = True
        else:
            eff_ver = resolve_effective_engine_version(lib)
            supports_v028 = eff_ver is not None and eff_ver >= MIN_ENGINE_VERSION_FOR_V028_FEATURES
            supports_v030 = eff_ver is not None and eff_ver >= MIN_ENGINE_VERSION_FOR_V030_FEATURES

        def _fail_ver(
            keys: Sequence[str],
            min_ver: tuple[int, int, int] = MIN_ENGINE_VERSION_FOR_V028_FEATURES,
        ) -> NoReturn:
            ver_desc = describe_engine_version(lib, eff_ver)
            min_str = ".".join(str(x) for x in min_ver)
            label = "v0.0.30" if min_ver == MIN_ENGINE_VERSION_FOR_V030_FEATURES else "v0.0.28"
            raise UnsupportedError(
                f"QuantFunc native engine {ver_desc} does not support {label} session option(s) "
                f"{', '.join(keys)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )

        out: dict[str, Any] = {}
        is_steps_mode = raw_steps is not None

        # Native integer refine_steps path on Engine >= 0.0.30
        if is_steps_mode and supports_v030:
            steps_i = int(raw_steps)  # type: ignore[arg-type]
            if steps_i > 0:
                eff_anchor = (
                    raw_anchor
                    if raw_anchor is not None
                    else (default_pair[1] if default_pair else "auto")
                )
                out["refine_steps"] = steps_i
                if eff_anchor is not None:
                    out["refine_step_anchor"] = str(eff_anchor)
                return out
            # Explicit refine_steps == 0 on Engine >= 0.0.30: unconditionally emit {"refine_steps": 0}
            out["refine_steps"] = 0
            return out

        # Legacy < 0.0.30 conversion or explicit refine_step_pct path
        eff_pct: float | None = None
        if is_steps_mode:
            steps_i = int(raw_steps)  # type: ignore[arg-type]
            if steps_i <= 0:
                eff_pct = 0.0
            else:
                eff_total = self._resolve_refine_total_steps(total_steps=total_steps)
                eff_pct = refine_steps_to_pct(steps_i, eff_total)
        elif raw_pct is not None:
            eff_pct = float(raw_pct)

        if eff_pct is not None:
            if eff_pct > 0.0:
                eff_anchor = (
                    raw_anchor
                    if raw_anchor is not None
                    else (default_pair[1] if default_pair else ("auto" if is_steps_mode else None))
                )
                if eff_anchor == "ends" and not supports_v030:
                    _fail_ver(("refine_step_anchor='ends'",), MIN_ENGINE_VERSION_FOR_V030_FEATURES)
                if not supports_v028:
                    _fail_ver(("refine_step_pct",))
                out["refine_step_pct"] = eff_pct
                if eff_anchor is not None:
                    out["refine_step_anchor"] = str(eff_anchor)
                return out
            if (has_engine_default or has_env_pct) and supports_v028:
                out["refine_step_pct"] = 0.0
            return out

        if default_pair is not None:
            if not supports_v028:
                if raw_anchor == "ends":
                    _fail_ver(("refine_step_anchor='ends'",), MIN_ENGINE_VERSION_FOR_V030_FEATURES)
                if raw_anchor is not None:
                    _fail_ver(("refine_step_anchor",))
                return out
            def_pct, def_anchor = default_pair
            eff_anchor = str(raw_anchor if raw_anchor is not None else def_anchor)
            if eff_anchor == "ends" and not supports_v030:
                _fail_ver(("refine_step_anchor='ends'",), MIN_ENGINE_VERSION_FOR_V030_FEATURES)
            out["refine_step_pct"] = float(def_pct)
            out["refine_step_anchor"] = eff_anchor
            return out

        if raw_anchor is not None:
            if raw_anchor == "ends":
                if not supports_v030:
                    _fail_ver(("refine_step_anchor='ends'",), MIN_ENGINE_VERSION_FOR_V030_FEATURES)
            elif not supports_v028:
                _fail_ver(("refine_step_anchor",))
            out["refine_step_anchor"] = str(raw_anchor)
        return out


__all__ = ["RefinePolicyMixin"]
