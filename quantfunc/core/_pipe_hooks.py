"""Instance-level session, cache, Sol, and offload hooks for diffusion pipelines.

All hooks live strictly on object instance dictionaries (never mutating
``pipe.__class__``) and remain safe under ``copy.deepcopy(pipe.scheduler)``.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from quantfunc.core._scheduler_policy import is_stochastic_scheduler
from quantfunc.core.session import StagedSchedule, _WeakOrDirectRef
from quantfunc.core.sol import SolConfig

_MISSING = object()
_BOUND_METHOD_MARKER = object()
_HOOK_STATE_ATTR = "_qf_hook_state"
_STEP_CALLS_ATTR = "_qf_step_calls"
_VALID_OFFLOAD_MODES = ("model", "low_vram")
_SIGMA_UNIT_TOL: float = 1e-4
_SIGMA_DUP_EPS: float = 1e-6
_HIGH_TIMESTEP_SCALE: float = 1000.0
_UNIT_TIMESTEP_SCALE: float = 1.0


def _unbind_for_owner(owner: Any, orig_attr: Any) -> tuple[Any | None, Any | None]:
    if isinstance(orig_attr, types.MethodType) and orig_attr.__self__ is owner:
        return (orig_attr.__func__, None)
    return (None, orig_attr)


def _call_original(
    orig_func: Any | None,
    orig_callable: Any | None,
    owner: Any | None,
    *args: Any,
    **kwargs: Any,
) -> Any:
    if orig_func is not None:
        if owner is None:
            raise ReferenceError("Hooked target object has been garbage-collected.")
        return orig_func(owner, *args, **kwargs)
    return orig_callable(*args, **kwargs)


class _DeepcopySafeMethodHook:
    """Instance-bound method wrapper that unwraps cleanly on ``copy.deepcopy``.

    When a pipeline duplicates its primary scheduler via
    ``copy.deepcopy(self.scheduler)``, Python invokes ``__deepcopy__`` on every
    entry in ``scheduler.__dict__``. Returning the unwrapped original method
    bound to the copied owner avoids copying hook closures or locks and ensures
    auxiliary scheduler copies never trigger primary session hooks.
    """

    def __init__(
        self,
        owner: Any,
        orig_func: Any | None,
        orig_callable: Any | None,
        wrapper: Any,
    ) -> None:
        self._owner_ref = _WeakOrDirectRef(owner)
        self._orig_func = orig_func
        self._orig_callable = orig_callable
        self._wrapper = wrapper

    def _reconstruct_orig(self) -> Any:
        if self._orig_func is not None:
            owner = self._owner_ref()
            if owner is not None:
                return types.MethodType(self._orig_func, owner)
            return self._orig_func
        return self._orig_callable

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._wrapper(*args, **kwargs)

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        owner = self._owner_ref()
        new_owner = memo.get(id(owner)) if owner is not None else None
        if new_owner is not None and self._orig_func is not None:
            return types.MethodType(self._orig_func, new_owner)
        if new_owner is not None:
            return copy.deepcopy(self._orig_callable, memo)
        return self._reconstruct_orig()

    def __getattr__(self, name: str) -> Any:
        orig = self._reconstruct_orig()
        if orig is None:
            raise AttributeError(name)
        return getattr(orig, name)


@dataclass
class _PipeHookState:
    _primary_scheduler_ref: _WeakOrDirectRef | None
    saved_sched_attrs: dict[str, Any]
    saved_pipe_attrs: dict[str, Any]
    saved_xfm_attrs: dict[int, tuple[_WeakOrDirectRef, dict[str, Any]]] = field(default_factory=dict)
    per_xfm_step_calls: dict[int, int] = field(default_factory=dict)
    last_active_xfm_id: int | None = None
    switch_count: int = 0
    saved_peer_handoffs: dict[int, tuple[_WeakOrDirectRef, bool | None, str | None]] = field(
        default_factory=dict
    )
    total_step_calls: int | None = None
    step_calls: int = 0
    low_vram: bool = False

    @property
    def primary_scheduler(self) -> Any | None:
        return self._primary_scheduler_ref() if self._primary_scheduler_ref is not None else None


def _is_quantfunc_transformer(obj: Any) -> bool:
    if obj is None:
        return False
    return bool(
        getattr(obj, "_is_quantfunc_transformer_base", False)
        or getattr(obj, "_is_quantfunc_transformer", False)
    )


def discover_transformers(pipe: Any) -> list[Any]:
    """Return all unique QuantFunc transformer instances attached to ``pipe``."""
    found: list[Any] = []
    seen: set[int] = set()

    def _add(candidate: Any) -> None:
        if _is_quantfunc_transformer(candidate):
            cid = id(candidate)
            if cid not in seen:
                seen.add(cid)
                found.append(candidate)

    def _consider(candidate: Any) -> None:
        if candidate is None:
            return
        if _is_quantfunc_transformer(candidate):
            _add(candidate)
            return
        high = getattr(candidate, "high_noise_transformer", None)
        low = getattr(candidate, "low_noise_transformer", None)
        if _is_quantfunc_transformer(high) or _is_quantfunc_transformer(low):
            _add(high)
            _add(low)

    _consider(getattr(pipe, "transformer", None))
    _consider(getattr(pipe, "transformer_2", None))
    _consider(getattr(pipe, "transformer_ref", None))

    components = getattr(pipe, "components", None)
    if isinstance(components, dict):
        for comp in components.values():
            _consider(comp)

    pipe_dict = getattr(pipe, "__dict__", None)
    if isinstance(pipe_dict, dict):
        for key, val in pipe_dict.items():
            if key == _HOOK_STATE_ATTR:
                continue
            _consider(val)

    return found


def _to_float_list(values: Any) -> list[float] | None:
    if values is None:
        return None
    if hasattr(values, "detach") and hasattr(values, "cpu") and hasattr(values, "tolist"):
        raw = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        raw = values.tolist()
    else:
        try:
            raw = list(values)
        except TypeError:
            return None
    if not isinstance(raw, list):
        return [float(raw)]
    return [float(v) for v in raw]


def _set_transformer_hook_cursor(transformer: Any, cursor: int) -> None:
    setter = getattr(transformer, "set_hook_step_cursor", None)
    if callable(setter):
        setter(int(cursor))


def _infer_timestep_scale(ts_list: list[float] | None) -> float | None:
    if not ts_list:
        return None
    return _HIGH_TIMESTEP_SCALE if max(ts_list) > 1.0 else _UNIT_TIMESTEP_SCALE


def _should_use_cursor_indexing(sigmas: tuple[float, ...], total_calls: int | None) -> bool:
    if not sigmas:
        return True
    if any(s > 1.0 + _SIGMA_UNIT_TOL for s in sigmas):
        return True
    if total_calls is not None and len(sigmas) != total_calls + 1:
        return True
    return any(abs(a - b) <= _SIGMA_DUP_EPS for a, b in zip(sigmas, sigmas[1:], strict=False))


def _close_transformer_session(transformer: Any, *, unload_low_vram: bool = False) -> None:
    try:
        if callable(getattr(transformer, "end_session_if_open", None)):
            transformer.end_session_if_open()
        else:
            auto_session = getattr(transformer, "_auto_session", None)
            if auto_session is not None and callable(getattr(auto_session, "close", None)):
                auto_session.close()
            handle = getattr(transformer, "_handle", None)
            if handle is not None and callable(getattr(handle, "end_session_if_open", None)):
                handle.end_session_if_open()
    finally:
        _set_transformer_hook_cursor(transformer, 0)

    if unload_low_vram and callable(getattr(transformer, "unload_vram", None)):
        transformer.unload_vram()


def _close_all_sessions(pipe: Any, *, unload_low_vram: bool = False) -> None:
    first_error: BaseException | None = None
    for transformer in discover_transformers(pipe):
        try:
            _close_transformer_session(transformer, unload_low_vram=unload_low_vram)
        except BaseException as exc:  # pragma: no cover - preserve first cleanup error
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _bind_scheduler_to_transformer(transformer: Any, scheduler: Any | None) -> None:
    if callable(getattr(transformer, "set_bound_scheduler", None)):
        transformer.set_bound_scheduler(scheduler)
    else:
        tracker = getattr(transformer, "_session_tracker", None)
        if tracker is not None and callable(getattr(tracker, "set_bound_scheduler", None)):
            tracker.set_bound_scheduler(scheduler)


def bind_scheduler_to_pipe(pipe: Any, scheduler: Any | None) -> Any:
    """Bind a live scheduler via weakref to all QuantFunc transformers attached to ``pipe``."""
    for transformer in discover_transformers(pipe):
        _bind_scheduler_to_transformer(transformer, scheduler)
    return pipe


def _push_schedule_to_transformer(
    transformer: Any,
    schedule: StagedSchedule,
    sigmas: list[float] | None,
    *,
    scheduler: Any | None = None,
) -> None:
    if scheduler is not None:
        _bind_scheduler_to_transformer(transformer, scheduler)
    if callable(getattr(transformer, "set_staged_schedule", None)):
        transformer.set_staged_schedule(schedule)
    elif callable(getattr(transformer, "_set_staged_schedule", None)):
        transformer._set_staged_schedule(schedule)
    else:
        auto_session = getattr(transformer, "_auto_session", None)
        if auto_session is not None and callable(getattr(auto_session, "stage_schedule", None)):
            auto_session.stage_schedule(schedule)
        elif hasattr(transformer, "_staged_schedule"):
            transformer._staged_schedule = schedule

    if sigmas is not None:
        if callable(getattr(transformer, "set_sol_sigmas", None)):
            transformer.set_sol_sigmas(sigmas)
        elif hasattr(transformer, "_sol_sigmas"):
            transformer._sol_sigmas = list(sigmas)


def _infer_total_step_calls(sched: Any, sigmas: list[float] | None) -> int | None:
    timesteps = getattr(sched, "timesteps", None)
    if timesteps is not None:
        try:
            length = len(timesteps)
            if length > 0:
                return int(length)
        except TypeError:
            pass
    if sigmas is not None and len(sigmas) > 0:
        if len(sigmas) > 1:
            return len(sigmas) - 1
        return len(sigmas)
    return None


def _save_and_wrap(
    target: Any,
    attr: str,
    saved: dict[str, Any],
    wrapper_factory: Any,
) -> None:
    orig_attr = getattr(target, attr, None)
    if not callable(orig_attr):
        return
    if attr not in saved:
        target_dict = target.__dict__
        if attr in target_dict:
            prev = target_dict[attr]
            if isinstance(prev, types.MethodType) and prev.__self__ is target:
                saved[attr] = (_BOUND_METHOD_MARKER, prev.__func__)
            else:
                saved[attr] = prev
        else:
            saved[attr] = _MISSING
    orig_func, orig_callable = _unbind_for_owner(target, orig_attr)
    hook = _DeepcopySafeMethodHook(target, orig_func, orig_callable, wrapper_factory(orig_func, orig_callable))
    target.__dict__[attr] = hook


def _restore_attrs(target: Any, saved: dict[str, Any]) -> None:
    if target is None or not hasattr(target, "__dict__"):
        return
    target_dict = target.__dict__
    for attr, prev in saved.items():
        if prev is _MISSING:
            target_dict.pop(attr, None)
        elif isinstance(prev, tuple) and len(prev) == 2 and prev[0] is _BOUND_METHOD_MARKER:
            target_dict[attr] = types.MethodType(prev[1], target)
        else:
            target_dict[attr] = prev


def _get_hook_state(pipe: Any) -> _PipeHookState | None:
    pipe_dict = getattr(pipe, "__dict__", None)
    if not isinstance(pipe_dict, dict):
        return None
    state = pipe_dict.get(_HOOK_STATE_ATTR)
    return state if isinstance(state, _PipeHookState) else None


def _split_dual_stage_schedules(
    pipe: Any,
    sched: Any,
    transformers: list[Any],
    *,
    sigmas_tuple: tuple[float, ...],
    ts_list: list[float] | None,
    total_calls: int,
    guidance_scale: float,
    do_cfg: bool,
    timestep_scale: float | None,
) -> list[tuple[StagedSchedule, list[float] | None]]:
    """Build per-transformer sub-stage schedules with forced ``use_cursor_indexing=True``."""
    is_stochastic, stochastic_reason = is_stochastic_scheduler(sched)
    if len(transformers) == 2:
        n0: int | None = None
        bt = getattr(pipe, "boundary_timestep", None)
        if bt is None:
            br = getattr(pipe, "boundary_ratio", None)
            if br is None:
                cfg = getattr(pipe, "config", None)
                if isinstance(cfg, dict):
                    br = cfg.get("boundary_ratio")
                elif cfg is not None:
                    br = getattr(cfg, "boundary_ratio", None)
            if isinstance(br, int | float) and not isinstance(br, bool) and 0.0 < float(br) < 1.0:
                sched_cfg = getattr(sched, "config", None)
                train_steps = None
                if isinstance(sched_cfg, dict):
                    train_steps = sched_cfg.get("num_train_timesteps")
                elif sched_cfg is not None:
                    train_steps = getattr(sched_cfg, "num_train_timesteps", None)
                if ts_list:
                    scale_ref = float(train_steps) if isinstance(train_steps, int | float) and train_steps > 0 else (
                        _HIGH_TIMESTEP_SCALE if max(ts_list) > 1.0 else _UNIT_TIMESTEP_SCALE
                    )
                    bt = float(br) * scale_ref
                elif sigmas_tuple and len(sigmas_tuple) >= total_calls:
                    n0 = sum(1 for s in sigmas_tuple[:total_calls] if float(s) >= float(br))
        if n0 is None and isinstance(bt, int | float) and not isinstance(bt, bool) and ts_list:
            n0 = sum(1 for t in ts_list[:total_calls] if float(t) >= float(bt))

        if n0 is not None and 0 < n0 < total_calls:
            n1 = total_calls - n0
            if len(sigmas_tuple) == total_calls + 1:
                s0 = sigmas_tuple[: n0 + 1]
                s1 = sigmas_tuple[n0:]
            elif len(sigmas_tuple) == total_calls:
                s0 = sigmas_tuple[:n0]
                s1 = sigmas_tuple[n0:]
            else:
                s0 = sigmas_tuple
                s1 = sigmas_tuple
            return [
                (
                    StagedSchedule(
                        sigmas=s0,
                        num_steps=n0,
                        guidance_scale=guidance_scale,
                        do_cfg=do_cfg,
                        timestep_scale=timestep_scale,
                        use_cursor_indexing=True,
                        is_stochastic_sampler=is_stochastic,
                        stochastic_reason=stochastic_reason,
                    ),
                    list(s0) if s0 else None,
                ),
                (
                    StagedSchedule(
                        sigmas=s1,
                        num_steps=n1,
                        guidance_scale=guidance_scale,
                        do_cfg=do_cfg,
                        timestep_scale=timestep_scale,
                        use_cursor_indexing=True,
                        is_stochastic_sampler=is_stochastic,
                        stochastic_reason=stochastic_reason,
                    ),
                    list(s1) if s1 else None,
                ),
            ]

    per_xfm_sigmas = list(sigmas_tuple) if sigmas_tuple else None
    return [
        (
            StagedSchedule(
                sigmas=sigmas_tuple,
                num_steps=total_calls,
                guidance_scale=guidance_scale,
                do_cfg=do_cfg,
                timestep_scale=timestep_scale,
                use_cursor_indexing=True,
                is_stochastic_sampler=is_stochastic,
                stochastic_reason=stochastic_reason,
            ),
            per_xfm_sigmas,
        )
        for _ in transformers
    ]


def _ensure_multi_xfm_forward_hooks(pipe: Any, state: _PipeHookState, transformers: list[Any]) -> None:
    if len(transformers) < 2:
        return
    pipe_ref = _WeakOrDirectRef(pipe)
    for xfm in transformers:
        xid = id(xfm)
        if xid in state.saved_xfm_attrs or not hasattr(xfm, "__dict__"):
            continue
        saved: dict[str, Any] = {}
        xfm_ref = _WeakOrDirectRef(xfm)

        def _make_fwd_wrapper(
            orig_func: Any | None,
            orig_callable: Any | None,
            bound_xfm_ref: _WeakOrDirectRef = xfm_ref,
            bound_id: int = xid,
        ) -> Any:
            def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
                cur_pipe = pipe_ref()
                cur_xfm = bound_xfm_ref()
                cur_state = _get_hook_state(cur_pipe) if cur_pipe is not None else None
                if cur_pipe is None or cur_state is None:
                    return _call_original(orig_func, orig_callable, cur_xfm, *args, **kwargs)
                prev_id = cur_state.last_active_xfm_id
                if prev_id is not None and prev_id != bound_id:
                    cur_state.switch_count += 1
                    cur_xfms = discover_transformers(cur_pipe)
                    if cur_state.switch_count == 1:
                        for cand in cur_xfms:
                            if id(cand) == prev_id:
                                _close_transformer_session(cand, unload_low_vram=False)
                                break
                    else:
                        for cand in cur_xfms:
                            setter = getattr(cand, "set_peer_handoff", None)
                            if callable(setter):
                                cid = id(cand)
                                if cid not in cur_state.saved_peer_handoffs:
                                    prev_rel = getattr(cand, "_peer_release_on_last_step", None)
                                    prev_pol = getattr(cand, "_peer_policy", None)
                                    cur_state.saved_peer_handoffs[cid] = (
                                        _WeakOrDirectRef(cand),
                                        prev_rel,
                                        prev_pol,
                                    )
                                cur_rel = getattr(cand, "_peer_release_on_last_step", None)
                                setter(release_on_last_step=cur_rel, peer_policy="co_resident_pair")
                cur_state.last_active_xfm_id = bound_id
                return _call_original(orig_func, orig_callable, cur_xfm, *args, **kwargs)

            return _wrapped_forward

        _save_and_wrap(xfm, "forward", saved, _make_fwd_wrapper)
        if saved:
            state.saved_xfm_attrs[xid] = (xfm_ref, saved)


def attach_session_hooks(pipe: Any, *, primary_scheduler: Any | None = None) -> Any:
    """Attach instance-level Tier-1 session lifecycle hooks to ``pipe``.

    Only the single primary scheduler (``primary_scheduler`` if supplied, else
    ``pipe.scheduler``) is wrapped. Auxiliary schedulers attached to the
    pipeline or created via ``copy.deepcopy(pipe.scheduler)`` are never hooked.
    ``pipe.__class__`` is never modified.
    """
    existing = _get_hook_state(pipe)
    prev_low_vram = existing.low_vram if existing is not None else False
    if existing is not None:
        detach_session_hooks(pipe)

    sched = primary_scheduler if primary_scheduler is not None else getattr(pipe, "scheduler", None)
    pipe_ref = _WeakOrDirectRef(pipe)
    sched_ref = _WeakOrDirectRef(sched) if sched is not None else None
    state = _PipeHookState(
        _primary_scheduler_ref=sched_ref,
        saved_sched_attrs={},
        saved_pipe_attrs={},
        total_step_calls=None,
        step_calls=0,
        low_vram=prev_low_vram,
    )
    pipe.__dict__[_HOOK_STATE_ATTR] = state
    init_transformers = discover_transformers(pipe)
    _ensure_multi_xfm_forward_hooks(pipe, state, init_transformers)
    if sched is not None:
        for transformer in init_transformers:
            _bind_scheduler_to_transformer(transformer, sched)

    if sched is not None and sched_ref is not None and hasattr(sched, "__dict__"):
        def _make_set_timesteps_wrapper(orig_func: Any | None, orig_callable: Any | None) -> Any:
            def _wrapped_set_timesteps(*args: Any, **kwargs: Any) -> Any:
                cur_pipe = pipe_ref()
                cur_sched = sched_ref()
                cur_state = _get_hook_state(cur_pipe) if cur_pipe is not None else None
                if cur_pipe is None or cur_sched is None or cur_state is None:
                    return _call_original(orig_func, orig_callable, cur_sched, *args, **kwargs)
                _close_all_sessions(cur_pipe, unload_low_vram=False)
                result = _call_original(orig_func, orig_callable, cur_sched, *args, **kwargs)

                sigmas_list = _to_float_list(getattr(cur_sched, "sigmas", None))
                ts_list = _to_float_list(getattr(cur_sched, "timesteps", None))
                total_calls = _infer_total_step_calls(cur_sched, sigmas_list)
                cur_state.total_step_calls = total_calls
                cur_state.step_calls = 0
                cur_state.last_active_xfm_id = None
                cur_state.switch_count = 0
                cur_sched.__dict__[_STEP_CALLS_ATTR] = 0

                guidance_scale_raw = getattr(cur_pipe, "guidance_scale", None)
                guidance_scale = 1.0
                if guidance_scale_raw is not None:
                    try:
                        guidance_scale = float(guidance_scale_raw)
                    except (TypeError, ValueError):
                        guidance_scale = 1.0
                do_cfg = bool(getattr(cur_pipe, "do_classifier_free_guidance", False))

                transformers = discover_transformers(cur_pipe)
                cur_state.per_xfm_step_calls = {id(t): 0 for t in transformers}
                _ensure_multi_xfm_forward_hooks(cur_pipe, cur_state, transformers)
                if total_calls is not None and total_calls > 0:
                    sigmas_tuple = tuple(sigmas_list) if sigmas_list is not None else ()
                    timestep_scale = _infer_timestep_scale(ts_list)
                    if len(transformers) >= 2:
                        per_schedules = _split_dual_stage_schedules(
                            cur_pipe,
                            cur_sched,
                            transformers,
                            sigmas_tuple=sigmas_tuple,
                            ts_list=ts_list,
                            total_calls=total_calls,
                            guidance_scale=guidance_scale,
                            do_cfg=do_cfg,
                            timestep_scale=timestep_scale,
                        )
                        for transformer, (xfm_sched, xfm_sigmas) in zip(
                            transformers, per_schedules, strict=True
                        ):
                            _push_schedule_to_transformer(
                                transformer, xfm_sched, xfm_sigmas, scheduler=cur_sched
                            )
                            _set_transformer_hook_cursor(transformer, 0)
                    else:
                        is_stochastic, stochastic_reason = is_stochastic_scheduler(cur_sched)
                        use_cursor_indexing = _should_use_cursor_indexing(sigmas_tuple, total_calls)
                        schedule = StagedSchedule(
                            sigmas=sigmas_tuple,
                            num_steps=total_calls,
                            guidance_scale=guidance_scale,
                            do_cfg=do_cfg,
                            timestep_scale=timestep_scale,
                            use_cursor_indexing=use_cursor_indexing,
                            is_stochastic_sampler=is_stochastic,
                            stochastic_reason=stochastic_reason,
                        )
                        for transformer in transformers:
                            _push_schedule_to_transformer(
                                transformer, schedule, sigmas_list, scheduler=cur_sched
                            )
                            _set_transformer_hook_cursor(transformer, 0)
                else:
                    for transformer in transformers:
                        _set_transformer_hook_cursor(transformer, 0)
                return result

            return _wrapped_set_timesteps

        def _make_step_wrapper(orig_func: Any | None, orig_callable: Any | None) -> Any:
            def _wrapped_step(*args: Any, **kwargs: Any) -> Any:
                cur_pipe = pipe_ref()
                cur_sched = sched_ref()
                cur_state = _get_hook_state(cur_pipe) if cur_pipe is not None else None
                if cur_pipe is None or cur_sched is None or cur_state is None:
                    return _call_original(orig_func, orig_callable, cur_sched, *args, **kwargs)
                try:
                    result = _call_original(orig_func, orig_callable, cur_sched, *args, **kwargs)
                except BaseException:
                    _close_all_sessions(cur_pipe, unload_low_vram=cur_state.low_vram)
                    raise

                cur_state.step_calls += 1
                cur_sched.__dict__[_STEP_CALLS_ATTR] = cur_state.step_calls
                transformers = discover_transformers(cur_pipe)
                if len(transformers) >= 2 and cur_state.last_active_xfm_id is not None:
                    active_id = cur_state.last_active_xfm_id
                    next_cursor = cur_state.per_xfm_step_calls.get(active_id, 0) + 1
                    cur_state.per_xfm_step_calls[active_id] = next_cursor
                    for transformer in transformers:
                        if id(transformer) == active_id:
                            _set_transformer_hook_cursor(transformer, next_cursor)
                            break
                else:
                    for transformer in transformers:
                        _set_transformer_hook_cursor(transformer, cur_state.step_calls)

                total = cur_state.total_step_calls
                cur_idx = getattr(cur_sched, "step_index", None)
                done = (
                    (total is not None and cur_idx is not None and cur_idx >= total)
                    or (total is not None and cur_state.step_calls >= total)
                    or bool(getattr(cur_pipe, "interrupt", False))
                )
                if done:
                    _close_all_sessions(cur_pipe, unload_low_vram=cur_state.low_vram)
                return result

            return _wrapped_step

        _save_and_wrap(sched, "set_timesteps", state.saved_sched_attrs, _make_set_timesteps_wrapper)
        _save_and_wrap(sched, "step", state.saved_sched_attrs, _make_step_wrapper)

    if hasattr(pipe, "__dict__") and callable(getattr(pipe, "maybe_free_model_hooks", None)):
        def _make_free_hooks_wrapper(orig_func: Any | None, orig_callable: Any | None) -> Any:
            def _wrapped_free(*args: Any, **kwargs: Any) -> Any:
                cur_pipe = pipe_ref()
                cur_state = _get_hook_state(cur_pipe) if cur_pipe is not None else None
                if cur_pipe is None or cur_state is None:
                    return _call_original(orig_func, orig_callable, cur_pipe, *args, **kwargs)
                try:
                    return _call_original(orig_func, orig_callable, cur_pipe, *args, **kwargs)
                finally:
                    _close_all_sessions(cur_pipe, unload_low_vram=cur_state.low_vram)

            return _wrapped_free

        _save_and_wrap(pipe, "maybe_free_model_hooks", state.saved_pipe_attrs, _make_free_hooks_wrapper)

    return pipe


def detach_session_hooks(pipe: Any) -> Any:
    """Restore primary scheduler, transformer, and pipeline instance dictionaries."""
    pipe_dict = getattr(pipe, "__dict__", None)
    if not isinstance(pipe_dict, dict):
        return pipe
    state = pipe_dict.pop(_HOOK_STATE_ATTR, None)
    if not isinstance(state, _PipeHookState):
        return pipe

    first_err: BaseException | None = None
    prim_sched = state.primary_scheduler
    if prim_sched is not None:
        for transformer in discover_transformers(pipe):
            cur = getattr(transformer, "bound_scheduler", None)
            if cur is None:
                tracker = getattr(transformer, "_session_tracker", None)
                cur = getattr(tracker, "bound_scheduler", None) if tracker is not None else None
            if cur is prim_sched:
                try:
                    _bind_scheduler_to_transformer(transformer, None)
                except BaseException as exc:  # noqa: BLE001
                    if first_err is None:
                        first_err = exc
        try:
            _restore_attrs(prim_sched, state.saved_sched_attrs)
            if hasattr(prim_sched, "__dict__"):
                prim_sched.__dict__.pop(_STEP_CALLS_ATTR, None)
        except BaseException as exc:  # noqa: BLE001
            if first_err is None:
                first_err = exc
    for xfm_ref, saved_attrs in state.saved_xfm_attrs.values():
        xfm = xfm_ref()
        if xfm is not None:
            try:
                _restore_attrs(xfm, saved_attrs)
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
    for xfm_ref, prev_rel, prev_pol in state.saved_peer_handoffs.values():
        xfm = xfm_ref()
        if xfm is not None:
            setter = getattr(xfm, "set_peer_handoff", None)
            if callable(setter):
                try:
                    setter(release_on_last_step=prev_rel, peer_policy=prev_pol)
                except BaseException as exc:  # noqa: BLE001
                    if first_err is None:
                        first_err = exc
    try:
        _restore_attrs(pipe, state.saved_pipe_attrs)
    except BaseException as exc:  # noqa: BLE001
        if first_err is None:
            first_err = exc
    if first_err is not None:
        raise first_err
    return pipe


@contextlib.contextmanager
def pipe_session(pipe: Any) -> Iterator[Any]:
    """Context manager guaranteeing session cleanup on exit or exception."""
    try:
        yield pipe
    finally:
        state = _get_hook_state(pipe)
        low_vram = bool(state.low_vram) if state is not None else False
        _close_all_sessions(pipe, unload_low_vram=low_vram)


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _snapshot_cache_full(transformer: Any) -> tuple[Any, Any, Any]:
    """Capture current ``(step_cache, block_cache, step_cache_diff_beta)`` using ``_MISSING`` for absent attrs."""
    cache_cfg = getattr(transformer, "_cache_config", None) or getattr(transformer, "cache_config", None)
    if cache_cfg is not None:
        return (
            getattr(cache_cfg, "step_cache", _MISSING),
            getattr(cache_cfg, "block_cache", _MISSING),
            getattr(cache_cfg, "step_cache_diff_beta", _MISSING),
        )
    return (
        getattr(transformer, "step_cache", _MISSING),
        getattr(transformer, "block_cache", _MISSING),
        getattr(transformer, "step_cache_diff_beta", _MISSING),
    )


def _restore_cache_snapshot(
    transformer: Any,
    prev: tuple[Any, ...],
    touched_override: frozenset[str] | set[str] | None = None,
) -> None:
    """Restore a ``_snapshot_cache_full`` snapshot without leaking ``step_cache_diff_beta``."""
    prev_step = prev[0]
    prev_block = prev[1]
    has_beta = len(prev) >= 3
    prev_beta = prev[2] if has_beta else _MISSING
    if touched_override is not None:
        touched: frozenset[str] = frozenset(touched_override)
    elif len(prev) >= 4:
        touched = frozenset(prev[3])
    else:
        touched = frozenset(
            ("step_cache", "block_cache", "step_cache_diff_beta")
            if has_beta
            else ("step_cache", "block_cache")
        )
    set_cache_fn = getattr(transformer, "set_cache", None)
    if callable(set_cache_fn):
        kwargs: dict[str, Any] = {}
        if "step_cache" in touched and prev_step is not None and prev_step is not _MISSING:
            kwargs["step_cache"] = prev_step
        if "block_cache" in touched and prev_block is not None and prev_block is not _MISSING:
            kwargs["block_cache"] = prev_block
        beta_touched = has_beta and "step_cache_diff_beta" in touched
        beta_was_unset = beta_touched and (prev_beta is None or prev_beta is _MISSING)
        beta_handled_by_set_cache = False
        if beta_touched and _callable_accepts_kwarg(set_cache_fn, "step_cache_diff_beta"):
            kwargs["step_cache_diff_beta"] = None if prev_beta is _MISSING else prev_beta
            beta_handled_by_set_cache = True
        if kwargs:
            try:
                set_cache_fn(**kwargs)
            except (TypeError, ValueError):
                if beta_was_unset and "step_cache_diff_beta" in kwargs:
                    beta_handled_by_set_cache = False
                    fallback_kw = {k: v for k, v in kwargs.items() if k != "step_cache_diff_beta"}
                    if fallback_kw:
                        set_cache_fn(**fallback_kw)
                else:
                    raise
        if beta_was_unset or (beta_touched and not beta_handled_by_set_cache):
            inst_dict = getattr(transformer, "__dict__", None)
            if isinstance(inst_dict, dict):
                if "step_cache_diff_beta" in inst_dict:
                    try:
                        if prev_beta is _MISSING:
                            delattr(transformer, "step_cache_diff_beta")
                        elif inst_dict["step_cache_diff_beta"] != prev_beta:
                            setattr(transformer, "step_cache_diff_beta", prev_beta)
                    except AttributeError:
                        pass
            else:
                try:
                    if prev_beta is _MISSING:
                        if hasattr(transformer, "step_cache_diff_beta"):
                            delattr(transformer, "step_cache_diff_beta")
                    elif getattr(transformer, "step_cache_diff_beta", _MISSING) != prev_beta:
                        setattr(transformer, "step_cache_diff_beta", prev_beta)
                except AttributeError:
                    pass
    else:
        pairs: list[tuple[str, Any]] = [
            ("step_cache", prev_step),
            ("block_cache", prev_block),
        ]
        if has_beta:
            pairs.append(("step_cache_diff_beta", prev_beta))
        first_attr_err: AttributeError | None = None
        for attr, val in pairs:
            if attr not in touched:
                continue
            try:
                if val is _MISSING:
                    if hasattr(transformer, attr):
                        delattr(transformer, attr)
                else:
                    setattr(transformer, attr, val)
            except AttributeError as attr_exc:
                if val is not _MISSING and getattr(transformer, attr, _MISSING) == val:
                    continue
                if first_attr_err is None:
                    first_attr_err = attr_exc
        if first_attr_err is not None:
            raise first_attr_err


def apply_cache_on_pipe(
    pipe: Any,
    block_cache: float | None = None,
    step_cache: float | None = None,
    residual_diff_threshold: float | None = None,
    step_cache_diff_beta: float | None = None,
) -> Any:
    """Configure block/step caching on all QuantFunc transformers on ``pipe``."""
    if block_cache is not None and residual_diff_threshold is not None:
        if float(block_cache) != float(residual_diff_threshold):
            raise ValueError(
                "Conflicting values for block_cache and residual_diff_threshold; "
                "provide only one or equal values."
            )
    eff_block_cache = block_cache if block_cache is not None else residual_diff_threshold

    transformers = discover_transformers(pipe)
    if not transformers:
        raise ValueError("No QuantFunc transformer found on pipeline.")

    kwargs: dict[str, Any] = {}
    if eff_block_cache is not None:
        kwargs["block_cache"] = eff_block_cache
    if step_cache is not None:
        kwargs["step_cache"] = step_cache
    if step_cache_diff_beta is not None:
        kwargs["step_cache_diff_beta"] = step_cache_diff_beta

    if kwargs:
        touched_keys = frozenset(kwargs.keys())
        applied: list[tuple[Any, tuple[Any, Any, Any]]] = []
        try:
            for transformer in transformers:
                prev = _snapshot_cache_full(transformer)
                applied.append((transformer, prev))
                transformer.set_cache(**kwargs)
        except Exception:
            for prev_xfm, prev in reversed(applied):
                try:
                    _restore_cache_snapshot(prev_xfm, prev, touched_override=touched_keys)
                except Exception:
                    pass
            raise

    if _get_hook_state(pipe) is None:
        attach_session_hooks(pipe)
    return pipe


def apply_sol_on_pipe(pipe: Any, sol_config: SolConfig | str) -> Any:
    """Apply ``SolConfig`` (or Engine 0.0.22 profile string) to all QuantFunc transformers on ``pipe``."""
    if isinstance(sol_config, str):
        sol_config = SolConfig.from_profile(sol_config)
    elif not isinstance(sol_config, SolConfig):
        raise TypeError(f"Expected SolConfig instance or profile string, got {type(sol_config).__name__}.")

    transformers = discover_transformers(pipe)
    if not transformers:
        raise ValueError("No QuantFunc transformer found on pipeline.")

    for transformer in transformers:
        transformer.set_sol(sol_config)

    if _get_hook_state(pipe) is None:
        attach_session_hooks(pipe)
    return pipe


def enable_offload(pipe: Any, mode: str = "model") -> Any:
    """Enable pipeline CPU offloading and optional low-VRAM end-of-loop unloading."""
    if mode not in _VALID_OFFLOAD_MODES:
        raise ValueError(
            f"Unsupported offload mode {mode!r}; expected one of {_VALID_OFFLOAD_MODES}."
        )

    if _get_hook_state(pipe) is None:
        attach_session_hooks(pipe)
    state = _get_hook_state(pipe)
    if state is not None:
        state.low_vram = mode == "low_vram"

    if mode == "model":
        if callable(getattr(pipe, "enable_model_cpu_offload", None)):
            pipe.enable_model_cpu_offload()
    else:
        if callable(getattr(pipe, "enable_sequential_cpu_offload", None)):
            pipe.enable_sequential_cpu_offload()
        elif callable(getattr(pipe, "enable_model_cpu_offload", None)):
            pipe.enable_model_cpu_offload()

    return pipe
