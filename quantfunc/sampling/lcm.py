"""Flow-matching Latent Consistency Model (LCM) scheduler and pipeline helper.

Provides exact parity with rectified-flow LCM consistency sampling (zero noise
on terminal ``sigma_next <= 0``, per-step linear interpolation from ``s_noise``
to ``s_noise_end``, and optional ``noise_clip_std * noise.std()`` clamping)
with full ``ConfigMixin.from_config`` support and pure-PyTorch fallback.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from quantfunc.core.protocols import get_step_observer
from quantfunc.sampling.res_multistep import (
    _DEFAULT_MIN_STEP_RATIO,
    FlowMatchResMultistepScheduler,
    _attach_base_init_signature,
    _extract_scheduler_config,
    _is_flow_match_euler_scheduler,
    _validate_nonneg_finite,
    _validate_optional_nonneg_finite,
)


class FlowMatchLCMScheduler(FlowMatchResMultistepScheduler):
    """Flow-matching LCM scheduler defaulting to ``sampler_mode="lcm"``."""

    order: int = 1

    def __init__(
        self,
        *args: Any,
        sampler_mode: Literal["res_multistep", "euler", "lcm"] = "lcm",
        min_step_ratio: float = _DEFAULT_MIN_STEP_RATIO,
        s_noise: float = 1.0,
        s_noise_end: float | None = None,
        noise_clip_std: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            *args,
            sampler_mode=sampler_mode,
            min_step_ratio=min_step_ratio,
            s_noise=s_noise,
            s_noise_end=s_noise_end,
            noise_clip_std=noise_clip_std,
            **kwargs,
        )


_LCM_EXTRA_INIT_PARAMS: tuple[tuple[str, Any], ...] = (
    ("sampler_mode", "lcm"),
    ("min_step_ratio", _DEFAULT_MIN_STEP_RATIO),
    ("s_noise", 1.0),
    ("s_noise_end", None),
    ("noise_clip_std", 0.0),
)

_attach_base_init_signature(FlowMatchLCMScheduler, _LCM_EXTRA_INIT_PARAMS)


def use_lcm_scheduler(
    pipe: Any,
    *,
    primary_scheduler: Any | None = None,
    force: bool = False,
    s_noise: float = 1.0,
    s_noise_end: float | None = None,
    noise_clip_std: float = 0.0,
) -> Any:
    """Replace a pipeline's flow-matching scheduler with ``FlowMatchLCMScheduler``.

    Idempotent when the active scheduler is already a ``FlowMatchLCMScheduler``
    (updating its noise dials and ensuring ``sampler_mode == "lcm"``).
    Non-FlowMatch-Euler custom or mock schedulers are preserved untouched unless
    ``force=True``. Preserves runtime ``shift`` and re-attaches session hooks
    if they were previously bound to the replaced scheduler.
    """
    val_s_noise = _validate_nonneg_finite(s_noise, "s_noise")
    val_s_noise_end = _validate_optional_nonneg_finite(s_noise_end, "s_noise_end")
    val_noise_clip = _validate_nonneg_finite(noise_clip_std, "noise_clip_std")

    sched = primary_scheduler if primary_scheduler is not None else getattr(pipe, "scheduler", None)
    if sched is None:
        return None

    if isinstance(sched, FlowMatchLCMScheduler):
        sched.sampler_mode = "lcm"
        sched.s_noise = val_s_noise
        sched.s_noise_end = val_s_noise_end
        sched.noise_clip_std = val_noise_clip
        observer = get_step_observer()
        bind_fn = getattr(observer, "bind_scheduler", None)
        if callable(bind_fn):
            bind_fn(pipe, sched)
        return sched

    is_compatible = isinstance(sched, FlowMatchResMultistepScheduler) or _is_flow_match_euler_scheduler(sched)
    if not is_compatible and not force:
        return sched

    cfg = _extract_scheduler_config(sched)
    new_sched = FlowMatchLCMScheduler.from_config(
        cfg,
        s_noise=val_s_noise,
        s_noise_end=val_s_noise_end,
        noise_clip_std=val_noise_clip,
    )

    orig_shift = getattr(sched, "shift", None)
    if (
        isinstance(orig_shift, int | float)
        and not isinstance(orig_shift, bool)
        and math.isfinite(float(orig_shift))
        and callable(getattr(new_sched, "set_shift", None))
    ):
        cur_shift = getattr(new_sched, "shift", None)
        if cur_shift is None or float(orig_shift) != float(cur_shift):
            new_sched.set_shift(float(orig_shift))

    observer = get_step_observer()
    hook_state = observer.get_hook_state(pipe)
    was_hooked_primary = hook_state is not None and hook_state.primary_scheduler is sched

    if primary_scheduler is None or getattr(pipe, "scheduler", None) is sched:
        pipe.scheduler = new_sched
    elif hasattr(pipe, "__dict__"):
        for attr, val in list(pipe.__dict__.items()):
            if val is sched:
                pipe.__dict__[attr] = new_sched

    if was_hooked_primary:
        observer.attach_session_hooks(
            pipe,
            primary_scheduler=new_sched if primary_scheduler is not None else None,
        )
    else:
        bind_fn = getattr(observer, "bind_scheduler", None)
        if callable(bind_fn):
            bind_fn(pipe, new_sched)

    return new_sched


__all__ = [
    "FlowMatchLCMScheduler",
    "use_lcm_scheduler",
]
