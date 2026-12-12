"""Generic, model-agnostic multi-stage sampling primitives."""

from __future__ import annotations

from quantfunc.sampling.bundle import LatentBundle
from quantfunc.sampling.lcm import FlowMatchLCMScheduler, use_lcm_scheduler
from quantfunc.sampling.postprocess import apply_image_cas, resolve_cas_strength
from quantfunc.sampling.renoise import FlowMatchRenoise
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    bypass_explicit_sigma_shift,
    use_res_multistep_scheduler,
)
from quantfunc.sampling.runner import MultiStageRunner, StageResult, StageSpec, run_stages
from quantfunc.sampling.sigmas import (
    build_linear_sigmas,
    build_logit_normal_sigmas,
    denoise_sigmas,
    interpolate_anchor_sigmas,
    split_sigmas,
)
from quantfunc.sampling.upscalers import (
    InterpolateLatentUpscaler,
    LatentUpscaler,
    video_only_upscaler,
)

__all__ = [
    "FlowMatchLCMScheduler",
    "FlowMatchRenoise",
    "FlowMatchResMultistepScheduler",
    "InterpolateLatentUpscaler",
    "LatentBundle",
    "LatentUpscaler",
    "MultiStageRunner",
    "StageResult",
    "StageSpec",
    "apply_image_cas",
    "build_linear_sigmas",
    "build_logit_normal_sigmas",
    "bypass_explicit_sigma_shift",
    "denoise_sigmas",
    "interpolate_anchor_sigmas",
    "resolve_cas_strength",
    "run_stages",
    "split_sigmas",
    "use_lcm_scheduler",
    "use_res_multistep_scheduler",
    "video_only_upscaler",
]
