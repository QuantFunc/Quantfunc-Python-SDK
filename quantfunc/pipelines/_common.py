"""Shared internal L4 helpers for model-specific pipeline loaders and presets."""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Sequence
from typing import Any

import torch

from quantfunc.accelerate.hooks import attach_session_hooks, enable_offload
from quantfunc.sampling.lcm import use_lcm_scheduler
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    use_res_multistep_scheduler,
)

_VALID_PIPELINE_SCHEDULERS: tuple[str, ...] = ("res_multistep", "euler", "lcm", "keep")


def import_diffusers_class(
    module_name: str,
    class_name: str,
    *,
    fallback_names: Sequence[str] = (),
    repo_hint: str | None = None,
) -> Any:
    """Import ``class_name`` (or fallback aliases) from ``module_name`` with actionable errors."""
    names = (class_name, *fallback_names)
    try:
        mod = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"{module_name} is required to load {class_name}. "
            "Install with `pip install quantfunc[diffusers]`."
        ) from exc

    for name in names:
        cls = getattr(mod, name, None)
        if cls is not None:
            return cls

    version = getattr(mod, "__version__", "unknown")
    hint = f" or the official model repository ({repo_hint})" if repo_hint else ""
    if len(names) == 1:
        subject = f"{names[0]} is not available"
    else:
        subject = f"None of {names} are available"
    raise ImportError(
        f"{subject} in installed {module_name} ({version}). "
        f"Install diffusers@main{hint}, or pass an explicit `pipeline_cls=` argument."
    )


def align_size(value: int | float, multiple: int) -> int:
    """Round ``value`` to the nearest positive integer multiple of ``multiple``."""
    if isinstance(multiple, bool) or not isinstance(multiple, int) or multiple <= 0:
        raise ValueError(f"multiple must be a positive integer, got {multiple!r}")
    return max(multiple, int(round(value / multiple)) * multiple)


def resolve_pipeline_execution_device(
    transformer: Any,
    *,
    latents: Any = None,
    prompt_embeds: Any = None,
) -> torch.device:
    """Resolve pipeline execution device without downgrading CUDA inputs or native engine handles to CPU."""
    for candidate in (latents, prompt_embeds):
        if torch.is_tensor(candidate) and candidate.device.type != "meta":
            return candidate.device

    raw_dev = getattr(transformer, "device", None)
    if isinstance(raw_dev, str):
        raw_dev = torch.device(raw_dev)
    if isinstance(raw_dev, torch.device) and raw_dev.type not in ("cpu", "meta"):
        return raw_dev

    handle = getattr(transformer, "_handle", None)
    native_lib = getattr(transformer, "_lib", None)
    if native_lib is None and handle is not None:
        native_lib = getattr(handle, "lib", None)
    if isinstance(native_lib, ctypes.CDLL) and torch.cuda.is_available():
        dev_id = int(getattr(transformer, "_device_id", 0))
        return torch.device(f"cuda:{dev_id}")

    return torch.device("cpu")


def infer_module_device_dtype(module: Any) -> tuple[torch.device | None, torch.dtype | None]:
    """Infer a module's execution ``(device, floating_dtype)`` from attributes, parameters, or buffers."""
    dev: torch.device | None = None
    dtype: torch.dtype | None = None
    raw_dev = getattr(module, "device", None)
    if isinstance(raw_dev, torch.device | str):
        cand = torch.device(raw_dev)
        if cand.type != "meta":
            dev = cand
    raw_dt = getattr(module, "dtype", None)
    if isinstance(raw_dt, torch.dtype) and raw_dt.is_floating_point:
        dtype = raw_dt
    if (dev is None or dtype is None) and callable(getattr(module, "parameters", None)):
        for param in module.parameters():
            if dev is None and param.device.type != "meta":
                dev = param.device
            if dtype is None and param.is_floating_point():
                dtype = param.dtype
            if dev is not None and dtype is not None:
                break
    if (dev is None or dtype is None) and callable(getattr(module, "buffers", None)):
        for buf in module.buffers():
            if dev is None and buf.device.type != "meta":
                dev = buf.device
            if dtype is None and buf.is_floating_point():
                dtype = buf.dtype
            if dev is not None and dtype is not None:
                break
    return dev, dtype


def apply_loader_cond_select_options(
    transformer: Any,
    *,
    refs_speedup: bool,
    condition_select: Any,
) -> None:
    """Apply explicit ``refs_speedup`` / ``condition_select`` onto a pre-supplied transformer without clobbering defaults."""
    if refs_speedup:
        set_rs = getattr(transformer, "set_refs_speedup", None)
        if callable(set_rs):
            set_rs(True)
        else:
            transformer.refs_speedup = True
    if condition_select is not None:
        set_cs = getattr(transformer, "set_condition_select", None)
        if callable(set_cs):
            set_cs(condition_select)
        else:
            transformer.condition_select = condition_select


def finalize_pipeline_load(
    pipe: Any,
    *,
    attach_hooks: bool = True,
    offload: str | None = None,
    primary_scheduler: Any | None = None,
    scheduler: str | None = "res_multistep",
) -> Any:
    """Configure default scheduler, attach Tier-1 session hooks, and optional CPU offload."""
    eff_scheduler = "keep" if scheduler is None else scheduler
    if not isinstance(eff_scheduler, str) or eff_scheduler not in _VALID_PIPELINE_SCHEDULERS:
        raise ValueError(
            f"Unsupported scheduler {scheduler!r}; expected one of {_VALID_PIPELINE_SCHEDULERS} or None."
        )

    eff_primary = primary_scheduler
    if eff_scheduler == "res_multistep":
        active = use_res_multistep_scheduler(pipe, primary_scheduler=primary_scheduler)
        if primary_scheduler is not None:
            eff_primary = active
    elif eff_scheduler == "euler":
        target = primary_scheduler if primary_scheduler is not None else getattr(pipe, "scheduler", None)
        if isinstance(target, FlowMatchResMultistepScheduler):
            target.sampler_mode = "euler"
    elif eff_scheduler == "lcm":
        target = primary_scheduler if primary_scheduler is not None else getattr(pipe, "scheduler", None)
        if isinstance(target, FlowMatchResMultistepScheduler):
            target.sampler_mode = "lcm"
        else:
            active = use_lcm_scheduler(pipe, primary_scheduler=primary_scheduler)
            if primary_scheduler is not None:
                eff_primary = active

    if attach_hooks:
        attach_session_hooks(pipe, primary_scheduler=eff_primary)
    if offload is not None:
        enable_offload(pipe, mode=offload)
    return pipe


__all__ = [
    "align_size",
    "apply_loader_cond_select_options",
    "finalize_pipeline_load",
    "import_diffusers_class",
    "infer_module_device_dtype",
    "resolve_pipeline_execution_device",
]
