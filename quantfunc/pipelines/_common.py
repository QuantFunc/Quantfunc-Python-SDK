"""Shared internal L4 helpers for model-specific pipeline loaders and presets."""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import logging
import math
import os
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from quantfunc.accelerate.hooks import attach_session_hooks, enable_offload
from quantfunc.core._pipe_hooks import bind_scheduler_to_pipe
from quantfunc.core._vae_latent_norm import (
    scale_vae_latents,
    unscale_vae_latents,
    validate_vae_channel_stats,
    validate_vae_scalar_stats,
)
from quantfunc.core.tensor_bytes import is_cdll_instance, tensor_cpu_bytes_view
from quantfunc.core.config import (
    WIRE_QUALITY_RATIO_KEY,
    _validate_vram_budget_mb,
    normalize_attention_backend,
    normalize_parallel_config,
    validate_refine_options,
)
from quantfunc.core.sol import SolConfig
from quantfunc.enhance import (
    FaceDetectConfig,
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    detect_face_tracks,
    refine_regions,
)
from quantfunc.sampling.lcm import use_lcm_scheduler
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    use_res_multistep_scheduler,
)

_VALID_PIPELINE_SCHEDULERS: tuple[str, ...] = ("res_multistep", "euler", "lcm", "keep")
_VALID_PIXEL_RANGES: tuple[str, ...] = ("auto", "0_1", "neg1_1")
_FLUX2_PATCH_FACTOR: int = 2
_FLUX2_BN_DEFAULT_EPS: float = 1e-4
_logger = logging.getLogger(__name__)

_TRANSFORMER_LOAD_KWARGS: frozenset[str] = frozenset(
    {
        "lib",
        "handle",
        "device_id",
        "config",
        "preset",
        "so_path",
        "auto_install",
        "vram_budget_mb",
        "pinned_memory",
        "cache_dir",
        "local_files_only",
        "subfolder",
        "filename",
        "api_key",
        "server_url",
        "weight_bit_mode",
        "prefix_2x",
        "cuda_graph_mode",
        "step_cache_diff_beta",
        "step_cache",
        "block_cache",
        "sol_config",
        "quality_enhance",
    }
)

_REFINE_CONTEXT_KEYS: tuple[str, ...] = (
    "prompt",
    "negative_prompt",
    "prompt_embeds",
    "negative_prompt_embeds",
    "pooled_prompt_embeds",
    "prompt_attention_mask",
    "negative_prompt_attention_mask",
    "encoder_attention_mask",
    "negative_encoder_attention_mask",
    "attention_mask",
    "negative_attention_mask",
    "context_attention_bias",
    "negative_context_attention_bias",
    "additional_t_cond",
    "guidance",
    "guidance_scale",
    "frame_rate",
    "minimax_refs",
    "av_conditions",
    "ref_conds",
    "ref_images",
    "text_token_tags",
    "shift",
)

COMMON_TRANSFORMER_ACCEL_KWARGS: frozenset[str] = frozenset(
    {
        "step_cache",
        "block_cache",
        "sol_config",
        "quality_enhance",
    }
)
COMMON_REFINE_KWARGS: frozenset[str] = frozenset(
    {
        "refine_steps",
        "refine_step_pct",
        "refine_step_anchor",
    }
)
_NONCANONICAL_ACCEL_KWARGS: dict[str, str] = {
    "step_cache_thresh": "step_cache",
    "block_cache_thresh": "block_cache",
    "sparse_attn": "sol_config",
    WIRE_QUALITY_RATIO_KEY: "quality_enhance",
}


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


def resolve_pipeline_parallel_args(
    parallel: Any = None,
    devices: int | Sequence[int] | str | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    *,
    normalize_always: bool = False,
    gpu_probe: Callable[[], Sequence[Any]] | None = None,
) -> tuple[Any, int | Sequence[int] | str | None]:
    """Resolve pipeline ``(parallel, devices, gpu_devices)`` once upfront.

    When ``normalize_always`` is True or ``gpu_devices is not None``, validates and
    returns ``(resolved_parallel, None)`` so downstream loaders never re-probe or
    self-conflict. Otherwise forwards ``(parallel, devices)`` verbatim to preserve
    caller-mocked forwarding assertions.
    """
    if gpu_devices is not None or normalize_always:
        resolved = normalize_parallel_config(
            parallel,
            devices=devices,
            gpu_devices=gpu_devices,
            gpu_probe=gpu_probe,
        )
        return resolved, None
    return parallel, devices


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
        if torch.is_tensor(candidate) and candidate.device.type not in ("cpu", "meta"):
            return candidate.device

    if getattr(transformer, "_handle", None) is None and getattr(transformer, "transformer", None) is not None:
        transformer = transformer.transformer

    raw_dev = getattr(transformer, "device", None)
    if isinstance(raw_dev, str):
        raw_dev = torch.device(raw_dev)
    if isinstance(raw_dev, torch.device) and raw_dev.type not in ("cpu", "meta"):
        return raw_dev

    handle = getattr(transformer, "_handle", None)
    native_lib = getattr(transformer, "_lib", None)
    if native_lib is None and handle is not None:
        native_lib = getattr(handle, "lib", None)
    if (
        is_cdll_instance(native_lib) or bool(getattr(native_lib, "_qf_requires_device_ptrs", False))
    ) and torch.cuda.is_available():
        raw_dev_id = getattr(transformer, "_device_id", None)
        if raw_dev_id is None and handle is not None:
            raw_dev_id = getattr(handle, "device_id", None)
        dev_id = int(raw_dev_id) if raw_dev_id is not None and int(raw_dev_id) >= 0 else 0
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


def _validate_finite_nonneg_accel(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return fval


def validate_loader_accel_options(
    *,
    step_cache: float = 0.0,
    block_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    quality_enhance: bool = False,
    attention_backend: str = "auto",
    step_cache_diff_beta: float = 0.0,
    vram_budget_mb: int = 0,
    extra_kwargs: Mapping[str, Any] | None = None,
    loader_name: str = "pipeline loader",
) -> tuple[str, float, float, SolConfig | None]:
    """Validate canonical acceleration kwargs and reject non-canonical aliases fail-closed."""
    if extra_kwargs:
        if "refine_algo" in extra_kwargs:
            raise TypeError(f"{loader_name} got an unexpected keyword argument 'refine_algo'")
        for bad_key, canonical_key in _NONCANONICAL_ACCEL_KWARGS.items():
            if bad_key in extra_kwargs:
                raise ValueError(
                    f"{loader_name} does not accept non-canonical argument {bad_key!r}; "
                    f"use {canonical_key!r} instead."
                )
    norm_backend = normalize_attention_backend(attention_backend)
    if not isinstance(quality_enhance, bool):
        raise ValueError(f"quality_enhance must be bool, got {quality_enhance!r}")
    eff_step = _validate_finite_nonneg_accel(step_cache, "step_cache")
    eff_block = _validate_finite_nonneg_accel(block_cache, "block_cache")
    eff_beta = _validate_finite_nonneg_accel(step_cache_diff_beta, "step_cache_diff_beta")
    if eff_beta > 1.0:
        raise ValueError(f"step_cache_diff_beta must be in [0.0, 1.0], got {step_cache_diff_beta!r}")
    _validate_vram_budget_mb(vram_budget_mb)
    if isinstance(sol_config, str):
        eff_sol: SolConfig | None = SolConfig.from_profile(sol_config)
    elif sol_config is None or isinstance(sol_config, SolConfig):
        eff_sol = sol_config
    else:
        raise TypeError(
            f"sol_config must be a SolConfig, profile string, or None, got {type(sol_config).__name__}"
        )
    return norm_backend, eff_step, eff_block, eff_sol


def build_loader_xfm_accel_kwargs(
    *,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    step_cache: float = 0.0,
    block_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    quality_enhance: bool = False,
    include_defaults: bool = False,
) -> dict[str, Any]:
    """Build transformer acceleration & VRAM budget kwargs for ``from_pretrained()``."""
    out: dict[str, Any] = {}
    if include_defaults or quality_enhance:
        out["quality_enhance"] = quality_enhance
    if include_defaults or block_cache != 0.0:
        out["block_cache"] = block_cache
    if include_defaults or step_cache != 0.0:
        out["step_cache"] = step_cache
    if include_defaults or sol_config is not None:
        out["sol_config"] = sol_config
    if vram_budget_mb != 0:
        out["vram_budget_mb"] = vram_budget_mb
    if step_cache_diff_beta != 0.0:
        out["step_cache_diff_beta"] = step_cache_diff_beta
    return out


def apply_loader_accel_options(
    transformer: Any,
    *,
    step_cache: float = 0.0,
    block_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    quality_enhance: bool = False,
    attention_backend: str = "auto",
    step_cache_diff_beta: float = 0.0,
    vram_budget_mb: int = 0,
) -> None:
    """Apply explicit canonical acceleration options onto a pre-supplied transformer without clobbering defaults."""
    norm_backend, eff_step, eff_block, eff_sol = validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
    )
    eff_beta = float(step_cache_diff_beta)
    eff_budget = int(vram_budget_mb)
    if eff_budget > 0:
        set_budget = getattr(transformer, "set_vram_budget_mb", None)
        if callable(set_budget):
            set_budget(eff_budget)
        else:
            cur_budget = getattr(transformer, "vram_budget_mb", None)
            if cur_budget is None and getattr(transformer, "_engine_config", None) is not None:
                cur_budget = getattr(transformer._engine_config, "vram_budget_mb", None)
            if not (
                isinstance(cur_budget, int)
                and not isinstance(cur_budget, bool)
                and int(cur_budget) == eff_budget
            ):
                raise ValueError(
                    f"Cannot apply non-zero vram_budget_mb={eff_budget} to a pre-built transformer "
                    f"(current vram_budget_mb={cur_budget!r}); pass vram_budget_mb when loading the transformer "
                    "via from_pretrained() or omit transformer=."
                )
    if norm_backend != "auto":
        set_ab = getattr(transformer, "set_attention_backend", None)
        if callable(set_ab):
            set_ab(norm_backend)
        else:
            transformer.attention_backend = norm_backend
    if eff_step > 0.0 or eff_block > 0.0 or eff_beta > 0.0:
        cache_kw: dict[str, float] = {}
        if eff_step > 0.0:
            cache_kw["step_cache"] = eff_step
        if eff_block > 0.0:
            cache_kw["block_cache"] = eff_block
        if eff_beta > 0.0:
            cache_kw["step_cache_diff_beta"] = eff_beta
        set_cache = getattr(transformer, "set_cache", None)
        if callable(set_cache):
            set_cache(**cache_kw)
        else:
            if "step_cache" in cache_kw:
                transformer.step_cache = cache_kw["step_cache"]
            if "block_cache" in cache_kw:
                transformer.block_cache = cache_kw["block_cache"]
            if "step_cache_diff_beta" in cache_kw:
                transformer.step_cache_diff_beta = cache_kw["step_cache_diff_beta"]
    if eff_sol is not None:
        set_sol = getattr(transformer, "set_sol", None)
        if callable(set_sol):
            set_sol(eff_sol)
        else:
            transformer.sol_config = eff_sol
    if quality_enhance:
        set_qe = getattr(transformer, "set_quality_enhance", None)
        if callable(set_qe):
            set_qe(True)
        else:
            transformer.quality_enhance = True


def validate_loader_refine_options(
    *,
    refine_steps: Any = None,
    refine_step_pct: Any = None,
    refine_step_anchor: Any = None,
    extra_kwargs: Mapping[str, Any] | None = None,
    loader_name: str = "pipeline loader",
) -> dict[str, Any]:
    """Fail-closed validation for step-level activation refinement pipeline loader kwargs."""
    if extra_kwargs and "refine_algo" in extra_kwargs:
        raise TypeError(f"{loader_name} got an unexpected keyword argument 'refine_algo'")
    return validate_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
    )


def apply_loader_refine_options(
    transformer: Any,
    *,
    refine_steps: Any = None,
    refine_step_pct: Any = None,
    refine_step_anchor: Any = None,
) -> None:
    """Apply explicit step-level refinement options onto a pre-supplied transformer without clobbering siblings."""
    validated = validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
    )
    if not validated:
        return
    set_fn = getattr(transformer, "set_refine_options", None)
    if not callable(set_fn):
        raise TypeError(
            f"Pre-supplied transformer {type(transformer).__name__!r} does not support "
            f"step-level refinement options ({', '.join(sorted(validated))}); "
            "expected a QuantFunc transformer exposing set_refine_options()."
        )
    state_fn = getattr(transformer, "_snapshot_refine_state", None)
    if callable(state_fn):
        cur_steps, cur_pct, cur_anchor = state_fn()
    else:
        snap_fn = getattr(transformer, "_snapshot_refine_options", None)
        if callable(snap_fn):
            cur_pct, cur_anchor = snap_fn()
        else:
            cur_pct = getattr(transformer, "refine_step_pct", getattr(transformer, "_refine_step_pct", None))
            cur_anchor = getattr(transformer, "refine_step_anchor", getattr(transformer, "_refine_step_anchor", None))
        cur_steps = getattr(transformer, "refine_steps", getattr(transformer, "_refine_steps", None))

    if "refine_steps" in validated:
        merged_steps = validated["refine_steps"]
        merged_pct = None
    elif "refine_step_pct" in validated:
        merged_steps = None
        merged_pct = validated["refine_step_pct"]
    else:
        merged_steps = cur_steps
        merged_pct = cur_pct
    merged_anchor = validated["refine_step_anchor"] if "refine_step_anchor" in validated else cur_anchor

    if _callable_accepts_kwarg(set_fn, "refine_steps"):
        set_fn(
            refine_steps=merged_steps,
            refine_step_pct=merged_pct,
            refine_step_anchor=merged_anchor,
        )
    else:
        if merged_steps is not None:
            raise TypeError(
                f"Pre-supplied transformer {type(transformer).__name__!r} set_refine_options() "
                "does not accept 'refine_steps'."
            )
        set_fn(
            refine_step_pct=merged_pct,
            refine_step_anchor=merged_anchor,
        )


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
        if (
            isinstance(active, FlowMatchResMultistepScheduler)
            and getattr(active, "sampler_mode", None) != "res_multistep"
        ):
            active.sampler_mode = "res_multistep"
        if primary_scheduler is not None:
            eff_primary = active
    elif eff_scheduler == "euler":
        target = primary_scheduler if primary_scheduler is not None else getattr(pipe, "scheduler", None)
        if (
            isinstance(target, FlowMatchResMultistepScheduler)
            and getattr(target, "sampler_mode", None) != "euler"
        ):
            target.sampler_mode = "euler"
    elif eff_scheduler == "lcm":
        target = primary_scheduler if primary_scheduler is not None else getattr(pipe, "scheduler", None)
        if isinstance(target, FlowMatchResMultistepScheduler):
            if getattr(target, "sampler_mode", None) != "lcm":
                target.sampler_mode = "lcm"
            bind_scheduler_to_pipe(pipe, target)
        else:
            active = use_lcm_scheduler(pipe, primary_scheduler=primary_scheduler)
            if primary_scheduler is not None:
                eff_primary = active

    if attach_hooks:
        attach_session_hooks(pipe, primary_scheduler=eff_primary)
    else:
        live_sched = eff_primary if eff_primary is not None else getattr(pipe, "scheduler", None)
        if live_sched is not None:
            bind_scheduler_to_pipe(pipe, live_sched)
    if offload is not None:
        enable_offload(pipe, mode=offload)
    return pipe


def close_pipeline_components(*components: Any) -> None:
    """Idempotently close native pipeline components (transformers, routers, VAEs), preserving first error."""
    first_err: BaseException | None = None
    seen: set[int] = set()
    for comp in components:
        if comp is None or id(comp) in seen:
            continue
        seen.add(id(comp))
        close_fn = getattr(comp, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
    if first_err is not None:
        raise first_err


def patchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    """Fold 2x2 spatial patches into channels for 128-channel Flux2-family VAEs."""
    b, c, h, w = (int(d) for d in latents.shape)
    if h % _FLUX2_PATCH_FACTOR != 0 or w % _FLUX2_PATCH_FACTOR != 0:
        raise ValueError(f"Flux2 2x2 patchify requires even spatial dims, got {(h, w)}")
    x = latents.view(b, c, h // 2, 2, w // 2, 2)
    x = x.permute(0, 1, 3, 5, 2, 4)
    return x.reshape(b, c * 4, h // 2, w // 2)


def unpatchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    """Unfold 2x2 channel-packed patches back to 32-channel Flux2 VAE latent space."""
    b, c4, h, w = (int(d) for d in latents.shape)
    if c4 % 4 != 0:
        raise ValueError(f"Flux2 2x2 unpatchify requires channels divisible by 4, got {c4}")
    c = c4 // 4
    x = latents.reshape(b, c, 2, 2, h, w)
    x = x.permute(0, 1, 4, 2, 5, 3)
    return x.reshape(b, c, h * 2, w * 2)


def vae_bn_stats(vae: Any) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Extract ``(running_mean, running_var, eps)`` from a Flux2-style BN VAE, or ``None``."""
    bn = getattr(vae, "bn", None)
    if bn is None:
        return None
    rm = getattr(bn, "running_mean", None)
    rv = getattr(bn, "running_var", None)
    if rm is None or rv is None:
        return None
    if not torch.is_tensor(rm):
        rm = torch.as_tensor(rm, dtype=torch.float32)
    if not torch.is_tensor(rv):
        rv = torch.as_tensor(rv, dtype=torch.float32)
    cfg = getattr(vae, "config", None)
    raw_eps = getattr(cfg, "batch_norm_eps", None) if cfg is not None else None
    if raw_eps is None:
        raw_eps = getattr(bn, "eps", None)
    if raw_eps is None:
        raw_eps = getattr(vae, "bn_eps", _FLUX2_BN_DEFAULT_EPS)
    return rm, rv, float(raw_eps)


def _infer_override_channels(raw_mean: Any, raw_std: Any) -> int:
    for raw in (raw_mean, raw_std):
        if isinstance(raw, torch.Tensor):
            if raw.ndim == 1 and int(raw.shape[0]) > 0:
                return int(raw.shape[0])
            if raw.ndim in (4, 5) and int(raw.shape[1]) > 0:
                return int(raw.shape[1])
        elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray) and len(raw) > 0:
            return len(raw)
    return 1


def _validate_single_file_stat_overrides(
    overrides: Mapping[str, Any] | None,
    *,
    vp: Path,
    label: str,
) -> None:
    if not overrides:
        return
    if "scaling_factor" in overrides or "shift_factor" in overrides:
        validate_vae_scalar_stats(
            overrides.get("scaling_factor"),
            overrides.get("shift_factor"),
            label=label,
        )
    if "latents_mean" in overrides or "latents_std" in overrides:
        raw_mean = overrides.get("latents_mean")
        raw_std = overrides.get("latents_std")
        if "latent_channels" in overrides:
            ch = overrides["latent_channels"]
        else:
            inferred = _single_file_vae_config_kwargs(vp) if vp.is_file() else {}
            ch = (
                inferred["latent_channels"]
                if "latent_channels" in inferred
                else _infer_override_channels(raw_mean, raw_std)
            )
        validate_vae_channel_stats(raw_mean, raw_std, ch, label=label)


def tensor_to_pil_list(images: torch.Tensor) -> list[Any]:
    """Convert ``[B, C, H, W]`` (or ``[B, C, 1, H, W]``) tensor in ``[0, 1]`` into RGB PIL images."""
    from PIL import Image

    t = images.squeeze(2) if (images.ndim == 5 and int(images.shape[2]) == 1) else images
    out: list[Any] = []
    cpu_imgs = t.detach().clamp(0.0, 1.0).mul(255.0).round().to(dtype=torch.uint8, device="cpu")
    for idx in range(int(cpu_imgs.shape[0])):
        hwc = cpu_imgs[idx].permute(1, 2, 0).contiguous()
        h, w, c = (int(d) for d in hwc.shape)
        if c == 1:
            hwc = hwc.expand(h, w, 3).contiguous()
        elif c != 3:
            raise ValueError(f"Expected 1 or 3 image channels for PIL output, got {c}")
        raw = tensor_cpu_bytes_view(hwc)
        out.append(Image.frombytes("RGB", (w, h), raw))
    return out


_LDM_VAE_PREFIXES: tuple[str, ...] = ("", "first_stage_model.", "vae.")
_SINGLE_FILE_16CH_LATENTS: int = 16
_CONV_OUT_4D_RANK: int = 4


def _single_file_vae_config_kwargs(vp: Path) -> dict[str, Any]:
    """Infer pure topology AutoencoderKL overrides from a safetensors header (including extensionless blobs)."""
    from quantfunc.core.checkpoint import sniff_safetensors_header  # noqa: PLC0415

    try:
        header = sniff_safetensors_header(str(vp))
    except (OSError, ValueError):
        return {}
    if not isinstance(header, Mapping) or not header:
        return {}
    latent_ch: int | None = None
    for pfx in _LDM_VAE_PREFIXES:
        meta = header.get(f"{pfx}encoder.conv_out.weight")
        shape = meta.get("shape") if isinstance(meta, Mapping) else None
        if isinstance(shape, list | tuple) and len(shape) == _CONV_OUT_4D_RANK:
            out_ch = shape[0]
            if isinstance(out_ch, int) and not isinstance(out_ch, bool) and out_ch > 0 and out_ch % 2 == 0:
                latent_ch = out_ch // 2
                break
    if latent_ch != _SINGLE_FILE_16CH_LATENTS:
        return {}
    has_quant_conv = any(
        f"{pfx}quant_conv.weight" in header or f"{pfx}post_quant_conv.weight" in header
        for pfx in _LDM_VAE_PREFIXES
    )
    if has_quant_conv:
        return {"latent_channels": _SINGLE_FILE_16CH_LATENTS}
    return {
        "latent_channels": _SINGLE_FILE_16CH_LATENTS,
        "use_quant_conv": False,
        "use_post_quant_conv": False,
    }


def load_optional_vae(
    vae_path: str | os.PathLike[str] | None,
    *,
    torch_dtype: torch.dtype | None,
    prefer_flux2: bool = True,
    label: str = "VAE",
    single_file_config_overrides: Mapping[str, Any] | None = None,
    parallel: Any = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    vram_budget_mb: int = 0,
) -> Any | None:
    """Load an optional VAE from a local file or directory, routing ``.safetensors`` via native ``load_vae()`` first."""
    if vae_path is None:
        return None
    vp = Path(os.path.expanduser(os.fspath(vae_path)))
    if not vp.exists():
        raise FileNotFoundError(f"{label} path does not exist: {vp}")
    _validate_single_file_stat_overrides(single_file_config_overrides, vp=vp, label=label)
    if vp.is_file() and vp.suffix.lower() == ".safetensors":
        from quantfunc.models.vae import load_vae as _load_native_vae  # noqa: PLC0415
        from quantfunc.native.errors import (  # noqa: PLC0415
            AuthError,
            CancelledError,
            EngineBusyError,
            EngineNotInstallable,
            OutOfMemoryError,
            UnsupportedError,
        )

        native_kw: dict[str, Any] = {
            "backend": "native",
            "torch_dtype": torch_dtype,
        }
        if parallel is not None:
            native_kw["parallel"] = parallel
        if devices is not None:
            native_kw["devices"] = devices
        if license_path is not None:
            native_kw["license_path"] = license_path
        if vram_budget_mb:
            native_kw["vram_budget_mb"] = vram_budget_mb
        if single_file_config_overrides and not prefer_flux2:
            inferred = _single_file_vae_config_kwargs(vp)
            if (
                inferred
                and inferred.get("use_quant_conv") is False
                and inferred.get("use_post_quant_conv") is False
            ):
                sibling_cfg: dict[str, Any] = {}
                sib_path = vp.parent / "config.json"
                if sib_path.is_file():
                    try:
                        parsed = json.loads(sib_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            sibling_cfg = parsed
                    except (OSError, ValueError):
                        sibling_cfg = {}
                for cfg_k in ("scaling_factor", "shift_factor", "sample_size", "latents_mean", "latents_std"):
                    if cfg_k in single_file_config_overrides and cfg_k not in sibling_cfg:
                        native_kw[cfg_k] = single_file_config_overrides[cfg_k]
        try:
            return _load_native_vae(str(vp), **native_kw)
        except (AuthError, OutOfMemoryError, EngineBusyError, CancelledError):
            raise
        except (UnsupportedError, EngineNotInstallable, ImportError, FileNotFoundError, OSError) as exc:
            _logger.debug(
                "%s: native FastVAE load_vae(%s) unavailable/unsupported (%s); falling back to Diffusers",
                label,
                vp.name,
                exc,
            )
        except ValueError as exc:
            msg_low = str(exc).lower()
            if any(
                tok in msg_low
                for tok in (
                    "auth",
                    "license",
                    "api key",
                    "api_key",
                    "vram_budget",
                    "parallel",
                    "device",
                    "symlink",
                    "nul",
                    "security",
                    "reparse",
                    "latents_mean",
                    "latents_std",
                    "scaling_factor",
                    "shift_factor",
                    "timestep_conditioning",
                )
            ):
                raise
            _logger.debug(
                "%s: native FastVAE load_vae(%s) checkpoint format incompatible (%s); falling back to Diffusers",
                label,
                vp.name,
                exc,
            )
        except RuntimeError as exc:
            msg_low = str(exc).lower()
            if any(
                tok in msg_low
                for tok in ("auth", "license", "api key", "api_key", "entitlement", "forbidden", "unauthorized", "symlink")
            ):
                raise
            _logger.debug(
                "%s: native FastVAE load_vae(%s) runtime unavailable (%s); falling back to Diffusers",
                label,
                vp.name,
                exc,
            )
    diffusers = importlib.import_module("diffusers")
    auto_kl = diffusers.AutoencoderKL
    vae_cls = (getattr(diffusers, "AutoencoderKLFlux2", None) or auto_kl) if prefer_flux2 else auto_kl
    kw: dict[str, Any] = {}
    if torch_dtype is not None:
        kw["torch_dtype"] = torch_dtype
    if vp.is_file() and hasattr(vae_cls, "from_single_file"):
        if vae_cls is auto_kl:
            inferred = _single_file_vae_config_kwargs(vp)
            if inferred:
                kw.update(inferred)
                if (
                    single_file_config_overrides
                    and inferred.get("use_quant_conv") is False
                    and inferred.get("use_post_quant_conv") is False
                ):
                    kw.update(single_file_config_overrides)
        return vae_cls.from_single_file(str(vp), **kw)
    return vae_cls.from_pretrained(str(vp), **kw)


def load_optional_text_components(
    model_id_or_path: str | os.PathLike[str] | None,
    *,
    text_encoder_path: str | os.PathLike[str] | None = None,
    torch_dtype: torch.dtype | None = None,
) -> tuple[Any | None, Any | None]:
    """Best-effort load optional ``(text_encoder, tokenizer)`` from a local Diffusers/HF directory."""
    src = text_encoder_path or model_id_or_path
    if src is None:
        return None, None
    src_path = Path(os.path.expanduser(os.fspath(src)))
    if not src_path.is_dir():
        return None, None
    if (src_path / "text_encoder").is_dir():
        te_dir = src_path / "text_encoder"
        tok_dir = src_path / "tokenizer" if (src_path / "tokenizer").is_dir() else te_dir
    elif text_encoder_path is not None:
        te_dir = src_path
        tok_dir = src_path / "tokenizer" if (src_path / "tokenizer").is_dir() else te_dir
    elif (src_path / "config.json").is_file() and (
        (src_path / "tokenizer_config.json").is_file() or (src_path / "tokenizer.json").is_file()
    ):
        te_dir = src_path
        tok_dir = src_path
    else:
        return None, None
    try:
        transformers = importlib.import_module("transformers")
        tok = transformers.AutoTokenizer.from_pretrained(str(tok_dir))
        kw: dict[str, Any] = {}
        if torch_dtype is not None:
            kw["torch_dtype"] = torch_dtype
        te = transformers.AutoModel.from_pretrained(str(te_dir), **kw)
        return te, tok
    except Exception:  # noqa: BLE001
        return None, None


def encode_prompt_with_text_encoder(
    tokenizer: Any,
    text_encoder: Any,
    prompt: str | Sequence[str],
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_chat_template: bool = False,
    prefer_penultimate: bool = False,
    label: str = "Pipeline",
) -> torch.Tensor:
    """Encode ``prompt`` via ``tokenizer`` + ``text_encoder`` into ``[B, S, D]`` on ``(device, dtype)``."""
    if tokenizer is None or text_encoder is None:
        raise ValueError(
            f"{label} prompt encoding requires precomputed `prompt_embeds` or loaded `tokenizer` and `text_encoder`."
        )
    texts = [prompt] if isinstance(prompt, str) else list(prompt)
    if not texts or any(not isinstance(t, str) for t in texts):
        raise ValueError(f"{label} prompt must be str or Sequence[str], got {prompt!r}")

    formatted = texts
    if use_chat_template and callable(getattr(tokenizer, "apply_chat_template", None)):
        formatted = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": t}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for t in texts
        ]
    try:
        tokens = tokenizer(formatted, padding=True, return_tensors="pt")
    except TypeError:
        tokens = tokenizer(formatted)

    te_dev, _ = infer_module_device_dtype(text_encoder)
    if isinstance(tokens, Mapping):
        te_inputs = {
            k: (v.to(te_dev) if torch.is_tensor(v) and te_dev is not None else v)
            for k, v in tokens.items()
        }
    elif torch.is_tensor(tokens):
        te_inputs = {"input_ids": tokens.to(te_dev) if te_dev is not None else tokens}
    else:
        raise RuntimeError(f"Unsupported {label} tokenizer output type: {type(tokens).__name__}")

    with torch.no_grad():
        try:
            enc_out = text_encoder(**te_inputs, output_hidden_states=True)
        except TypeError:
            enc_out = text_encoder(**te_inputs)

    if (
        prefer_penultimate
        and hasattr(enc_out, "hidden_states")
        and enc_out.hidden_states
        and len(enc_out.hidden_states) >= 2
    ):
        embeds = enc_out.hidden_states[-2]
    elif hasattr(enc_out, "last_hidden_state") and enc_out.last_hidden_state is not None:
        embeds = enc_out.last_hidden_state
    elif hasattr(enc_out, "hidden_states") and enc_out.hidden_states:
        embeds = enc_out.hidden_states[-1]
    elif isinstance(enc_out, tuple) and enc_out:
        embeds = enc_out[0]
    else:
        embeds = enc_out

    if not torch.is_tensor(embeds):
        raise RuntimeError(f"{label} text_encoder returned non-tensor output: {type(embeds).__name__}")
    if embeds.ndim == 2:
        embeds = embeds.unsqueeze(0)
    return embeds.to(device=device, dtype=dtype)


# ── Shared Face / Region Refinement Helpers (Model-Family Adapter Support) ───


def normalize_pixels_to_neg1_1(
    img: torch.Tensor,
    *,
    pixel_range: str = "auto",
) -> torch.Tensor:
    """Convert floating-point RGB pixels to ``[-1, 1]`` using an explicit range or legacy auto-detect.

    - ``pixel_range="0_1"``: unconditionally applies ``img * 2.0 - 1.0`` (immune to bright-crop ambiguity).
    - ``pixel_range="neg1_1"``: preserves ``img`` as already in ``[-1, 1]`` without rescaling.
    - ``pixel_range="auto"``: backward-compatible heuristic mapping ``[0, 1]`` inputs to ``[-1, 1]``.
    """
    if pixel_range not in _VALID_PIXEL_RANGES:
        raise ValueError(
            f"pixel_range must be one of {_VALID_PIXEL_RANGES}, got {pixel_range!r}"
        )
    out = img.float()
    if pixel_range == "0_1":
        return out * 2.0 - 1.0
    if pixel_range == "neg1_1":
        return out
    if out.numel() > 0 and float(out.min().item()) >= 0.0 and float(out.max().item()) <= 1.0:
        return out * 2.0 - 1.0
    return out


def _callable_accepts_named_kwarg(fn: Any, name: str) -> bool:
    """Return True iff ``fn`` (or its ``forward`` method) explicitly declares parameter ``name``."""
    target = getattr(fn, "forward", None)
    if not callable(target):
        target = fn
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True iff ``fn`` (or its ``forward`` method) accepts keyword ``name`` (explicit or ``**kwargs``)."""
    target = getattr(fn, "forward", None)
    if not callable(target):
        target = fn
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _is_mask_like_tensor(t: Any) -> bool:
    return (
        torch.is_tensor(t)
        and t.ndim <= 2
        and (not t.is_floating_point() or t.dtype == torch.bool)
    )


def resolve_refine_prompt_context(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    pooled_prompt_embeds: torch.Tensor | None = None,
    prompt_attention_mask: torch.Tensor | None = None,
    negative_prompt_attention_mask: torch.Tensor | None = None,
    encoder_attention_mask: torch.Tensor | None = None,
    negative_encoder_attention_mask: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    negative_attention_mask: torch.Tensor | None = None,
    text_token_tags: Any = None,
    do_cfg: bool = False,
    skip_encode: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    eff_mode: str | None = None,
    ref_vlm_encode: str = "auto",
) -> dict[str, Any]:
    """Resolve prompt embeddings & masks for face refinement from precomputed tensors or text ``prompt``.

    Zero-overhead passthrough when ``prompt_embeds`` is already supplied (and no unencoded
    ``negative_prompt`` is requested). When only text ``prompt`` is available, invokes
    ``pipe.encode_prompt``, ``pipe._encode_prompt``, ``pipe._encode_single_prompt``, or
    ``pipe.tokenizer`` + ``pipe.text_encoder`` so diffusion refinement with ``steps > 0``
    never passes ``encoder_hidden_states=None``.
    """
    use_vlm_ref = False
    resolved_prompt_text: str | None = prompt if isinstance(prompt, str) else None
    if eff_mode is not None and (prompt is None or isinstance(prompt, str)):
        from quantfunc._enhance.vlm_prompt import resolve_ref_vlm_prompt

        use_vlm_ref, resolved_prompt_text = resolve_ref_vlm_prompt(
            eff_mode,
            user_prompt=prompt if isinstance(prompt, str) else None,
            ref_vlm_encode=ref_vlm_encode,
        )
        prompt = resolved_prompt_text
    pos_emb = prompt_embeds if torch.is_tensor(prompt_embeds) else None
    neg_emb = negative_prompt_embeds if torch.is_tensor(negative_prompt_embeds) else None
    pooled_emb = pooled_prompt_embeds if torch.is_tensor(pooled_prompt_embeds) else None
    pos_mask = (
        prompt_attention_mask
        if torch.is_tensor(prompt_attention_mask)
        else (
            encoder_attention_mask
            if torch.is_tensor(encoder_attention_mask)
            else (attention_mask if torch.is_tensor(attention_mask) else None)
        )
    )
    neg_mask = (
        negative_prompt_attention_mask
        if torch.is_tensor(negative_prompt_attention_mask)
        else (
            negative_encoder_attention_mask
            if torch.is_tensor(negative_encoder_attention_mask)
            else (negative_attention_mask if torch.is_tensor(negative_attention_mask) else None)
        )
    )
    tags = text_token_tags

    want_pos = not skip_encode and pos_emb is None and prompt is not None
    want_neg = not skip_encode and neg_emb is None and (negative_prompt is not None or bool(do_cfg))
    if (want_pos or want_neg) and pipe is not None:
        xfm = getattr(pipe, "transformer", None)
        eff_dev = device or (
            resolve_pipeline_execution_device(xfm, prompt_embeds=pos_emb)
            if xfm is not None
            else torch.device("cpu")
        )
        raw_dt = getattr(xfm, "dtype", None) if xfm is not None else None
        eff_dt = (
            dtype
            if dtype is not None
            else (
                raw_dt
                if raw_dt in (torch.float16, torch.bfloat16, torch.float32)
                else (pos_emb.dtype if pos_emb is not None else torch.bfloat16)
            )
        )
        eff_prompt = prompt if prompt is not None else ""
        eff_do_cfg = bool(do_cfg or negative_prompt is not None)

        encode_prompt_fn = getattr(pipe, "encode_prompt", None)
        priv_encode_fn = getattr(pipe, "_encode_prompt", None)
        single_encode_fn = getattr(pipe, "_encode_single_prompt", None)
        pipe_tok = getattr(pipe, "tokenizer", None)
        pipe_te = getattr(pipe, "text_encoder", None)

        if callable(encode_prompt_fn):
            try:
                sig = inspect.signature(encode_prompt_fn)
                params = sig.parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            except (TypeError, ValueError):
                params = {}
                has_varkw = False

            call_kw: dict[str, Any] = {}
            if "negative_prompt" in params or has_varkw:
                if negative_prompt is not None:
                    call_kw["negative_prompt"] = negative_prompt
            if "do_classifier_free_guidance" in params:
                call_kw["do_classifier_free_guidance"] = eff_do_cfg
            if "do_cfg" in params:
                call_kw["do_cfg"] = eff_do_cfg
            if "device" in params:
                call_kw["device"] = eff_dev
            if "dtype" in params:
                call_kw["dtype"] = eff_dt
            if "prompt_embeds" in params and pos_emb is not None:
                call_kw["prompt_embeds"] = pos_emb
            if "negative_prompt_embeds" in params and neg_emb is not None:
                call_kw["negative_prompt_embeds"] = neg_emb

            with torch.no_grad():
                if "prompt" in params or has_varkw or not params:
                    enc_res = encode_prompt_fn(prompt=eff_prompt, **call_kw)
                else:
                    enc_res = encode_prompt_fn(eff_prompt, **call_kw)

            if torch.is_tensor(enc_res):
                if pos_emb is None:
                    pos_emb = enc_res
            elif isinstance(enc_res, Mapping):
                if pos_emb is None and torch.is_tensor(enc_res.get("prompt_embeds")):
                    pos_emb = enc_res["prompt_embeds"]
                if neg_emb is None and torch.is_tensor(enc_res.get("negative_prompt_embeds")):
                    neg_emb = enc_res["negative_prompt_embeds"]
                if pooled_emb is None and torch.is_tensor(enc_res.get("pooled_prompt_embeds")):
                    pooled_emb = enc_res["pooled_prompt_embeds"]
                if pos_mask is None:
                    for mk in ("prompt_attention_mask", "encoder_attention_mask", "attention_mask"):
                        if torch.is_tensor(enc_res.get(mk)):
                            pos_mask = enc_res[mk]
                            break
                if neg_mask is None:
                    for mk in ("negative_prompt_attention_mask", "negative_encoder_attention_mask", "negative_attention_mask"):
                        if torch.is_tensor(enc_res.get(mk)):
                            neg_mask = enc_res[mk]
                            break
                if tags is None and enc_res.get("text_token_tags") is not None:
                    tags = enc_res["text_token_tags"]
            elif isinstance(enc_res, tuple) and enc_res:
                if pos_emb is None and torch.is_tensor(enc_res[0]):
                    pos_emb = enc_res[0]
                if len(enc_res) >= 4:
                    if _is_mask_like_tensor(enc_res[1]):
                        if pos_mask is None:
                            pos_mask = enc_res[1]
                        if neg_emb is None and torch.is_tensor(enc_res[2]):
                            neg_emb = enc_res[2]
                        if neg_mask is None and torch.is_tensor(enc_res[3]):
                            neg_mask = enc_res[3]
                    else:
                        if neg_emb is None and torch.is_tensor(enc_res[1]) and enc_res[1].ndim == 3:
                            neg_emb = enc_res[1]
                        if pooled_emb is None and torch.is_tensor(enc_res[2]) and enc_res[2].ndim == 2:
                            pooled_emb = enc_res[2]
                elif len(enc_res) == 3:
                    if torch.is_tensor(enc_res[1]) and enc_res[1].ndim == 3:
                        if neg_emb is None:
                            neg_emb = enc_res[1]
                        if tags is None and enc_res[2] is not None:
                            tags = enc_res[2]
                    elif enc_res[1] is None:
                        if tags is None and enc_res[2] is not None:
                            tags = enc_res[2]
                    elif torch.is_tensor(enc_res[1]) and enc_res[1].ndim == 2 and enc_res[1].is_floating_point():
                        if pooled_emb is None:
                            pooled_emb = enc_res[1]
                    elif _is_mask_like_tensor(enc_res[1]):
                        if pos_mask is None:
                            pos_mask = enc_res[1]
                elif len(enc_res) == 2:
                    if torch.is_tensor(enc_res[1]):
                        if enc_res[1].ndim == 3:
                            if neg_emb is None:
                                neg_emb = enc_res[1]
                        elif _is_mask_like_tensor(enc_res[1]):
                            if pos_mask is None:
                                pos_mask = enc_res[1]
                        elif enc_res[1].ndim == 2 and enc_res[1].is_floating_point():
                            if pooled_emb is None:
                                pooled_emb = enc_res[1]
            else:
                if pos_emb is None and torch.is_tensor(getattr(enc_res, "prompt_embeds", None)):
                    pos_emb = enc_res.prompt_embeds
                if neg_emb is None and torch.is_tensor(getattr(enc_res, "negative_prompt_embeds", None)):
                    neg_emb = enc_res.negative_prompt_embeds
                if pooled_emb is None and torch.is_tensor(getattr(enc_res, "pooled_prompt_embeds", None)):
                    pooled_emb = enc_res.pooled_prompt_embeds
                if pos_mask is None and torch.is_tensor(getattr(enc_res, "prompt_attention_mask", None)):
                    pos_mask = enc_res.prompt_attention_mask
                if neg_mask is None and torch.is_tensor(getattr(enc_res, "negative_prompt_attention_mask", None)):
                    neg_mask = enc_res.negative_prompt_attention_mask
        elif callable(priv_encode_fn) and (pipe_tok is not None and pipe_te is not None):
            with torch.no_grad():
                if want_pos:
                    pos_emb = priv_encode_fn(eff_prompt, device=eff_dev, dtype=eff_dt)
                if want_neg:
                    neg_text = negative_prompt if negative_prompt is not None else ""
                    neg_emb = priv_encode_fn(neg_text, device=eff_dev, dtype=eff_dt)
        elif callable(single_encode_fn) and (pipe_tok is not None and pipe_te is not None):
            def _unwrap_str(raw_p: Any) -> str:
                if isinstance(raw_p, str):
                    return raw_p
                if isinstance(raw_p, Sequence) and not isinstance(raw_p, bytes | bytearray) and raw_p:
                    return str(raw_p[0])
                return str(raw_p)

            with torch.no_grad():
                if want_pos:
                    r_pos = single_encode_fn(_unwrap_str(eff_prompt), device=eff_dev, dtype=eff_dt)
                    if isinstance(r_pos, tuple):
                        pos_emb = r_pos[0]
                        if tags is None and len(r_pos) > 1:
                            tags = r_pos[1]
                    else:
                        pos_emb = r_pos
                if want_neg:
                    neg_text = _unwrap_str(negative_prompt) if negative_prompt is not None else ""
                    r_neg = single_encode_fn(neg_text, device=eff_dev, dtype=eff_dt)
                    neg_emb = r_neg[0] if isinstance(r_neg, tuple) else r_neg
        elif pipe_tok is not None and pipe_te is not None:
            if want_pos:
                pos_emb = encode_prompt_with_text_encoder(
                    pipe_tok,
                    pipe_te,
                    eff_prompt,
                    device=eff_dev,
                    dtype=eff_dt,
                )
            if want_neg:
                neg_text = negative_prompt if negative_prompt is not None else ""
                neg_emb = encode_prompt_with_text_encoder(
                    pipe_tok,
                    pipe_te,
                    neg_text,
                    device=eff_dev,
                    dtype=eff_dt,
                )

    return {
        "prompt_embeds": pos_emb,
        "negative_prompt_embeds": neg_emb,
        "pooled_prompt_embeds": pooled_emb,
        "prompt_attention_mask": pos_mask,
        "negative_prompt_attention_mask": neg_mask,
        "encoder_attention_mask": pos_mask,
        "negative_encoder_attention_mask": neg_mask,
        "use_vlm_ref": use_vlm_ref,
        "resolved_prompt": resolved_prompt_text,
        "attention_mask": pos_mask,
        "negative_attention_mask": neg_mask,
        "text_token_tags": tags,
    }


def align_frame_count(num_frames: int, stride: int) -> int:
    """Align video frame count upward to ``k * stride + 1`` (or return ``0`` when already aligned)."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 1:
        return 0
    if num_frames == 1:
        return 0
    aligned = ((num_frames - 1 + stride - 1) // stride) * stride + 1
    return 0 if aligned == num_frames else aligned


def align_canvas_up(canvas_size: int, multiple: int) -> int:
    """Round ``canvas_size`` upward to a positive multiple of ``multiple``."""
    if isinstance(multiple, bool) or not isinstance(multiple, int) or multiple <= 0:
        raise ValueError(f"multiple must be a positive int, got {multiple!r}")
    size = max(int(canvas_size), multiple)
    return ((size + multiple - 1) // multiple) * multiple


def _collect_transformer_targets(objs: Sequence[Any]) -> list[Any]:
    targets: list[Any] = []
    seen: set[int] = set()
    queue = list(objs)
    while queue:
        obj = queue.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        targets.append(obj)
        for child_attr in ("transformer", "transformer_2", "high_noise_transformer", "low_noise_transformer"):
            child = getattr(obj, child_attr, None)
            if child is not None and id(child) not in seen:
                queue.append(child)
    return targets


_LOW_BIT_OR_AUTO_ATTN_BACKENDS: frozenset[str] = frozenset(
    {"", "auto", "i4xi8", "i4", "int4", "i4xi4"}
)
_EXACT_FLOAT_ATTN_BACKENDS: frozenset[str] = frozenset({"fp16", "bf16", "fp32"})


def _resolve_dense_refine_attention_backend(xfm: Any, prev_ab: Any) -> str | None:
    """Return dense refinement attention backend, or ``None`` to keep ``prev_ab`` untouched.

    Never downgrades exact floating-point attention (``fp16``/``bf16``/``fp32``) to ``int8``,
    and respects model-declared exact-attention requirements (e.g. ``head_dim=256`` models
    whose native engine rejects ``int8`` with ``CA_OPT_AB_D256``).
    """
    prev_norm = prev_ab.strip().lower() if isinstance(prev_ab, str) else ""
    if prev_norm in _EXACT_FLOAT_ATTN_BACKENDS:
        return None
    if prev_ab is not None and prev_norm not in _LOW_BIT_OR_AUTO_ATTN_BACKENDS:
        return None

    preferred = getattr(xfm, "_DENSE_REFINE_ATTENTION_BACKEND", None)
    if isinstance(preferred, str) and preferred.strip():
        target = preferred.strip().lower()
        return None if target == prev_norm else target

    cfg = getattr(xfm, "config", None)
    if cfg is not None:
        head_dim = getattr(cfg, "attention_head_dim", None) or getattr(cfg, "head_dim", None)
        if isinstance(head_dim, int) and not isinstance(head_dim, bool) and head_dim == 256:
            return None

    return "int8"


@contextmanager
def temporary_dense_transformers(*transformers: Any) -> Iterator[None]:
    """Temporarily disable sparse attention, step/block caches, quality_enhance, and cond_select,
    and switch low-bit/auto attention to exact dense attention (``int8`` or model-required ``fp16``).

    All original runtime dials are snapshotted before any mutation and unconditionally rolled back
    in ``finally`` even if a setter or sampling raises mid-way.
    """
    targets = _collect_transformer_targets(transformers)
    saved: list[tuple[Any, dict[str, Any]]] = []
    try:
        for xfm in targets:
            end_sess = getattr(xfm, "_end_session_if_open", None)
            if callable(end_sess):
                end_sess()

            state: dict[str, Any] = {}
            if hasattr(xfm, "sol_config") or callable(getattr(xfm, "set_sol", None)):
                state["sol_config"] = getattr(xfm, "sol_config", None)

            has_cache_dials = (
                hasattr(xfm, "step_cache")
                or hasattr(xfm, "block_cache")
                or callable(getattr(xfm, "set_cache", None))
            )
            if has_cache_dials:
                state["step_cache"] = getattr(xfm, "step_cache", 0.0)
                state["block_cache"] = getattr(xfm, "block_cache", 0.0)

            if hasattr(xfm, "quality_enhance") or callable(getattr(xfm, "set_quality_enhance", None)):
                state["quality_enhance"] = getattr(xfm, "quality_enhance", False)

            if hasattr(xfm, "refs_speedup") or callable(getattr(xfm, "set_refs_speedup", None)):
                state["refs_speedup"] = getattr(xfm, "refs_speedup", False)

            if hasattr(xfm, "condition_select") or callable(getattr(xfm, "set_condition_select", None)):
                state["condition_select"] = getattr(xfm, "condition_select", None)

            target_ab: str | None = None
            if hasattr(xfm, "attention_backend") or callable(getattr(xfm, "set_attention_backend", None)):
                prev_ab = getattr(xfm, "attention_backend", None)
                target_ab = _resolve_dense_refine_attention_backend(xfm, prev_ab)
                if target_ab is not None:
                    state["attention_backend"] = prev_ab

            # Register snapshot BEFORE mutating any dial so mid-entry setter errors still roll back cleanly.
            saved.append((xfm, state))

            if state.get("sol_config") is not None:
                set_sol = getattr(xfm, "set_sol", None)
                if callable(set_sol):
                    set_sol(None)
                else:
                    xfm.sol_config = None

            if has_cache_dials:
                prev_step = state["step_cache"]
                prev_block = state["block_cache"]
                if (isinstance(prev_step, int | float) and prev_step > 0.0) or (
                    isinstance(prev_block, int | float) and prev_block > 0.0
                ):
                    set_cache = getattr(xfm, "set_cache", None)
                    if callable(set_cache):
                        set_cache(block_cache=0.0, step_cache=0.0)
                    else:
                        if hasattr(xfm, "step_cache"):
                            xfm.step_cache = 0.0
                        if hasattr(xfm, "block_cache"):
                            xfm.block_cache = 0.0

            if state.get("quality_enhance"):
                set_qe = getattr(xfm, "set_quality_enhance", None)
                if callable(set_qe):
                    set_qe(False)
                else:
                    xfm.quality_enhance = False

            if state.get("refs_speedup"):
                set_rs = getattr(xfm, "set_refs_speedup", None)
                if callable(set_rs):
                    set_rs(False)
                else:
                    xfm.refs_speedup = False

            if state.get("condition_select") is not None:
                set_cs = getattr(xfm, "set_condition_select", None)
                if callable(set_cs):
                    set_cs(None)
                else:
                    xfm.condition_select = None

            if target_ab is not None:
                set_ab = getattr(xfm, "set_attention_backend", None)
                if callable(set_ab):
                    set_ab(target_ab)
                else:
                    xfm.attention_backend = target_ab
        yield
    finally:
        for xfm, state in reversed(saved):
            end_sess = getattr(xfm, "_end_session_if_open", None)
            if callable(end_sess):
                try:
                    end_sess()
                except Exception:  # noqa: BLE001
                    pass

            if "sol_config" in state and state["sol_config"] is not None:
                if not hasattr(xfm, "sol_config") or getattr(xfm, "sol_config", None) != state["sol_config"]:
                    set_sol = getattr(xfm, "set_sol", None)
                    if callable(set_sol):
                        set_sol(state["sol_config"])
                    else:
                        xfm.sol_config = state["sol_config"]

            if "step_cache" in state or "block_cache" in state:
                prev_step = state.get("step_cache", 0.0)
                prev_block = state.get("block_cache", 0.0)
                if (isinstance(prev_step, int | float) and prev_step > 0.0) or (
                    isinstance(prev_block, int | float) and prev_block > 0.0
                ):
                    cur_step = getattr(xfm, "step_cache", None)
                    cur_block = getattr(xfm, "block_cache", None)
                    if cur_step != prev_step or cur_block != prev_block:
                        set_cache = getattr(xfm, "set_cache", None)
                        if callable(set_cache):
                            set_cache(block_cache=float(prev_block), step_cache=float(prev_step))
                        else:
                            if hasattr(xfm, "step_cache"):
                                xfm.step_cache = prev_step
                            if hasattr(xfm, "block_cache"):
                                xfm.block_cache = prev_block

            if state.get("quality_enhance"):
                if not hasattr(xfm, "quality_enhance") or getattr(xfm, "quality_enhance", False) != state["quality_enhance"]:
                    set_qe = getattr(xfm, "set_quality_enhance", None)
                    if callable(set_qe):
                        set_qe(bool(state["quality_enhance"]))
                    else:
                        xfm.quality_enhance = state["quality_enhance"]

            if state.get("refs_speedup"):
                if not hasattr(xfm, "refs_speedup") or getattr(xfm, "refs_speedup", False) != state["refs_speedup"]:
                    set_rs = getattr(xfm, "set_refs_speedup", None)
                    if callable(set_rs):
                        set_rs(bool(state["refs_speedup"]))
                    else:
                        xfm.refs_speedup = state["refs_speedup"]

            if state.get("condition_select") is not None:
                if not hasattr(xfm, "condition_select") or getattr(xfm, "condition_select", None) != state["condition_select"]:
                    set_cs = getattr(xfm, "set_condition_select", None)
                    if callable(set_cs):
                        set_cs(state["condition_select"])
                    else:
                        xfm.condition_select = state["condition_select"]

            if "attention_backend" in state:
                prev_ab = state["attention_backend"]
                if not hasattr(xfm, "attention_backend") or getattr(xfm, "attention_backend", None) != prev_ab:
                    set_ab = getattr(xfm, "set_attention_backend", None)
                    if callable(set_ab):
                        set_ab(prev_ab if prev_ab is not None else "auto")
                    elif hasattr(xfm, "attention_backend"):
                        xfm.attention_backend = prev_ab


def validate_face_refine_args(
    face_refine: FaceRefineConfig | RegionRefineConfig | None,
    region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
    *,
    output_type: str | None = None,
    label: str = "Pipeline",
) -> tuple[FaceDetectConfig | None, RegionRefineConfig | None]:
    """Validate optional ``face_refine`` / ``region_track`` arguments fail-closed.

    Returns ``(None, None)`` with zero overhead when ``face_refine`` is ``None`` or disabled.
    """
    if face_refine is None:
        return None, None
    if isinstance(face_refine, FaceRefineConfig):
        if not face_refine.enabled:
            return None, None
        detect_cfg: FaceDetectConfig | None = face_refine.to_detect_config()
        refine_cfg = face_refine.to_refine_config()
    elif isinstance(face_refine, RegionRefineConfig):
        if not face_refine.enabled:
            return None, None
        if region_track is None:
            raise ValueError(
                f"{label} requires `region_track` when passing `RegionRefineConfig` directly; "
                "pass `FaceRefineConfig(enabled=True, ...)` for integrated detection and refinement."
            )
        detect_cfg = None
        refine_cfg = face_refine
    else:
        raise TypeError(
            f"{label} face_refine must be FaceRefineConfig, RegionRefineConfig, or None, "
            f"got {type(face_refine).__name__}"
        )

    if region_track is not None and not isinstance(region_track, RegionTrackBundle | Mapping):
        raise TypeError(
            f"{label} region_track must be RegionTrackBundle, mapping, or None, "
            f"got {type(region_track).__name__}"
        )

    if output_type is not None and str(output_type).strip().lower() == "latent":
        raise ValueError(
            f"{label} cannot apply face_refine when output_type='latent'; "
            "decode frames first (output_type='pt', 'np', or 'pil')."
        )
    return detect_cfg, refine_cfg


def normalize_anchor_latent_4d(anchor_latent: torch.Tensor | None) -> list[torch.Tensor]:
    """Normalize an optional anchor latent to a 0-or-1-element 4D ``[B, C, H, W]`` list."""
    if anchor_latent is None:
        return []
    lat = anchor_latent
    if lat.ndim == 5 and int(lat.shape[2]) == 1:
        lat = lat.squeeze(2)
    return [lat]


def _build_low_denoise_sigmas(
    steps: int,
    denoise: float,
    *,
    shift: float = 1.0,
) -> list[float]:
    """Build a safe low-denoise Flow-Matching sigma schedule for region crop refinement."""
    eff_steps = max(1, int(steps))
    start = min(max(float(denoise), 1e-4), 1.0)
    sval = float(shift)
    if sval > 2.0:
        # High-shift flow models (e.g. MiniMax-H3 shift=12, Wan shift=8, MOSS shift=5, Z-Image/Qwen shift=3):
        # cap effective shift s_eff = min(shift, 3.0) and sigma_0 <= 0.60 so default denoise=0.35, steps=2
        # schedules [0.60, 0.288, 0.0] without high-noise chromatic snow on small face crops.
        s_eff = min(sval, 3.0)
        sigma_0 = min(0.60, (s_eff * start) / (1.0 + (s_eff - 1.0) * start))
        if eff_steps == 2:
            return [sigma_0, sigma_0 * 0.48, 0.0]
        return [
            sigma_0 * (((eff_steps - i) / float(eff_steps)) ** 1.25)
            for i in range(eff_steps)
        ] + [0.0]
    if sval != 1.0:
        raw = [start * (1.0 - i / eff_steps) for i in range(eff_steps)] + [0.0]
        return [
            0.0 if t <= 0.0 else (sval * t) / (1.0 + (sval - 1.0) * t)
            for t in raw
        ]
    return [start * (1.0 - i / eff_steps) for i in range(eff_steps)] + [0.0]


def run_dense_euler_crop_loop(
    latent: torch.Tensor,
    *,
    predict_velocity: Callable[..., torch.Tensor],
    steps: int,
    denoise: float,
    seed: int,
    sigmas: Sequence[float] | None = None,
    shift: float = 1.0,
    transformers: Sequence[Any] = (),
    latent_frame_offset: int = 0,
    refine_mode: str = "auto",
    repaint_mask: Any = None,
) -> torch.Tensor:
    """Deterministic low-denoise Flow-Matching Euler loop with dense transformer isolation.

    For 5D video latents ``[B, C, T_lat, H, W]``, initial noise is generated per frame using
    global latent frame index ``t_global = latent_frame_offset + t_local`` so overlapping
    temporal chunks share bit-for-bit identical initial noise across shared latent frames.
    """
    if steps <= 0 or denoise <= 0.0:
        return latent

    if sigmas is not None:
        sched = [float(s) for s in sigmas]
        if len(sched) < 2:
            raise ValueError(f"sigmas must contain at least 2 entries, got {len(sched)}")
        eff_steps = len(sched) - 1
    elif str(refine_mode).strip().lower() in ("refine", "redraw"):
        from quantfunc.enhance import build_refine_sigmas  # noqa: PLC0415

        sched = build_refine_sigmas(int(steps), float(denoise), mode=str(refine_mode).strip().lower())
        eff_steps = len(sched) - 1
    else:
        sched = _build_low_denoise_sigmas(int(steps), float(denoise), shift=float(shift))
        eff_steps = len(sched) - 1

    base_seed = int(seed) & ((1 << 63) - 1)
    if latent.ndim == 5:
        b_sz, ch_sz, t_lat, h_lat, w_lat = (int(d) for d in latent.shape)
        frame_noises: list[torch.Tensor] = []
        off = int(latent_frame_offset)
        for t_local in range(t_lat):
            gen = torch.Generator(device="cpu")
            frame_seed = (base_seed + (off + t_local) * 1000003) & ((1 << 63) - 1)
            gen.manual_seed(frame_seed)
            frame_noises.append(
                torch.randn((b_sz, ch_sz, 1, h_lat, w_lat), generator=gen, dtype=torch.float32)
            )
        noise = torch.cat(frame_noises, dim=2).to(device=latent.device)
    else:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(base_seed)
        noise = torch.randn(latent.shape, generator=gen, dtype=torch.float32).to(device=latent.device)
    s0 = float(sched[0])
    orig_f32 = latent.detach().to(dtype=torch.float32)
    x = (1.0 - s0) * orig_f32 + s0 * noise

    m_lat: torch.Tensor | None = None
    if repaint_mask is not None:
        m_t = repaint_mask if torch.is_tensor(repaint_mask) else torch.as_tensor(repaint_mask)
        m_t = m_t.to(device=latent.device, dtype=torch.float32).clamp(0.0, 1.0)
        if m_t.ndim == 2:
            m_t = m_t.view(*((1,) * (x.ndim - 2)), int(m_t.shape[0]), int(m_t.shape[1]))
        elif m_t.ndim == 3 and x.ndim == 5:
            m_t = m_t.unsqueeze(0).unsqueeze(0)
        elif m_t.ndim < x.ndim:
            m_t = m_t.view(*((1,) * (x.ndim - m_t.ndim)), *m_t.shape)
        m_lat = m_t

    wants_sigmas = _callable_accepts_named_kwarg(predict_velocity, "sample_sigmas")

    with temporary_dense_transformers(*transformers), torch.no_grad():
        for step_idx in range(eff_steps):
            sigma = float(sched[step_idx])
            sigma_next = float(sched[step_idx + 1])
            if wants_sigmas:
                vel = predict_velocity(
                    x.to(dtype=latent.dtype),
                    sigma,
                    step_idx,
                    eff_steps,
                    sample_sigmas=sched,
                )
            else:
                vel = predict_velocity(x.to(dtype=latent.dtype), sigma, step_idx, eff_steps)
            x = x + (sigma_next - sigma) * vel.detach().to(device=x.device, dtype=torch.float32)
            if m_lat is not None:
                x_known = (1.0 - sigma_next) * orig_f32 + sigma_next * noise
                x = m_lat * x + (1.0 - m_lat) * x_known

    return x.to(device=latent.device, dtype=latent.dtype)


def _pil_list_to_nhwc_f32(imgs: Sequence[Any]) -> tuple[Any, list[str]]:
    import numpy as np  # noqa: PLC0415

    modes: list[str] = []
    arrays: list[Any] = []
    for img in imgs:
        mode = getattr(img, "mode", "RGB")
        if mode == "RGBA":
            modes.append("RGBA")
            arr = np.asarray(img, dtype=np.float32) / 255.0
        else:
            modes.append("RGB")
            rgb = img.convert("RGB") if mode != "RGB" and callable(getattr(img, "convert", None)) else img
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arrays.append(arr)
    return np.ascontiguousarray(np.stack(arrays, axis=0), dtype=np.float32), modes


def _nhwc_f32_to_pil_list(arr: Any, modes: Sequence[str] | None = None) -> list[Any]:
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    u8 = np.rint(np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    out: list[Any] = []
    for idx in range(int(u8.shape[0])):
        frame = u8[idx]
        want_mode = modes[idx] if (modes is not None and idx < len(modes)) else ("RGBA" if frame.shape[-1] == 4 else "RGB")
        if want_mode == "RGBA" and frame.shape[-1] == 4:
            out.append(Image.fromarray(frame, mode="RGBA"))
        else:
            out.append(Image.fromarray(frame[..., :3], mode="RGB"))
    return out


def _is_pil_image(obj: Any) -> bool:
    return callable(getattr(obj, "convert", None)) and hasattr(obj, "mode") and hasattr(obj, "size")


def _refine_media_payload(
    payload: Any,
    *,
    detect_cfg: FaceDetectConfig | None,
    refine_cfg: RegionRefineConfig,
    region_track: RegionTrackBundle | Mapping[str, Any] | None,
    backend: Any,
    ref_images: Any = None,
    lib: Any,
    is_video: bool,
) -> Any:
    """Refine a single decoded media payload (tensor, ndarray, PIL list, or nested video PIL list)."""
    import numpy as np  # noqa: PLC0415

    def _run_one(frames_nhwc: Any, track_override: Any) -> Any:
        arr = np.ascontiguousarray(frames_nhwc, dtype=np.float32)
        track = track_override if track_override is not None else detect_face_tracks(arr, config=detect_cfg, lib=lib)
        return refine_regions(
            arr,
            track,
            backend=backend,
            config=refine_cfg,
            ref_images=ref_images,
            lib=lib,
        )

    if payload is None:
        return None

    # Single PIL image
    if _is_pil_image(payload):
        nhwc, modes = _pil_list_to_nhwc_f32([payload])
        refined = _run_one(nhwc, region_track)
        return _nhwc_f32_to_pil_list(refined, modes)[0]

    # Sequence of PIL images or batch of video PIL frame sequences
    if isinstance(payload, list) and payload:
        if isinstance(payload[0], list) and payload[0] and _is_pil_image(payload[0][0]):
            out_batches: list[list[Any]] = []
            for item in payload:
                nhwc, modes = _pil_list_to_nhwc_f32(item)
                refined = _run_one(nhwc, region_track)
                out_batches.append(_nhwc_f32_to_pil_list(refined, modes))
            return out_batches
        if _is_pil_image(payload[0]):
            if not is_video and region_track is None and len(payload) > 1:
                out_imgs: list[Any] = []
                for img in payload:
                    nhwc, modes = _pil_list_to_nhwc_f32([img])
                    refined = _run_one(nhwc, None)
                    out_imgs.append(_nhwc_f32_to_pil_list(refined, modes)[0])
                return out_imgs
            nhwc, modes = _pil_list_to_nhwc_f32(payload)
            refined = _run_one(nhwc, region_track)
            return _nhwc_f32_to_pil_list(refined, modes)

    # PyTorch Tensor
    if torch.is_tensor(payload):
        orig_dev = payload.device
        orig_dtype = payload.dtype
        was_u8 = orig_dtype == torch.uint8
        t_cpu = payload.detach().to(device="cpu", dtype=torch.float32)
        if was_u8:
            t_cpu = t_cpu / 255.0

        def _restore_tensor(arr_np: Any) -> torch.Tensor:
            out_t = torch.from_numpy(np.ascontiguousarray(arr_np, dtype=np.float32))
            if was_u8:
                out_t = out_t.clamp(0.0, 1.0).mul(255.0).round().to(dtype=torch.uint8)
            else:
                out_t = out_t.to(dtype=orig_dtype)
            return out_t.to(device=orig_dev)

        if t_cpu.ndim == 5:
            # Distinguish [B, C, T, H, W] vs [B, T, H, W, C]
            if int(t_cpu.shape[1]) in (3, 4) and int(t_cpu.shape[-1]) not in (3, 4):
                # [B, C, T, H, W]
                batches = []
                for b_idx in range(int(t_cpu.shape[0])):
                    thwc = t_cpu[b_idx].permute(1, 2, 3, 0).contiguous().numpy()
                    ref_thwc = _run_one(thwc, region_track)
                    batches.append(np.transpose(ref_thwc, (3, 0, 1, 2)))
                return _restore_tensor(np.stack(batches, axis=0))
            # [B, T, H, W, C]
            batches = []
            for b_idx in range(int(t_cpu.shape[0])):
                thwc = t_cpu[b_idx].contiguous().numpy()
                batches.append(_run_one(thwc, region_track))
            return _restore_tensor(np.stack(batches, axis=0))

        if t_cpu.ndim == 4:
            is_bchw = (
                (int(t_cpu.shape[1]) in (3, 4) and int(t_cpu.shape[-1]) not in (3, 4))
                or (not is_video and int(t_cpu.shape[1]) in (3, 4))
            )
            if is_bchw:
                nhwc = t_cpu.permute(0, 2, 3, 1).contiguous().numpy()
                if not is_video and region_track is None and int(nhwc.shape[0]) > 1:
                    refined_list = [_run_one(nhwc[i : i + 1], None) for i in range(int(nhwc.shape[0]))]
                    ref_nhwc = np.concatenate(refined_list, axis=0)
                else:
                    ref_nhwc = _run_one(nhwc, region_track)
                return _restore_tensor(np.transpose(ref_nhwc, (0, 3, 1, 2)))
            # [N, H, W, C]
            nhwc = t_cpu.contiguous().numpy()
            if not is_video and region_track is None and int(nhwc.shape[0]) > 1:
                refined_list = [_run_one(nhwc[i : i + 1], None) for i in range(int(nhwc.shape[0]))]
                ref_nhwc = np.concatenate(refined_list, axis=0)
            else:
                ref_nhwc = _run_one(nhwc, region_track)
            return _restore_tensor(ref_nhwc)

        if t_cpu.ndim == 3:
            if int(t_cpu.shape[0]) in (3, 4) and int(t_cpu.shape[-1]) not in (3, 4):
                nhwc = t_cpu.permute(1, 2, 0).unsqueeze(0).contiguous().numpy()
                ref = _run_one(nhwc, region_track)[0]
                return _restore_tensor(np.transpose(ref, (2, 0, 1)))
            nhwc = t_cpu.unsqueeze(0).contiguous().numpy()
            ref = _run_one(nhwc, region_track)[0]
            return _restore_tensor(ref)

        raise ValueError(f"Unsupported tensor rank for face_refine: shape={tuple(payload.shape)}")

    # NumPy ndarray
    if isinstance(payload, np.ndarray):
        orig_np_dtype = payload.dtype
        was_u8 = orig_np_dtype == np.uint8
        arr = payload.astype(np.float32, copy=False)
        if was_u8:
            arr = arr / 255.0

        def _restore_np(out_f32: Any) -> Any:
            if was_u8:
                return np.rint(np.clip(out_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
            return np.asarray(out_f32, dtype=orig_np_dtype)

        if arr.ndim == 5:
            if int(arr.shape[1]) in (3, 4) and int(arr.shape[-1]) not in (3, 4):
                batches = [
                    np.transpose(_run_one(np.transpose(arr[b], (1, 2, 3, 0)), region_track), (3, 0, 1, 2))
                    for b in range(int(arr.shape[0]))
                ]
                return _restore_np(np.stack(batches, axis=0))
            batches = [_run_one(arr[b], region_track) for b in range(int(arr.shape[0]))]
            return _restore_np(np.stack(batches, axis=0))

        if arr.ndim == 4:
            if int(arr.shape[1]) in (3, 4) and int(arr.shape[-1]) not in (3, 4):
                nhwc = np.transpose(arr, (0, 2, 3, 1))
                if not is_video and region_track is None and int(nhwc.shape[0]) > 1:
                    ref = np.concatenate([_run_one(nhwc[i : i + 1], None) for i in range(int(nhwc.shape[0]))], axis=0)
                else:
                    ref = _run_one(nhwc, region_track)
                return _restore_np(np.transpose(ref, (0, 3, 1, 2)))
            if not is_video and region_track is None and int(arr.shape[0]) > 1:
                ref = np.concatenate([_run_one(arr[i : i + 1], None) for i in range(int(arr.shape[0]))], axis=0)
            else:
                ref = _run_one(arr, region_track)
            return _restore_np(ref)

        if arr.ndim == 3:
            ref = _run_one(arr[np.newaxis, ...], region_track)[0]
            return _restore_np(ref)

        raise ValueError(f"Unsupported ndarray rank for face_refine: shape={arr.shape}")

    raise TypeError(f"Unsupported media output type for face_refine: {type(payload).__name__}")


def apply_optional_face_refine(
    output: Any,
    *,
    face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
    region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
    ref_images: Any = None,
    backend: Any = None,
    backend_factory: Callable[[], Any] | None = None,
    lib: Any = None,
    is_video: bool = False,
    label: str = "Pipeline",
) -> Any:
    """Apply optional post-decode face/region refinement to any SDK or Diffusers pipeline output.

    - Zero-copy, zero-overhead passthrough when ``face_refine`` is ``None`` or ``enabled=False``.
    - Preserves sibling output fields (such as ``audio`` and metadata) and RGBA alpha channels losslessly.
    """
    detect_cfg, refine_cfg = validate_face_refine_args(face_refine, region_track, label=label)
    if refine_cfg is None:
        return output

    active_backend = backend
    if active_backend is None and callable(backend_factory):
        active_backend = backend_factory()

    def _refine(payload: Any) -> Any:
        return _refine_media_payload(
            payload,
            detect_cfg=detect_cfg,
            refine_cfg=refine_cfg,
            region_track=region_track,
            backend=active_backend,
            ref_images=ref_images,
            lib=lib,
            is_video=is_video,
        )

    if isinstance(output, dict):
        out_dict = dict(output)
        if "frames" in out_dict and out_dict["frames"] is not None:
            refined = _refine(out_dict["frames"])
            out_dict["frames"] = refined
            if "videos" in out_dict:
                out_dict["videos"] = refined
            return out_dict
        if "images" in out_dict and out_dict["images"] is not None:
            out_dict["images"] = _refine(out_dict["images"])
            return out_dict
        if "videos" in out_dict and out_dict["videos"] is not None:
            out_dict["videos"] = _refine(out_dict["videos"])
            return out_dict
        raise ValueError(f"{label} face_refine could not find 'frames', 'images', or 'videos' in output dict")

    if isinstance(output, tuple) and output:
        return (_refine(output[0]), *output[1:])

    if hasattr(output, "frames") and getattr(output, "frames", None) is not None:
        refined = _refine(output.frames)
        output.frames = refined
        if hasattr(output, "videos"):
            output.videos = refined
        return output

    if hasattr(output, "images") and getattr(output, "images", None) is not None:
        output.images = _refine(output.images)
        return output

    return _refine(output)


def make_2d_serial_refine_backend(
    *,
    spatial_multiple: int,
    encode_frame: Callable[[torch.Tensor], torch.Tensor],
    predict_velocity: Callable[..., torch.Tensor],
    decode_frame: Callable[[torch.Tensor], torch.Tensor],
    transformers: Sequence[Any] = (),
    shift: float = 1.0,
    spatial_compression: int = 8,
) -> Any:
    """Build a strict ``B=1`` serial per-frame 2D ``SdkRefineBackend``.

    - Aligns crop canvas upward to ``spatial_multiple`` with ``pad_to_frames = 0``.
    - Passes each ``[1, 3, H, W]`` FP32 linear RGB frame in ``[0, 1]`` to ``encode_frame``
      so model-family encoders apply their exact normalization once (zero double-scaling).
    - Encodes, samples, and decodes each frame strictly at ``B=1`` (6 GB VRAM safe and
      compatible with single-batch 2D models).
    - Passes ``(x_cur, orig_latent, sigma, step_idx, total_steps, cfg)`` (plus optional
      ``sample_sigmas=sched`` when declared on ``predict_velocity``) inside
      ``temporary_dense_transformers(*transformers)``.
    """
    from quantfunc.enhance import CallbackRefineBackend  # noqa: PLC0415

    mult = max(int(spatial_multiple), 1)
    wants_sigmas = _callable_accepts_named_kwarg(predict_velocity, "sample_sigmas")
    wants_anchor = _callable_accepts_named_kwarg(predict_velocity, "anchor_latent")

    def _align_canvas(canvas_size: int, _num_frames: int) -> tuple[int, int, int]:
        hw = align_canvas_up(canvas_size, mult)
        return hw, hw, 0

    def _encode_crops(crops_nhwc_f32: Any) -> list[torch.Tensor]:
        import numpy as np  # noqa: PLC0415

        arr = np.ascontiguousarray(crops_nhwc_f32, dtype=np.float32)
        if not arr.flags.writeable:
            arr = arr.copy()
        latents_list: list[torch.Tensor] = []
        for idx in range(int(arr.shape[0])):
            frame_01_bchw = torch.from_numpy(arr[idx]).permute(2, 0, 1).unsqueeze(0)
            latents_list.append(encode_frame(frame_01_bchw))
        return latents_list

    _anchor_lat_cache: list[tuple[Any, Any, torch.Tensor]] = []

    def _sample_crops(
        latents_list: list[torch.Tensor],
        *,
        steps: int,
        denoise: float,
        seed: int,
        cfg: float,
        anchor_crop: Any = None,
        latent_frame_offset: int = 0,
    ) -> list[torch.Tensor]:
        anchor_lat: torch.Tensor | None = None
        if wants_anchor:
            if anchor_crop is not None:
                if (
                    _anchor_lat_cache
                    and _anchor_lat_cache[0][0] is anchor_crop
                    and not getattr(getattr(anchor_crop, "flags", None), "writeable", True)
                ):
                    anchor_lat = _anchor_lat_cache[0][2]
                else:
                    import numpy as np  # noqa: PLC0415

                    a_arr = np.ascontiguousarray(anchor_crop, dtype=np.float32)
                    if a_arr.ndim == 3:
                        a_arr = a_arr[None, ...]
                    a_key = np.ascontiguousarray(a_arr[:1], dtype=np.float32)
                    if (
                        _anchor_lat_cache
                        and _anchor_lat_cache[0][1].shape == a_key.shape
                        and bool(np.array_equal(_anchor_lat_cache[0][1], a_key))
                    ):
                        anchor_lat = _anchor_lat_cache[0][2]
                    else:
                        a_frame = a_key[0] if a_key[0].flags.writeable else a_key[0].copy()
                        anchor_01_bchw = torch.from_numpy(a_frame).permute(2, 0, 1).unsqueeze(0)
                        anchor_lat = encode_frame(anchor_01_bchw)
                        _anchor_lat_cache[:] = [(anchor_crop, a_key.copy(), anchor_lat.detach())]
            else:
                _anchor_lat_cache.clear()

        out_list: list[torch.Tensor] = []
        off = int(latent_frame_offset)
        try:
            for idx, orig_lat in enumerate(latents_list):
                frame_seed = (int(seed) + (off + idx) * 1000003) & ((1 << 63) - 1)
                if wants_sigmas:
                    def _pred_fn(
                        x_cur: torch.Tensor,
                        sigma: float,
                        step_i: int,
                        total_s: int,
                        *,
                        sample_sigmas: Sequence[float],
                        _orig: torch.Tensor = orig_lat,
                        _anchor: torch.Tensor | None = anchor_lat,
                    ) -> torch.Tensor:
                        if wants_anchor:
                            return predict_velocity(
                                x_cur,
                                _orig,
                                sigma,
                                step_i,
                                total_s,
                                float(cfg),
                                sample_sigmas=sample_sigmas,
                                anchor_latent=_anchor,
                            )
                        return predict_velocity(
                            x_cur,
                            _orig,
                            sigma,
                            step_i,
                            total_s,
                            float(cfg),
                            sample_sigmas=sample_sigmas,
                        )
                else:
                    def _pred_fn(
                        x_cur: torch.Tensor,
                        sigma: float,
                        step_i: int,
                        total_s: int,
                        _orig: torch.Tensor = orig_lat,
                        _anchor: torch.Tensor | None = anchor_lat,
                    ) -> torch.Tensor:
                        if wants_anchor:
                            return predict_velocity(
                                x_cur,
                                _orig,
                                sigma,
                                step_i,
                                total_s,
                                float(cfg),
                                anchor_latent=_anchor,
                            )
                        return predict_velocity(
                            x_cur, _orig, sigma, step_i, total_s, float(cfg)
                        )
                refined = run_dense_euler_crop_loop(
                    orig_lat,
                    predict_velocity=_pred_fn,
                    steps=steps,
                    denoise=denoise,
                    seed=frame_seed,
                    shift=shift,
                    transformers=transformers,
                    latent_frame_offset=off + idx,
                )
                out_list.append(refined)
        finally:
            for xfm in _collect_transformer_targets(transformers):
                end_fn = getattr(xfm, "end_session_if_open", None)
                if callable(end_fn):
                    end_fn()
        return out_list

    def _decode_crops(refined_list: list[torch.Tensor], num_frames: int) -> Any:
        import numpy as np  # noqa: PLC0415

        frames: list[Any] = []
        for lat in refined_list[: int(num_frames)]:
            dec = decode_frame(lat).detach().float()
            if dec.ndim == 5:
                dec = dec[:, :, 0]
            if dec.ndim == 4:
                dec = dec[0]
            if dec.ndim == 3 and int(dec.shape[0]) in (1, 3, 4) and int(dec.shape[-1]) not in (3, 4):
                dec = dec.permute(1, 2, 0)
            if int(dec.shape[-1]) == 1:
                dec = dec.expand(dec.shape[0], dec.shape[1], 3)
            frames.append(np.ascontiguousarray(dec.clamp(0.0, 1.0).cpu().numpy(), dtype=np.float32))
        return np.ascontiguousarray(np.stack(frames, axis=0), dtype=np.float32)

    return CallbackRefineBackend(
        align_canvas=_align_canvas,
        encode_crops=_encode_crops,
        sample_crops=_sample_crops,
        decode_crops=_decode_crops,
        temporal_chunk_spec=(1, 1, 1),
        spatial_compression=int(spatial_compression),
        clear_anchor_cache=_anchor_lat_cache.clear,
    )


def invoke_pipeline_face_refine(
    pipe: Any,
    output: Any,
    *,
    face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
    region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
    ref_images: Any = None,
    backend_factory: Callable[..., Any] | None = None,
    lib: Any = None,
    is_video: bool = False,
    label: str = "Pipeline",
    **backend_kwargs: Any,
) -> Any:
    """Thin shared entry for ``pipe.apply_face_refine(...)`` on both native and attached pipelines."""
    _, active_cfg = validate_face_refine_args(face_refine, region_track, label=label)
    eff_kw = dict(backend_kwargs)
    if active_cfg is not None:
        if float(active_cfg.cfg) > 1.0:
            eff_kw.setdefault("do_cfg", True)
        if active_cfg.steps <= 0 or active_cfg.denoise <= 0.0:
            eff_kw.setdefault("_skip_prompt_encode", True)
        if hasattr(active_cfg, "ref_vlm_encode"):
            eff_kw.setdefault("ref_vlm_encode", active_cfg.ref_vlm_encode)
        if hasattr(active_cfg, "refine_mode"):
            eff_kw.setdefault("refine_mode", active_cfg.refine_mode)
    eff_lib = getattr(pipe, "_enhance_lib", None) if lib is None else lib
    resolved_factory: Callable[[], Any] | None
    if backend_factory is not None:
        def _make_from_factory() -> Any:
            return backend_factory(pipe, **eff_kw)

        resolved_factory = _make_from_factory
    else:
        build_fn = getattr(pipe, "_build_refine_backend", None)
        if callable(build_fn):
            def _make_from_pipe() -> Any:
                return build_fn(**eff_kw)

            resolved_factory = _make_from_pipe
        else:
            resolved_factory = None
    return apply_optional_face_refine(
        output,
        face_refine=face_refine,
        region_track=region_track,
        ref_images=ref_images,
        backend_factory=resolved_factory,
        lib=eff_lib,
        is_video=is_video,
        label=label,
    )


def attach_pipeline_face_refine(
    pipe: Any,
    backend_factory: Callable[..., Any],
    *,
    is_video: bool = False,
    label: str = "Pipeline",
) -> Any:
    """Attach instance-level face refinement helpers onto ``pipe.__dict__`` without mutating ``pipe.__class__``."""

    def _build_refine_backend(**backend_kwargs: Any) -> Any:
        return backend_factory(pipe, **backend_kwargs)

    def _apply_face_refine(
        output: Any,
        *,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
        lib: Any = None,
        **backend_kwargs: Any,
    ) -> Any:
        return invoke_pipeline_face_refine(
            pipe,
            output,
            face_refine=face_refine,
            region_track=region_track,
            ref_images=ref_images,
            backend_factory=backend_factory,
            lib=lib,
            is_video=is_video,
            label=label,
            **backend_kwargs,
        )

    def _generate(
        *args: Any,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
        **kwargs: Any,
    ) -> Any:
        _, refine_cfg = validate_face_refine_args(
            face_refine,
            region_track,
            output_type=kwargs.get("output_type"),
            label=label,
        )
        pipe_kw = dict(kwargs)
        if ref_images is not None and _callable_accepts_named_kwarg(pipe, "ref_images"):
            pipe_kw["ref_images"] = ref_images
        out = pipe(*args, **pipe_kw)
        if refine_cfg is None:
            return out
        refine_kw = {k: kwargs[k] for k in _REFINE_CONTEXT_KEYS if k in kwargs}
        if "prompt" not in refine_kw and args:
            refine_kw["prompt"] = args[0]
        return _apply_face_refine(
            out,
            face_refine=face_refine,
            region_track=region_track,
            ref_images=ref_images,
            **refine_kw,
        )

    if not hasattr(type(pipe), "_build_refine_backend"):
        pipe._build_refine_backend = _build_refine_backend
    if not hasattr(type(pipe), "apply_face_refine"):
        pipe.apply_face_refine = _apply_face_refine
    if not hasattr(type(pipe), "generate"):
        pipe.generate = _generate
    return pipe


_EDIT_REF_WRAPPER_CLASSES: weakref.WeakKeyDictionary[
    type[Any], weakref.ReferenceType[type[Any]]
] = weakref.WeakKeyDictionary()
_VIDEO_REF_WRAPPER_CLASSES: weakref.WeakKeyDictionary[
    type[Any], weakref.ReferenceType[type[Any]]
] = weakref.WeakKeyDictionary()
_EDIT_REF_WRAPPER_LOCK = threading.Lock()
_FALLBACK_REF_PIXELS_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = (
    weakref.WeakKeyDictionary()
)
_FALLBACK_REF_PIXELS_LOCK_GUARD = threading.Lock()
_REF_PIXELS_UNSET: Any = object()
_UINT8_SCALE: float = 255.0
_VALID_IMAGE_CHANNELS: tuple[int, ...] = (1, 3, 4)


def _normalize_channel_dim_4d(t_f: torch.Tensor, *, label: str) -> torch.Tensor:
    c = int(t_f.shape[1])
    if c == 1:
        return t_f.repeat(1, 3, 1, 1)
    if c == 4:
        return t_f[:, :3, :, :]
    if c == 3:
        return t_f
    raise ValueError(f"{label}: unsupported channel count {c} (expected 1, 3, or 4)")


def _normalize_value_range_01(t_f: torch.Tensor, *, was_u8: bool) -> torch.Tensor:
    if not was_u8 and t_f.numel() > 0:
        t_min = float(t_f.min().item())
        t_max = float(t_f.max().item())
        if t_min < 0.0:
            t_f = t_f * 0.5 + 0.5
        elif t_max > 1.0:
            t_f = t_f / _UINT8_SCALE
    return t_f.clamp(0.0, 1.0).contiguous()


def _tensor_to_cpu_f32_01_raw(t: torch.Tensor, *, label: str) -> tuple[torch.Tensor, bool]:
    if t.dtype == torch.uint8:
        return t.detach().to(device="cpu", dtype=torch.float32) / _UINT8_SCALE, True
    if t.is_floating_point():
        t_f = t.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(t_f).all().item()):
            raise ValueError(f"{label}: reference pixel tensor contains non-finite (NaN/Inf) values")
        return t_f, False
    raise ValueError(f"{label}: unsupported reference pixel tensor dtype {t.dtype}")


def normalize_ref_pixels_01(image: Any, *, label: str = "reference") -> torch.Tensor:
    """Normalize a single reference image (Tensor/ndarray/PIL/path) to CPU FP32 ``[B, 3, H, W]`` in ``[0, 1]``."""
    if torch.is_tensor(image):
        t_f, was_u8 = _tensor_to_cpu_f32_01_raw(image, label=label)
        if t_f.ndim == 3:
            sh = tuple(int(d) for d in t_f.shape)
            if sh[0] in _VALID_IMAGE_CHANNELS and sh[-1] not in _VALID_IMAGE_CHANNELS:
                t_4d = t_f.unsqueeze(0)
            elif sh[-1] in _VALID_IMAGE_CHANNELS and sh[0] not in _VALID_IMAGE_CHANNELS:
                t_4d = t_f.permute(2, 0, 1).unsqueeze(0)
            elif sh[0] in _VALID_IMAGE_CHANNELS:
                t_4d = t_f.unsqueeze(0)
            else:
                raise ValueError(f"{label}: unsupported 3D reference pixel shape {sh}")
        elif t_f.ndim == 4:
            sh = tuple(int(d) for d in t_f.shape)
            if sh[1] in _VALID_IMAGE_CHANNELS and sh[-1] not in _VALID_IMAGE_CHANNELS:
                t_4d = t_f
            elif sh[-1] in _VALID_IMAGE_CHANNELS and sh[1] not in _VALID_IMAGE_CHANNELS:
                t_4d = t_f.permute(0, 3, 1, 2)
            elif sh[1] in _VALID_IMAGE_CHANNELS:
                t_4d = t_f
            else:
                raise ValueError(f"{label}: unsupported 4D reference pixel shape {sh}")
        else:
            raise ValueError(f"{label}: reference pixel tensor must be 3D or 4D, got {t_f.ndim}D")
        t_4d = _normalize_channel_dim_4d(t_4d, label=label)
        return _normalize_value_range_01(t_4d, was_u8=was_u8)

    if _is_pil_image(image) or isinstance(image, str | os.PathLike):
        from quantfunc.pipelines.media import pil_to_tensor  # noqa: PLC0415

        return (
            pil_to_tensor(image, dtype=torch.float32, normalize="0_1")
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
        )

    try:
        import numpy as np  # noqa: PLC0415

        if isinstance(image, np.ndarray):
            return normalize_ref_pixels_01(torch.from_numpy(np.ascontiguousarray(image)), label=label)
    except ImportError:
        pass

    raise TypeError(f"{label}: unsupported reference image type {type(image).__name__}")


def _normalize_video_ref_5d_01(video: torch.Tensor, *, label: str) -> torch.Tensor:
    t_f, was_u8 = _tensor_to_cpu_f32_01_raw(video, label=label)
    if t_f.ndim != 5:
        raise ValueError(f"{label}: expected 5D video tensor, got {t_f.ndim}D")
    if int(t_f.shape[0]) != 1:
        raise ValueError(f"{label}: 5D reference video must have batch=1, got shape {tuple(t_f.shape)}")
    inner = t_f[0]
    sh = tuple(int(d) for d in inner.shape)
    c0 = sh[0] in _VALID_IMAGE_CHANNELS
    c1 = sh[1] in _VALID_IMAGE_CHANNELS
    c2 = sh[2] in _VALID_IMAGE_CHANNELS
    c3 = sh[3] in _VALID_IMAGE_CHANNELS
    if c3 and not c1 and (not c0 or not c2):
        # BTHWC: channel-last [1, T, H, W, C] (including T in (1, 3, 4) when H/W are spatial)
        tchw = inner.permute(0, 3, 1, 2)
    elif c0 and not c1:
        # Unambiguous BCTHW: [1, C, T, H, W]
        tchw = inner.permute(1, 0, 2, 3)
    elif c1 and not c0:
        # Unambiguous BTCHW: [1, T, C, H, W]
        tchw = inner
    elif c0 and c1:
        # Both leading dims in (1, 3, 4): [1, 1, 3/4, H, W] is 1-frame RGB/RGBA BTCHW;
        # otherwise prefer PyTorch/Diffusers BCTHW ([1, 3/4, 1/3/4, H, W] and [1, 1, 1, H, W]).
        if sh[0] == 1 and sh[1] != 1:
            tchw = inner
        else:
            tchw = inner.permute(1, 0, 2, 3)
    else:
        raise ValueError(f"{label}: unsupported 5D reference video shape {tuple(t_f.shape)}")
    tchw = _normalize_channel_dim_4d(tchw, label=label)
    return _normalize_value_range_01(tchw, was_u8=was_u8)


def extract_ref_pixels_list(
    raw_image: Any,
    *,
    label: str = "reference",
    allow_video_5d: bool = False,
) -> list[torch.Tensor]:
    """Extract a list of normalized CPU FP32 ``[B/T, 3, H, W]`` ``[0, 1]`` reference tensors."""
    if raw_image is None:
        return []
    if allow_video_5d:
        if torch.is_tensor(raw_image) and raw_image.ndim == 5:
            return [_normalize_video_ref_5d_01(raw_image, label=label)]
        try:
            import numpy as np  # noqa: PLC0415

            if isinstance(raw_image, np.ndarray) and raw_image.ndim == 5:
                return [
                    _normalize_video_ref_5d_01(
                        torch.from_numpy(np.ascontiguousarray(raw_image)),
                        label=label,
                    )
                ]
        except ImportError:
            pass
    if (
        isinstance(raw_image, Sequence)
        and not isinstance(raw_image, str | bytes | bytearray)
        and not torch.is_tensor(raw_image)
    ):
        seq = list(raw_image)
        if not seq:
            return []
        if (
            len(seq) == 1
            and isinstance(seq[0], Sequence)
            and not isinstance(seq[0], str | bytes | bytearray)
            and not torch.is_tensor(seq[0])
        ):
            seq = list(seq[0])
            if not seq:
                return []
        out: list[torch.Tensor] = []
        for item in seq:
            if item is None:
                continue
            if allow_video_5d and torch.is_tensor(item) and item.ndim == 5:
                out.append(_normalize_video_ref_5d_01(item, label=label))
            else:
                out.append(normalize_ref_pixels_01(item, label=label))
        return out
    return [normalize_ref_pixels_01(raw_image, label=label)]


@contextmanager
def _scoped_xfm_ref_pixels(xfm: Any, pixels: Sequence[Any] | None) -> Iterator[None]:
    scoped_fn = getattr(xfm, "_scoped_ref_pixels", None)
    if callable(scoped_fn):
        with scoped_fn(pixels):
            yield
        return
    with _FALLBACK_REF_PIXELS_LOCK_GUARD:
        lock = _FALLBACK_REF_PIXELS_LOCKS.get(xfm)
        if lock is None:
            lock = threading.RLock()
            _FALLBACK_REF_PIXELS_LOCKS[xfm] = lock
    with lock:
        prev = getattr(xfm, "_active_ref_pixels", None)
        set_fn = getattr(xfm, "set_ref_pixels", None)
        if callable(set_fn):
            set_fn(pixels)
        else:
            xfm._active_ref_pixels = None if pixels is None else list(pixels)
        try:
            yield
        finally:
            if callable(set_fn):
                set_fn(prev)
            else:
                xfm._active_ref_pixels = prev


def _invoke_with_edit_ref_pixels(
    pipe_self: Any,
    orig_call: Callable[..., Any],
    sig: inspect.Signature,
    declares_ref_pixels: bool,
    varkw_name: str | None,
    allow_video_5d: bool,
    label: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    xfm = getattr(pipe_self, "transformer", None)
    if xfm is None:
        return orig_call(pipe_self, *args, **kwargs)

    call_kwargs = dict(kwargs)
    explicit_ref_pixels: Any = _REF_PIXELS_UNSET
    if not declares_ref_pixels and "ref_pixels" in call_kwargs:
        explicit_ref_pixels = call_kwargs.pop("ref_pixels")

    try:
        bound = sig.bind_partial(pipe_self, *args, **call_kwargs)
        arg_map: dict[str, Any] = dict(bound.arguments)
        if varkw_name is not None:
            extra_kw = bound.arguments.get(varkw_name)
            if isinstance(extra_kw, dict):
                arg_map.update(extra_kw)
    except TypeError:
        arg_map = dict(call_kwargs)

    if declares_ref_pixels and "ref_pixels" in arg_map:
        return orig_call(pipe_self, *args, **call_kwargs)

    if explicit_ref_pixels is not _REF_PIXELS_UNSET:
        if explicit_ref_pixels is None:
            with _scoped_xfm_ref_pixels(xfm, None):
                return orig_call(pipe_self, *args, **call_kwargs)
        if (
            isinstance(explicit_ref_pixels, Sequence)
            and not isinstance(explicit_ref_pixels, str | bytes | bytearray)
            and not torch.is_tensor(explicit_ref_pixels)
        ):
            explicit_list: list[Any] = list(explicit_ref_pixels)
        else:
            explicit_list = [explicit_ref_pixels]
        with _scoped_xfm_ref_pixels(xfm, explicit_list):
            return orig_call(pipe_self, *args, **call_kwargs)

    if (
        getattr(xfm, "_active_ref_pixels", None) is not None
        or getattr(xfm, "_active_ref_keep_masks", None) is not None
        or getattr(xfm, "_active_condition_keep_plan", None) is not None
    ):
        return orig_call(pipe_self, *args, **call_kwargs)

    eff_fn = getattr(xfm, "effective_condition_select", None)
    eff_cs = eff_fn() if callable(eff_fn) else None
    if (
        eff_cs is None
        or not bool(getattr(eff_cs, "enabled", False))
        or getattr(eff_cs, "provider", None) == "custom_mask"
    ):
        return orig_call(pipe_self, *args, **call_kwargs)

    media_keys = ("image", "images", "video") if allow_video_5d else ("image", "images")
    media_key: str | None = None
    raw_media: Any = None
    for mk in media_keys:
        if mk in arg_map and arg_map[mk] is not None:
            media_key = mk
            raw_media = arg_map[mk]
            break
    if raw_media is None:
        return orig_call(pipe_self, *args, **call_kwargs)

    extracted = extract_ref_pixels_list(raw_media, label=label, allow_video_5d=allow_video_5d)
    if not extracted:
        return orig_call(pipe_self, *args, **call_kwargs)

    if allow_video_5d and media_key == "video" and len(extracted) > 1:
        extracted = [torch.cat(extracted, dim=0)]

    with _scoped_xfm_ref_pixels(xfm, extracted):
        return orig_call(pipe_self, *args, **call_kwargs)


class _RefPixelsForwardingProxy:
    """Fallback proxy when a pipeline class cannot rebind ``__class__`` (e.g., C-layout/``__slots__``)."""

    _qf_ref_pixels_wrapped: bool = True

    def __init__(
        self,
        pipe: Any,
        *,
        sig: inspect.Signature,
        declares_ref_pixels: bool,
        varkw_name: str | None,
        allow_video_5d: bool,
        label: str,
    ) -> None:
        object.__setattr__(self, "_pipe", pipe)
        object.__setattr__(self, "_sig", sig)
        object.__setattr__(self, "_declares_ref_pixels", declares_ref_pixels)
        object.__setattr__(self, "_varkw_name", varkw_name)
        object.__setattr__(self, "_allow_video_5d", allow_video_5d)
        object.__setattr__(self, "_label", label)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        pipe = object.__getattribute__(self, "_pipe")
        return _invoke_with_edit_ref_pixels(
            pipe,
            type(pipe).__call__,
            object.__getattribute__(self, "_sig"),
            object.__getattribute__(self, "_declares_ref_pixels"),
            object.__getattribute__(self, "_varkw_name"),
            object.__getattribute__(self, "_allow_video_5d"),
            object.__getattribute__(self, "_label"),
            args,
            kwargs,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_pipe"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_pipe"), name, value)


def attach_diffusers_edit_ref_pixels_wrapper(
    pipe: Any,
    *,
    label: str = "EditPipeline",
    allow_video_5d: bool = False,
) -> Any:
    """Wrap a Diffusers Edit/Video pipeline's ``__call__`` to auto-supply thread-local ``ref_pixels``."""
    if pipe is None or not callable(pipe) or getattr(pipe, "_qf_ref_pixels_wrapped", False):
        return pipe

    orig_cls = type(pipe)
    orig_call = orig_cls.__call__
    try:
        sig = inspect.signature(orig_call)
    except (TypeError, ValueError):
        return pipe

    declares_ref_pixels = (
        "ref_pixels" in sig.parameters
        and sig.parameters["ref_pixels"].kind != inspect.Parameter.VAR_KEYWORD
    )
    varkw_name = next(
        (n for n, p in sig.parameters.items() if p.kind == inspect.Parameter.VAR_KEYWORD),
        None,
    )

    cache = _VIDEO_REF_WRAPPER_CLASSES if allow_video_5d else _EDIT_REF_WRAPPER_CLASSES
    with _EDIT_REF_WRAPPER_LOCK:
        subcls_ref = cache.get(orig_cls)
        subcls = subcls_ref() if subcls_ref is not None else None
        if subcls is None:
            @functools.wraps(orig_call)
            def _wrapped_call(self: Any, *args: Any, **kwargs: Any) -> Any:
                eff_label = str(getattr(self, "_qf_ref_pixels_label", "EditPipeline"))
                return _invoke_with_edit_ref_pixels(
                    self,
                    orig_call,
                    sig,
                    declares_ref_pixels,
                    varkw_name,
                    allow_video_5d,
                    eff_label,
                    args,
                    kwargs,
                )

            subcls = type(
                orig_cls.__name__,
                (orig_cls,),
                {
                    "__call__": _wrapped_call,
                    "_qf_ref_pixels_wrapped": True,
                    "__module__": orig_cls.__module__,
                },
            )
            cache[orig_cls] = weakref.ref(subcls)

    try:
        pipe.__class__ = subcls
        pipe._qf_ref_pixels_label = label
        return pipe
    except TypeError:
        return _RefPixelsForwardingProxy(
            pipe,
            sig=sig,
            declares_ref_pixels=declares_ref_pixels,
            varkw_name=varkw_name,
            allow_video_5d=allow_video_5d,
            label=label,
        )


__all__ = [
    "COMMON_REFINE_KWARGS",
    "COMMON_TRANSFORMER_ACCEL_KWARGS",
    "_TRANSFORMER_LOAD_KWARGS",
    "align_canvas_up",
    "align_frame_count",
    "align_size",
    "apply_loader_accel_options",
    "apply_loader_cond_select_options",
    "apply_loader_refine_options",
    "apply_optional_face_refine",
    "attach_diffusers_edit_ref_pixels_wrapper",
    "attach_pipeline_face_refine",
    "build_loader_xfm_accel_kwargs",
    "close_pipeline_components",
    "encode_prompt_with_text_encoder",
    "extract_ref_pixels_list",
    "finalize_pipeline_load",
    "import_diffusers_class",
    "infer_module_device_dtype",
    "invoke_pipeline_face_refine",
    "load_optional_text_components",
    "load_optional_vae",
    "make_2d_serial_refine_backend",
    "normalize_anchor_latent_4d",
    "normalize_pixels_to_neg1_1",
    "normalize_ref_pixels_01",
    "patchify_flux2_latents",
    "resolve_pipeline_execution_device",
    "resolve_refine_prompt_context",
    "run_dense_euler_crop_loop",
    "scale_vae_latents",
    "temporary_dense_transformers",
    "tensor_to_pil_list",
    "unpatchify_flux2_latents",
    "unscale_vae_latents",
    "vae_bn_stats",
    "validate_face_refine_args",
    "validate_loader_accel_options",
    "validate_loader_refine_options",
]
