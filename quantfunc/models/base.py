"""Base drop-in PyTorch/diffusers transformer backed by the QuantFunc PC Engine."""

from __future__ import annotations

import ctypes
import dataclasses
import logging
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NoReturn

import torch
import torch.nn as nn

from quantfunc.core.checkpoint import (
    PresetMetadata,
    bundled_preset_dir,
    resolve_checkpoint,
    resolve_transformer_config,
)
from quantfunc.core.cond_select import (
    MAX_COND_KEEP_TOKENS,
    MAX_STEP_REF_MASK_TOKENS,
    MAX_TEXT_KEEP_TOKENS,
    ConditionKeepPlan,
    ConditionSelectConfig,
    CondKeepEntry,
    build_refs_speedup_config,
    pack_keep_mask_b64,
    unpack_keep_mask_b64,
)
from quantfunc.core.cond_select_providers import compute_condition_masks_parallel
from quantfunc.core.config import (
    DEFAULT_MAX_CONTEXT_SEQ,
    DEFAULT_QUALITY_RATIO,
    DEFAULT_TIMESTEP_SCALE,
    WIRE_QUALITY_RATIO_KEY,
    AuthConfig,
    CacheConfig,
    EngineConfig,
    ParallelConfig,
    normalize_attention_backend,
    normalize_parallel_config,
    refine_steps_to_pct,
    resolve_auth,
    sync_native_auth_config,
    validate_api_key,
    validate_https_url,
    validate_refine_options,
)
from quantfunc.core.lora import (
    LoRACompatibilityPolicy,
    LoRAEntry,
    LoRAManager,
    LoRATrunkMismatchRule,
    normalize_lora_entries,
)
from quantfunc.core.session_schema import (
    normalize_cuda_graph_mode,
    normalize_prefix_2x,
    normalize_weight_bit_mode,
)
from quantfunc.models._base import (
    CondSelectMixin,
    LockingMixin,
    RefinePolicyMixin,
    SessionExecutionMixin,
)
from quantfunc.native.handle import (
    probe_checkpoint_capabilities,
    query_model_runtime_policy,
)
from quantfunc.core.memory import (
    _best_effort_empty_cuda_cache,
    validate_unload_bytes,
    validate_unload_mode,
)
from quantfunc.core.registry import get_model_spec
from quantfunc.core._scheduler_policy import is_stochastic_scheduler
from quantfunc.core.session import (
    DEFAULT_AUTO_SESSION_MAX_STEPS,
    AutoSessionTracker,
    SamplingSession,
    StagedSchedule,
    _WeakOrDirectRef,
    _make_scheduler_ref,
    _make_weak_method_callback,
)
from quantfunc.core.sol import SolConfig
from quantfunc.native.capi import (
    QF_DTYPE_BF16,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_UINT64_MAX,
    ColdNeed,
    QFStepAvParams,
    QFStepParams,
    QFStepRefsParams,
)
from quantfunc.native.errors import InvalidArgError, OutOfMemoryError, UnsupportedError
from quantfunc.native.handle import (
    MAX_CFG_CONTEXT_PAIRS,
    MAX_CONTEXT_BIAS_ENTRIES,
    MIN_ENGINE_VERSION_FOR_COND_SELECT,
    MIN_ENGINE_VERSION_FOR_MULTIGPU,
    MIN_ENGINE_VERSION_FOR_V028_FEATURES,
    MIN_ENGINE_VERSION_FOR_V030_FEATURES,
    VALID_PEER_POLICIES,
    QFEngineHandle,
    estimate_vram,
    make_create_params,
)
from quantfunc.native.loader import (
    _parse_marker_version,
    describe_engine_version,
    load_lib,
    resolve_effective_engine_version,
)

logger = logging.getLogger(__name__)
_STOCHASTIC_EVAL_TLS = threading.local()

_CUDA_STREAM_LEGACY: int = 1  # cudaStreamLegacy sentinel (0x1) for GPU-side default-stream sync
_MAX_SESSION_CTX_KEEPALIVE: int = 16
_CFG_B2_BATCH: int = 2
_HYBRID_MIN_WORLD: int = 4
_CFG_PARALLEL_STRATEGIES: tuple[str, ...] = ("auto", "cfg_parallel", "hybrid_cfg_sp")
_SIGMA_EPS_BASE: float = 1e-6
_UNSET: Any = object()
_SCOPE_UNSET: Any = object()
_NONCANONICAL_ACCEL_KWARGS: dict[str, str] = {
    "step_cache_thresh": "step_cache",
    "block_cache_thresh": "block_cache",
    "sparse_attn": "sol_config",
    WIRE_QUALITY_RATIO_KEY: "quality_enhance",
}

_TORCH_TO_QF_DTYPE: dict[torch.dtype, int] = {
    torch.float32: QF_DTYPE_FP32,
    torch.float16: QF_DTYPE_FP16,
    torch.bfloat16: QF_DTYPE_BF16,
}

try:
    from diffusers.configuration_utils import ConfigMixin as _BaseConfigMixin
    from diffusers.models.cache_utils import CacheMixin as _BaseCacheMixin
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    from diffusers.models.modeling_utils import ModelMixin as _BaseModelMixin

    _HAS_DIFFUSERS = True
except ImportError:
    _HAS_DIFFUSERS = False

    class _FrozenConfigDict(OrderedDict):  # type: ignore[type-arg]
        """Minimal dict-like frozen config container when diffusers is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            for key, value in self.items():
                super().__setattr__(key, value)
            super().__setattr__("_frozen", True)

        def __setattr__(self, name: str, value: Any) -> None:
            if getattr(self, "_frozen", False):
                raise AttributeError(f"Cannot mutate frozen config attribute {name!r}")
            super().__setattr__(name, value)

        def __setitem__(self, key: str, value: Any) -> None:
            if getattr(self, "_frozen", False):
                raise TypeError(f"Cannot mutate frozen config key {key!r}")
            super().__setitem__(key, value)

    class Transformer2DModelOutput(OrderedDict):  # type: ignore[no-redef,type-arg]
        """Minimal drop-in output container when diffusers is not installed."""

        def __init__(self, sample: torch.Tensor) -> None:
            super().__init__(sample=sample)
            self.sample = sample

        def __getitem__(self, item: Any) -> Any:
            if isinstance(item, int):
                return tuple(self.values())[item]
            return super().__getitem__(item)

    class _BaseModelMixin(nn.Module):  # type: ignore[no-redef]
        """Pure-PyTorch shim matching diffusers ModelMixin."""

    class _BaseConfigMixin:  # type: ignore[no-redef]
        """Pure-PyTorch shim matching diffusers ConfigMixin."""

        config_name: str | None = "config.json"

        def register_to_config(self, **kwargs: Any) -> None:
            kwargs.pop("kwargs", None)
            prev = dict(getattr(self, "_internal_dict", {}))
            prev.update(kwargs)
            self._internal_dict = _FrozenConfigDict(prev)

        @property
        def config(self) -> Mapping[str, Any]:
            return self._internal_dict

    class _BaseCacheMixin:  # type: ignore[no-redef]
        """Pure-PyTorch shim matching diffusers CacheMixin."""

        _cache_config: Any = None

        @property
        def is_cache_enabled(self) -> bool:
            return self._cache_config is not None

        def enable_cache(self, config: Any) -> None:
            self._cache_config = config

        def disable_cache(self) -> None:
            self._cache_config = None

        def _reset_stateful_cache(self, recurse: bool = True) -> None:
            _ = recurse

        @contextmanager
        def cache_context(self, name: str):
            _ = name
            yield


def _torch_dtype_to_qf(dtype: torch.dtype) -> int:
    """Map a floating-point torch.dtype to the engine C-API dtype enum."""
    code = _TORCH_TO_QF_DTYPE.get(dtype)
    if code is None:
        raise ValueError(
            f"Unsupported tensor dtype {dtype!r}; expected float32, float16, or bfloat16"
        )
    return code


def _extract_execution_device(hook: Any, seen: set[int]) -> torch.device | None:
    """Recursively inspect accelerate hooks (including SequentialHook) for execution_device."""
    if hook is None:
        return None
    obj_id = id(hook)
    if obj_id in seen:
        return None
    seen.add(obj_id)

    exec_dev = getattr(hook, "execution_device", None)
    if exec_dev is not None:
        return torch.device(exec_dev)

    sub_hooks = getattr(hook, "hooks", None)
    if isinstance(sub_hooks, Sequence) and not isinstance(sub_hooks, str | bytes):
        for sub in sub_hooks:
            found = _extract_execution_device(sub, seen)
            if found is not None:
                return found

    inner = getattr(hook, "hook", None)
    if inner is not None:
        return _extract_execution_device(inner, seen)
    return None


_H3_IMAGE_LORA_ALIASES: tuple[str, ...] = (
    "minimax-h3-image",
    "minimax_h3_image",
    "minimaxh3image",
    "minimax-h3-img",
    "minimax_h3_img",
)
_QWEN_IMAGE_21_LORA_ALIASES: tuple[str, ...] = (
    "qwen-image-2.1",
    "qwen_image_2.1",
    "qwenimage21",
    "qwen-image-21",
    "qwen_image_21",
)
_QWEN_IMAGE_CLASSIC_EXCLUDES: tuple[str, ...] = (
    "qwen-image-edit",
    "qwen_image_edit",
    "qwen-image-2512",
    "qwen_image_2512",
    "qwen-image-2511",
    "qwen_image_2511",
    "qwen-image-2509",
    "qwen_image_2509",
    "qwen-image-layered",
    "qwen_image_layered",
)
_WAN21_LORA_EXCLUDES: tuple[str, ...] = ("wan2.1", "wan-2.1", "wan_2.1", "wan21")

_LORA_FAMILY_ALIASES: dict[str, tuple[str, ...]] = {
    "minimax_h3": ("minimax-h3", "minimax_h3", "minimaxh3"),
    "minimax_h3_image": _H3_IMAGE_LORA_ALIASES,
    "moss_image": ("moss-image", "moss_image", "mossimage", "moss-img", "moss_img"),
    "ltx25": ("ltx25", "ltx-2.5", "ltx_2_5", "ltx2", "ltx-2", "ltx_2", "ltxv"),
    "qwenimage21": _QWEN_IMAGE_21_LORA_ALIASES,
    "qwen_image": ("qwen-image", "qwen_image", "qwenimage"),
    "krea2": ("krea2", "krea-2", "krea_2"),
    "flux2": ("flux2", "flux-2", "flux_2"),
    "flux3": ("flux3", "flux-3", "flux_3"),
    "wan": ("wan2.2", "wan-2.2", "wan_2.2", "wan22"),
    "scail2": ("scail2", "scail-2", "scail_2", "scail2wan", "wan_scail2"),
    "ideogram46": ("ideogram46", "ideogram-4.6", "ideogram_4.6", "ideogram-46"),
    "zimage": ("zimage", "z-image", "z_image"),
    "fibo2": ("fibo2", "fibo-2", "fibo_2"),
}

_LORA_FAMILY_EXCLUDE_ALIASES: dict[str, tuple[str, ...]] = {
    "minimax_h3": _H3_IMAGE_LORA_ALIASES,
    "qwen_image": _QWEN_IMAGE_21_LORA_ALIASES,
    "qwenimage21": _QWEN_IMAGE_CLASSIC_EXCLUDES,
    "wan": _WAN21_LORA_EXCLUDES,
    "scail2": (
        "wan2.2",
        "wan_2.2",
        "wan-2.2",
        "wan22",
        "wan-22",
        "wan_22",
        "preview",
        "scail_preview",
        "scail-preview",
    ),
    "flux2": ("flux1", "flux-1", "flux_1", "flux3", "flux-3", "flux_3"),
    "flux3": ("flux1", "flux-1", "flux_1", "flux2", "flux-2", "flux_2"),
}


def _check_min_engine_version(
    native_lib: Any,
    min_engine_version: str | None,
    *,
    arch: str,
) -> None:
    """Fail closed when loaded engine version is older than preset minimum (strict fail-closed for >= 0.0.26)."""
    if not min_engine_version or native_lib is None:
        return
    req_parts = str(min_engine_version).strip().lstrip("vV").split(".")
    if len(req_parts) != 3 or not all(part.isdigit() for part in req_parts):
        return
    required = tuple(int(part) for part in req_parts)
    req_str = ".".join(str(x) for x in required)

    eff_ver = resolve_effective_engine_version(native_lib)
    if required >= MIN_ENGINE_VERSION_FOR_COND_SELECT:
        if eff_ver is None or eff_ver < required:
            ver_desc = describe_engine_version(native_lib, eff_ver)
            raise UnsupportedError(
                f"Model architecture '{arch}' requires libquantfunc >= v{req_str}, "
                f"but the loaded engine is {ver_desc}. "
                "Run 'quantfunc update' (or 'quantfunc update-engine') to upgrade the native engine."
            )
        return

    actual: tuple[int, int, int] | None = (
        eff_ver if (eff_ver is not None and eff_ver > (0, 0, 0)) else _parse_marker_version(native_lib)
    )

    if actual is None:
        return
    if actual < required:
        actual_str = ".".join(str(x) for x in actual)
        raise UnsupportedError(
            f"Model architecture '{arch}' requires libquantfunc >= v{req_str}, "
            f"but the loaded managed engine is v{actual_str}. "
            "Run 'quantfunc update' (or 'quantfunc update-engine') to upgrade the native engine."
        )

_H3_LORA_TRUNK_RULES: tuple[LoRATrunkMismatchRule, ...] = (
    LoRATrunkMismatchRule(
        lora_tokens=("ref2va", "ref2av", "transformer_ref", "ref2v_"),
        exclude_lora_tokens=("fl2va", "fl2av", "fl2v_"),
        base_tokens=("fl2va", "fl2av"),
        exclude_base_tokens=("ref2va", "ref2av"),
        warning_detail="LoRA targets Ref2VA trunk, but base transformer is FL2VA; output quality may degrade.",
    ),
    LoRATrunkMismatchRule(
        lora_tokens=("fl2va", "fl2av", "fl2v_"),
        exclude_lora_tokens=("ref2va", "ref2av", "transformer_ref", "ref2v_"),
        base_tokens=("ref2va", "ref2av"),
        exclude_base_tokens=("fl2va", "fl2av"),
        warning_detail="LoRA targets FL2VA trunk, but base transformer is Ref2VA; output quality may degrade.",
    ),
    LoRATrunkMismatchRule(
        lora_tokens=("flex_ref2av", "flex_fl2av", "flex_ref2va", "flex_fl2va"),
        base_tokens=("4step", "8step", "turbo", "r128"),
        warning_detail="Flex LoRA targets an un-distilled base checkpoint, but base transformer appears distilled.",
    ),
)


def _build_lora_compatibility_policy(
    model_arch: str,
    weights_path: str | os.PathLike[str] | None,
) -> LoRACompatibilityPolicy:
    base_name = os.path.basename(os.fspath(weights_path)) if weights_path else ""
    return LoRACompatibilityPolicy(
        model_family=str(model_arch or "").strip().lower(),
        model_name=base_name,
        family_aliases=_LORA_FAMILY_ALIASES,
        family_exclude_aliases=_LORA_FAMILY_EXCLUDE_ALIASES,
        trunk_meta_keys=(
            "source_file",
            "ss_h3_training_mode",
            "ss_sd_model_name",
            "base_model",
            "qf_lora_trunk",
            "trunk",
        ),
        trunk_target_family="minimax_h3",
        trunk_family_match_tokens=("fl2va", "ref2va", "fl2av", "ref2av"),
        trunk_rules=_H3_LORA_TRUNK_RULES,
    )


def _parse_to_args(*args: Any, **kwargs: Any) -> tuple[torch.device | None, torch.dtype | None]:
    """Parse PyTorch Module.to(*args, **kwargs) into (device, dtype)."""
    try:
        parsed = torch._C._nn._parse_to(*args, **kwargs)
        return parsed[0], parsed[1]
    except Exception:
        device: torch.device | None = None
        dtype: torch.dtype | None = None
        if "device" in kwargs and kwargs["device"] is not None:
            device = torch.device(kwargs["device"])
        if "dtype" in kwargs and kwargs["dtype"] is not None:
            dtype = kwargs["dtype"]
        for arg in args:
            if isinstance(arg, torch.dtype):
                dtype = arg
            elif isinstance(arg, torch.Tensor):
                device = arg.device
                dtype = arg.dtype
            elif isinstance(arg, torch.device | str | int):
                device = torch.device(arg)
        return device, dtype


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that value is a strictly positive integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_finite_nonneg(value: Any, name: str) -> float:
    """Validate that value is a finite non-negative float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return fval


def _validate_text_keep_plan_wire(raw_tkp: Any) -> dict[str, Any]:
    """Validate a ``text_keep_plan`` wire dict against the 3-key schema and strict base64 bitset rules."""
    if not isinstance(raw_tkp, Mapping):
        raise ValueError(f"text_keep_plan must be a mapping, got {type(raw_tkp).__name__}")
    allowed = frozenset({"orig_len", "keep_mask_b64", "already_compacted"})
    unknown = sorted(k for k in raw_tkp if not isinstance(k, str) or k not in allowed)
    if unknown:
        raise ValueError(f"Unknown text_keep_plan key(s): {unknown}")
    if "orig_len" not in raw_tkp or "keep_mask_b64" not in raw_tkp:
        raise ValueError("text_keep_plan requires 'orig_len' and 'keep_mask_b64'")
    orig_len = raw_tkp["orig_len"]
    if isinstance(orig_len, bool) or not isinstance(orig_len, int) or not (1 <= orig_len <= MAX_TEXT_KEEP_TOKENS):
        raise ValueError(
            f"text_keep_plan.orig_len must be an int in [1, {MAX_TEXT_KEEP_TOKENS}], got {orig_len!r}"
        )
    already_compacted = raw_tkp.get("already_compacted", False)
    if not isinstance(already_compacted, bool):
        raise ValueError(
            f"text_keep_plan.already_compacted must be bool, got {already_compacted!r}"
        )
    b64 = raw_tkp["keep_mask_b64"]
    _ = unpack_keep_mask_b64(b64, orig_len, max_tokens=MAX_TEXT_KEEP_TOKENS)
    return {
        "orig_len": int(orig_len),
        "keep_mask_b64": str(b64),
        "already_compacted": bool(already_compacted),
    }


def _or_pool_bool_mask(src: Sequence[bool], target_len: int) -> list[bool]:
    """Deterministically OR-pool a 1D boolean mask onto ``target_len`` positions (retaining >= 1)."""
    n = len(src)
    if target_len <= 0:
        return []
    if n == target_len:
        return [bool(v) for v in src]
    if n == 0:
        return [True] * target_len
    out = [False] * target_len
    for i in range(target_len):
        s = (i * n) // target_len
        e = max(s + 1, ((i + 1) * n) // target_len)
        out[i] = any(src[s : min(n, e)])
    if not any(out):
        out[0] = True
    return out


def _build_vlm_text_keep_plan(
    text_token_tags: Any,
    vision_ranges: Sequence[Sequence[int]],
    vlm_masks: Sequence[Sequence[bool] | None],
    *,
    already_compacted: bool = False,
) -> dict[str, Any] | None:
    """Build a ``text_keep_plan`` preserving all text tokens while compacting aligned vision spans."""
    if text_token_tags is None or not vision_ranges:
        return None
    if not any(m is not None for m in vlm_masks):
        return None
    if torch.is_tensor(text_token_tags):
        orig_len = int(text_token_tags.numel())
    else:
        orig_len = len(text_token_tags)
    if orig_len <= 0 or orig_len > MAX_TEXT_KEEP_TOKENS:
        return None

    full_mask = [True] * orig_len
    any_applied = False
    for span_idx, span in enumerate(vision_ranges):
        start, length = int(span[0]), int(span[1])
        if start < 0 or length <= 0 or start + length > orig_len:
            continue
        if span_idx >= len(vlm_masks) or vlm_masks[span_idx] is None:
            # Keep the full vision span whenever the corresponding visual condition has no VLM mask.
            continue
        src_mask = vlm_masks[span_idx]
        assert src_mask is not None
        pooled = _or_pool_bool_mask(src_mask, length)
        full_mask[start : start + length] = pooled
        any_applied = True
    if not any_applied:
        return None
    return {
        "orig_len": int(orig_len),
        "keep_mask_b64": pack_keep_mask_b64(full_mask, max_tokens=MAX_TEXT_KEEP_TOKENS),
        "already_compacted": bool(already_compacted),
    }


def _cond_select_cfg_cache_key(cfg: ConditionSelectConfig) -> tuple[Any, ...]:
    """Return a complete hashable key covering every mask/schedule-affecting field of ``ConditionSelectConfig``."""
    sched = cfg.resolved_schedule
    return (
        cfg.enabled,
        cfg.provider,
        cfg.mode,
        cfg.tau_m,
        cfg.tau_r,
        cfg.image_tau_r,
        cfg.target_drop_ratio,
        cfg.keep_ratio,
        cfg.priority_lambda,
        sched.mode,
        sched.dense_tail_steps,
        sched.step_table,
        cfg.select_vlm_vision,
        cfg.vlm_image_tau_scale,
        cfg.min_keep_tokens,
        cfg.image_deadzone,
        cfg.video_intra_deadzone,
        cfg.skip_sad,
        cfg.max_workers,
    )


def _step_ref_pixel_fingerprints(
    ref_pixels: Sequence[Any],
) -> tuple[tuple[Any, ...] | None, ...] | None:
    """Return strict per-tensor fingerprints for ``ref_pixels`` or ``None`` if any non-None item is uncacheable."""
    fps: list[tuple[Any, ...] | None] = []
    for px in ref_pixels:
        if px is None:
            fps.append(None)
            continue
        if (
            type(px) is not torch.Tensor
            or px.is_meta
            or px.is_nested
            or px.is_inference()
            or px.layout != torch.strided
        ):
            return None
        ver = getattr(px, "_version", None)
        if isinstance(ver, bool) or not isinstance(ver, int) or ver < 0:
            return None
        fps.append(
            (
                id(px),
                int(px.data_ptr()),
                tuple(int(d) for d in px.shape),
                tuple(int(s) for s in px.stride()),
                str(px.dtype),
                str(px.device),
                int(ver),
            )
        )
    return tuple(fps)


def _normalize_single_visual_keep_mask(
    entry: Mapping[str, Any],
    orig_grid: tuple[int, int, int],
) -> str | None:
    """Validate an explicit ``keep_mask_b64`` or ``keep_mask`` on a visual condition mapping."""
    orig_tokens = orig_grid[0] * orig_grid[1] * orig_grid[2]
    has_b64 = "keep_mask_b64" in entry and entry["keep_mask_b64"] is not None
    has_mask = "keep_mask" in entry and entry["keep_mask"] is not None
    if has_b64 and has_mask:
        b64_val = str(entry["keep_mask_b64"])
        packed = pack_keep_mask_b64(entry["keep_mask"], max_tokens=MAX_COND_KEEP_TOKENS)
        _ = unpack_keep_mask_b64(b64_val, orig_tokens, max_tokens=MAX_COND_KEEP_TOKENS)
        if packed != b64_val:
            raise ValueError("Conflicting 'keep_mask_b64' and 'keep_mask' on visual condition entry")
        return b64_val
    if has_b64:
        b64_val = entry["keep_mask_b64"]
        _ = unpack_keep_mask_b64(b64_val, orig_tokens, max_tokens=MAX_COND_KEEP_TOKENS)
        return str(b64_val)
    if has_mask:
        packed = pack_keep_mask_b64(entry["keep_mask"], max_tokens=MAX_COND_KEEP_TOKENS)
        _ = unpack_keep_mask_b64(packed, orig_tokens, max_tokens=MAX_COND_KEEP_TOKENS)
        return packed
    return None


class QuantFuncBaseTransformer(
    LockingMixin,
    RefinePolicyMixin,
    CondSelectMixin,
    SessionExecutionMixin,
    _BaseModelMixin,
    _BaseConfigMixin,
    _BaseCacheMixin,
):
    """Base drop-in transformer delegating compute to a QuantFunc PC Engine handle."""

    config_name: str = "config.json"
    model_arch: str = ""
    _is_quantfunc_transformer: bool = True
    _is_quantfunc_transformer_base: bool = True
    _supports_gradient_checkpointing: bool = False
    _supports_condition_select: bool = False
    _supports_stage_split_odd_world: bool = False
    _refs_speedup_adaptive_schedule: bool = False
    _ENGINE_HAS_DEFAULT_REFINE: bool = False
    _DEFAULT_REFINE_OPTIONS: tuple[float, str] | None = None
    _no_split_modules: list[str] = []

    def __init__(
        self,
        *,
        handle: QFEngineHandle,
        config: Mapping[str, Any],
        preset: PresetMetadata | None = None,
        weights_path: str | os.PathLike[str] | None = None,
        engine_config: EngineConfig | None = None,
        auth_config: AuthConfig | None = None,
        torch_dtype: torch.dtype | None = torch.bfloat16,
        device_id: int = 0,
        extra_create_config: Mapping[str, Any] | None = None,
        lib: Any | None = None,
        weight_bit_mode: str = "auto",
    ) -> None:
        super().__init__()
        self._init_instance_locking()
        self.register_to_config(**dict(config))
        eff_dtype = torch.bfloat16 if torch_dtype is None else torch_dtype
        self._qf_device_anchor = nn.Parameter(
            torch.empty(0, dtype=eff_dtype),
            requires_grad=False,
        )

        self._handle: QFEngineHandle = handle
        self._lib: Any = lib if lib is not None else getattr(handle, "lib", None)
        self._preset: PresetMetadata | None = preset
        self._weights_path: str | None = str(weights_path) if weights_path is not None else None
        self._device_id: int = int(device_id)
        self._cuda_target_device: torch.device | None = None
        self._engine_config: EngineConfig = (
            engine_config if engine_config is not None else EngineConfig(device_id=self._device_id)
        )
        self._auth_config: AuthConfig | None = auth_config
        self._explicit_api_key: str | None = None
        self._explicit_server_url: str | None = None
        self._explicit_cache_dir: str | None = None
        self._extra_create_config: dict[str, Any] = dict(extra_create_config or {})

        cfg_arch = (self._engine_config.model_arch or "").strip()
        eff_arch = cfg_arch if (cfg_arch and cfg_arch != "auto") else self.model_arch
        self._lora_manager: LoRAManager = LoRAManager(
            self._handle,
            model_path=self._weights_path,
            on_before_rebind=_make_weak_method_callback(self._end_session_if_open),
            compatibility_policy=_build_lora_compatibility_policy(eff_arch, self._weights_path),
        )

        self._default_steps: int = int(DEFAULT_AUTO_SESSION_MAX_STEPS)
        self._session_ctx_keepalive: dict[int, torch.Tensor] = {}
        self._active_cfg_context_pairs: dict[int, dict[str, int]] = {}
        self._active_cfg_biases: dict[int, list[float]] = {}
        self._session_tracker: AutoSessionTracker = AutoSessionTracker(
            self._handle,
            default_steps=self._default_steps,
            on_session_reset=_make_weak_method_callback(self._clear_session_bind_caches),
        )
        self._staged_schedule: StagedSchedule | None = None
        self._bound_scheduler_ref: _WeakOrDirectRef | None = None
        self._last_stochastic_guard_log_key: tuple[str, bool] | None = None
        self._sol_sigmas: list[float] | None = None
        self._session_saw_scaled_timestep: bool = False
        self._scaled_timestep_session_ref: Any = None
        self._pending_scaled_timestep_for_open: bool = False

        self._cache_config: CacheConfig = CacheConfig()
        self._sol_config: SolConfig | None = None
        self._condition_select_config: ConditionSelectConfig | None = None
        self._refs_speedup: bool = False
        self._refs_speedup_stage_hint: tuple[int | None, bool] | None = None
        self._active_condition_keep_plan: ConditionKeepPlan | None = None
        self._active_ref_keep_masks: list[Any] | None = None
        self._active_ref_pixels: list[Any] | None = None
        self._thread_local_ref_pixels: threading.local = threading.local()
        self._step_ref_select_cache: (
            tuple[Any, list[dict[str, Any] | None], dict[str, Any], tuple[Any, ...]] | None
        ) = None
        self._quality_enhance: bool = False
        self._attention_backend: str = normalize_attention_backend(
            getattr(self._engine_config, "attention_backend", "auto")
        )
        self._producer_stream_mode: str = str(
            getattr(self._engine_config, "producer_stream_mode", "torch_current")
        )
        self._active_cache_context: str | None = None
        self._peer_release_on_last_step: bool | None = None
        self._peer_policy: str | None = None
        self._parallel_rank_pin: int | None = None
        self._refine_steps: int | None = None
        self._refine_step_pct: float | None = None
        self._refine_step_anchor: str | None = None
        self._prefix_2x: str | None = None
        self._cuda_graph_mode: str | None = None
        self._weight_bit_mode: str = normalize_weight_bit_mode(
            weight_bit_mode if weight_bit_mode != "auto" else getattr(self._engine_config, "weight_bit_mode", "auto")
        )
        self._scratch: dict[str, torch.Tensor] = {}
        self._closed: bool = False

    @property
    def parallel_config(self) -> ParallelConfig | None:
        par = getattr(self._engine_config, "parallel", None)
        return par if isinstance(par, ParallelConfig) else None

    def _clear_session_bind_caches(self) -> None:
        self._session_ctx_keepalive.clear()
        self._active_cfg_context_pairs.clear()
        self._active_cfg_biases.clear()

    def supports_cfg_parallel(self) -> bool:
        par = self.parallel_config
        if par is None or not par.is_distributed:
            return False
        world = len(par.devices)
        valid_world = world == _CFG_B2_BATCH or (world >= _HYBRID_MIN_WORLD and world % _CFG_B2_BATCH == 0)
        return bool(valid_world and par.strategy in _CFG_PARALLEL_STRATEGIES)

    def _engine_supports_cfg_context_pairs(self) -> bool:
        lib = getattr(self, "_lib", None)
        if lib is None:
            lib = getattr(getattr(self, "_handle", None), "lib", None)
        is_versioned = lib is not None and (
            isinstance(lib, ctypes.CDLL)
            or callable(getattr(lib, "qf_version", None))
            or getattr(lib, "_qf_engine_version", None) is not None
            or getattr(lib, "_qf_marker_version", None) is not None
        )
        if not is_versioned:
            return False
        eff_ver = resolve_effective_engine_version(lib)
        return eff_ver is not None and eff_ver >= MIN_ENGINE_VERSION_FOR_V030_FEATURES

    # ── Construction factories ──────────────────────────────────────────────

    @classmethod
    def _load_preset_metadata(cls, arch: str | None) -> PresetMetadata | None:
        if not arch:
            return None
        try:
            pdir = bundled_preset_dir(arch)
        except Exception:
            return None
        preset_file = Path(pdir) / "preset.json"
        if preset_file.is_file():
            loader = getattr(PresetMetadata, "from_file", None) or getattr(
                PresetMetadata, "load", None
            )
            if callable(loader):
                return loader(preset_file)
        return None

    @classmethod
    def _build_extra_create_config(
        cls,
        *,
        weights_path: str | None,
        config: Mapping[str, Any],
        config_path: str | None,
        preset: PresetMetadata | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        _ = (weights_path, config, config_path, preset, kwargs)
        return {}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        config_path: str | os.PathLike[str] | None = None,
        config: Mapping[str, Any] | None = None,
        torch_dtype: torch.dtype | None = torch.bfloat16,
        device_id: int = 0,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        pinned_memory: bool = False,
        vram_budget_mb: int = 0,
        act_scale_g32: bool | None = None,
        glu_fuse: bool | None = None,
        producer_stream_mode: str = "torch_current",
        api_key: str | None = None,
        server_url: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        source: str = "auto",
        revision: str | None = None,
        subfolder: str | None = None,
        auto_install: bool = False,
        keep_host_backup: str | None = None,
        so_path: str | os.PathLike[str] | None = None,
        lib: Any | None = None,
        handle: QFEngineHandle | None = None,
        preset: PresetMetadata | None = None,
        quality_enhance: bool = False,
        block_cache: float = 0.0,
        step_cache: float = 0.0,
        sol_config: SolConfig | str | None = None,
        refs_speedup: bool = False,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        loras: Sequence[Any] | None = None,
        default_steps: int | None = None,
        parallel: ParallelConfig | Mapping[str, Any] | None = None,
        parallel_config: ParallelConfig | Mapping[str, Any] | None = None,
        parallel_strategy: str | None = None,
        wire_dtype: str | None = None,
        devices: int | Sequence[int] | str | None = None,
        license_path: str | os.PathLike[str] | None = None,
        refine_steps: int | None = None,
        refine_step_pct: float | None = None,
        refine_step_anchor: str | None = None,
        weight_bit_mode: str = "auto",
        prefix_2x: str | bool | None = None,
        cuda_graph_mode: str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        step_cache_diff_beta: float = 0.0,
        **kwargs: Any,
    ) -> QuantFuncBaseTransformer:
        """Load a QuantFunc transformer from a local file/dir, HuggingFace Hub, or ModelScope."""
        if "refine_algo" in kwargs:
            raise TypeError(
                f"{cls.__name__}.from_pretrained() got an unexpected keyword argument 'refine_algo'"
            )
        for bad_key, canonical_key in _NONCANONICAL_ACCEL_KWARGS.items():
            if bad_key in kwargs:
                raise ValueError(
                    f"{cls.__name__}.from_pretrained() does not accept non-canonical argument "
                    f"{bad_key!r}; use {canonical_key!r} instead."
                )
        if not isinstance(quality_enhance, bool):
            raise ValueError(f"quality_enhance must be bool, got {quality_enhance!r}")
        eff_block_cache = _validate_finite_nonneg(block_cache, "block_cache")
        eff_step_cache = _validate_finite_nonneg(step_cache, "step_cache")
        eff_step_cache_diff_beta = _validate_finite_nonneg(step_cache_diff_beta, "step_cache_diff_beta")
        if eff_step_cache_diff_beta > 1.0:
            raise ValueError(
                f"step_cache_diff_beta must be in [0.0, 1.0], got {step_cache_diff_beta!r}"
            )
        if isinstance(sol_config, str):
            eff_sol_config: SolConfig | None = SolConfig.from_profile(sol_config)
        elif sol_config is None or isinstance(sol_config, SolConfig):
            eff_sol_config = sol_config
        else:
            raise TypeError(
                f"sol_config must be a SolConfig, profile string, or None, got {type(sol_config).__name__}"
            )
        if not isinstance(refs_speedup, bool):
            raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
        if refs_speedup and not cls._supports_condition_select:
            raise UnsupportedError(
                f"Model architecture '{cls.model_arch or cls.__name__}' does not support refs_speedup."
            )
        eff_parallel = normalize_parallel_config(
            parallel,
            devices=devices,
            parallel_config=parallel_config,
            strategy=parallel_strategy,
            wire_dtype=wire_dtype,
            gpu_devices=gpu_devices,
        )
        eff_device_id = (
            int(eff_parallel.primary_device)
            if (eff_parallel is not None and eff_parallel.devices and device_id == 0)
            else int(device_id)
        )
        validated_refine = validate_refine_options(
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )
        arch = cls.model_arch or str(kwargs.pop("model_arch", "") or "")
        spec = None
        if arch:
            try:
                spec = get_model_spec(arch)
            except KeyError:
                spec = None
        engine_arch = spec.engine_arch if spec is not None else (arch or "auto")
        default_cfg_path = spec.default_config_path if spec is not None else None
        resolved_preset = preset if preset is not None else cls._load_preset_metadata(arch)

        raw_path = str(pretrained_model_name_or_path)
        if handle is not None and not os.path.exists(raw_path):
            resolved_weights = raw_path
        elif os.path.isfile(raw_path):
            resolved_weights = str(Path(raw_path).resolve())
        else:
            file_hints = (
                getattr(resolved_preset, "file_hints", ())
                if resolved_preset is not None
                else (spec.file_hints if spec is not None else ())
            )
            exclude_file_hints = (
                getattr(resolved_preset, "exclude_file_hints", ())
                if resolved_preset is not None
                else ()
            )
            resolved_weights = str(
                resolve_checkpoint(
                    pretrained_model_name_or_path,
                    source=source,
                    revision=revision,
                    subfolder=subfolder,
                    file_hints=file_hints,
                    exclude_file_hints=exclude_file_hints,
                )
            )

        resolved_cfg: dict[str, Any]
        resolved_cfg_path: str | None
        if config is not None:
            resolved_cfg = dict(config)
            resolved_cfg_path = str(config_path) if config_path is not None else None
            if resolved_cfg_path is None and default_cfg_path is not None and Path(default_cfg_path).is_file():
                resolved_cfg_path = str(Path(default_cfg_path).resolve())
            if resolved_cfg_path is None and arch:
                try:
                    candidate = Path(bundled_preset_dir(arch)) / "transformer" / "config.json"
                    if candidate.is_file():
                        resolved_cfg_path = str(candidate)
                except Exception:
                    resolved_cfg_path = None
        else:
            cfg_res = resolve_transformer_config(
                arch=arch or None,
                config_path=config_path,
                weights_path=resolved_weights,
                default_config_path=default_cfg_path,
            )
            if isinstance(cfg_res, tuple) and len(cfg_res) == 2:
                resolved_cfg = dict(cfg_res[0])
                resolved_cfg_path = str(cfg_res[1]) if cfg_res[1] is not None else None
            else:
                resolved_cfg = dict(cfg_res)
                resolved_cfg_path = str(config_path) if config_path is not None else None

        if (
            getattr(cls, "_supports_stage_split_odd_world", False)
            and eff_parallel is not None
            and eff_parallel.is_distributed
            and eff_parallel.strategy == "auto"
        ):
            world = len(eff_parallel.devices)
            raw_heads = None
            for h_key in ("num_attention_heads", "num_heads", "n_heads"):
                cand = resolved_cfg.get(h_key)
                if cand is not None:
                    raw_heads = cand
                    break
            parsed_heads = (
                int(raw_heads)
                if (not isinstance(raw_heads, bool) and isinstance(raw_heads, int) and raw_heads > 0)
                else None
            )
            use_stage_split = False
            if parsed_heads is not None:
                if parsed_heads % world != 0:
                    use_stage_split = True
                    logger.warning(
                        "[QuantFunc] Selected %dx GPUs on %s; auto-selecting stage_split for parallel execution.",
                        world,
                        arch or cls.__name__,
                    )
            elif world >= 3 and (world & (world - 1)) != 0:
                use_stage_split = True
                logger.warning(
                    "[QuantFunc] Selected %dx GPUs on %s (config head count unavailable); "
                    "auto-selecting stage_split for parallel execution.",
                    world,
                    arch or cls.__name__,
                )
            if use_stage_split:
                eff_parallel = ParallelConfig(
                    devices=eff_parallel.devices,
                    strategy="stage_split",
                    vae_strategy=eff_parallel.vae_strategy,
                    transport=eff_parallel.transport,
                    wire_dtype=eff_parallel.wire_dtype,
                    balance_mode=eff_parallel.balance_mode,
                    timeout_ms=eff_parallel.timeout_ms,
                    prefix_guard=eff_parallel.prefix_guard,
                    vram_weights=eff_parallel.vram_weights,
                )

        norm_backend = normalize_attention_backend(attention_backend)
        raw_wbm = weight_bit_mode
        if raw_wbm == "auto":
            env_wbm = os.environ.get("QF_WEIGHT_BIT_MODE", "").strip()
            if env_wbm:
                raw_wbm = env_wbm
        eff_weight_bit_mode = normalize_weight_bit_mode(raw_wbm)
        eff_prefix_2x = normalize_prefix_2x(prefix_2x)
        eff_cuda_graph_mode = normalize_cuda_graph_mode(cuda_graph_mode)
        eng_cfg = EngineConfig(
            model_arch=engine_arch,
            attention_backend=norm_backend,
            offload_mode=offload_mode,
            pinned_memory=pinned_memory,
            vram_budget_mb=vram_budget_mb,
            device_id=eff_device_id,
            act_scale_g32=act_scale_g32,
            glu_fuse=glu_fuse,
            producer_stream_mode=producer_stream_mode,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            keep_host_backup=keep_host_backup,
            parallel=eff_parallel,
            license_path=os.fspath(license_path) if license_path is not None else None,
            weight_bit_mode=eff_weight_bit_mode,
        )
        explicit_api_key: str | None = (
            validate_api_key(str(api_key))
            if api_key is not None and str(api_key).strip()
            else None
        )
        explicit_server_url: str | None = (
            validate_https_url(str(server_url).strip())
            if server_url is not None and str(server_url).strip()
            else None
        )
        raw_cache_dir = os.fspath(cache_dir) if cache_dir is not None else None
        explicit_cache_dir: str | None = (
            os.fsdecode(os.path.abspath(os.path.expanduser(raw_cache_dir)))
            if raw_cache_dir is not None and raw_cache_dir.strip()
            else None
        )
        auth_cfg = resolve_auth(
            api_key=explicit_api_key,
            server_url=explicit_server_url,
            cache_dir=explicit_cache_dir,
        )

        native_lib: Any = None
        deferred_lib_exc: BaseException | None = None
        if handle is None:
            if lib is not None:
                native_lib = lib
            else:
                try:
                    native_lib = load_lib(
                        device_id=eff_device_id,
                        so_path=str(so_path) if so_path is not None else None,
                        auto_install=auto_install,
                    )
                except (RuntimeError, FileNotFoundError, OSError) as exc:
                    deferred_lib_exc = exc
        else:
            native_lib = lib if lib is not None else getattr(handle, "lib", None)

        kwargs["_native_lib"] = native_lib
        try:
            extra_create = cls._build_extra_create_config(
                weights_path=resolved_weights,
                config=resolved_cfg,
                config_path=resolved_cfg_path,
                preset=resolved_preset,
                kwargs=kwargs,
            )
        finally:
            kwargs.pop("_native_lib", None)
        if resolved_cfg_path is not None and "config_path" not in extra_create:
            extra_create["config_path"] = resolved_cfg_path

        min_engine_version = (
            getattr(resolved_preset, "min_engine_version", None) if resolved_preset is not None else None
        )
        if handle is None:
            if deferred_lib_exc is not None:
                raise deferred_lib_exc
            _check_min_engine_version(native_lib, min_engine_version, arch=arch)
            if eff_weight_bit_mode != "auto" and resolved_weights:
                probed = probe_checkpoint_capabilities(native_lib, resolved_weights, hint_arch=engine_arch)
                if probed is None and engine_arch:
                    probed = query_model_runtime_policy(native_lib, engine_arch, sm_arch=0)
                if isinstance(probed, dict):
                    supported_modes = probed.get("supports_weight_bit_mode")
                    if isinstance(supported_modes, list) and eff_weight_bit_mode not in supported_modes:
                        raise UnsupportedError(
                            f"Checkpoint/model does not support weight_bit_mode={eff_weight_bit_mode!r}; "
                            f"supported modes: {supported_modes}"
                        )
            if eff_parallel is not None and eff_parallel.is_distributed:
                eff_ver = resolve_effective_engine_version(native_lib)
                if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_MULTIGPU:
                    ver_desc = describe_engine_version(native_lib, eff_ver)
                    raise UnsupportedError(
                        f"Multi-GPU requires QuantFunc Engine >= {'.'.join(str(x) for x in MIN_ENGINE_VERSION_FOR_MULTIGPU)}, "
                        f"found {ver_desc}; run `quantfunc update`."
                    )
            create_dict = cls._assemble_create_dict(
                arch=engine_arch,
                engine_config=eng_cfg,
                auth_config=auth_cfg,
                extra_create_config=extra_create,
            )
            sync_native_auth_config(native_lib, auth_cfg, device_id=eff_device_id)
            live_handle = QFEngineHandle.create(
                native_lib,
                weights_path=resolved_weights,
                device_id=eff_device_id,
                config_json=create_dict,
            )
        else:
            live_handle = handle
            native_lib = lib if lib is not None else getattr(handle, "lib", None)
            _check_min_engine_version(native_lib, min_engine_version, arch=arch)

        model = cls(
            handle=live_handle,
            config=resolved_cfg,
            preset=resolved_preset,
            weights_path=resolved_weights,
            engine_config=eng_cfg,
            auth_config=None,
            torch_dtype=torch_dtype,
            device_id=eff_device_id,
            extra_create_config=extra_create,
            lib=native_lib,
            weight_bit_mode=eff_weight_bit_mode,
            **kwargs,
        )
        model._explicit_api_key = explicit_api_key
        model._explicit_server_url = explicit_server_url
        model._explicit_cache_dir = explicit_cache_dir
        model._prefix_2x = eff_prefix_2x
        model._cuda_graph_mode = eff_cuda_graph_mode
        model.set_attention_backend(norm_backend)
        model.set_quality_enhance(quality_enhance)
        if validated_refine:
            model.set_refine_options(
                refine_steps=validated_refine.get("refine_steps"),
                refine_step_pct=validated_refine.get("refine_step_pct"),
                refine_step_anchor=validated_refine.get("refine_step_anchor"),
            )
        if eff_block_cache > 0.0 or eff_step_cache > 0.0 or eff_step_cache_diff_beta > 0.0:
            model.set_cache(
                block_cache=eff_block_cache,
                step_cache=eff_step_cache,
                step_cache_diff_beta=eff_step_cache_diff_beta,
            )
        if eff_sol_config is not None:
            model.set_sol(eff_sol_config)
        if refs_speedup:
            model.set_refs_speedup(True)
        if condition_select is not None:
            model.set_condition_select(condition_select)
        if default_steps is not None:
            model.set_default_steps(default_steps)
        if loras:
            model.set_loras(loras)
        return model

    @classmethod
    def from_single_file(
        cls,
        pretrained_model_link_or_path: str | os.PathLike[str],
        **kwargs: Any,
    ) -> QuantFuncBaseTransformer:
        """Load a QuantFunc transformer from a single safetensors checkpoint file."""
        return cls.from_pretrained(pretrained_model_link_or_path, **kwargs)

    @staticmethod
    def _assemble_create_dict(
        *,
        arch: str,
        engine_config: EngineConfig,
        auth_config: AuthConfig | None,
        extra_create_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        create_dict = dict(engine_config.to_create_dict())
        if arch:
            create_dict["model_arch"] = arch
        if auth_config is not None:
            if getattr(auth_config, "server_url", None):
                create_dict["server_url"] = auth_config.server_url
            if getattr(auth_config, "api_key", None):
                create_dict["api_key"] = auth_config.api_key
            if getattr(auth_config, "cache_dir", None) and "cache_dir" not in create_dict:
                create_dict["cache_dir"] = auth_config.cache_dir
        for key, value in extra_create_config.items():
            if value is not None:
                create_dict[key] = value
        return create_dict

    def _resolve_live_auth(self) -> AuthConfig:
        if self._auth_config is not None:
            return self._auth_config
        return resolve_auth(
            api_key=getattr(self, "_explicit_api_key", None),
            server_url=getattr(self, "_explicit_server_url", None),
            cache_dir=getattr(self, "_explicit_cache_dir", None),
            required=False,
        )

    def _build_create_dict(self, *, auth_config: AuthConfig | None = None) -> dict[str, Any]:
        eff_auth = auth_config if auth_config is not None else self._resolve_live_auth()
        return self._assemble_create_dict(
            arch=self._engine_config.model_arch or self.model_arch,
            engine_config=self._engine_config,
            auth_config=eff_auth,
            extra_create_config=self._extra_create_config,
        )

    # ── Device, dtype, offload & meta-safe .to() ───────────────────────────

    @property
    def device(self) -> torch.device:
        """Resolve effective execution device without returning 'meta' under sequential offload."""
        anchor_dev = self._qf_device_anchor.device
        if anchor_dev.type == "meta":
            hf_hook = getattr(self, "_hf_hook", None)
            if hf_hook is not None:
                exec_dev = _extract_execution_device(hf_hook, set())
                if exec_dev is not None:
                    return exec_dev
            if self._cuda_target_device is not None:
                return self._cuda_target_device
            if torch.cuda.is_available():
                return torch.device(f"cuda:{self._device_id}")
            return torch.device("cpu")
        if anchor_dev.type == "cpu" and self._cuda_target_device is not None:
            return self._cuda_target_device
        return anchor_dev

    @property
    def dtype(self) -> torch.dtype:
        """Return the module's active activation dtype from the 0-byte anchor."""
        return self._qf_device_anchor.dtype

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncBaseTransformer:
        """Move/cast transformer while managing engine VRAM, cross-GPU rebuilds, and meta safety."""
        target_dev, target_dtype = _parse_to_args(*args, **kwargs)

        if target_dev is not None and target_dev.type == "cpu":
            self._cuda_target_device = None
            self._end_session_if_open()
            self.unload_vram(QF_UINT64_MAX)
        elif target_dev is not None and target_dev.type == "cuda":
            new_dev_id = int(target_dev.index) if target_dev.index is not None else 0
            if new_dev_id != self._device_id:
                self._recreate_handle_on_device(new_dev_id)
        elif target_dev is not None and target_dev.type == "meta":
            self._session_ctx_keepalive.clear()
            self._step_ref_select_cache = None

        anchor = self._qf_device_anchor
        eff_dtype = target_dtype if target_dtype is not None else anchor.dtype

        if anchor.device.type == "meta":
            eff_dev = target_dev if target_dev is not None else anchor.device
            if eff_dev.type == "cuda" and not torch.cuda.is_available():
                new_idx = int(eff_dev.index) if eff_dev.index is not None else self._device_id
                self._cuda_target_device = torch.device(f"cuda:{new_idx}")
                self._qf_device_anchor = nn.Parameter(
                    torch.empty(0, device="cpu", dtype=eff_dtype),
                    requires_grad=False,
                )
            else:
                if eff_dev.type != "meta":
                    self._cuda_target_device = None
                self._qf_device_anchor = nn.Parameter(
                    torch.empty(0, device=eff_dev, dtype=eff_dtype),
                    requires_grad=False,
                )
            return self

        if target_dev is not None and target_dev.type == "cuda" and not torch.cuda.is_available():
            new_idx = int(target_dev.index) if target_dev.index is not None else self._device_id
            self._cuda_target_device = torch.device(f"cuda:{new_idx}")
            self._qf_device_anchor = nn.Parameter(
                torch.empty(0, device="cpu", dtype=eff_dtype),
                requires_grad=False,
            )
            return self

        if target_dev is not None and target_dev.type == "meta":
            self._cuda_target_device = None
            self._qf_device_anchor = nn.Parameter(
                torch.empty(0, device="meta", dtype=eff_dtype),
                requires_grad=False,
            )
            return self

        if target_dev is not None:
            self._cuda_target_device = None
        return nn.Module.to(self, *args, **kwargs)

    def _recreate_handle_on_device(self, new_device_id: int) -> None:
        """Destroy current engine handle and recreate it on a new CUDA device index."""
        self._end_session_if_open()
        old_lora_mgr = self._lora_manager
        saved_loras = list(old_lora_mgr.active_loras)
        saved_cache_dir = old_lora_mgr.cache_dir
        saved_registry = old_lora_mgr.lora_registry
        saved_roots = old_lora_mgr.allowed_lora_roots
        saved_strict = old_lora_mgr.strict_registry
        saved_policy = old_lora_mgr._compatibility_policy
        if self._lib is None or not self._weights_path:
            raise RuntimeError(
                "Cannot migrate transformer to another GPU without native library and weights_path"
            )
        old_handle = self._handle
        if old_handle is not None:
            old_handle.destroy()

        self._device_id = int(new_device_id)
        self._engine_config = dataclasses.replace(
            self._engine_config,
            attention_backend=self._attention_backend,
            producer_stream_mode=self._producer_stream_mode,
            device_id=self._device_id,
        )
        # EngineConfig.__post_init__ promotes device_id==0 to parallel.primary_device;
        # keep explicit .to("cuda:0") target device_id synchronized with self._device_id.
        self._engine_config.device_id = self._device_id
        live_auth = self._resolve_live_auth()
        create_dict = self._build_create_dict(auth_config=live_auth)
        sync_native_auth_config(self._lib, live_auth, device_id=self._device_id)
        new_handle = QFEngineHandle.create(
            self._lib,
            weights_path=self._weights_path,
            device_id=self._device_id,
            config_json=create_dict,
        )
        self._handle = new_handle
        self._lora_manager = LoRAManager(
            new_handle,
            cache_dir=saved_cache_dir,
            model_path=self._weights_path,
            lora_registry=saved_registry,
            allowed_lora_roots=saved_roots,
            strict_registry=saved_strict,
            on_before_rebind=_make_weak_method_callback(self._end_session_if_open),
            compatibility_policy=saved_policy,
        )
        self._session_tracker = AutoSessionTracker(
            new_handle,
            default_steps=self._default_steps,
            on_session_reset=_make_weak_method_callback(self._clear_session_bind_caches),
        )
        if self._staged_schedule is not None:
            self._session_tracker.set_schedule(self._staged_schedule)
        prev_sched = getattr(self, "bound_scheduler", None)
        if prev_sched is not None:
            self._session_tracker.set_bound_scheduler(prev_sched)
        if saved_loras:
            self.set_loras(saved_loras, force=True)

    # ── CacheMixin integration ──────────────────────────────────────────────

    @property
    def is_cache_enabled(self) -> bool:
        cfg = self._cache_config
        if isinstance(cfg, CacheConfig):
            return bool(cfg.step_cache > 0.0 or cfg.block_cache > 0.0)
        return cfg is not None

    def enable_cache(self, config: Any) -> None:
        if isinstance(config, CacheConfig):
            self.set_cache(
                block_cache=config.block_cache,
                step_cache=config.step_cache,
                step_cache_diff_beta=config.step_cache_diff_beta,
            )
            return
        thresh = getattr(config, "threshold", None)
        if thresh is not None:
            self.set_cache(block_cache=float(thresh))
            return
        raise ValueError(
            f"Unsupported cache config {type(config).__name__}; use set_cache(block_cache=..., step_cache=...)"
        )

    def disable_cache(self) -> None:
        self.set_cache(block_cache=0.0, step_cache=0.0, step_cache_diff_beta=0.0)

    def _reset_stateful_cache(self, recurse: bool = True) -> None:
        _ = recurse

    @contextmanager
    def cache_context(self, name: str):
        prev = self._active_cache_context
        self._active_cache_context = str(name)
        try:
            yield
        finally:
            self._active_cache_context = prev

    # ── LoRA management ─────────────────────────────────────────────────────

    def configure_lora_policy(
        self,
        *,
        lora_registry: Any = ...,
        allowed_lora_roots: Any = ...,
        strict_registry: Any = ...,
    ) -> None:
        """Configure default LoRA alias registry, allowed roots, and strict registry mode."""
        self._lora_manager.configure_policy(
            lora_registry=lora_registry,
            allowed_lora_roots=allowed_lora_roots,
            strict_registry=strict_registry,
        )

    def load_lora(
        self,
        path: str | os.PathLike[str],
        scale: float = 1.0,
        *,
        scope: str = "auto",
        force: bool = False,
        lora_registry: Mapping[str, str | os.PathLike[str]] | None = None,
        allowed_lora_roots: Sequence[str | os.PathLike[str]] | None = None,
        strict_registry: bool | None = None,
    ) -> None:
        """Hot-load a single LoRA adapter into the live engine handle."""
        self.set_loras(
            [LoRAEntry(path=os.fspath(path), scale=scale, scope=scope)],
            force=force,
            lora_registry=lora_registry,
            allowed_lora_roots=allowed_lora_roots,
            strict_registry=strict_registry,
        )

    def set_loras(
        self,
        loras: Sequence[
            LoRAEntry
            | tuple[str | os.PathLike[str], float]
            | list[Any]
            | Mapping[str, Any]
            | str
            | os.PathLike[str]
        ],
        *,
        force: bool = False,
        lora_registry: Mapping[str, str | os.PathLike[str]] | None = None,
        allowed_lora_roots: Sequence[str | os.PathLike[str]] | None = None,
        strict_registry: bool | None = None,
    ) -> None:
        """Hot-swap the active LoRA stack without rebuilding the engine handle (O(1) no-op on identical stack)."""
        entries = normalize_lora_entries(loras)
        eff_model_path = (
            self._weights_path
            if (self._weights_path is not None and os.path.isfile(self._weights_path))
            else None
        )
        self._lora_manager.set_loras(
            entries,
            model_path=eff_model_path,
            lora_registry=lora_registry,
            allowed_lora_roots=allowed_lora_roots,
            strict_registry=strict_registry,
            force=force,
        )

    def unload_loras(self, *, force: bool = False) -> None:
        """Clear all active LoRA adapters by sending [] to the engine (O(1) no-op when already empty)."""
        self._lora_manager.unload_loras(force=force)

    def preflight_lora(self, path: str | os.PathLike[str]) -> list[str]:
        """Safely preflight a LoRA header against this transformer's family/trunk policy without crashing."""
        return self._lora_manager.preflight_lora(path)

    def load_lora_adapter(self, *args: Any, **kwargs: Any) -> None:
        """Unsupported diffusers PEFT entrypoint; directs users to native load_lora()."""
        _ = (args, kwargs)
        raise NotImplementedError(
            "QuantFunc transformers load LoRA adapters natively via the engine. "
            "Use transformer.load_lora(path, scale=1.0) or transformer.set_loras([(path, scale), ...]) instead."
        )

    # ── Runtime dials ───────────────────────────────────────────────────────

    @property
    def quality_enhance(self) -> bool:
        return self._quality_enhance

    @quality_enhance.setter
    def quality_enhance(self, enabled: bool) -> None:
        self.set_quality_enhance(enabled)

    @property
    def attention_backend(self) -> str:
        return self._attention_backend

    @attention_backend.setter
    def attention_backend(self, backend: str) -> None:
        self.set_attention_backend(backend)

    @property
    def block_cache(self) -> float:
        return self._cache_config.block_cache

    @block_cache.setter
    def block_cache(self, threshold: float) -> None:
        self.set_cache(block_cache=threshold)

    @property
    def step_cache(self) -> float:
        return self._cache_config.step_cache

    @step_cache.setter
    def step_cache(self, threshold: float) -> None:
        self.set_cache(step_cache=threshold)

    @property
    def step_cache_diff_beta(self) -> float:
        return self._cache_config.step_cache_diff_beta

    @step_cache_diff_beta.setter
    def step_cache_diff_beta(self, beta: float) -> None:
        self.set_cache(step_cache_diff_beta=beta)

    @property
    def sol_config(self) -> SolConfig | None:
        return self._sol_config

    @sol_config.setter
    def sol_config(self, config: SolConfig | str | None) -> None:
        self.set_sol(config)

    @property
    def refs_speedup(self) -> bool:
        return self._refs_speedup

    @refs_speedup.setter
    def refs_speedup(self, enabled: bool) -> None:
        self.set_refs_speedup(enabled)

    @property
    def condition_select(self) -> ConditionSelectConfig | None:
        return self._condition_select_config

    @condition_select.setter
    def condition_select(self, config: ConditionSelectConfig | Mapping[str, Any] | None) -> None:
        self.set_condition_select(config)

    @property
    def condition_keep_plan(self) -> ConditionKeepPlan | None:
        return self._active_condition_keep_plan

    @property
    def active_loras(self) -> list[LoRAEntry]:
        return list(self._lora_manager.active_loras)

    @property
    def refine_steps(self) -> int | None:
        return getattr(self, "_refine_steps", None)

    @refine_steps.setter
    def refine_steps(self, value: int | None) -> None:
        self._merge_refine_options(refine_steps=value)

    @property
    def refine_step_pct(self) -> float | None:
        return getattr(self, "_refine_step_pct", None)

    @refine_step_pct.setter
    def refine_step_pct(self, value: float | None) -> None:
        self._merge_refine_options(refine_step_pct=value)

    @property
    def refine_step_anchor(self) -> str | None:
        return getattr(self, "_refine_step_anchor", None)

    @refine_step_anchor.setter
    def refine_step_anchor(self, value: str | None) -> None:
        self._merge_refine_options(refine_step_anchor=value)

    @staticmethod
    def _coerce_condition_select_arg(
        config: ConditionSelectConfig | Mapping[str, Any],
    ) -> ConditionSelectConfig:
        if isinstance(config, Mapping):
            return ConditionSelectConfig.from_dict(config)
        if isinstance(config, ConditionSelectConfig):
            return config
        raise TypeError(
            "condition_select must be ConditionSelectConfig, mapping, or None, "
            f"got {type(config).__name__}"
        )

    def set_refs_speedup(self, enabled: bool) -> bool:
        """Enable or disable one-switch reference token speedup (fail-closed on unsupported architectures)."""
        if not isinstance(enabled, bool):
            raise ValueError(f"refs_speedup must be bool, got {enabled!r}")
        if enabled and not self._supports_condition_select:
            raise UnsupportedError(
                f"Model architecture '{self.model_arch or type(self).__name__}' does not support refs_speedup."
            )
        self._refs_speedup = enabled
        self._step_ref_select_cache = None
        return enabled

    @contextmanager
    def refs_speedup_stage_context(
        self,
        num_steps: int | None,
        *,
        is_terminal_stage: bool = True,
    ) -> Iterator[None]:
        """Transiently scope stage step count and terminal-stage flag for adaptive ``refs_speedup`` schedules."""
        if not isinstance(is_terminal_stage, bool):
            raise ValueError(f"is_terminal_stage must be bool, got {is_terminal_stage!r}")
        eff_steps: int | None = None
        if num_steps is not None:
            if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 0:
                raise ValueError(f"num_steps must be a non-negative integer or None, got {num_steps!r}")
            eff_steps = int(num_steps)
        prev = self._refs_speedup_stage_hint
        self._refs_speedup_stage_hint = (eff_steps, is_terminal_stage)
        self._step_ref_select_cache = None
        try:
            yield
        finally:
            self._refs_speedup_stage_hint = prev
            self._step_ref_select_cache = None

    def _resolve_refs_speedup_step_context(self) -> tuple[int | None, bool, float | None]:
        """Resolve ``(num_steps, is_terminal_stage, last_sigma)`` from active stage/session/schedule state."""
        if self._refs_speedup_stage_hint is not None:
            hint_steps, hint_term = self._refs_speedup_stage_hint
            return hint_steps, hint_term, None

        explicit_sess = getattr(self._session_tracker, "_explicit_session", None)
        if explicit_sess is not None:
            sess_steps = getattr(explicit_sess, "num_steps", None)
            sess_sigmas = getattr(explicit_sess, "sigmas", None)
            if sess_steps is not None:
                n_steps = int(sess_steps)
                last_sig = (
                    float(sess_sigmas[-1])
                    if (sess_sigmas is not None and len(sess_sigmas) == n_steps + 1)
                    else None
                )
                return n_steps, True, last_sig
            if sess_sigmas is not None and len(sess_sigmas) >= 2:
                return len(sess_sigmas) - 1, True, float(sess_sigmas[-1])

        if self._staged_schedule is not None:
            n_steps = int(self._staged_schedule.num_steps)
            sigmas = self._staged_schedule.sigmas
            last_sig = (
                float(sigmas[-1])
                if (sigmas is not None and len(sigmas) == n_steps + 1)
                else None
            )
            return n_steps, True, last_sig

        if self._sol_sigmas is not None and len(self._sol_sigmas) >= 2:
            return len(self._sol_sigmas) - 1, True, float(self._sol_sigmas[-1])

        if self._default_steps != DEFAULT_AUTO_SESSION_MAX_STEPS:
            return int(self._default_steps), True, None

        return None, True, None

    def _resolve_effective_condition_select(
        self,
        explicit_override: ConditionSelectConfig | Mapping[str, Any] | None = None,
        *,
        num_steps: int | None = None,
        is_terminal_stage: bool | None = None,
        last_sigma: float | None = None,
    ) -> tuple[ConditionSelectConfig | None, bool]:
        """Resolve ``(effective_config, is_auto_from_refs_speedup)`` honoring strict precedence."""
        if explicit_override is not None:
            parsed = self._coerce_condition_select_arg(explicit_override)
            if parsed.enabled and not self._supports_condition_select:
                raise UnsupportedError(
                    f"Model architecture '{self.model_arch or type(self).__name__}' does not support condition selection."
                )
            return parsed, False
        if self._condition_select_config is not None:
            return self._condition_select_config, False
        if self._refs_speedup and self._supports_condition_select:
            if self._refs_speedup_adaptive_schedule:
                ctx_steps, ctx_term, ctx_last_sigma = self._resolve_refs_speedup_step_context()
                eff_steps = ctx_steps if num_steps is None else num_steps
                eff_term = ctx_term if is_terminal_stage is None else is_terminal_stage
                eff_last_sigma = ctx_last_sigma if last_sigma is None else last_sigma
                return (
                    build_refs_speedup_config(
                        adaptive_schedule=True,
                        num_steps=eff_steps,
                        is_terminal_stage=eff_term,
                        last_sigma=eff_last_sigma,
                    ),
                    True,
                )
            return build_refs_speedup_config(adaptive_schedule=False), True
        return None, False

    def effective_condition_select(self) -> ConditionSelectConfig | None:
        """Return the active resolved ``ConditionSelectConfig`` under current precedence and step context."""
        cfg, _ = self._resolve_effective_condition_select()
        return cfg

    def set_condition_select(
        self,
        config: ConditionSelectConfig | Mapping[str, Any] | None,
    ) -> ConditionSelectConfig | None:
        """Configure host-side condition token selection (fail-closed on unsupported architectures)."""
        if config is None:
            self._condition_select_config = None
            self._active_condition_keep_plan = None
            self._step_ref_select_cache = None
            return None
        parsed = self._coerce_condition_select_arg(config)
        if parsed.enabled and not self._supports_condition_select:
            raise UnsupportedError(
                f"Model architecture '{self.model_arch or type(self).__name__}' does not support condition selection."
            )
        self._condition_select_config = parsed
        self._step_ref_select_cache = None
        return parsed

    def set_condition_keep_plan(self, plan: ConditionKeepPlan | None) -> None:
        """Bind a precomputed per-request ``ConditionKeepPlan`` (cleared by ``reset_request_state()``)."""
        if plan is None:
            self._active_condition_keep_plan = None
            self._step_ref_select_cache = None
            return
        if not self._supports_condition_select:
            raise UnsupportedError(
                f"Model architecture '{self.model_arch or type(self).__name__}' does not support condition selection."
            )
        if not isinstance(plan, ConditionKeepPlan):
            raise TypeError(f"condition_keep_plan must be ConditionKeepPlan or None, got {type(plan).__name__}")
        self._active_condition_keep_plan = plan
        self._step_ref_select_cache = None

    def set_ref_keep_masks(self, masks: Sequence[Any] | ConditionKeepPlan | None) -> None:
        """Bind per-reference keep masks for step-reference models (cleared by ``reset_request_state()``)."""
        if masks is None:
            self._active_ref_keep_masks = None
            self._step_ref_select_cache = None
            return
        if not self._supports_condition_select:
            raise UnsupportedError(
                f"Model architecture '{self.model_arch or type(self).__name__}' does not support condition selection."
            )
        if isinstance(masks, ConditionKeepPlan):
            self._active_condition_keep_plan = masks
            self._active_ref_keep_masks = None
            self._step_ref_select_cache = None
            return
        if isinstance(masks, str | bytes | bytearray) or not isinstance(masks, Sequence):
            raise ValueError(
                f"ref_keep_masks must be a sequence or ConditionKeepPlan, got {type(masks).__name__}"
            )
        self._active_ref_keep_masks = list(masks)
        self._step_ref_select_cache = None

    def set_ref_pixels(self, pixels: Sequence[Any] | None) -> None:
        """Bind transient per-request reference pixels for step-reference models (cleared by ``reset_request_state()``)."""
        if pixels is None:
            self._active_ref_pixels = None
            self._step_ref_select_cache = None
            return
        if not self._supports_condition_select:
            raise UnsupportedError(
                f"Model architecture '{self.model_arch or type(self).__name__}' does not support condition selection."
            )
        if isinstance(pixels, str | bytes | bytearray) or not isinstance(pixels, Sequence):
            raise ValueError(
                f"ref_pixels must be a sequence or None, got {type(pixels).__name__}"
            )
        self._active_ref_pixels = list(pixels)
        self._step_ref_select_cache = None

    @contextmanager
    def _scoped_ref_pixels(self, pixels: Sequence[Any] | None) -> Iterator[None]:
        """Thread-local per-call ref_pixels override (supports explicit ``None`` shadowing)."""
        if pixels is not None:
            if isinstance(pixels, str | bytes | bytearray) or not isinstance(pixels, Sequence):
                raise ValueError(
                    f"ref_pixels must be a sequence or None, got {type(pixels).__name__}"
                )
            scoped_val: list[Any] | None = list(pixels)
        else:
            scoped_val = None
        prev = getattr(self._thread_local_ref_pixels, "pixels", _SCOPE_UNSET)
        self._thread_local_ref_pixels.pixels = scoped_val
        try:
            yield
        finally:
            if prev is _SCOPE_UNSET:
                if hasattr(self._thread_local_ref_pixels, "pixels"):
                    delattr(self._thread_local_ref_pixels, "pixels")
            else:
                self._thread_local_ref_pixels.pixels = prev

    def _active_cond_select_schedule_wire(
        self,
        plan: ConditionKeepPlan | None = None,
        *,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        num_steps: int | None = None,
        is_terminal_stage: bool | None = None,
        last_sigma: float | None = None,
    ) -> dict[str, Any] | None:
        eff_plan = plan if plan is not None else self._active_condition_keep_plan
        if eff_plan is not None:
            return eff_plan.schedule.to_wire_dict()
        cfg, _ = self._resolve_effective_condition_select(
            condition_select,
            num_steps=num_steps,
            is_terminal_stage=is_terminal_stage,
            last_sigma=last_sigma,
        )
        if cfg is not None and cfg.enabled:
            return cfg.resolved_schedule.to_wire_dict()
        return None

    def _resolve_step_ref_select_options(
        self,
        *,
        refs: Sequence[torch.Tensor],
        ref_keep_masks: Sequence[Any] | None = None,
        ref_pixels: Sequence[Any] | None = None,
        condition_keep_plan: ConditionKeepPlan | None = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        ref_patch_size: int = 1,
        is_video: bool = False,
        temporal_grid: tuple[int, int | None] | None = None,
    ) -> tuple[list[dict[str, Any] | None] | None, dict[str, Any] | None]:
        """Resolve validated ``(step_ref_keep_masks, cond_select_schedule)`` for step-reference models."""
        if isinstance(ref_patch_size, bool) or not isinstance(ref_patch_size, int) or ref_patch_size < 1:
            raise ValueError(f"ref_patch_size must be a positive int, got {ref_patch_size!r}")
        ps = int(ref_patch_size)

        def _ref_token_grid(ref_t: torch.Tensor) -> tuple[int, int, int]:
            rt = int(ref_t.shape[-3]) if ref_t.ndim == 5 else 1
            rh = max(1, (int(ref_t.shape[-2]) + ps - 1) // ps)
            rw = max(1, (int(ref_t.shape[-1]) + ps - 1) // ps)
            return (rt, rh, rw)

        eff_plan = condition_keep_plan if condition_keep_plan is not None else self._active_condition_keep_plan
        eff_masks = ref_keep_masks if ref_keep_masks is not None else self._active_ref_keep_masks
        if ref_pixels is not None:
            eff_pixels = ref_pixels
        else:
            tl_pixels = getattr(self._thread_local_ref_pixels, "pixels", _SCOPE_UNSET)
            eff_pixels = self._active_ref_pixels if tl_pixels is _SCOPE_UNSET else tl_pixels
        cfg, is_auto = self._resolve_effective_condition_select(condition_select)
        num_refs = len(refs)

        if num_refs == 0:
            if (eff_masks is not None and len(eff_masks) > 0) or (
                eff_plan is not None and len(eff_plan.entries) > 0
            ):
                raise ValueError("step_ref_keep_masks cannot be configured when no reference latents are provided")
            return None, None

        if eff_plan is not None and eff_plan.entries:
            wire_slots = eff_plan.step_ref_keep_masks_wire(num_refs=num_refs)
            for idx, (ref, slot) in enumerate(zip(refs, wire_slots, strict=True)):
                if slot is None:
                    continue
                rt, rh, rw = _ref_token_grid(ref)
                expected_tok = rt * rh * rw
                if int(slot["orig_tokens"]) != expected_tok:
                    raise ValueError(
                        f"step_ref_keep_masks[{idx}].orig_tokens ({slot['orig_tokens']}) != "
                        f"ref_latents[{idx}] spatial token count ({expected_tok})"
                    )
            return wire_slots, eff_plan.schedule.to_wire_dict()

        if eff_masks is not None:
            if len(eff_masks) != num_refs:
                raise ValueError(
                    f"ref_keep_masks length ({len(eff_masks)}) must match ref_latents count ({num_refs})"
                )
            wire_slots_out: list[dict[str, Any] | None] = []
            any_active = False
            for idx, (ref, item) in enumerate(zip(refs, eff_masks, strict=True)):
                if item is None:
                    wire_slots_out.append(None)
                    continue
                any_active = True
                rt, rh, rw = _ref_token_grid(ref)
                expected_tok = rt * rh * rw
                if expected_tok > MAX_STEP_REF_MASK_TOKENS:
                    raise ValueError(
                        f"ref_latents[{idx}] token count ({expected_tok}) exceeds MAX_STEP_REF_MASK_TOKENS "
                        f"({MAX_STEP_REF_MASK_TOKENS})"
                    )
                if isinstance(item, CondKeepEntry):
                    if item.orig_tokens != expected_tok:
                        raise ValueError(
                            f"ref_keep_masks[{idx}] orig_tokens ({item.orig_tokens}) != {expected_tok}"
                        )
                    wire_slots_out.append(item.to_step_ref_wire_dict())
                elif isinstance(item, Mapping):
                    allowed = frozenset({"orig_tokens", "keep_mask_b64"})
                    if set(item.keys()) != allowed:
                        raise ValueError(
                            f"ref_keep_masks[{idx}] mapping must have exact keys 'orig_tokens' and 'keep_mask_b64'"
                        )
                    ot = item["orig_tokens"]
                    if isinstance(ot, bool) or not isinstance(ot, int) or ot != expected_tok:
                        raise ValueError(
                            f"ref_keep_masks[{idx}].orig_tokens ({ot!r}) != expected {expected_tok}"
                        )
                    b64 = item["keep_mask_b64"]
                    _ = unpack_keep_mask_b64(b64, expected_tok, max_tokens=MAX_STEP_REF_MASK_TOKENS)
                    wire_slots_out.append({"orig_tokens": expected_tok, "keep_mask_b64": str(b64)})
                elif isinstance(item, str):
                    _ = unpack_keep_mask_b64(item, expected_tok, max_tokens=MAX_STEP_REF_MASK_TOKENS)
                    wire_slots_out.append({"orig_tokens": expected_tok, "keep_mask_b64": item})
                else:
                    b64 = pack_keep_mask_b64(item, max_tokens=MAX_STEP_REF_MASK_TOKENS)
                    _ = unpack_keep_mask_b64(b64, expected_tok, max_tokens=MAX_STEP_REF_MASK_TOKENS)
                    wire_slots_out.append({"orig_tokens": expected_tok, "keep_mask_b64": b64})
            if not any_active:
                return None, None
            sched = self._active_cond_select_schedule_wire(condition_select=condition_select)
            if sched is None:
                sched = {"mode": "static", "dense_tail_steps": 0}
            return wire_slots_out, sched

        if cfg is not None and cfg.enabled:
            if eff_pixels is not None:
                if len(eff_pixels) != num_refs:
                    raise ValueError(
                        f"ref_pixels length ({len(eff_pixels)}) must match ref_latents count ({num_refs})"
                    )
                strong_refs = tuple(eff_pixels)
                px_fps = _step_ref_pixel_fingerprints(strong_refs) if cfg.custom_masks is None else None
                cache_key: tuple[Any, ...] | None = None
                if px_fps is not None:
                    ref_grids = tuple(_ref_token_grid(r) for r in refs)
                    cache_key = (
                        _cond_select_cfg_cache_key(cfg),
                        bool(is_auto),
                        ps,
                        ref_grids,
                        px_fps,
                        bool(is_video),
                        temporal_grid,
                    )
                    cached = self._step_ref_select_cache
                    if cached is not None and cached[0] == cache_key:
                        cached_wire, cached_sched = cached[1], cached[2]
                        if cached_wire is None:
                            return None, None
                        return (
                            [dict(m) if m is not None else None for m in cached_wire],
                            dict(cached_sched),
                        )
                else:
                    self._step_ref_select_cache = None

                tasks: list[dict[str, Any]] = []
                for idx, (ref, px) in enumerate(zip(refs, strong_refs, strict=True)):
                    if px is None:
                        continue
                    task_item: dict[str, Any] = {
                        "cond_index": idx,
                        "orig_grid": _ref_token_grid(ref),
                        "pixels": px,
                        "is_video": bool(is_video),
                    }
                    if temporal_grid is not None:
                        task_item["temporal_grid"] = temporal_grid
                    tasks.append(task_item)
                if not tasks:
                    self._step_ref_select_cache = None
                    return None, None
                plan = compute_condition_masks_parallel(tasks, config=cfg)
                guarded_plan = self._apply_auto_bind_plan_guards(plan, is_auto=is_auto)
                if guarded_plan is None:
                    if cache_key is not None:
                        self._step_ref_select_cache = (cache_key, None, None, strong_refs)  # type: ignore[assignment]
                    return None, None
                wire_masks = guarded_plan.step_ref_keep_masks_wire(num_refs=num_refs)
                sched_wire = guarded_plan.schedule.to_wire_dict()
                if cache_key is not None:
                    stored_wire = [dict(m) if m is not None else None for m in wire_masks]
                    stored_sched = dict(sched_wire)
                    self._step_ref_select_cache = (cache_key, stored_wire, stored_sched, strong_refs)
                    return (
                        [dict(m) if m is not None else None for m in stored_wire],
                        dict(stored_sched),
                    )
                return wire_masks, sched_wire
            if cfg.provider == "custom_mask" and cfg.custom_masks is not None:
                tasks = []
                for idx, ref in enumerate(refs):
                    task_item = {
                        "cond_index": idx,
                        "orig_grid": _ref_token_grid(ref),
                        "is_video": bool(is_video),
                    }
                    if temporal_grid is not None:
                        task_item["temporal_grid"] = temporal_grid
                    tasks.append(task_item)
                plan = compute_condition_masks_parallel(tasks, config=cfg)
                return plan.step_ref_keep_masks_wire(num_refs=num_refs), plan.schedule.to_wire_dict()

        return None, None

    def set_cache(
        self,
        block_cache: float | None = None,
        step_cache: float | None = None,
        step_cache_diff_beta: float | None = None,
    ) -> None:
        """Configure engine step-cache, block-cache, and step-cache diff-beta thresholds."""
        updates: dict[str, float] = {}
        if block_cache is not None:
            updates["block_cache"] = _validate_finite_nonneg(block_cache, "block_cache")
        if step_cache is not None:
            updates["step_cache"] = _validate_finite_nonneg(step_cache, "step_cache")
        if step_cache_diff_beta is not None:
            updates["step_cache_diff_beta"] = CacheConfig(
                step_cache_diff_beta=step_cache_diff_beta
            ).step_cache_diff_beta
        if updates:
            base_cfg = self._cache_config if isinstance(self._cache_config, CacheConfig) else CacheConfig()
            self._cache_config = dataclasses.replace(base_cfg, **updates)

    def set_sol(self, sol_config: SolConfig | str | None) -> None:
        """Configure sparse attention policy (``SolConfig``, profile string, or ``None``) for subsequent sessions."""
        if isinstance(sol_config, str):
            sol_config = SolConfig.from_profile(sol_config)
        elif sol_config is not None and not isinstance(sol_config, SolConfig):
            raise TypeError(f"sol_config must be a SolConfig, profile string, or None, got {type(sol_config).__name__}")
        self._sol_config = sol_config

    def set_attention_backend(self, backend: str) -> None:
        """Set attention backend dial ('auto', 'int8', 'i4xi8', 'int4', 'fp16')."""
        self._attention_backend = normalize_attention_backend(backend)

    def set_quality_enhance(self, enabled: bool) -> None:
        """Toggle quality enhancement mode (True forces full ratio 1.0)."""
        if not isinstance(enabled, bool):
            raise ValueError(f"quality_enhance must be bool, got {enabled!r}")
        self._quality_enhance = enabled

    def set_default_steps(self, n: int) -> None:
        """Override Tier-2 AutoSessionTracker fallback step budget."""
        val = _validate_positive_int(n, "default_steps")
        self._default_steps = val
        self._session_tracker.set_default_steps(val)

    def set_staged_schedule(self, schedule: StagedSchedule | None) -> None:
        """Bind or clear a Tier-1 StagedSchedule pushed by pipeline hooks."""
        self._staged_schedule = schedule
        self._reset_timestep_scale_tracking()
        if schedule is not None and schedule.sigmas is not None:
            self._sol_sigmas = [float(s) for s in schedule.sigmas]
        else:
            self._sol_sigmas = None
        if hasattr(self._session_tracker, "set_schedule"):
            self._session_tracker.set_schedule(schedule)
        elif hasattr(self._session_tracker, "stage_schedule"):
            self._session_tracker.stage_schedule(schedule)

    def set_hook_step_cursor(self, idx: int) -> None:
        """Update the external Tier-1 step cursor pushed by pipeline scheduler hooks."""
        self._session_tracker.set_step_cursor(idx)

    def set_sol_sigmas(self, sigmas: Sequence[float] | None) -> None:
        """Update active sigma schedule used for SolConfig window conversion."""
        self._sol_sigmas = [float(s) for s in sigmas] if sigmas is not None else None

    def set_peer_handoff(
        self,
        *,
        release_on_last_step: bool | None = None,
        peer_policy: str | None = None,
    ) -> tuple[bool | None, str | None]:
        """Configure dual-transformer peer handoff session options for subsequent sessions."""
        if release_on_last_step is not None and not isinstance(release_on_last_step, bool):
            raise ValueError(f"release_on_last_step must be bool or None, got {release_on_last_step!r}")
        if peer_policy is not None:
            if not isinstance(peer_policy, str) or peer_policy not in VALID_PEER_POLICIES:
                raise ValueError(
                    f"peer_policy must be one of {sorted(VALID_PEER_POLICIES)} or None, got {peer_policy!r}"
                )
        prev = (self._peer_release_on_last_step, self._peer_policy)
        self._peer_release_on_last_step = release_on_last_step
        self._peer_policy = peer_policy
        return prev

    @contextmanager
    def peer_handoff_context(
        self,
        *,
        release_on_last_step: bool | None = None,
        peer_policy: str | None = None,
    ) -> Iterator[QuantFuncBaseTransformer]:
        """Temporarily apply peer handoff session options and restore previous values on exit."""
        prev_rel, prev_pol = self._peer_release_on_last_step, self._peer_policy
        new_rel = prev_rel if release_on_last_step is None else release_on_last_step
        new_pol = prev_pol if peer_policy is None else peer_policy
        self.set_peer_handoff(release_on_last_step=new_rel, peer_policy=new_pol)
        try:
            yield self
        finally:
            self._peer_release_on_last_step = prev_rel
            self._peer_policy = prev_pol

    def set_bound_scheduler(self, scheduler: Any | None) -> None:
        """Bind or clear a live scheduler via weakref for real-time stochastic guard checks."""
        tracker = getattr(self, "_session_tracker", None)
        if tracker is not None and callable(getattr(tracker, "set_bound_scheduler", None)):
            tracker.set_bound_scheduler(scheduler)
            self._bound_scheduler_ref = None
        else:
            self._bound_scheduler_ref = _make_scheduler_ref(scheduler)

    @property
    def bound_scheduler(self) -> Any | None:
        tracker = getattr(self, "_session_tracker", None)
        if tracker is not None and callable(getattr(tracker, "set_bound_scheduler", None)):
            return getattr(tracker, "bound_scheduler", None)
        ref = getattr(self, "_bound_scheduler_ref", None)
        return ref() if ref is not None else None

    def live_stochastic_status(self) -> tuple[bool, str]:
        """Return ``(is_stochastic, reason)`` from live bound scheduler or staged schedule."""
        tracker = getattr(self, "_session_tracker", None)
        if tracker is not None and callable(getattr(tracker, "live_stochastic_status", None)):
            return tracker.live_stochastic_status()
        ref = getattr(self, "_bound_scheduler_ref", None)
        sched = ref() if ref is not None else None
        if sched is not None:
            return is_stochastic_scheduler(sched)
        staged = getattr(self, "_staged_schedule", None)
        if staged is not None:
            return (
                bool(getattr(staged, "is_stochastic_sampler", False)),
                str(getattr(staged, "stochastic_reason", "")),
            )
        return (False, "")

    def _supports_x0_space_cat(self) -> bool:
        """Query native runtime policy for ``supports_x0_space_cat`` (fail-closed ``False``)."""
        lib_ref = getattr(self, "_lib", None) or getattr(getattr(self, "_handle", None), "lib", None)
        eng_cfg = getattr(self, "_engine_config", None)
        raw_arch = (
            (getattr(eng_cfg, "model_arch", "") if eng_cfg is not None else "")
            or getattr(self, "model_arch", "")
            or getattr(self, "engine_arch", "")
        )
        arch_str = str(raw_arch or "").strip().lower()
        if lib_ref is None or not arch_str:
            return False
        try:
            pol = query_model_runtime_policy(lib_ref, arch_str, sm_arch=0)
        except Exception as exc:  # noqa: BLE001 - fail-closed on incompatible/legacy native libs
            logger.debug("query_model_runtime_policy failed for arch=%r: %s", arch_str, exc)
            return False
        if not isinstance(pol, Mapping):
            return False
        return pol.get("supports_x0_space_cat") is True

    def _maybe_log_stochastic_guard(self, reason: str, supports_x0_cat: bool) -> None:
        key = (reason, bool(supports_x0_cat))
        if getattr(self, "_last_stochastic_guard_log_key", None) == key:
            return
        self._last_stochastic_guard_log_key = key
        if supports_x0_cat:
            logger.info(
                "Stochastic scheduler detected (%s): disabling step/block cache; "
                "keeping %s enabled (supports_x0_space_cat=True).",
                reason,
                WIRE_QUALITY_RATIO_KEY,
            )
        else:
            logger.info(
                "Stochastic scheduler detected (%s): disabling step/block cache "
                "and forcing %s=1.0 (supports_x0_space_cat=False).",
                reason,
                WIRE_QUALITY_RATIO_KEY,
            )

    def _effective_quality_ratio(
        self,
        has_refs: bool = False,
        batch: int = 1,
        single_cond_group: bool = True,
    ) -> float:
        """Compute model-appropriate quality ratio for session options."""
        if self._quality_enhance or has_refs or batch != 1 or not single_cond_group:
            return 1.0
        eval_ctx = getattr(_STOCHASTIC_EVAL_TLS, "ctx", None)
        if eval_ctx is not None and eval_ctx[0] is self:
            _, is_stoch, reason, get_supports_x0 = eval_ctx
        else:
            is_stoch, reason = self.live_stochastic_status()
            get_supports_x0 = self._supports_x0_space_cat
        if is_stoch:
            supports_x0 = get_supports_x0()
            self._maybe_log_stochastic_guard(reason, supports_x0)
            if not supports_x0:
                return 1.0
        else:
            self._last_stochastic_guard_log_key = None
        if self._preset is not None and self._preset.default_quality_ratio is not None:
            return float(self._preset.default_quality_ratio)
        return float(DEFAULT_QUALITY_RATIO)

    def _resolve_sol_total_steps(
        self,
        *,
        total_steps: int | None = None,
        eff_sigmas: Sequence[float] | None = None,
    ) -> int | None:
        if total_steps is not None:
            return total_steps
        if self._staged_schedule is not None:
            return int(self._staged_schedule.num_steps)
        if eff_sigmas is not None and len(eff_sigmas) > 0:
            derived = len(eff_sigmas) - 1 if float(eff_sigmas[-1]) == 0.0 else len(eff_sigmas)
            if derived > 0:
                return derived
        if self._default_steps != DEFAULT_AUTO_SESSION_MAX_STEPS:
            return int(self._default_steps)
        return None

    # Refine policy methods (_snapshot_refine_options, _snapshot_refine_state, _merge_refine_options,
    # set_refine_options, _resolve_refine_total_steps, _resolve_refine_session_options) live in RefinePolicyMixin.

    def set_parallel_rank_pin(self, rank: int | None) -> int | None:
        """Pin sessions to a single multi-GPU rank (>= 0), or clear with ``None`` / ``-1``."""
        if rank is None:
            prev = self._parallel_rank_pin
            self._parallel_rank_pin = None
            return prev
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < -1:
            raise ValueError(f"parallel_rank_pin must be int >= -1 or None, got {rank!r}")
        prev = getattr(self, "_parallel_rank_pin", None)
        self._parallel_rank_pin = None if rank < 0 else int(rank)
        return prev

    def _has_ref_only_lora(self) -> bool:
        """Return True if any bound LoRA targets reference tokens only (ref_only/ref_visual_only/ref_audio_only)."""
        ref_scopes = ("ref_only", "ref_visual_only", "ref_audio_only")
        mgr = getattr(self, "_lora_manager", None)
        if mgr is not None:
            for sc in getattr(mgr, "resolved_lora_scopes", ()) or ():
                if isinstance(sc, str) and sc.strip().lower() in ref_scopes:
                    return True
        for entry in getattr(self, "active_loras", ()) or ():
            sc = entry.get("scope") if isinstance(entry, Mapping) else getattr(entry, "scope", None)
            if isinstance(sc, str) and sc.strip().lower() in ref_scopes:
                return True
        return False

    def _build_base_session_options(
        self,
        *,
        has_refs: bool = False,
        batch: int = 1,
        single_cond_group: bool = True,
        sigmas: Sequence[float] | None = None,
        total_steps: int | None = None,
    ) -> dict[str, Any]:
        is_stoch, stoch_reason = self.live_stochastic_status()
        supports_x0: bool | None = None

        def _get_supports_x0() -> bool:
            nonlocal supports_x0
            if supports_x0 is None:
                supports_x0 = self._supports_x0_space_cat()
            return supports_x0

        prev_eval = getattr(_STOCHASTIC_EVAL_TLS, "ctx", None)
        _STOCHASTIC_EVAL_TLS.ctx = (self, is_stoch, stoch_reason, _get_supports_x0)
        try:
            qr = float(
                self._effective_quality_ratio(
                    has_refs=has_refs,
                    batch=batch,
                    single_cond_group=single_cond_group,
                )
            )
        finally:
            _STOCHASTIC_EVAL_TLS.ctx = prev_eval
        opts: dict[str, Any] = {
            "attention_backend": self._attention_backend,
            WIRE_QUALITY_RATIO_KEY: qr,
        }
        if is_stoch:
            if self._cache_config.step_cache > 0.0 or self._cache_config.block_cache > 0.0:
                self._maybe_log_stochastic_guard(stoch_reason, _get_supports_x0())
        else:
            if self._cache_config.step_cache > 0.0:
                opts["step_cache_thresh"] = float(self._cache_config.step_cache)
                if getattr(self._cache_config, "step_cache_diff_beta", 0.0) > 0.0:
                    opts["step_cache_diff_beta"] = float(self._cache_config.step_cache_diff_beta)
            if self._cache_config.block_cache > 0.0:
                opts["block_cache_thresh"] = float(self._cache_config.block_cache)
        if self._sol_config is not None and self._sol_config.enabled:
            eff_sigmas = sigmas
            if eff_sigmas is None:
                eff_sigmas = self._sol_sigmas
            if eff_sigmas is None and self._staged_schedule is not None:
                eff_sigmas = self._staged_schedule.sigmas
            eff_total_steps = self._resolve_sol_total_steps(
                total_steps=total_steps,
                eff_sigmas=eff_sigmas,
            )
            sparse = self._sol_config.to_native(sigmas=eff_sigmas, total_steps=eff_total_steps)
            if sparse is not None:
                opts["sparse"] = sparse
        if getattr(self, "_peer_release_on_last_step", None) is not None:
            opts["release_on_last_step"] = bool(self._peer_release_on_last_step)
        if getattr(self, "_peer_policy", None) is not None:
            opts["peer_policy"] = str(self._peer_policy)
        rank_pin = getattr(self, "_parallel_rank_pin", None)
        if rank_pin is not None:
            opts["parallel_rank_pin"] = int(rank_pin)
        refine_opts = self._resolve_refine_session_options(total_steps=total_steps)
        if refine_opts:
            opts.update(refine_opts)
        lib_ref = getattr(self, "_lib", None) or getattr(getattr(self, "_handle", None), "lib", None)
        eff_ver = resolve_effective_engine_version(lib_ref) if lib_ref is not None else None
        is_pre_v030 = (eff_ver is None and lib_ref is not None) or (
            eff_ver is not None and eff_ver < (0, 0, 30)
        )
        if (has_refs or self._has_ref_only_lora()) and not is_pre_v030:
            opts["allow_empty_ref_step"] = True
        p2x_val = getattr(self, "_prefix_2x", None)
        if p2x_val is not None and not (is_pre_v030 and str(p2x_val) == "auto"):
            opts["prefix_2x"] = str(p2x_val)
        cgm_val = getattr(self, "_cuda_graph_mode", None)
        if cgm_val is not None and not (is_pre_v030 and str(cgm_val) == "auto"):
            opts["cuda_graph_mode"] = str(cgm_val)
        return opts

    def _validate_cond_select_wire_options(self, opts: Mapping[str, Any] | None) -> None:
        """Validate L1 capability-parameterized condition-selection keys before opening/reusing a session."""
        if not opts or not any(
            k in opts for k in ("text_keep_plan", "step_ref_keep_masks", "cond_select_schedule")
        ):
            return
        from quantfunc.core.session_schema import (
            CondSelectSchemaCaps,
            validate_cond_select_session_schema,
        )

        validate_cond_select_session_schema(
            opts,
            caps=CondSelectSchemaCaps(
                supports_text_keep_plan=bool(getattr(self, "_supports_condition_select", True)),
                supports_step_ref_keep_masks=bool(getattr(self, "_supports_condition_select", True)),
                supports_cond_select_schedule=bool(getattr(self, "_supports_condition_select", True)),
            ),
        )

    # ── Session & VRAM lifecycle ────────────────────────────────────────────

    def sampling_session(
        self,
        *,
        width: int,
        height: int,
        num_steps: int,
        max_context_dims: tuple[int, int, int] = (0, 0, 0),
        cond_dtype: torch.dtype | int | None = None,
        options: Mapping[str, Any] | None = None,
        sigmas: Sequence[float] | None = None,
        do_cfg: bool = False,
        has_refs: bool = False,
        batch: int = 1,
    ) -> SamplingSession:
        """Create an explicit Tier-3 SamplingSession context manager."""
        qf_cond_dtype = (
            _torch_dtype_to_qf(self.dtype)
            if cond_dtype is None
            else (
                _torch_dtype_to_qf(cond_dtype)
                if isinstance(cond_dtype, torch.dtype)
                else int(cond_dtype)
            )
        )
        merged_opts = self._build_base_session_options(
            has_refs=has_refs,
            batch=batch,
            single_cond_group=not do_cfg and batch == 1,
            sigmas=sigmas,
            total_steps=int(num_steps),
        )
        if options:
            merged_opts.update(dict(options))
        self._validate_cond_select_wire_options(merged_opts)
        return SamplingSession(
            handle=self._handle,
            tracker=self._session_tracker,
            width=int(width),
            height=int(height),
            num_steps=int(num_steps),
            max_context_dims=tuple(int(d) for d in max_context_dims),
            cond_dtype=qf_cond_dtype,
            options=merged_opts,
            sigmas=sigmas,
            do_cfg=do_cfg,
            on_session_end=_make_weak_method_callback(self._clear_session_bind_caches),
        )

    def end_session_if_open(self) -> tuple[bool, bool]:
        """Close any active engine session and clear scratch buffers."""
        return self._end_session_if_open()

    def reset_request_state(self) -> None:
        """Clear per-request transient session/schedule/scratch state without unloading weights or LoRAs."""
        lock = getattr(self, "_instance_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            if not self._closed:
                self._end_session_if_open()
            else:
                self._release_scratch()
                self._reset_timestep_scale_tracking()
            self.set_staged_schedule(None)
            self._last_stochastic_guard_log_key = None
            self._sol_sigmas = None
            self._active_cache_context = None
            self._active_condition_keep_plan = None
            self._active_ref_keep_masks = None
            self._active_ref_pixels = None
            self._refs_speedup_stage_hint = None
            self._step_ref_select_cache = None
            self._release_scratch()

    def _reset_timestep_scale_tracking(self) -> None:
        self._session_saw_scaled_timestep = False
        self._scaled_timestep_session_ref = None
        self._pending_scaled_timestep_for_open = False

    def _end_session_if_open(self, *, preserve_cursor: bool = False) -> tuple[bool, bool]:
        lock = getattr(self, "_instance_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            self._release_scratch()
            self._clear_session_bind_caches()
            self._reset_timestep_scale_tracking()
            if self._session_tracker is not None and hasattr(self._session_tracker, "end_session_if_open"):
                if preserve_cursor:
                    return self._session_tracker.end_session_if_open(preserve_cursor=True)
                return self._session_tracker.end_session_if_open()
            if self._handle is not None:
                return self._handle.end_session_if_open()
            return (False, True)

    # unload_vram(nonblocking=...) and non-blocking __del__ live in LockingMixin.

    def resident_vram_bytes(self) -> int:
        """Query current engine resident VRAM bytes."""
        if self._handle is None:
            return 0
        return int(self._handle.resident_vram_bytes())

    def estimate_vram(self) -> ColdNeed:
        """Run header-only VRAM estimation via qf_xfm_estimate_vram."""
        if self._lib is None or not self._weights_path:
            raise RuntimeError("estimate_vram requires a loaded native library and weights_path")
        live_auth = self._resolve_live_auth()
        params = make_create_params(
            weights_path=self._weights_path,
            device_id=self._device_id,
            config_json=self._build_create_dict(auth_config=live_auth),
        )
        sync_native_auth_config(self._lib, live_auth, device_id=self._device_id)
        return estimate_vram(self._lib, params)

    def _clear_pre_unload_transient_state(self) -> None:
        self._active_condition_keep_plan = None
        self._active_ref_keep_masks = None
        self._active_ref_pixels = None
        self._refs_speedup_stage_hint = None
        self._step_ref_select_cache = None
        self._release_scratch()
        clear_sub = getattr(self, "_clear_subclass_vram_caches", None)
        if callable(clear_sub):
            clear_sub()

    def close(self) -> None:
        """Close any active session, free scratch buffers, and destroy the engine handle."""
        cond = getattr(self, "_session_cond", None)
        slot_owned = False
        if cond is not None and getattr(self, "_active_session_owner_tid", None) != threading.get_ident():
            self._acquire_session_slot()
            slot_owned = True
        lock = getattr(self, "_instance_lock", None)
        try:
            with lock if lock is not None else contextlib.nullcontext():
                if self._closed:
                    return
                self._clear_pre_unload_transient_state()
                end_err: BaseException | None = None
                try:
                    self._end_session_if_open()
                except BaseException as exc:  # noqa: BLE001
                    end_err = exc
                finally:
                    if self._handle is not None:
                        try:
                            self._handle.destroy()
                        except BaseException as destroy_exc:
                            if end_err is None:
                                raise
                            raise end_err from destroy_exc
                    self._closed = True
                if end_err is not None:
                    raise end_err
        finally:
            if slot_owned:
                self._release_session_slot()

    # ── Shared internal helpers for L2 subclasses ───────────────────────────

    def _ensure_scratch(
        self,
        key: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        buf = self._scratch.get(key)
        target_shape = tuple(int(d) for d in shape)
        if buf is None or tuple(buf.shape) != target_shape or buf.dtype != dtype or buf.device != device:
            buf = torch.empty(target_shape, dtype=dtype, device=device)
            self._scratch[key] = buf
        return buf

    def _release_scratch(self) -> None:
        self._scratch.clear()
        self._session_ctx_keepalive.clear()

    def _resolve_producer_stream(self, tensor: torch.Tensor) -> int:
        if self._producer_stream_mode == "torch_current" and tensor.is_cuda:
            raw = int(torch.cuda.current_stream(tensor.device).cuda_stream)
            return raw if raw != 0 else _CUDA_STREAM_LEGACY
        return 0

    def _producer_stream_ptr(self, tensor: torch.Tensor) -> int:
        return self._resolve_producer_stream(tensor)

    def _spatial_scale(self) -> int:
        if self._preset is not None:
            sc = getattr(self._preset, "spatial_compression", None)
            if sc is not None and int(sc) > 0:
                return int(sc)
            vsf = getattr(self._preset, "vae_scale_factors", None)
            if vsf:
                return int(vsf[-1])
        vsf_cfg = self.config.get("vae_scale_factors")
        if vsf_cfg:
            return int(vsf_cfg[-1])
        sc_cfg = self.config.get("spatial_compression")
        if sc_cfg is not None and int(sc_cfg) > 0:
            return int(sc_cfg)
        raise ValueError(
            f"{type(self).__name__}: missing spatial_compression / vae_scale_factors in preset and config"
        )

    def _temporal_scale(self) -> int:
        if self._preset is not None:
            tc = getattr(self._preset, "temporal_compression", None)
            if tc is not None and int(tc) > 0:
                return int(tc)
            vsf = getattr(self._preset, "vae_scale_factors", None)
            if vsf and len(vsf) >= 3:
                return int(vsf[0])
        vsf_cfg = self.config.get("vae_scale_factors")
        if vsf_cfg and len(vsf_cfg) >= 3:
            return int(vsf_cfg[0])
        tc_cfg = self.config.get("temporal_compression")
        if tc_cfg is not None and int(tc_cfg) > 0:
            return int(tc_cfg)
        raise ValueError(
            f"{type(self).__name__}: missing temporal_compression / vae_scale_factors in preset and config"
        )

    def _timestep_scale_multiplier(self) -> float:
        raw = self.config.get("timestep_scale_multiplier")
        if raw is None:
            return float(DEFAULT_TIMESTEP_SCALE)
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"timestep_scale_multiplier must be positive and finite, got {raw!r}")
        return val

    def _normalize_scalar_sigma(
        self,
        value: float,
        *,
        timestep_is_normalized: bool | None = None,
    ) -> float:
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"Non-finite or negative sigma/timestep value: {value!r}")
        if timestep_is_normalized is True:
            return fval
        cur_sess = getattr(self._handle, "current_session", None)
        if self._scaled_timestep_session_ref is not None and cur_sess is not self._scaled_timestep_session_ref:
            self._reset_timestep_scale_tracking()
        scale = self._timestep_scale_multiplier()
        sched_scale = self._staged_schedule.timestep_scale if self._staged_schedule is not None else None
        eff_scale = sched_scale if (sched_scale is not None and sched_scale > 1.0) else scale
        if timestep_is_normalized is False:
            self._session_saw_scaled_timestep = True
            self._pending_scaled_timestep_for_open = True
            if cur_sess is not None:
                self._scaled_timestep_session_ref = cur_sess
            return fval / scale
        if fval > 1.0:
            self._session_saw_scaled_timestep = True
            self._pending_scaled_timestep_for_open = True
            if cur_sess is not None:
                self._scaled_timestep_session_ref = cur_sess
            return fval / eff_scale
        if fval > 0.0 and ((sched_scale is not None and sched_scale > 1.0) or self._session_saw_scaled_timestep):
            return fval / eff_scale
        return fval

    def _extract_batch_sigmas(
        self,
        timestep: Any,
        batch: int,
        *,
        timestep_is_normalized: bool | None = None,
    ) -> list[float]:
        def _norm(val: float) -> float:
            if timestep_is_normalized is None:
                return self._normalize_scalar_sigma(val)
            return self._normalize_scalar_sigma(val, timestep_is_normalized=timestep_is_normalized)

        if torch.is_tensor(timestep):
            flat = timestep.detach().float().reshape(-1)
            if flat.numel() == 0:
                raise ValueError("timestep tensor must be non-empty")
            vals = flat.cpu().tolist()
            if len(vals) == 1:
                v = _norm(float(vals[0]))
                return [v] * batch
            if len(vals) >= batch:
                return [_norm(float(vals[i])) for i in range(batch)]
            raise ValueError(f"timestep length {len(vals)} does not match batch size {batch}")
        v = _norm(float(timestep))
        return [v] * batch

    def _context_fingerprint(
        self,
        ctx_item: torch.Tensor | Sequence[torch.Tensor | None],
        batch_idx: int,
    ) -> Any:
        """Build a stable conditioning-group identity token for CtxKeyAssigner with 0-sync fast path.

        Contract:
        - When ``cache_context(name)`` is active, returns ``(name, batch_idx)``.
        - Normal path (up to 16 distinct caller tensor ``data_ptr()`` values per session):
          retains references in ``_session_ctx_keepalive`` (cleared on session end / scratch release)
          to prevent allocator address reuse (ABA) and fingerprints via
          ``(data_ptr, _version, shape, stride, dtype, device)`` with zero GPU->CPU ``.item()`` syncs.
          Standard PyTorch in-place ops (``mul_``, ``copy_``, ``zero_``, etc.) automatically bump
          ``_version`` and rotate the key; mutations bypassing ``_version`` (such as
          ``tensor.data.copy_()``) must use an explicit ``cache_context(...)``.
          Inference tensors created under ``torch.inference_mode()`` have no ``_version`` counter
          (accessing ``t._version`` raises ``RuntimeError``) and map to ``-1`` via
          ``t.is_inference()`` (0-sync C++ ``TensorImpl`` flag check). They cannot be mutated
          in-place outside ``inference_mode``; any in-place mutation inside ``inference_mode``
          bypasses ``_version`` and must use an explicit ``cache_context(...)`` (consistent with
          the ``tensor.data.copy_()`` contract).
        - Overflow fallback (>16 distinct ``data_ptr()`` in a single session): never evicts existing
          keepalive entries (preventing ABA collisions) and falls back for the overflow call to a
          lightweight 3-scalar content fingerprint ``(flat[0], flat[mid], flat[-1])``.
        """
        if self._active_cache_context is not None:
            return (self._active_cache_context, batch_idx)

        raw_tensors: tuple[torch.Tensor, ...]
        if torch.is_tensor(ctx_item):
            raw_tensors = (ctx_item,)
        else:
            raw_tensors = tuple(t for t in ctx_item if t is not None)

        new_ptrs: dict[int, torch.Tensor] = {}
        for t in raw_tensors:
            ptr = int(t.data_ptr())
            if ptr not in self._session_ctx_keepalive and ptr not in new_ptrs:
                new_ptrs[ptr] = t

        if len(self._session_ctx_keepalive) + len(new_ptrs) <= _MAX_SESSION_CTX_KEEPALIVE:
            if new_ptrs:
                self._session_ctx_keepalive.update(new_ptrs)
            return (
                "ptr",
                tuple(
                    (
                        int(t.data_ptr()),
                        -1 if t.is_inference() else int(getattr(t, "_version", 0)),
                        tuple(t.shape),
                        tuple(t.stride()),
                        t.dtype,
                        t.device,
                    )
                    for t in raw_tensors
                ),
                batch_idx,
            )

        val_sig: list[tuple[Any, ...]] = []
        for t in raw_tensors:
            flat = t.detach().reshape(-1)
            n = flat.numel()
            if n == 0:
                sample = (0.0, 0.0, 0.0)
            else:
                mid = n // 2
                sample = (
                    float(flat[0].item()),
                    float(flat[mid].item()),
                    float(flat[-1].item()),
                )
            val_sig.append((tuple(t.shape), t.dtype, sample))
        return ("val", tuple(val_sig), batch_idx)

    def _max_context_dims_for(self, ctx_item: torch.Tensor) -> tuple[int, int, int]:
        seq = max(int(ctx_item.shape[1]), int(DEFAULT_MAX_CONTEXT_SEQ))
        return (1, seq, int(ctx_item.shape[2]))

    def _pack_cfg_parallel_b2(
        self,
        *,
        c0: torch.Tensor,
        c1: torch.Tensor,
        sig0_id: Any,
        sig1_id: Any,
        sigma: float,
        opts: dict[str, Any],
        geometry_key: Any,
        bias0: tuple[list[float], bytes] | None = None,
        bias1: tuple[list[float], bytes] | None = None,
        extra_biases: Mapping[int, tuple[list[float], bytes]] | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int, int], Any, Callable[[], None]] | None:
        """Pack B=2 CFG contexts ([2, S, D] equal or [1, S0+S1, D] varlen) & register cfg_context_pairs.

        Returns ``(packed_ctx, max_context_dims, pair_sig, after_begin_sync)`` or ``None`` if the caller
        must fall back to serial ``B=1x2`` execution (legacy <0.0.30 engine or explicit session mismatch).
        """
        if not self._engine_supports_cfg_context_pairs():
            return None

        seq0 = int(c0.shape[1])
        seq1 = int(c1.shape[1])
        ctx_dim = int(c0.shape[2])
        required_seq = seq0 if seq0 == seq1 else seq0 + seq1

        b0_sig = bias0[1] if bias0 is not None else None
        b1_sig = bias1[1] if bias1 is not None else None
        eff_sig0 = (sig0_id, b0_sig) if b0_sig is not None else sig0_id
        eff_sig1 = (sig1_id, b1_sig) if b1_sig is not None else sig1_id
        pair_sig: Any = ("b2_cfg", eff_sig0, eff_sig1, seq0, seq1)

        tracker = self._session_tracker
        assigner = getattr(tracker, "_ctx_assigner", None)
        explicit_sess = getattr(tracker, "_explicit_session", None)
        if explicit_sess is not None:
            exp_mcd = explicit_sess.max_context_dims
            if exp_mcd is not None and any(int(d) > 0 for d in exp_mcd) and int(exp_mcd[1]) < required_seq:
                return None
            exp_open = bool(getattr(tracker, "_session_open", False)) and (
                getattr(self._handle, "current_session", None) is not None
            )
            if exp_open:
                exp_opts = explicit_sess.options or {}
                if "cfg_context_pairs" not in exp_opts:
                    if (
                        seq0 != seq1
                        or bias0 is not None
                        or bias1 is not None
                        or bool(extra_biases)
                        or getattr(self, "_ctx_biases_explicit", False)
                    ):
                        return None
                    legacy_pair_sig: Any = ("b2_cfg", sig0_id, sig1_id, seq0, seq1)
                    max_dims = (
                        (1, int(exp_mcd[1]), int(exp_mcd[2]))
                        if (exp_mcd is not None and any(int(d) > 0 for d in exp_mcd))
                        else (1, max(int(DEFAULT_MAX_CONTEXT_SEQ), required_seq), ctx_dim)
                    )
                    packed_ctx = torch.cat([c0, c1], dim=0 if seq0 == seq1 else 1).contiguous()
                    return (packed_ctx, max_dims, legacy_pair_sig, lambda: None)
                raw_exp_pairs = exp_opts.get("cfg_context_pairs")
                existing_map = assigner.snapshot() if assigner is not None else {}
                cand_pk = existing_map.get(pair_sig)
                cand_b0 = existing_map.get(("branch", eff_sig0))
                cand_b1 = existing_map.get(("branch", eff_sig1))
                matched_pair = (
                    isinstance(raw_exp_pairs, Sequence)
                    and not isinstance(raw_exp_pairs, str | bytes)
                    and cand_pk is not None
                    and cand_b0 is not None
                    and cand_b1 is not None
                    and any(
                        isinstance(e, Mapping)
                        and int(e.get("pair_key", -1)) == int(cand_pk)
                        and int(e.get("seq0", -1)) == seq0
                        and int(e.get("seq1", -1)) == seq1
                        and int(e.get("key_b0", -1)) == int(cand_b0)
                        and int(e.get("key_b1", -1)) == int(cand_b1)
                        for e in raw_exp_pairs
                    )
                )
                if not matched_pair:
                    return None
                if bias0 is not None or bias1 is not None or bool(extra_biases):
                    raw_exp_biases = exp_opts.get("context_attention_biases")
                    exp_bias_map: dict[int, list[float]] = {}
                    if isinstance(raw_exp_biases, Sequence) and not isinstance(raw_exp_biases, str | bytes):
                        for be in raw_exp_biases:
                            if isinstance(be, Mapping) and "cfg_context_key" in be and "bias" in be:
                                exp_bias_map[int(be["cfg_context_key"])] = [float(x) for x in be["bias"]]
                    if extra_biases and any(
                        exp_bias_map.get(int(k)) != [float(x) for x in v[0]] for k, v in extra_biases.items()
                    ):
                        return None
                    if bias0 is not None and exp_bias_map.get(int(cand_b0)) != [float(x) for x in bias0[0]]:
                        return None
                    if bias1 is not None and exp_bias_map.get(int(cand_b1)) != [float(x) for x in bias1[0]]:
                        return None
                max_dims = (
                    (1, int(exp_mcd[1]), int(exp_mcd[2]))
                    if (exp_mcd is not None and any(int(d) > 0 for d in exp_mcd))
                    else (1, max(int(DEFAULT_MAX_CONTEXT_SEQ), required_seq), ctx_dim)
                )
                packed_ctx = torch.cat([c0, c1], dim=0 if seq0 == seq1 else 1).contiguous()
                return (packed_ctx, max_dims, pair_sig, lambda: None)

        req_max_seq = max(int(DEFAULT_MAX_CONTEXT_SEQ), required_seq)
        sess_alive = bool(getattr(tracker, "_session_open", False)) and (
            getattr(self._handle, "current_session", None) is not None
        )
        cur_sigma = float(sigma)
        last_sigma = getattr(tracker, "_last_sigma", None)
        bound_seq = int(getattr(tracker, "_bound_max_ctx_seq", 0) or 0)
        sigma_upjump = last_sigma is not None and cur_sigma > float(last_sigma) + _SIGMA_EPS_BASE
        steps_exhausted = (
            last_sigma is not None
            and abs(cur_sigma - float(last_sigma)) > _SIGMA_EPS_BASE
            and int(getattr(tracker, "_step_index", -1)) + 1 >= int(getattr(tracker, "_bound_total_steps", 0))
        )
        schedule = getattr(tracker, "staged_schedule", getattr(self, "_staged_schedule", None))
        will_reopen = explicit_sess is None and (
            (not sess_alive)
            or (geometry_key != getattr(tracker, "_bound_geom_key", None))
            or (req_max_seq > bound_seq)
            or (schedule is None and (sigma_upjump or steps_exhausted))
            or (
                schedule is not None
                and int(schedule.num_steps) > int(getattr(tracker, "_bound_total_steps", 0))
            )
        )

        if explicit_sess is not None:
            exp_mcd = explicit_sess.max_context_dims
            if exp_mcd is not None and any(int(d) > 0 for d in exp_mcd):
                max_ctx_dims = (1, int(exp_mcd[1]), int(exp_mcd[2]))
            else:
                max_ctx_dims = (1, req_max_seq, ctx_dim)
        elif (not will_reopen) and getattr(tracker, "_session_open", False):
            max_ctx_dims = (1, max(req_max_seq, bound_seq), ctx_dim)
        else:
            max_ctx_dims = (1, req_max_seq, ctx_dim)

        # Build & validate next state atomically before closing the active session or mutating caches.
        assigner_snap: dict[Any, int] = (
            {} if (will_reopen or assigner is None) else assigner.snapshot()
        )
        next_pairs: dict[int, dict[str, int]] = (
            {} if will_reopen else dict(self._active_cfg_context_pairs)
        )
        next_biases: dict[int, list[float]] = (
            {} if will_reopen else dict(self._active_cfg_biases)
        )

        def _alloc_key(sig_id: Any) -> int:
            existing = assigner_snap.get(sig_id)
            if existing is not None:
                return int(existing)
            assigned = len(assigner_snap) + 1
            assigner_snap[sig_id] = assigned
            return assigned

        pair_key = _alloc_key(pair_sig)
        key_b0 = _alloc_key(("branch", eff_sig0))
        key_b1 = _alloc_key(("branch", eff_sig1))

        pair_entry = {
            "pair_key": int(pair_key),
            "seq0": int(seq0),
            "seq1": int(seq1),
            "key_b0": int(key_b0),
            "key_b1": int(key_b1),
        }
        evicted_bias_keys: tuple[int, ...] = ()
        if pair_key not in next_pairs and len(next_pairs) >= MAX_CFG_CONTEXT_PAIRS:
            oldest_k = next(iter(next_pairs))
            evicted = next_pairs.pop(oldest_k, None)
            if evicted is not None:
                evicted_bias_keys = (int(evicted["key_b0"]), int(evicted["key_b1"]))
        next_pairs[pair_key] = pair_entry
        if evicted_bias_keys and not getattr(self, "_ctx_biases_explicit", False):
            live_bias_keys = {
                bk
                for entry in next_pairs.values()
                for bk in (int(entry["key_b0"]), int(entry["key_b1"]))
            }
            for orphan_k in evicted_bias_keys:
                if orphan_k not in live_bias_keys:
                    next_biases.pop(orphan_k, None)

        if extra_biases:
            for k, val in extra_biases.items():
                ik = int(k)
                if ik not in next_biases and len(next_biases) >= MAX_CONTEXT_BIAS_ENTRIES:
                    raise InvalidArgError(
                        f"Active context_attention_biases exceed {MAX_CONTEXT_BIAS_ENTRIES}"
                    )
                next_biases[ik] = list(val[0])
        for bk, bval in ((key_b0, bias0), (key_b1, bias1)):
            if bval is not None:
                if bk not in next_biases and len(next_biases) >= MAX_CONTEXT_BIAS_ENTRIES:
                    raise InvalidArgError(
                        f"Active context_attention_biases exceed {MAX_CONTEXT_BIAS_ENTRIES}"
                    )
                next_biases[bk] = list(bval[0])
            elif not getattr(self, "_ctx_biases_explicit", False):
                next_biases.pop(bk, None)

        def _collect_ptr_ids(node: Any, out_ptrs: set[int]) -> None:
            if isinstance(node, tuple):
                if len(node) >= 2 and node[0] == "ptr" and isinstance(node[1], tuple):
                    for rec in node[1]:
                        if isinstance(rec, tuple) and rec and isinstance(rec[0], int):
                            out_ptrs.add(rec[0])
                else:
                    for item in node:
                        _collect_ptr_ids(item, out_ptrs)

        if will_reopen:
            cur_ptrs: set[int] = set()
            _collect_ptr_ids((sig0_id, sig1_id), cur_ptrs)
            saved_keepalive: dict[int, torch.Tensor] = {
                k: v for k, v in self._session_ctx_keepalive.items() if k in cur_ptrs
            }
        else:
            saved_keepalive = dict(self._session_ctx_keepalive)

        packed_ctx = torch.cat([c0, c1], dim=0 if seq0 == seq1 else 1).contiguous()
        if will_reopen:
            self._end_session_if_open(preserve_cursor=True)
            if saved_keepalive:
                self._session_ctx_keepalive.update(saved_keepalive)
        if assigner is not None:
            assigner.restore(assigner_snap)
        self._active_cfg_context_pairs = next_pairs
        self._active_cfg_biases = next_biases

        opts["cfg_context_pairs"] = [dict(next_pairs[k]) for k in sorted(next_pairs)]
        if next_biases:
            opts["context_attention_biases"] = [
                {"cfg_context_key": k, "bias": list(next_biases[k])}
                for k in sorted(next_biases)
            ]

        saved_pairs = {k: dict(v) for k, v in next_pairs.items()}
        saved_biases = {k: list(v) for k, v in next_biases.items()}
        saved_assigner_snap = dict(assigner_snap)

        def _after_begin_sync() -> None:
            # Restore pairs/biases/assigner/keepalive wiped by AutoSessionTracker._reset_session_tracking() on cold/non-rotate opens.
            self._active_cfg_context_pairs = {k: dict(v) for k, v in saved_pairs.items()}
            self._active_cfg_biases = {k: list(v) for k, v in saved_biases.items()}
            if saved_keepalive:
                self._session_ctx_keepalive.update(saved_keepalive)
            cur_assigner = getattr(tracker, "_ctx_assigner", None)
            if cur_assigner is not None:
                cur_assigner.restore(dict(saved_assigner_snap))

        return (packed_ctx, max_ctx_dims, pair_sig, _after_begin_sync)

    def _can_attempt_cfg_parallel_b2(
        self,
        *,
        batch: int,
        sigmas: Sequence[float],
        sigma_eps: float = _SIGMA_EPS_BASE,
        allow_explicit_session: bool = True,
    ) -> bool:
        """Unified eligibility gate for B=2 CFG-parallel dispatch across transformer subclasses."""
        if batch != _CFG_B2_BATCH or len(sigmas) < _CFG_B2_BATCH:
            return False
        return bool(
            self.supports_cfg_parallel()
            and self._parallel_rank_pin is None
            and not getattr(self, "_ctx_biases_explicit", False)
            and (allow_explicit_session or self._session_tracker.explicit_session is None)
            and self._engine_supports_cfg_context_pairs()
            and abs(float(sigmas[0]) - float(sigmas[1])) <= sigma_eps
        )

    def _run_cfg_parallel_b2(
        self,
        *,
        c0: torch.Tensor,
        c1: torch.Tensor,
        sig0_id: Any,
        sig1_id: Any,
        sigma: float,
        opts: dict[str, Any],
        geometry_key: Any,
        width: int,
        height: int,
        producer_stream: int,
        prepare_and_run: Callable[[int, int, int, torch.Tensor], None],
        bias0: tuple[list[float], bytes] | None = None,
        bias1: tuple[list[float], bytes] | None = None,
        extra_biases: Mapping[int, tuple[list[float], bytes]] | None = None,
        allow_busy_retry: bool = True,
        use_ctx_identity_factory: bool = False,
        before_begin: Callable[[], None] | None = None,
        after_begin: Callable[[], None] | None = None,
    ) -> bool:
        """Pack, open/rotate session, and execute a B=2 CFG-parallel step inside ``_step_error_cleanup``."""
        with self._step_error_cleanup():
            pack_res = self._pack_cfg_parallel_b2(
                c0=c0,
                c1=c1,
                sig0_id=sig0_id,
                sig1_id=sig1_id,
                sigma=sigma,
                opts=opts,
                geometry_key=geometry_key,
                bias0=bias0,
                bias1=bias1,
                extra_biases=extra_biases,
            )
            if pack_res is None:
                return False
            packed_ctx, max_ctx_dims, pair_sig, after_b2_sync = pack_res

            def _combined_after() -> None:
                after_b2_sync()
                if after_begin is not None:
                    after_begin()

            step_idx, total_steps, ctx_key = self._ensure_session_step(
                width=width,
                height=height,
                sigma=sigma,
                max_context_dims=max_ctx_dims,
                cond_dtype=_torch_dtype_to_qf(packed_ctx.dtype),
                options=opts,
                geometry_key=geometry_key,
                ctx_identity=None if use_ctx_identity_factory else pair_sig,
                ctx_identity_factory=(lambda: pair_sig) if use_ctx_identity_factory else None,
                producer_stream=producer_stream,
                allow_busy_retry=allow_busy_retry,
                preserve_ctx_state_on_options_rotate=True,
                before_begin=before_begin,
                after_begin=_combined_after,
            )
            prepare_and_run(step_idx, total_steps, ctx_key, packed_ctx)
            return True

    @staticmethod
    def _slice_b2_cfg_contexts(
        ctx_in: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract leading token slice views ``(c0, c1)`` as ``[1, S_b, D]`` for B=2 CFG."""
        cb = int(ctx_in.shape[0])
        txt_len = int(ctx_in.shape[1])
        idx1 = 1 if cb > 1 else 0
        seq0 = txt_len
        seq1 = txt_len
        if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim >= 1 and int(attention_mask.shape[-1]) == txt_len:
            if attention_mask.ndim == 1:
                m_cpu = (attention_mask.detach() != 0).to(device="cpu")
                kept = int(m_cpu.sum().item())
                seq0 = seq1 = kept if (1 <= kept < txt_len and bool(m_cpu[:kept].all().item())) else txt_len
            else:
                mb = int(attention_mask.shape[0])
                rows_needed = 2 if mb > 1 else 1
                m_cpu = (attention_mask[:rows_needed].detach() != 0).to(device="cpu")
                parsed_seqs: list[int] = []
                for r_idx in range(rows_needed):
                    m_row = m_cpu[r_idx]
                    kept = int(m_row.sum().item())
                    parsed_seqs.append(kept if (1 <= kept < txt_len and bool(m_row[:kept].all().item())) else txt_len)
                seq0 = parsed_seqs[0]
                seq1 = parsed_seqs[1] if rows_needed > 1 else parsed_seqs[0]
        elif ctx_in.device.type == "cpu" and cb > 1:
            parsed_seqs = []
            for b_idx in (0, 1):
                active = ctx_in[b_idx].detach().ne(0).any(dim=-1)
                kept = int(active.sum().item())
                parsed_seqs.append(kept if (1 <= kept < txt_len and bool(active[:kept].all().item())) else txt_len)
            seq0, seq1 = parsed_seqs[0], parsed_seqs[1]
        return (
            ctx_in[0:1, :seq0, :],
            ctx_in[idx1 : idx1 + 1, :seq1, :],
        )

    def _session_is_open(self) -> bool:
        return getattr(self._handle, "current_session", None) is not None

    def _abort_session_on_error(
        self,
        exc: BaseException | None = None,
        *,
        session_begin_failed: bool = False,
    ) -> None:
        is_oom = isinstance(exc, OutOfMemoryError)
        if not is_oom and exc is not None:
            cuda_oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
            if cuda_oom is not None and isinstance(exc, cuda_oom):
                is_oom = True
        try:
            if self._handle is not None:
                if getattr(self, "_regen_session_options", None) is not None:
                    set_roi_fn = getattr(self._handle, "set_step_roi", None)
                    if (
                        callable(set_roi_fn)
                        and getattr(self._handle, "xfm", None) is not None
                        and callable(getattr(getattr(self._handle, "lib", None), "qf_xfm_set_step_roi", None))
                    ):
                        try:
                            set_roi_fn(None)
                        except Exception:  # noqa: BLE001
                            pass
                self._handle.end_session_if_open()
        finally:
            try:
                if hasattr(self._session_tracker, "on_session_closed"):
                    self._session_tracker.on_session_closed()
            finally:
                self._release_scratch()
                self._clear_session_bind_caches()
                self._reset_timestep_scale_tracking()
                if self._handle is not None and (is_oom or session_begin_failed):
                    ref_pending = False
                    ref_fn = getattr(self._handle, "reference_audio_pending", None)
                    if callable(ref_fn):
                        try:
                            ref_pending = bool(ref_fn())
                        except Exception:  # noqa: BLE001
                            ref_pending = True
                    if not ref_pending:
                        try:
                            self._handle.unload_vram(QF_UINT64_MAX if is_oom else 0)
                        except Exception:  # noqa: BLE001
                            pass
                    if is_oom:
                        _best_effort_empty_cuda_cache(self._device_id)

    @contextmanager
    def _step_error_cleanup(self, *, session_begin_failed: bool = False) -> Iterator[None]:
        try:
            yield
        except BaseException as exc:
            self._abort_session_on_error(exc=exc, session_begin_failed=session_begin_failed)
            raise

    def _ensure_session_step(
        self,
        *,
        width: int,
        height: int,
        sigma: float,
        max_context_dims: tuple[int, int, int],
        cond_dtype: int,
        options: dict[str, Any],
        geometry_key: Any,
        ctx_identity: Any = None,
        ctx_identity_factory: Callable[[], Any] | None = None,
        producer_stream: int = 0,
        allow_busy_retry: bool = True,
        preserve_ctx_state_on_options_rotate: bool = False,
        before_begin: Callable[[], None] | None = None,
        after_begin: Callable[[], None] | None = None,
    ) -> tuple[int, int, int]:
        """Ensure an active engine session via AutoSessionTracker and return (step_idx, total_steps, ctx_key)."""

        def _wrapped_after_begin() -> None:
            self._session_saw_scaled_timestep = self._pending_scaled_timestep_for_open
            self._scaled_timestep_session_ref = getattr(self._handle, "current_session", None)
            self._pending_scaled_timestep_for_open = False
            if after_begin is not None:
                after_begin()

        self._validate_cond_select_wire_options(options)
        lock = getattr(self, "_instance_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            self._in_session_op_depth = int(getattr(self, "_in_session_op_depth", 0)) + 1
            was_open = self._session_is_open()
            try:
                return self._session_tracker.prepare_step(
                    width=int(width),
                    height=int(height),
                    sigma=float(sigma),
                    max_context_dims=max_context_dims,
                    cond_dtype=int(cond_dtype),
                    options=options,
                    geometry_key=geometry_key,
                    ctx_identity=ctx_identity,
                    ctx_identity_factory=ctx_identity_factory,
                    producer_stream=int(producer_stream),
                    allow_busy_retry=allow_busy_retry,
                    preserve_ctx_state_on_options_rotate=bool(preserve_ctx_state_on_options_rotate),
                    before_begin=before_begin,
                    after_begin=_wrapped_after_begin,
                )
            except BaseException as exc:
                self._abort_session_on_error(
                    exc=exc,
                    session_begin_failed=(not was_open and not self._session_is_open()),
                )
                raise
            finally:
                self._in_session_op_depth = max(0, int(getattr(self, "_in_session_op_depth", 1)) - 1)

    def _call_step_guarded(self, step_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._guarded_auto_session_call(), self._step_error_cleanup():
            return step_fn(*args, **kwargs)

    @staticmethod
    def _build_step_params(
        *,
        latent_in: torch.Tensor,
        velocity_out: torch.Tensor,
        sigma: float,
        step_index: int,
        total_steps: int,
        context: torch.Tensor | None,
        cfg_context_key: int,
        producer_stream: int = 0,
    ) -> QFStepParams:
        p = QFStepParams()
        ctypes.memset(ctypes.byref(p), 0, ctypes.sizeof(p))
        p.struct_size = ctypes.sizeof(QFStepParams)
        p.latent_in = int(latent_in.data_ptr())
        p.velocity_out = int(velocity_out.data_ptr())
        p.velocity_out_capacity = int(velocity_out.numel() * velocity_out.element_size())
        for idx, dim in enumerate(latent_in.shape):
            p.dims[idx] = int(dim)
        p.dtype = _torch_dtype_to_qf(latent_in.dtype)
        p.sigma = float(sigma)
        p.step_index = int(step_index)
        p.total_steps = int(total_steps)
        if context is not None:
            p.context = int(context.data_ptr())
            p.context_dims = (ctypes.c_int32 * 3)(*(int(d) for d in context.shape))
            p.context_dtype = _torch_dtype_to_qf(context.dtype)
        p.cfg_context_key = int(cfg_context_key)
        p.producer_stream = int(producer_stream)
        return p

    def _run_step(
        self,
        *,
        latent_in: torch.Tensor,
        velocity_out: torch.Tensor,
        sigma: float,
        step_index: int,
        total_steps: int,
        context: torch.Tensor | None,
        cfg_context_key: int,
        producer_stream: int = 0,
    ) -> None:
        with self._step_error_cleanup():
            params = self._build_step_params(
                latent_in=latent_in,
                velocity_out=velocity_out,
                sigma=sigma,
                step_index=step_index,
                total_steps=total_steps,
                context=context,
                cfg_context_key=cfg_context_key,
                producer_stream=producer_stream,
            )
            self._call_step_guarded(self._handle.step, params)

    def _run_step_av(
        self,
        *,
        latent_in: torch.Tensor,
        velocity_out: torch.Tensor,
        audio_latent_in: torch.Tensor,
        audio_velocity_out: torch.Tensor,
        sigma: float,
        step_index: int,
        total_steps: int,
        context: torch.Tensor | None,
        cfg_context_key: int,
        audio_scale: float = 1.0,
        audio_reference_active: int = 0,
        producer_stream: int = 0,
    ) -> None:
        with self._step_error_cleanup():
            base = self._build_step_params(
                latent_in=latent_in,
                velocity_out=velocity_out,
                sigma=sigma,
                step_index=step_index,
                total_steps=total_steps,
                context=context,
                cfg_context_key=cfg_context_key,
                producer_stream=producer_stream,
            )
            av = QFStepAvParams()
            ctypes.memset(ctypes.byref(av), 0, ctypes.sizeof(av))
            av.struct_size = ctypes.sizeof(QFStepAvParams)
            av.base = base
            av.audio_latent_in = int(audio_latent_in.data_ptr())
            av.audio_velocity_out = int(audio_velocity_out.data_ptr())
            av.audio_velocity_out_capacity = int(
                audio_velocity_out.numel() * audio_velocity_out.element_size()
            )
            for idx, dim in enumerate(audio_latent_in.shape):
                av.audio_dims[idx] = int(dim)
            av.audio_dtype = _torch_dtype_to_qf(audio_latent_in.dtype)
            av.audio_scale = float(audio_scale)
            av.audio_reference_active = int(audio_reference_active)
            self._call_step_guarded(self._handle.step_av, av)

    def _run_step_refs(
        self,
        *,
        latent_in: torch.Tensor,
        velocity_out: torch.Tensor,
        sigma: float,
        step_index: int,
        total_steps: int,
        context: torch.Tensor | None,
        ref_latents: Sequence[torch.Tensor],
        image_slots: Sequence[int],
        cfg_context_key: int,
        producer_stream: int = 0,
    ) -> None:
        with self._step_error_cleanup():
            base = self._build_step_params(
                latent_in=latent_in,
                velocity_out=velocity_out,
                sigma=sigma,
                step_index=step_index,
                total_steps=total_steps,
                context=context,
                cfg_context_key=cfg_context_key,
                producer_stream=producer_stream,
            )
            n_refs = len(ref_latents)
            ptrs = (ctypes.c_void_p * n_refs)(*(int(t.data_ptr()) for t in ref_latents))
            flat_dims = [int(d) for t in ref_latents for d in t.shape]
            dims_arr = (ctypes.c_int32 * len(flat_dims))(*flat_dims)
            slots_arr = (ctypes.c_int32 * n_refs)(*(int(s) for s in image_slots))

            rp = QFStepRefsParams()
            ctypes.memset(ctypes.byref(rp), 0, ctypes.sizeof(rp))
            rp.struct_size = ctypes.sizeof(QFStepRefsParams)
            rp.base = base
            rp.num_refs = int(n_refs)
            rp.ref_latents = ctypes.cast(ptrs, ctypes.POINTER(ctypes.c_void_p))
            rp.ref_dims = ctypes.cast(dims_arr, ctypes.POINTER(ctypes.c_int32))
            rp.image_slots = ctypes.cast(slots_arr, ctypes.POINTER(ctypes.c_int32))
            # Keep backing ctypes buffers alive for the duration of the native call.
            rp._keep = (ptrs, dims_arr, slots_arr, ref_latents)
            self._call_step_guarded(self._handle.step_refs, rp)
