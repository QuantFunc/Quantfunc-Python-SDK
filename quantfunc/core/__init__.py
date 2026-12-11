"""L1 model-agnostic runtime core: Sol, Config, Auth, Session, LoRA, Checkpoint/Presets, and Registry."""

from __future__ import annotations

import importlib
from typing import Any

from .checkpoint import (
    PresetMetadata,
    bundled_preset_dir,
    bundled_presets_root,
    list_bundled_presets,
    name_matches_hints,
    resolve_checkpoint,
    resolve_transformer_config,
    safetensors_header_has_key_markers,
    sniff_safetensors_header,
)
from .cond_select import (
    DEFAULT_REFS_SPEEDUP_TAU_M,
    DEFAULT_REFS_SPEEDUP_TAU_R,
    MAX_COND_KEEP_TOKENS,
    MAX_DENSE_TAIL_STEPS,
    MAX_STEP_REF_MASK_TOKENS,
    MAX_TEXT_KEEP_TOKENS,
    NATIVE_MB_ALGO_VERSION,
    TERMINAL_SIGMA_EPS,
    ConditionKeepPlan,
    ConditionMaskProvider,
    ConditionSelectConfig,
    ConditionSelectionSchedule,
    CondKeepEntry,
    build_refs_speedup_config,
    compute_cond_plan_hash,
    pack_keep_mask_b64,
    project_contiguous_ranges,
    rescale_thresholds,
    resolve_refs_speedup_schedule,
    unpack_keep_mask_b64,
)
from .config import (
    ATTENTION_BACKENDS,
    DEFAULT_MAX_CONTEXT_SEQ,
    DEFAULT_QUALITY_RATIO,
    DEFAULT_SERVER_URL,
    DEFAULT_TIMESTEP_SCALE,
    MAX_VRAM_BUDGET_MB,
    OFFLOAD_MODES,
    PRODUCER_STREAM_MODES,
    WIRE_QUALITY_RATIO_KEY,
    AuthConfig,
    CacheConfig,
    EngineConfig,
    QualityConfig,
    clear_api_key,
    default_cache_dir,
    default_config_path,
    normalize_attention_backend,
    redact_api_key,
    resolve_auth,
    save_api_key,
    validate_api_key,
)
from .lora import (
    VALID_LORA_SCOPES,
    LoRAEntry,
    LoRAManager,
    convert_lora_file,
    detect_lora_format,
    detect_lora_metadata_scope,
    inspect_lora_metadata,
    normalize_lora_entries,
    parse_metadata_lora_alpha,
    resolve_lora_path,
    unsupported_lora_kind,
)
from .overrides import (
    UNSET,
    RuntimeOverrides,
)
from .registry import (
    ModelSpec,
    detect_model_arch,
    get_model_class,
    get_model_spec,
    list_registered_models,
    register_model,
    unregister_model,
)
from .session import (
    DEFAULT_AUTO_SESSION_MAX_STEPS,
    AutoSessionTracker,
    CtxKeyAssigner,
    SamplingSession,
    StagedSchedule,
)
from .sol import (
    SPARSE_PROFILES,
    SolConfig,
    from_legacy,
    legacy_tau,
    percent_to_sigma,
)

__all__ = [
    # sol
    "SPARSE_PROFILES",
    "SolConfig",
    "legacy_tau",
    "from_legacy",
    "percent_to_sigma",
    # config
    "DEFAULT_TIMESTEP_SCALE",
    "DEFAULT_MAX_CONTEXT_SEQ",
    "DEFAULT_QUALITY_RATIO",
    "DEFAULT_SERVER_URL",
    "WIRE_QUALITY_RATIO_KEY",
    "ATTENTION_BACKENDS",
    "OFFLOAD_MODES",
    "PRODUCER_STREAM_MODES",
    "MAX_VRAM_BUDGET_MB",
    "default_config_path",
    "default_cache_dir",
    "normalize_attention_backend",
    "CacheConfig",
    "QualityConfig",
    "EngineConfig",
    "AuthConfig",
    "resolve_auth",
    "validate_api_key",
    "redact_api_key",
    "save_api_key",
    "clear_api_key",
    # session
    "DEFAULT_AUTO_SESSION_MAX_STEPS",
    "CtxKeyAssigner",
    "StagedSchedule",
    "SamplingSession",
    "AutoSessionTracker",
    # lora
    "VALID_LORA_SCOPES",
    "LoRAEntry",
    "normalize_lora_entries",
    "resolve_lora_path",
    "parse_metadata_lora_alpha",
    "detect_lora_metadata_scope",
    "inspect_lora_metadata",
    "detect_lora_format",
    "unsupported_lora_kind",
    "convert_lora_file",
    "LoRAManager",
    # overrides
    "UNSET",
    "RuntimeOverrides",
    # selection
    "NATIVE_MB_ALGO_VERSION",
    "DEFAULT_REFS_SPEEDUP_TAU_M",
    "DEFAULT_REFS_SPEEDUP_TAU_R",
    "TERMINAL_SIGMA_EPS",
    "MAX_COND_KEEP_TOKENS",
    "MAX_TEXT_KEEP_TOKENS",
    "MAX_STEP_REF_MASK_TOKENS",
    "MAX_DENSE_TAIL_STEPS",
    "ConditionSelectionSchedule",
    "ConditionSelectConfig",
    "CondKeepEntry",
    "ConditionKeepPlan",
    "ConditionMaskProvider",
    "pack_keep_mask_b64",
    "unpack_keep_mask_b64",
    "rescale_thresholds",
    "project_contiguous_ranges",
    "compute_cond_plan_hash",
    "resolve_refs_speedup_schedule",
    "build_refs_speedup_config",
    # cond_select_providers (lazy PEP 562)
    "cond_select_providers",
    "NativeMacroblockProvider",
    "CustomMaskProvider",
    "resolve_mask_provider",
    "submit_condition_masks",
    "compute_condition_masks_parallel",
    # checkpoint
    "PresetMetadata",
    "name_matches_hints",
    "safetensors_header_has_key_markers",
    "sniff_safetensors_header",
    "bundled_presets_root",
    "list_bundled_presets",
    "bundled_preset_dir",
    "resolve_checkpoint",
    "resolve_transformer_config",
    # registry
    "ModelSpec",
    "register_model",
    "unregister_model",
    "get_model_spec",
    "get_model_class",
    "list_registered_models",
    "detect_model_arch",
    # checkpoint_convert (lazy PEP 562)
    "checkpoint_convert",
    "ConversionPlan",
    "build_conversion_plan",
    "write_converted_checkpoint",
    "self_check_output_header",
    "verify_converted_checkpoint",
]

_LAZY_CONVERT_EXPORTS: frozenset[str] = frozenset(
    {
        "ConversionPlan",
        "build_conversion_plan",
        "write_converted_checkpoint",
        "self_check_output_header",
        "verify_converted_checkpoint",
    }
)


_LAZY_COND_SELECT_PROVIDER_EXPORTS: frozenset[str] = frozenset(
    {
        "NativeMacroblockProvider",
        "CustomMaskProvider",
        "resolve_mask_provider",
        "submit_condition_masks",
        "compute_condition_masks_parallel",
    }
)


def __getattr__(name: str) -> Any:
    if name == "checkpoint_convert":
        mod = importlib.import_module("quantfunc.core.checkpoint_convert")
        globals()[name] = mod
        return mod
    if name in _LAZY_CONVERT_EXPORTS:
        mod = importlib.import_module("quantfunc.core.checkpoint_convert")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name == "cond_select_providers":
        mod = importlib.import_module("quantfunc.core.cond_select_providers")
        globals()[name] = mod
        return mod
    if name in _LAZY_COND_SELECT_PROVIDER_EXPORTS:
        mod = importlib.import_module("quantfunc.core.cond_select_providers")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'quantfunc.core' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
