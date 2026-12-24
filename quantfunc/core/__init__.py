"""L1 model-agnostic runtime core: Sol, Config, Auth, Session, LoRA, Checkpoint/Presets, and Registry."""

from __future__ import annotations

import importlib
from typing import Any

from ._gpu_combos import (
    GpuCombo,
    GpuInfo,
    list_gpu_combinations,
    normalize_gpu_display_name,
    parse_gpu_combo_syntax,
    probe_gpu_inventory,
    resolve_gpu_combo,
    resolve_gpu_devices_spec,
)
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
    DEFAULT_AUDIO_ANCHOR_STRIDE,
    DEFAULT_AUDIO_BOUNDARY_PAD,
    DEFAULT_AUDIO_MAX_DROP_RATIO,
    DEFAULT_AUDIO_MIN_KEEP_FRAMES,
    DEFAULT_AUDIO_SILENCE_DB_FLOOR,
    DEFAULT_AUDIO_SILENCE_DB_MARGIN,
    DEFAULT_AUDIO_TAU_R,
    DEFAULT_REFS_SPEEDUP_TAU_M,
    DEFAULT_REFS_SPEEDUP_TAU_R,
    MAX_AUDIO_DROP_RATIO,
    MAX_COND_KEEP_TOKENS,
    MAX_DENSE_TAIL_STEPS,
    MAX_STEP_REF_MASK_TOKENS,
    MAX_TEXT_KEEP_TOKENS,
    NATIVE_AUDIO_ALGO_VERSION,
    NATIVE_MB_ALGO_VERSION,
    TERMINAL_SIGMA_EPS,
    AudioCondKeepEntry,
    AudioSelectConfig,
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
    MAX_REFINE_STEPS,
    MAX_VRAM_BUDGET_MB,
    OFFLOAD_MODES,
    PRODUCER_STREAM_MODES,
    REFINE_STEP_ANCHORS,
    WIRE_QUALITY_RATIO_KEY,
    AuthConfig,
    CacheConfig,
    EngineConfig,
    ParallelConfig,
    QualityConfig,
    clear_api_key,
    default_cache_dir,
    default_config_path,
    normalize_attention_backend,
    normalize_parallel_config,
    redact_api_key,
    refine_steps_to_pct,
    resolve_auth,
    resolve_vram_budget_mb,
    save_api_key,
    validate_api_key,
    validate_refine_options,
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
    ModelCapabilities,
    ModelSpec,
    detect_model_arch,
    get_model_class,
    get_model_spec,
    list_registered_models,
    models_with_capability,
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
    "MAX_REFINE_STEPS",
    "REFINE_STEP_ANCHORS",
    "default_config_path",
    "default_cache_dir",
    "normalize_attention_backend",
    "refine_steps_to_pct",
    "validate_refine_options",
    "CacheConfig",
    "QualityConfig",
    "ParallelConfig",
    "normalize_parallel_config",
    "GpuInfo",
    "GpuCombo",
    "normalize_gpu_display_name",
    "probe_gpu_inventory",
    "list_gpu_combinations",
    "parse_gpu_combo_syntax",
    "resolve_gpu_combo",
    "resolve_gpu_devices_spec",
    "EngineConfig",
    "AuthConfig",
    "resolve_auth",
    "resolve_vram_budget_mb",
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
    "NATIVE_AUDIO_ALGO_VERSION",
    "DEFAULT_REFS_SPEEDUP_TAU_M",
    "DEFAULT_REFS_SPEEDUP_TAU_R",
    "DEFAULT_AUDIO_TAU_R",
    "DEFAULT_AUDIO_MAX_DROP_RATIO",
    "DEFAULT_AUDIO_SILENCE_DB_FLOOR",
    "DEFAULT_AUDIO_SILENCE_DB_MARGIN",
    "DEFAULT_AUDIO_BOUNDARY_PAD",
    "DEFAULT_AUDIO_ANCHOR_STRIDE",
    "DEFAULT_AUDIO_MIN_KEEP_FRAMES",
    "TERMINAL_SIGMA_EPS",
    "MAX_COND_KEEP_TOKENS",
    "MAX_TEXT_KEEP_TOKENS",
    "MAX_STEP_REF_MASK_TOKENS",
    "MAX_DENSE_TAIL_STEPS",
    "MAX_AUDIO_DROP_RATIO",
    "ConditionSelectionSchedule",
    "AudioSelectConfig",
    "ConditionSelectConfig",
    "CondKeepEntry",
    "AudioCondKeepEntry",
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
    "NativeAudioCodecProvider",
    "CustomAudioMaskProvider",
    "resolve_mask_provider",
    "resolve_audio_mask_provider",
    "submit_condition_masks",
    "submit_audio_condition_masks",
    "compute_condition_masks_parallel",
    "compute_audio_condition_masks_parallel",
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
    "ModelCapabilities",
    "ModelSpec",
    "register_model",
    "unregister_model",
    "get_model_spec",
    "get_model_class",
    "list_registered_models",
    "models_with_capability",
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
        "NativeAudioCodecProvider",
        "CustomAudioMaskProvider",
        "resolve_mask_provider",
        "resolve_audio_mask_provider",
        "submit_condition_masks",
        "submit_audio_condition_masks",
        "compute_condition_masks_parallel",
        "compute_audio_condition_masks_parallel",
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
