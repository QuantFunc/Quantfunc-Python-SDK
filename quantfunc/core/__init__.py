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
    LoRAEntry,
    LoRAManager,
    convert_lora_file,
    detect_lora_format,
    normalize_lora_entries,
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
    "LoRAEntry",
    "normalize_lora_entries",
    "resolve_lora_path",
    "detect_lora_format",
    "unsupported_lora_kind",
    "convert_lora_file",
    "LoRAManager",
    # overrides
    "UNSET",
    "RuntimeOverrides",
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
    raise AttributeError(f"module 'quantfunc.core' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
