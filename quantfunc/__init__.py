"""QuantFunc Python SDK — layered acceleration runtime for diffusion models.

This top-level facade uses PEP 562 lazy attribute loading so ``import quantfunc``
succeeds in minimal environments without eagerly importing optional dependencies
such as ``diffusers``, ``transformers``, ``accelerate``, ``huggingface_hub``, or
``modelscope``.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.8"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # L0: quantfunc.native
    "QuantFuncError": ("quantfunc.native.errors", "QuantFuncError"),
    "InvalidArgError": ("quantfunc.native.errors", "InvalidArgError"),
    "BackendError": ("quantfunc.native.errors", "BackendError"),
    "OutOfMemoryError": ("quantfunc.native.errors", "OutOfMemoryError"),
    "EngineIOError": ("quantfunc.native.errors", "EngineIOError"),
    "InternalEngineError": ("quantfunc.native.errors", "InternalEngineError"),
    "EngineBusyError": ("quantfunc.native.errors", "EngineBusyError"),
    "AuthError": ("quantfunc.native.errors", "AuthError"),
    "UnsupportedError": ("quantfunc.native.errors", "UnsupportedError"),
    "CancelledError": ("quantfunc.native.errors", "CancelledError"),
    "EngineNotInstallable": ("quantfunc.native.errors", "EngineNotInstallable"),
    "default_engine_dir": ("quantfunc.native.installer", "default_engine_dir"),
    "UpdateInfo": ("quantfunc.native.installer", "UpdateInfo"),
    "check_engine_update": ("quantfunc.native.installer", "check_engine_update"),
    "start_engine_install": ("quantfunc.native.installer", "start_engine_install"),
    "install_engine": ("quantfunc.native.installer", "install_engine"),
    "engine_install_status": ("quantfunc.native.installer", "engine_install_status"),
    "has_ready_so": ("quantfunc.native.installer", "has_ready_so"),
    "resolve_so_path": ("quantfunc.native.installer", "resolve_so_path"),
    "load_lib": ("quantfunc.native.loader", "load_lib"),
    "set_log_level": ("quantfunc.native.loader", "set_log_level"),
    "get_log_level": ("quantfunc.native.loader", "get_log_level"),
    "query_device_caps": ("quantfunc.native.loader", "query_device_caps"),
    "device_supports_native_bf16": ("quantfunc.native.loader", "device_supports_native_bf16"),
    "has_native_vae_api": ("quantfunc.native.loader", "has_native_vae_api"),
    "has_native_vae_encode_api": ("quantfunc.native.loader", "has_native_vae_encode_api"),
    "has_native_enhance_api": ("quantfunc.native.loader", "has_native_enhance_api"),
    "has_load_progress_callback_api": ("quantfunc.native.loader", "has_load_progress_callback_api"),
    "set_load_progress_callback": ("quantfunc.native.loader", "set_load_progress_callback"),
    "QFEngineHandle": ("quantfunc.native.handle", "QFEngineHandle"),
    "NativeVaeHandle": ("quantfunc.native.handle", "NativeVaeHandle"),
    "LazyNativeVaeHandle": ("quantfunc.native.handle", "LazyNativeVaeHandle"),
    # L1: quantfunc.core
    "SPARSE_PROFILES": ("quantfunc.core.sol", "SPARSE_PROFILES"),
    "SolConfig": ("quantfunc.core.sol", "SolConfig"),
    "ATTENTION_BACKENDS": ("quantfunc.core.config", "ATTENTION_BACKENDS"),
    "normalize_attention_backend": ("quantfunc.core.config", "normalize_attention_backend"),
    "CacheConfig": ("quantfunc.core.config", "CacheConfig"),
    "QualityConfig": ("quantfunc.core.config", "QualityConfig"),
    "EngineConfig": ("quantfunc.core.config", "EngineConfig"),
    "AuthConfig": ("quantfunc.core.config", "AuthConfig"),
    "resolve_auth": ("quantfunc.core.config", "resolve_auth"),
    "validate_api_key": ("quantfunc.core.config", "validate_api_key"),
    "redact_api_key": ("quantfunc.core.config", "redact_api_key"),
    "save_api_key": ("quantfunc.core.config", "save_api_key"),
    "clear_api_key": ("quantfunc.core.config", "clear_api_key"),
    "StagedSchedule": ("quantfunc.core.session", "StagedSchedule"),
    "SamplingSession": ("quantfunc.core.session", "SamplingSession"),
    "AutoSessionTracker": ("quantfunc.core.session", "AutoSessionTracker"),
    "LoRAEntry": ("quantfunc.core.lora", "LoRAEntry"),
    "LoRAManager": ("quantfunc.core.lora", "LoRAManager"),
    "convert_lora_file": ("quantfunc.core.lora", "convert_lora_file"),
    "detect_lora_format": ("quantfunc.core.lora", "detect_lora_format"),
    "UNSET": ("quantfunc.core.overrides", "UNSET"),
    "RuntimeOverrides": ("quantfunc.core.overrides", "RuntimeOverrides"),
    "NATIVE_MB_ALGO_VERSION": ("quantfunc.core.cond_select", "NATIVE_MB_ALGO_VERSION"),
    "NATIVE_AUDIO_ALGO_VERSION": ("quantfunc.core.cond_select", "NATIVE_AUDIO_ALGO_VERSION"),
    "DEFAULT_REFS_SPEEDUP_TAU_M": ("quantfunc.core.cond_select", "DEFAULT_REFS_SPEEDUP_TAU_M"),
    "DEFAULT_REFS_SPEEDUP_TAU_R": ("quantfunc.core.cond_select", "DEFAULT_REFS_SPEEDUP_TAU_R"),
    "resolve_refs_speedup_schedule": ("quantfunc.core.cond_select", "resolve_refs_speedup_schedule"),
    "build_refs_speedup_config": ("quantfunc.core.cond_select", "build_refs_speedup_config"),
    "ConditionSelectionSchedule": ("quantfunc.core.cond_select", "ConditionSelectionSchedule"),
    "AudioSelectConfig": ("quantfunc.core.cond_select", "AudioSelectConfig"),
    "ConditionSelectConfig": ("quantfunc.core.cond_select", "ConditionSelectConfig"),
    "CondKeepEntry": ("quantfunc.core.cond_select", "CondKeepEntry"),
    "AudioCondKeepEntry": ("quantfunc.core.cond_select", "AudioCondKeepEntry"),
    "ConditionKeepPlan": ("quantfunc.core.cond_select", "ConditionKeepPlan"),
    "ConditionMaskProvider": ("quantfunc.core.cond_select", "ConditionMaskProvider"),
    "pack_keep_mask_b64": ("quantfunc.core.cond_select", "pack_keep_mask_b64"),
    "unpack_keep_mask_b64": ("quantfunc.core.cond_select", "unpack_keep_mask_b64"),
    "rescale_thresholds": ("quantfunc.core.cond_select", "rescale_thresholds"),
    "NativeMacroblockProvider": ("quantfunc.core.cond_select_providers", "NativeMacroblockProvider"),
    "CustomMaskProvider": ("quantfunc.core.cond_select_providers", "CustomMaskProvider"),
    "NativeAudioCodecProvider": ("quantfunc.core.cond_select_providers", "NativeAudioCodecProvider"),
    "CustomAudioMaskProvider": ("quantfunc.core.cond_select_providers", "CustomAudioMaskProvider"),
    "compute_condition_masks_parallel": (
        "quantfunc.core.cond_select_providers",
        "compute_condition_masks_parallel",
    ),
    "compute_audio_condition_masks_parallel": (
        "quantfunc.core.cond_select_providers",
        "compute_audio_condition_masks_parallel",
    ),
    "PresetMetadata": ("quantfunc.core.checkpoint", "PresetMetadata"),
    "resolve_checkpoint": ("quantfunc.core.checkpoint", "resolve_checkpoint"),
    "resolve_transformer_config": ("quantfunc.core.checkpoint", "resolve_transformer_config"),
    "ConversionPlan": ("quantfunc.core.checkpoint_convert", "ConversionPlan"),
    "build_conversion_plan": ("quantfunc.core.checkpoint_convert", "build_conversion_plan"),
    "write_converted_checkpoint": ("quantfunc.core.checkpoint_convert", "write_converted_checkpoint"),
    "self_check_output_header": ("quantfunc.core.checkpoint_convert", "self_check_output_header"),
    "verify_converted_checkpoint": ("quantfunc.core.checkpoint_convert", "verify_converted_checkpoint"),
    "ModelSpec": ("quantfunc.core.registry", "ModelSpec"),
    "register_model": ("quantfunc.core.registry", "register_model"),
    "get_model_class": ("quantfunc.core.registry", "get_model_class"),
    "list_registered_models": ("quantfunc.core.registry", "list_registered_models"),
    "detect_model_arch": ("quantfunc.core.registry", "detect_model_arch"),
    # L2: quantfunc.models
    "QuantFuncBaseTransformer": ("quantfunc.models.base", "QuantFuncBaseTransformer"),
    "QuantFuncKrea2Transformer2DModel": ("quantfunc.models.krea2", "QuantFuncKrea2Transformer2DModel"),
    "QuantFuncQwenImage21Transformer2DModel": (
        "quantfunc.models.qwenimage21",
        "QuantFuncQwenImage21Transformer2DModel",
    ),
    "QuantFuncLTX25Transformer3DModel": ("quantfunc.models.ltx25", "QuantFuncLTX25Transformer3DModel"),
    "QuantFuncMiniMaxH3Transformer3DModel": (
        "quantfunc.models.minimax_h3",
        "QuantFuncMiniMaxH3Transformer3DModel",
    ),
    "QuantFuncMiniMaxH3ImageTransformer2DModel": (
        "quantfunc.models.minimax_h3_image",
        "QuantFuncMiniMaxH3ImageTransformer2DModel",
    ),
    "QuantFuncMOSSImageTransformer2DModel": (
        "quantfunc.models.moss_image",
        "QuantFuncMOSSImageTransformer2DModel",
    ),
    "QuantFuncFlux2Transformer2DModel": ("quantfunc.models.flux2", "QuantFuncFlux2Transformer2DModel"),
    "QuantFuncFlux3Transformer2DModel": ("quantfunc.models.flux3", "QuantFuncFlux3Transformer2DModel"),
    "QuantFuncQwenImageTransformer2DModel": (
        "quantfunc.models.qwen_image",
        "QuantFuncQwenImageTransformer2DModel",
    ),
    "QuantFuncWanTransformer3DModel": ("quantfunc.models.wan", "QuantFuncWanTransformer3DModel"),
    "Wan22DualExpertRouter": ("quantfunc.models.wan", "Wan22DualExpertRouter"),
    "QuantFuncIdeogram46Transformer2DModel": (
        "quantfunc.models.ideogram46",
        "QuantFuncIdeogram46Transformer2DModel",
    ),
    "QuantFuncZImageTransformer2DModel": ("quantfunc.models.zimage", "QuantFuncZImageTransformer2DModel"),
    "QuantFuncFibo2Transformer": ("quantfunc.models.fibo2", "QuantFuncFibo2Transformer"),
    "QuantFuncFibo2Transformer2DModel": ("quantfunc.models.fibo2", "QuantFuncFibo2Transformer2DModel"),
    "QuantFuncVAE": ("quantfunc.models.vae", "QuantFuncVAE"),
    "QuantFuncFastVAE": ("quantfunc.models.vae", "QuantFuncFastVAE"),
    "FastVAECheckpointInfo": ("quantfunc.models.vae", "FastVAECheckpointInfo"),
    "detect_fast_vae_checkpoint": ("quantfunc.models.vae", "detect_fast_vae_checkpoint"),
    "load_vae": ("quantfunc.models.vae", "load_vae"),
    "QuantFuncMiniMaxH3VideoVAE": (
        "quantfunc.models.minimax_h3_vae",
        "QuantFuncMiniMaxH3VideoVAE",
    ),
    "detect_minimax_h3_vae_checkpoint": (
        "quantfunc.models.minimax_h3_vae",
        "detect_minimax_h3_vae_checkpoint",
    ),
    "H3VaeSpec": ("quantfunc.models.minimax_h3_vae", "H3VaeSpec"),
    "AutoQuantFuncTransformer": ("quantfunc.models.auto", "AutoQuantFuncTransformer"),
    # L3a: quantfunc.accelerate
    "attach_session_hooks": ("quantfunc.accelerate.hooks", "attach_session_hooks"),
    "detach_session_hooks": ("quantfunc.accelerate.hooks", "detach_session_hooks"),
    "pipe_session": ("quantfunc.accelerate.hooks", "pipe_session"),
    "apply_cache_on_pipe": ("quantfunc.accelerate.hooks", "apply_cache_on_pipe"),
    "apply_sol_on_pipe": ("quantfunc.accelerate.hooks", "apply_sol_on_pipe"),
    "enable_offload": ("quantfunc.accelerate.hooks", "enable_offload"),
    "request_scope": ("quantfunc.accelerate.serving", "request_scope"),
    # L3b: quantfunc.sampling
    "LatentBundle": ("quantfunc.sampling.bundle", "LatentBundle"),
    "split_sigmas": ("quantfunc.sampling.sigmas", "split_sigmas"),
    "denoise_sigmas": ("quantfunc.sampling.sigmas", "denoise_sigmas"),
    "build_linear_sigmas": ("quantfunc.sampling.sigmas", "build_linear_sigmas"),
    "build_logit_normal_sigmas": ("quantfunc.sampling.sigmas", "build_logit_normal_sigmas"),
    "interpolate_anchor_sigmas": ("quantfunc.sampling.sigmas", "interpolate_anchor_sigmas"),
    "FlowMatchRenoise": ("quantfunc.sampling.renoise", "FlowMatchRenoise"),
    "FlowMatchResMultistepScheduler": (
        "quantfunc.sampling.res_multistep",
        "FlowMatchResMultistepScheduler",
    ),
    "bypass_explicit_sigma_shift": (
        "quantfunc.sampling.res_multistep",
        "bypass_explicit_sigma_shift",
    ),
    "use_res_multistep_scheduler": (
        "quantfunc.sampling.res_multistep",
        "use_res_multistep_scheduler",
    ),
    "FlowMatchLCMScheduler": ("quantfunc.sampling.lcm", "FlowMatchLCMScheduler"),
    "use_lcm_scheduler": ("quantfunc.sampling.lcm", "use_lcm_scheduler"),
    "apply_image_cas": ("quantfunc.sampling.postprocess", "apply_image_cas"),
    "resolve_cas_strength": ("quantfunc.sampling.postprocess", "resolve_cas_strength"),
    "LatentUpscaler": ("quantfunc.sampling.upscalers", "LatentUpscaler"),
    "InterpolateLatentUpscaler": ("quantfunc.sampling.upscalers", "InterpolateLatentUpscaler"),
    "video_only_upscaler": ("quantfunc.sampling.upscalers", "video_only_upscaler"),
    "StageSpec": ("quantfunc.sampling.runner", "StageSpec"),
    "StageResult": ("quantfunc.sampling.runner", "StageResult"),
    "MultiStageRunner": ("quantfunc.sampling.runner", "MultiStageRunner"),
    "run_stages": ("quantfunc.sampling.runner", "run_stages"),
    # L3c: quantfunc.enhance
    "FaceDetectConfig": ("quantfunc.enhance", "FaceDetectConfig"),
    "RegionRefineConfig": ("quantfunc.enhance", "RegionRefineConfig"),
    "FaceRefineConfig": ("quantfunc.enhance", "FaceRefineConfig"),
    "RegionTrackBundle": ("quantfunc.enhance", "RegionTrackBundle"),
    "SdkRefineBackend": ("quantfunc.enhance", "SdkRefineBackend"),
    "CallbackRefineBackend": ("quantfunc.enhance", "CallbackRefineBackend"),
    "detect_face_tracks": ("quantfunc.enhance", "detect_face_tracks"),
    "refine_regions": ("quantfunc.enhance", "refine_regions"),
    "solve_progressive_sigmas": ("quantfunc.enhance", "solve_progressive_sigmas"),
    "progressive_handoff_av": ("quantfunc.enhance", "progressive_handoff_av"),
    "clear_detector_cache": ("quantfunc.enhance", "clear_detector_cache"),
    # L4a: quantfunc.pipelines
    "load_krea2_pipeline": ("quantfunc.pipelines.krea2", "load_krea2_pipeline"),
    "make_krea2_two_stage_stages": ("quantfunc.pipelines.krea2", "make_krea2_two_stage_stages"),
    "encode_qwen3_vl_pre_norm": ("quantfunc.pipelines.qwenimage21", "encode_qwen3_vl_pre_norm"),
    "load_qwenimage21_pipeline": ("quantfunc.pipelines.qwenimage21", "load_qwenimage21_pipeline"),
    "LTX25_STAGE1_DISTILLED_SIGMAS": ("quantfunc.pipelines.ltx25", "LTX25_STAGE1_DISTILLED_SIGMAS"),
    "LTX25_STAGE2_SIGMAS": ("quantfunc.pipelines.ltx25", "LTX25_STAGE2_SIGMAS"),
    "LTX2NeuralLatentUpscaler": ("quantfunc.pipelines.ltx25", "LTX2NeuralLatentUpscaler"),
    "ensure_deterministic_scheduler": ("quantfunc.pipelines.ltx25", "ensure_deterministic_scheduler"),
    "make_ltx25_two_stage_stages": ("quantfunc.pipelines.ltx25", "make_ltx25_two_stage_stages"),
    "load_ltx25_pipeline": ("quantfunc.pipelines.ltx25", "load_ltx25_pipeline"),
    "H3_LATENTS_MEAN": ("quantfunc.pipelines.h3_upscaler", "H3_LATENTS_MEAN"),
    "H3_LATENTS_STD": ("quantfunc.pipelines.h3_upscaler", "H3_LATENTS_STD"),
    "DEFAULT_H3_UPSCALER_REPO": ("quantfunc.pipelines.h3_upscaler", "DEFAULT_H3_UPSCALER_REPO"),
    "DEFAULT_H3_UPSCALER_SUBFOLDER": (
        "quantfunc.pipelines.h3_upscaler",
        "DEFAULT_H3_UPSCALER_SUBFOLDER",
    ),
    "DEFAULT_H3_UPSCALER_FILENAME": (
        "quantfunc.pipelines.h3_upscaler",
        "DEFAULT_H3_UPSCALER_FILENAME",
    ),
    "MiniMaxH3NeuralLatentUpscaler": (
        "quantfunc.pipelines.h3_upscaler",
        "MiniMaxH3NeuralLatentUpscaler",
    ),
    "resolve_h3_upscaler_path": ("quantfunc.pipelines.h3_upscaler", "resolve_h3_upscaler_path"),
    "clear_h3_upscaler_cache": ("quantfunc.pipelines.h3_upscaler", "clear_h3_upscaler_cache"),
    "H3_FLEX_STEP_CHOICES": ("quantfunc.pipelines.minimax_h3", "H3_FLEX_STEP_CHOICES"),
    "H3_FLEX_SCHEDULES": ("quantfunc.pipelines.minimax_h3", "H3_FLEX_SCHEDULES"),
    "build_h3_flex_sigmas": ("quantfunc.pipelines.minimax_h3", "build_h3_flex_sigmas"),
    "build_h3_progressive_sigmas": ("quantfunc.pipelines.minimax_h3", "build_h3_progressive_sigmas"),
    "handoff_h3_progressive_av": ("quantfunc.pipelines.minimax_h3", "handoff_h3_progressive_av"),
    "encode_h3_image_latent": ("quantfunc.pipelines.minimax_h3", "encode_h3_image_latent"),
    "reuse_h3_stage2_conditioning": ("quantfunc.pipelines.minimax_h3", "reuse_h3_stage2_conditioning"),
    "make_minimax_h3_two_stage_stages": (
        "quantfunc.pipelines.minimax_h3",
        "make_minimax_h3_two_stage_stages",
    ),
    "load_minimax_h3_pipeline": ("quantfunc.pipelines.minimax_h3", "load_minimax_h3_pipeline"),
    "build_h3_image_sigmas": ("quantfunc.pipelines.minimax_h3_image", "build_h3_image_sigmas"),
    "QuantFuncMiniMaxH3ImagePipeline": (
        "quantfunc.pipelines.minimax_h3_image",
        "QuantFuncMiniMaxH3ImagePipeline",
    ),
    "load_minimax_h3_image_pipeline": (
        "quantfunc.pipelines.minimax_h3_image",
        "load_minimax_h3_image_pipeline",
    ),
    "build_moss_image_sigmas": ("quantfunc.pipelines.moss_image", "build_moss_image_sigmas"),
    "QuantFuncMOSSImagePipeline": ("quantfunc.pipelines.moss_image", "QuantFuncMOSSImagePipeline"),
    "load_moss_image_pipeline": ("quantfunc.pipelines.moss_image", "load_moss_image_pipeline"),
    "build_flux2_sigmas": ("quantfunc.pipelines.flux2", "build_flux2_sigmas"),
    "QuantFuncFlux2Pipeline": ("quantfunc.pipelines.flux2", "QuantFuncFlux2Pipeline"),
    "load_flux2_pipeline": ("quantfunc.pipelines.flux2", "load_flux2_pipeline"),
    "build_flux3_sigmas": ("quantfunc.pipelines.flux3", "build_flux3_sigmas"),
    "QuantFuncFlux3Pipeline": ("quantfunc.pipelines.flux3", "QuantFuncFlux3Pipeline"),
    "load_flux3_pipeline": ("quantfunc.pipelines.flux3", "load_flux3_pipeline"),
    "build_qwen_image_sigmas": ("quantfunc.pipelines.qwen_image", "build_qwen_image_sigmas"),
    "QuantFuncQwenImagePipeline": ("quantfunc.pipelines.qwen_image", "QuantFuncQwenImagePipeline"),
    "load_qwen_image_pipeline": ("quantfunc.pipelines.qwen_image", "load_qwen_image_pipeline"),
    "build_wan22_sigmas": ("quantfunc.pipelines.wan", "build_wan22_sigmas"),
    "QuantFuncWanPipeline": ("quantfunc.pipelines.wan", "QuantFuncWanPipeline"),
    "load_wan_pipeline": ("quantfunc.pipelines.wan", "load_wan_pipeline"),
    "build_ideogram46_sigmas": ("quantfunc.pipelines.ideogram46", "build_ideogram46_sigmas"),
    "QuantFuncIdeogram46Pipeline": ("quantfunc.pipelines.ideogram46", "QuantFuncIdeogram46Pipeline"),
    "load_ideogram46_pipeline": ("quantfunc.pipelines.ideogram46", "load_ideogram46_pipeline"),
    "build_zimage_sigmas": ("quantfunc.pipelines.zimage", "build_zimage_sigmas"),
    "QuantFuncZImagePipeline": ("quantfunc.pipelines.zimage", "QuantFuncZImagePipeline"),
    "load_zimage_pipeline": ("quantfunc.pipelines.zimage", "load_zimage_pipeline"),
    "build_fibo2_sigmas": ("quantfunc.pipelines.fibo2", "build_fibo2_sigmas"),
    "QuantFuncFibo2Pipeline": ("quantfunc.pipelines.fibo2", "QuantFuncFibo2Pipeline"),
    "load_fibo2_pipeline": ("quantfunc.pipelines.fibo2", "load_fibo2_pipeline"),
    "VIDEO_RESOLUTION_TIERS": ("quantfunc.pipelines.media", "VIDEO_RESOLUTION_TIERS"),
    "VIDEO_ASPECT_RATIOS": ("quantfunc.pipelines.media", "VIDEO_ASPECT_RATIOS"),
    "VideoResolution": ("quantfunc.pipelines.media", "VideoResolution"),
    "resolve_video_resolution": ("quantfunc.pipelines.media", "resolve_video_resolution"),
    "pil_to_tensor": ("quantfunc.pipelines.media", "pil_to_tensor"),
    "export_av_mp4": ("quantfunc.pipelines.media", "export_av_mp4"),
    "ServingPipeline": ("quantfunc.pipelines.serving", "ServingPipeline"),
    "ServingHTTPController": ("quantfunc.pipelines.http_server", "ServingHTTPController"),
    "build_app": ("quantfunc.pipelines.http_server", "build_app"),
    "build_stdlib_server": ("quantfunc.pipelines.http_server", "build_stdlib_server"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"native", "core", "models", "accelerate", "sampling", "enhance", "pipelines", "cli"}
)

__all__ = ["__version__", *sorted(_LAZY_EXPORTS.keys())]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(mod_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f"quantfunc.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'quantfunc' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__) | set(_LAZY_SUBMODULES))
