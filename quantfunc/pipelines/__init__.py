"""Model-specific pipeline loaders, two-stage presets, media helpers, and HTTP serving."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_H3_3D_UPSCALER_FILENAME": (
        "quantfunc.pipelines.h3_upscaler",
        "DEFAULT_H3_3D_UPSCALER_FILENAME",
    ),
    "DEFAULT_H3_3D_UPSCALER_SUBFOLDER": (
        "quantfunc.pipelines.h3_upscaler",
        "DEFAULT_H3_3D_UPSCALER_SUBFOLDER",
    ),
    "DEFAULT_H3_UPSCALER_FILENAME": (
        "quantfunc.pipelines.h3_upscaler",
        "DEFAULT_H3_UPSCALER_FILENAME",
    ),
    "DEFAULT_H3_UPSCALER_REPO": ("quantfunc.pipelines.h3_upscaler", "DEFAULT_H3_UPSCALER_REPO"),
    "DEFAULT_H3_UPSCALER_SUBFOLDER": (
        "quantfunc.pipelines.h3_upscaler",
        "DEFAULT_H3_UPSCALER_SUBFOLDER",
    ),
    "H3_FLEX_SCHEDULES": ("quantfunc.pipelines.minimax_h3", "H3_FLEX_SCHEDULES"),
    "H3_FLEX_STEP_CHOICES": ("quantfunc.pipelines.minimax_h3", "H3_FLEX_STEP_CHOICES"),
    "H3_LATENTS_MEAN": ("quantfunc.pipelines.h3_upscaler", "H3_LATENTS_MEAN"),
    "H3_LATENTS_STD": ("quantfunc.pipelines.h3_upscaler", "H3_LATENTS_STD"),
    "LTX25_STAGE1_DISTILLED_SIGMAS": (
        "quantfunc.pipelines.ltx25",
        "LTX25_STAGE1_DISTILLED_SIGMAS",
    ),
    "LTX25_STAGE2_SIGMAS": ("quantfunc.pipelines.ltx25", "LTX25_STAGE2_SIGMAS"),
    "LTX2NeuralLatentUpscaler": ("quantfunc.pipelines.ltx25", "LTX2NeuralLatentUpscaler"),
    "MiniMaxH3NeuralLatentUpscaler": (
        "quantfunc.pipelines.h3_upscaler",
        "MiniMaxH3NeuralLatentUpscaler",
    ),
    "QuantFuncFibo2Pipeline": ("quantfunc.pipelines.fibo2", "QuantFuncFibo2Pipeline"),
    "QuantFuncFlashVSRPipeline": ("quantfunc.pipelines.vsr", "QuantFuncFlashVSRPipeline"),
    "QuantFuncFlux2Pipeline": ("quantfunc.pipelines.flux2", "QuantFuncFlux2Pipeline"),
    "QuantFuncFlux3Pipeline": ("quantfunc.pipelines.flux3", "QuantFuncFlux3Pipeline"),
    "QuantFuncIdeogram46Pipeline": (
        "quantfunc.pipelines.ideogram46",
        "QuantFuncIdeogram46Pipeline",
    ),
    "QuantFuncKandinskyImageSRPipeline": (
        "quantfunc.pipelines.kandinsky_sr",
        "QuantFuncKandinskyImageSRPipeline",
    ),
    "QuantFuncKandinskyVideoSRPipeline": (
        "quantfunc.pipelines.kandinsky_sr",
        "QuantFuncKandinskyVideoSRPipeline",
    ),
    "QuantFuncMOSSImagePipeline": (
        "quantfunc.pipelines.moss_image",
        "QuantFuncMOSSImagePipeline",
    ),
    "QuantFuncMiniMaxH3ImagePipeline": (
        "quantfunc.pipelines.minimax_h3_image",
        "QuantFuncMiniMaxH3ImagePipeline",
    ),
    "QuantFuncOpenH3RegeneratePipeline": (
        "quantfunc.pipelines.openh3_regenerate",
        "QuantFuncOpenH3RegeneratePipeline",
    ),
    "QuantFuncPSSRPipeline": ("quantfunc.pipelines.pssr", "QuantFuncPSSRPipeline"),
    "QuantFuncQwenImagePipeline": (
        "quantfunc.pipelines.qwen_image",
        "QuantFuncQwenImagePipeline",
    ),
    "QuantFuncRelayVSRPipeline": ("quantfunc.pipelines.vsr", "QuantFuncRelayVSRPipeline"),
    "QuantFuncScail2Pipeline": ("quantfunc.pipelines.scail2", "QuantFuncScail2Pipeline"),
    "QuantFuncSeedVR2Pipeline": ("quantfunc.pipelines.vsr", "QuantFuncSeedVR2Pipeline"),
    "QuantFuncWanPipeline": ("quantfunc.pipelines.wan", "QuantFuncWanPipeline"),
    "QuantFuncZImagePipeline": ("quantfunc.pipelines.zimage", "QuantFuncZImagePipeline"),
    "ServingHTTPController": ("quantfunc.pipelines.http_server", "ServingHTTPController"),
    "ServingPipeline": ("quantfunc.pipelines.serving", "ServingPipeline"),
    "StreamingVideoWriter": ("quantfunc.pipelines.media", "StreamingVideoWriter"),
    "VIDEO_ASPECT_RATIOS": ("quantfunc.pipelines.media", "VIDEO_ASPECT_RATIOS"),
    "VIDEO_RESOLUTION_TIERS": ("quantfunc.pipelines.media", "VIDEO_RESOLUTION_TIERS"),
    "VideoResolution": ("quantfunc.pipelines.media", "VideoResolution"),
    "build_app": ("quantfunc.pipelines.http_server", "build_app"),
    "build_fibo2_sigmas": ("quantfunc.pipelines.fibo2", "build_fibo2_sigmas"),
    "build_flux2_sigmas": ("quantfunc.pipelines.flux2", "build_flux2_sigmas"),
    "build_flux3_sigmas": ("quantfunc.pipelines.flux3", "build_flux3_sigmas"),
    "build_h3_flex_sigmas": ("quantfunc.pipelines.minimax_h3", "build_h3_flex_sigmas"),
    "build_h3_image_sigmas": ("quantfunc.pipelines.minimax_h3_image", "build_h3_image_sigmas"),
    "build_h3_progressive_sigmas": (
        "quantfunc.pipelines.minimax_h3",
        "build_h3_progressive_sigmas",
    ),
    "build_h3_vlm_text_keep_plan": (
        "quantfunc.pipelines.minimax_h3",
        "build_h3_vlm_text_keep_plan",
    ),
    "build_ideogram46_sigmas": ("quantfunc.pipelines.ideogram46", "build_ideogram46_sigmas"),
    "build_minimax_h3_refine_backend": (
        "quantfunc.pipelines.minimax_h3",
        "build_minimax_h3_refine_backend",
    ),
    "build_moss_image_sigmas": ("quantfunc.pipelines.moss_image", "build_moss_image_sigmas"),
    "build_qwen_image_sigmas": ("quantfunc.pipelines.qwen_image", "build_qwen_image_sigmas"),
    "build_scail2_sigmas": ("quantfunc.pipelines.scail2", "build_scail2_sigmas"),
    "build_stdlib_server": ("quantfunc.pipelines.http_server", "build_stdlib_server"),
    "build_wan22_sigmas": ("quantfunc.pipelines.wan", "build_wan22_sigmas"),
    "build_zimage_sigmas": ("quantfunc.pipelines.zimage", "build_zimage_sigmas"),
    "clear_h3_upscaler_cache": ("quantfunc.pipelines.h3_upscaler", "clear_h3_upscaler_cache"),
    "decode_fibo2_latent": ("quantfunc.pipelines.fibo2", "decode_fibo2_latent"),
    "decode_flux2_latent": ("quantfunc.pipelines.flux2", "decode_flux2_latent"),
    "decode_flux3_latent": ("quantfunc.pipelines.flux3", "decode_flux3_latent"),
    "decode_ideogram46_latent": ("quantfunc.pipelines.ideogram46", "decode_ideogram46_latent"),
    "decode_qwen_image_latent": ("quantfunc.pipelines.qwen_image", "decode_qwen_image_latent"),
    "decode_wan22_latent": ("quantfunc.pipelines.wan", "decode_wan22_latent"),
    "decode_zimage_latent": ("quantfunc.pipelines.zimage", "decode_zimage_latent"),
    "encode_fibo2_latent": ("quantfunc.pipelines.fibo2", "encode_fibo2_latent"),
    "encode_flux2_latent": ("quantfunc.pipelines.flux2", "encode_flux2_latent"),
    "encode_flux3_latent": ("quantfunc.pipelines.flux3", "encode_flux3_latent"),
    "encode_h3_conditions_with_select": (
        "quantfunc.pipelines.minimax_h3",
        "encode_h3_conditions_with_select",
    ),
    "encode_h3_image_latent": ("quantfunc.pipelines.minimax_h3", "encode_h3_image_latent"),
    "encode_ideogram46_latent": ("quantfunc.pipelines.ideogram46", "encode_ideogram46_latent"),
    "encode_qwen3_vl_pre_norm": (
        "quantfunc.pipelines.qwenimage21",
        "encode_qwen3_vl_pre_norm",
    ),
    "encode_qwen_image_latent": ("quantfunc.pipelines.qwen_image", "encode_qwen_image_latent"),
    "encode_wan22_latent": ("quantfunc.pipelines.wan", "encode_wan22_latent"),
    "encode_zimage_latent": ("quantfunc.pipelines.zimage", "encode_zimage_latent"),
    "ensure_deterministic_scheduler": (
        "quantfunc.pipelines.ltx25",
        "ensure_deterministic_scheduler",
    ),
    "extract_scail2_mask_to_28ch": ("quantfunc.pipelines.scail2", "extract_scail2_mask_to_28ch"),
    "export_av_mp4": ("quantfunc.pipelines.media", "export_av_mp4"),
    "handoff_h3_progressive_av": (
        "quantfunc.pipelines.minimax_h3",
        "handoff_h3_progressive_av",
    ),
    "load_fibo2_pipeline": ("quantfunc.pipelines.fibo2", "load_fibo2_pipeline"),
    "load_flux2_pipeline": ("quantfunc.pipelines.flux2", "load_flux2_pipeline"),
    "load_flux3_pipeline": ("quantfunc.pipelines.flux3", "load_flux3_pipeline"),
    "load_ideogram46_pipeline": ("quantfunc.pipelines.ideogram46", "load_ideogram46_pipeline"),
    "load_kandinsky_imagesr_pipeline": (
        "quantfunc.pipelines.kandinsky_sr",
        "load_kandinsky_imagesr_pipeline",
    ),
    "load_kandinsky_vsr_pipeline": (
        "quantfunc.pipelines.kandinsky_sr",
        "load_kandinsky_vsr_pipeline",
    ),
    "load_krea2_pipeline": ("quantfunc.pipelines.krea2", "load_krea2_pipeline"),
    "load_ltx25_pipeline": ("quantfunc.pipelines.ltx25", "load_ltx25_pipeline"),
    "load_minimax_h3_image_pipeline": (
        "quantfunc.pipelines.minimax_h3_image",
        "load_minimax_h3_image_pipeline",
    ),
    "load_minimax_h3_pipeline": ("quantfunc.pipelines.minimax_h3", "load_minimax_h3_pipeline"),
    "load_moss_image_pipeline": ("quantfunc.pipelines.moss_image", "load_moss_image_pipeline"),
    "load_openh3_regenerate_pipeline": (
        "quantfunc.pipelines.openh3_regenerate",
        "load_openh3_regenerate_pipeline",
    ),
    "load_pssr_pipeline": ("quantfunc.pipelines.pssr", "load_pssr_pipeline"),
    "load_qwen_image_pipeline": ("quantfunc.pipelines.qwen_image", "load_qwen_image_pipeline"),
    "load_qwenimage21_pipeline": ("quantfunc.pipelines.qwenimage21", "load_qwenimage21_pipeline"),
    "load_scail2_pipeline": ("quantfunc.pipelines.scail2", "load_scail2_pipeline"),
    "load_wan_pipeline": ("quantfunc.pipelines.wan", "load_wan_pipeline"),
    "load_zimage_pipeline": ("quantfunc.pipelines.zimage", "load_zimage_pipeline"),
    "make_krea2_two_stage_stages": ("quantfunc.pipelines.krea2", "make_krea2_two_stage_stages"),
    "make_ltx25_two_stage_stages": ("quantfunc.pipelines.ltx25", "make_ltx25_two_stage_stages"),
    "make_minimax_h3_two_stage_stages": (
        "quantfunc.pipelines.minimax_h3",
        "make_minimax_h3_two_stage_stages",
    ),
    "pil_to_tensor": ("quantfunc.pipelines.media", "pil_to_tensor"),
    "resolve_h3_upscaler_path": ("quantfunc.pipelines.h3_upscaler", "resolve_h3_upscaler_path"),
    "resolve_video_resolution": ("quantfunc.pipelines.media", "resolve_video_resolution"),
    "reuse_h3_stage2_conditioning": (
        "quantfunc.pipelines.minimax_h3",
        "reuse_h3_stage2_conditioning",
    ),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "fibo2",
        "flux2",
        "flux3",
        "h3_upscaler",
        "http_server",
        "ideogram46",
        "kandinsky_sr",
        "krea2",
        "ltx25",
        "media",
        "minimax_h3",
        "minimax_h3_image",
        "moss_image",
        "openh3_regenerate",
        "pssr",
        "qwen_image",
        "qwenimage21",
        "scail2",
        "serving",
        "vsr",
        "wan",
        "zimage",
    }
)

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))
