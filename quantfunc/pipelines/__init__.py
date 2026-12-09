"""Model-specific pipeline loaders, two-stage presets, media helpers, and HTTP serving."""

from __future__ import annotations

from quantfunc.pipelines.h3_upscaler import (
    DEFAULT_H3_UPSCALER_FILENAME,
    DEFAULT_H3_UPSCALER_REPO,
    DEFAULT_H3_UPSCALER_SUBFOLDER,
    H3_LATENTS_MEAN,
    H3_LATENTS_STD,
    MiniMaxH3NeuralLatentUpscaler,
    clear_h3_upscaler_cache,
    resolve_h3_upscaler_path,
)
from quantfunc.pipelines.http_server import (
    ServingHTTPController,
    build_app,
    build_stdlib_server,
)
from quantfunc.pipelines.krea2 import load_krea2_pipeline, make_krea2_two_stage_stages
from quantfunc.pipelines.ltx25 import (
    LTX25_STAGE1_DISTILLED_SIGMAS,
    LTX25_STAGE2_SIGMAS,
    LTX2NeuralLatentUpscaler,
    ensure_deterministic_scheduler,
    load_ltx25_pipeline,
    make_ltx25_two_stage_stages,
)
from quantfunc.pipelines.media import (
    VIDEO_ASPECT_RATIOS,
    VIDEO_RESOLUTION_TIERS,
    VideoResolution,
    export_av_mp4,
    pil_to_tensor,
    resolve_video_resolution,
)
from quantfunc.pipelines.minimax_h3 import (
    H3_FLEX_SCHEDULES,
    H3_FLEX_STEP_CHOICES,
    build_h3_flex_sigmas,
    build_h3_vlm_text_keep_plan,
    encode_h3_conditions_with_select,
    encode_h3_image_latent,
    load_minimax_h3_pipeline,
    make_minimax_h3_two_stage_stages,
    reuse_h3_stage2_conditioning,
)
from quantfunc.pipelines.minimax_h3_image import (
    QuantFuncMiniMaxH3ImagePipeline,
    build_h3_image_sigmas,
    load_minimax_h3_image_pipeline,
)
from quantfunc.pipelines.moss_image import (
    QuantFuncMOSSImagePipeline,
    build_moss_image_sigmas,
    load_moss_image_pipeline,
)
from quantfunc.pipelines.qwenimage21 import encode_qwen3_vl_pre_norm, load_qwenimage21_pipeline
from quantfunc.pipelines.serving import ServingPipeline

__all__ = [
    "DEFAULT_H3_UPSCALER_FILENAME",
    "DEFAULT_H3_UPSCALER_REPO",
    "DEFAULT_H3_UPSCALER_SUBFOLDER",
    "H3_FLEX_SCHEDULES",
    "H3_FLEX_STEP_CHOICES",
    "H3_LATENTS_MEAN",
    "H3_LATENTS_STD",
    "LTX25_STAGE1_DISTILLED_SIGMAS",
    "LTX25_STAGE2_SIGMAS",
    "LTX2NeuralLatentUpscaler",
    "MiniMaxH3NeuralLatentUpscaler",
    "QuantFuncMOSSImagePipeline",
    "QuantFuncMiniMaxH3ImagePipeline",
    "ServingHTTPController",
    "ServingPipeline",
    "VIDEO_ASPECT_RATIOS",
    "VIDEO_RESOLUTION_TIERS",
    "VideoResolution",
    "build_app",
    "build_h3_flex_sigmas",
    "build_h3_image_sigmas",
    "build_h3_vlm_text_keep_plan",
    "build_moss_image_sigmas",
    "build_stdlib_server",
    "clear_h3_upscaler_cache",
    "encode_h3_conditions_with_select",
    "encode_h3_image_latent",
    "encode_qwen3_vl_pre_norm",
    "ensure_deterministic_scheduler",
    "export_av_mp4",
    "load_krea2_pipeline",
    "load_ltx25_pipeline",
    "load_minimax_h3_image_pipeline",
    "load_minimax_h3_pipeline",
    "load_moss_image_pipeline",
    "load_qwenimage21_pipeline",
    "make_krea2_two_stage_stages",
    "make_ltx25_two_stage_stages",
    "make_minimax_h3_two_stage_stages",
    "pil_to_tensor",
    "resolve_h3_upscaler_path",
    "resolve_video_resolution",
    "reuse_h3_stage2_conditioning",
]
