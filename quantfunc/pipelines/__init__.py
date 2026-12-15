"""Model-specific pipeline loaders, two-stage presets, media helpers, and HTTP serving."""

from __future__ import annotations

from quantfunc.pipelines.fibo2 import (
    QuantFuncFibo2Pipeline,
    build_fibo2_sigmas,
    decode_fibo2_latent,
    encode_fibo2_latent,
    load_fibo2_pipeline,
)
from quantfunc.pipelines.flux2 import (
    QuantFuncFlux2Pipeline,
    build_flux2_sigmas,
    decode_flux2_latent,
    encode_flux2_latent,
    load_flux2_pipeline,
)
from quantfunc.pipelines.flux3 import (
    QuantFuncFlux3Pipeline,
    build_flux3_sigmas,
    decode_flux3_latent,
    encode_flux3_latent,
    load_flux3_pipeline,
)
from quantfunc.pipelines.h3_upscaler import (
    DEFAULT_H3_3D_UPSCALER_FILENAME,
    DEFAULT_H3_3D_UPSCALER_SUBFOLDER,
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
from quantfunc.pipelines.ideogram46 import (
    QuantFuncIdeogram46Pipeline,
    build_ideogram46_sigmas,
    decode_ideogram46_latent,
    encode_ideogram46_latent,
    load_ideogram46_pipeline,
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
    build_h3_progressive_sigmas,
    build_h3_vlm_text_keep_plan,
    build_minimax_h3_refine_backend,
    encode_h3_conditions_with_select,
    encode_h3_image_latent,
    handoff_h3_progressive_av,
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
from quantfunc.pipelines.openh3_regenerate import (
    QuantFuncOpenH3RegeneratePipeline,
    load_openh3_regenerate_pipeline,
)
from quantfunc.pipelines.pssr import QuantFuncPSSRPipeline, load_pssr_pipeline
from quantfunc.pipelines.qwen_image import (
    QuantFuncQwenImagePipeline,
    build_qwen_image_sigmas,
    decode_qwen_image_latent,
    encode_qwen_image_latent,
    load_qwen_image_pipeline,
)
from quantfunc.pipelines.qwenimage21 import encode_qwen3_vl_pre_norm, load_qwenimage21_pipeline
from quantfunc.pipelines.serving import ServingPipeline
from quantfunc.pipelines.vsr import (
    QuantFuncFlashVSRPipeline,
    QuantFuncRelayVSRPipeline,
    QuantFuncSeedVR2Pipeline,
)
from quantfunc.pipelines.wan import (
    QuantFuncWanPipeline,
    build_wan22_sigmas,
    decode_wan22_latent,
    encode_wan22_latent,
    load_wan_pipeline,
)
from quantfunc.pipelines.zimage import (
    QuantFuncZImagePipeline,
    build_zimage_sigmas,
    decode_zimage_latent,
    encode_zimage_latent,
    load_zimage_pipeline,
)

__all__ = [
    "DEFAULT_H3_3D_UPSCALER_FILENAME",
    "DEFAULT_H3_3D_UPSCALER_SUBFOLDER",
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
    "QuantFuncFibo2Pipeline",
    "QuantFuncFlashVSRPipeline",
    "QuantFuncFlux2Pipeline",
    "QuantFuncFlux3Pipeline",
    "QuantFuncIdeogram46Pipeline",
    "QuantFuncMOSSImagePipeline",
    "QuantFuncMiniMaxH3ImagePipeline",
    "QuantFuncOpenH3RegeneratePipeline",
    "QuantFuncPSSRPipeline",
    "QuantFuncQwenImagePipeline",
    "QuantFuncRelayVSRPipeline",
    "QuantFuncSeedVR2Pipeline",
    "QuantFuncWanPipeline",
    "QuantFuncZImagePipeline",
    "ServingHTTPController",
    "ServingPipeline",
    "VIDEO_ASPECT_RATIOS",
    "VIDEO_RESOLUTION_TIERS",
    "VideoResolution",
    "build_app",
    "build_fibo2_sigmas",
    "build_flux2_sigmas",
    "build_flux3_sigmas",
    "build_h3_flex_sigmas",
    "build_h3_image_sigmas",
    "build_h3_progressive_sigmas",
    "build_h3_vlm_text_keep_plan",
    "build_ideogram46_sigmas",
    "build_minimax_h3_refine_backend",
    "build_moss_image_sigmas",
    "build_qwen_image_sigmas",
    "build_stdlib_server",
    "build_wan22_sigmas",
    "build_zimage_sigmas",
    "clear_h3_upscaler_cache",
    "decode_fibo2_latent",
    "decode_flux2_latent",
    "decode_flux3_latent",
    "decode_ideogram46_latent",
    "decode_qwen_image_latent",
    "decode_wan22_latent",
    "decode_zimage_latent",
    "encode_fibo2_latent",
    "encode_flux2_latent",
    "encode_flux3_latent",
    "encode_h3_conditions_with_select",
    "encode_h3_image_latent",
    "encode_ideogram46_latent",
    "encode_qwen3_vl_pre_norm",
    "encode_qwen_image_latent",
    "encode_wan22_latent",
    "encode_zimage_latent",
    "ensure_deterministic_scheduler",
    "export_av_mp4",
    "handoff_h3_progressive_av",
    "load_fibo2_pipeline",
    "load_flux2_pipeline",
    "load_flux3_pipeline",
    "load_ideogram46_pipeline",
    "load_krea2_pipeline",
    "load_ltx25_pipeline",
    "load_minimax_h3_image_pipeline",
    "load_minimax_h3_pipeline",
    "load_moss_image_pipeline",
    "load_openh3_regenerate_pipeline",
    "load_pssr_pipeline",
    "load_qwen_image_pipeline",
    "load_qwenimage21_pipeline",
    "load_wan_pipeline",
    "load_zimage_pipeline",
    "make_krea2_two_stage_stages",
    "make_ltx25_two_stage_stages",
    "make_minimax_h3_two_stage_stages",
    "pil_to_tensor",
    "resolve_h3_upscaler_path",
    "resolve_video_resolution",
    "reuse_h3_stage2_conditioning",
]
