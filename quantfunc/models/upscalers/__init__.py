"""L2 neural/native latent upscaler models (pure torch.Tensor interface, zero L3 imports)."""

from __future__ import annotations

from .h3_latent_upscaler import (
    DEFAULT_CHUNK_FRAMES,
    DEFAULT_H3_3D_UPSCALER_FILENAME,
    DEFAULT_H3_3D_UPSCALER_SUBFOLDER,
    DEFAULT_H3_UPSCALER_FILENAME,
    DEFAULT_H3_UPSCALER_REPO,
    DEFAULT_H3_UPSCALER_SUBFOLDER,
    H3_LATENTS_MEAN,
    H3_LATENTS_STD,
    SHARPNESS_DEFAULT,
    SHARPNESS_MAX,
    SHARPNESS_MIN,
    VALID_UPSCALER_BACKENDS,
    QuantFuncH3LatentUpscalerModel,
    clear_h3_upscaler_cache,
    resolve_h3_upscaler_path,
)

__all__ = [
    "DEFAULT_CHUNK_FRAMES",
    "DEFAULT_H3_3D_UPSCALER_FILENAME",
    "DEFAULT_H3_3D_UPSCALER_SUBFOLDER",
    "DEFAULT_H3_UPSCALER_FILENAME",
    "DEFAULT_H3_UPSCALER_REPO",
    "DEFAULT_H3_UPSCALER_SUBFOLDER",
    "H3_LATENTS_MEAN",
    "H3_LATENTS_STD",
    "SHARPNESS_DEFAULT",
    "SHARPNESS_MAX",
    "SHARPNESS_MIN",
    "VALID_UPSCALER_BACKENDS",
    "QuantFuncH3LatentUpscalerModel",
    "clear_h3_upscaler_cache",
    "resolve_h3_upscaler_path",
]
