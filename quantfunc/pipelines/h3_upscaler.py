"""L4 LatentBundle adapter over L2 ``QuantFuncH3LatentUpscalerModel``."""

from __future__ import annotations

from typing import Any

from quantfunc.models.upscalers import h3_latent_upscaler as _h3_model_mod
from quantfunc.models.upscalers.h3_latent_upscaler import (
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
from quantfunc.native._facade import build_symbol_owner_map, install_facade
from quantfunc.sampling.bundle import LatentBundle


class MiniMaxH3NeuralLatentUpscaler(QuantFuncH3LatentUpscalerModel):
    """L4 ``LatentUpscaler`` adapter unwrapping ``LatentBundle`` onto L2 ``QuantFuncH3LatentUpscalerModel``."""

    def __call__(
        self,
        bundle: LatentBundle,
        *,
        target_height: int | None = None,
        target_width: int | None = None,
        **kwargs: Any,
    ) -> LatentBundle:
        del kwargs
        video = bundle.video_or_image
        out = self.upscale_tensor(
            video,
            target_height=target_height,
            target_width=target_width,
        )
        new_meta = dict(bundle.meta)
        new_meta["reference_latent"] = video
        return LatentBundle(video_or_image=out, audio=bundle.audio, meta=new_meta)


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
    "MiniMaxH3NeuralLatentUpscaler",
    "clear_h3_upscaler_cache",
    "resolve_h3_upscaler_path",
]

_OWNERS = build_symbol_owner_map(_h3_model_mod)
_OWNERS.pop("MiniMaxH3NeuralLatentUpscaler", None)
_OWNERS.pop("LatentBundle", None)
install_facade(__name__, _OWNERS, default_owner=_h3_model_mod)
