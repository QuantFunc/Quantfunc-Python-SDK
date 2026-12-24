"""Standalone MiniMax-H3 video/image VAE facade over ``quantfunc.models._h3_vae``."""

from __future__ import annotations

import sys

from quantfunc.models._h3_vae import (
    audio_vae as _audio_vae,
    header_probe as _header_probe,
    image_vae as _image_vae,
    video_vae as _video_vae,
)
from quantfunc.models._h3_vae.audio_vae import *  # noqa: F403
from quantfunc.models._h3_vae.header_probe import *  # noqa: F403
from quantfunc.models._h3_vae.image_vae import *  # noqa: F403
from quantfunc.models._h3_vae.video_vae import *  # noqa: F403
from quantfunc.native._facade import build_symbol_owner_map, install_facade

__all__ = [
    "AutoencoderKLOutput",
    "CausalConv3d",
    "DEFAULT_LATENTS_MEAN",
    "DEFAULT_LATENTS_STD",
    "DecoderOutput",
    "DiagonalGaussianDistribution",
    "EncoderFCN3D",
    "H3VAECheckpointInfo",
    "H3VaeSpec",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "QuantFuncMiniMaxH3VideoVAE",
    "TemporalIsolatedGroupNorm",
    "detect_minimax_h3_vae_checkpoint",
    "resolve_vae_backend",
    "resolve_vae_compute_dtype",
]

_SUBMODULES = (_header_probe, _image_vae, _audio_vae, _video_vae)
_SYMBOL_OWNERS = build_symbol_owner_map(*_SUBMODULES)
# Pin monkeypatched symbols to their exact runtime consumer submodules.
for _sym in (
    "load_lib",
    "has_ready_so",
    "has_native_vae_api",
    "has_native_vae_encode_api",
    "bind_optional_vae_encode",
    "resolve_effective_engine_version",
    "describe_engine_version",
    "last_err",
    "sync_native_auth_config",
    "resolve_auth",
    "_NativeVaeHandle",
    "_LazyNativeVaeHandle",
    "_native_loader",
    "_DEFAULT_LOAD_LIB",
):
    _SYMBOL_OWNERS[_sym] = _audio_vae
for _sym in (
    "build_nd_rope_table",
    "build_periodic_3d_rope_for_grid",
    "build_shifted_window_3d_plan",
    "fused_int8_attention",
    "fused_rms_rope_split_half",
    "fused_fp16_conv3d",
    "fused_group_norm_silu_pad3d",
    "can_use_kitchen_conv3d_ndhwc",
    "linear_with_fused_act",
    "plan_ffn_chunk_rows",
    "plan_tile_batch",
    "plan_temporal_chunk",
    "next_oom_spatial_tile",
    "next_oom_temporal_chunk",
    "run_with_oom_backoff",
    "compute_vram_budget",
    "query_device_memory",
):
    _SYMBOL_OWNERS[_sym] = _image_vae
for _sym in ("open_safetensors_header_with_slices",):
    _SYMBOL_OWNERS[_sym] = _header_probe
for _sym in ("resolve_checkpoint", "cleanup_on_oom"):
    _SYMBOL_OWNERS[_sym] = _video_vae

install_facade(__name__, _SYMBOL_OWNERS, default_owner=_video_vae)
