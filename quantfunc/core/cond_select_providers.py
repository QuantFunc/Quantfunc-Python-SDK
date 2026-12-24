"""Thin zero-shadow facade for decomposed L1 condition-selection providers (quantfunc/core/_cond_select/)."""

from __future__ import annotations

from quantfunc.native._facade import build_symbol_owner_map, install_facade

from ._cond_select import (
    audio_provider as _audio_provider,
    motion_mb as _motion_mb,
    spatial_anchor as _spatial_anchor,
    ycbcra_dct as _ycbcra_dct,
)

__all__ = [
    "NativeMacroblockProvider",
    "CustomMaskProvider",
    "resolve_mask_provider",
    "submit_condition_masks",
    "compute_condition_masks_parallel",
    "clear_native_mb_cache",
    "NativeAudioCodecProvider",
    "CustomAudioMaskProvider",
    "resolve_audio_mask_provider",
    "submit_audio_condition_masks",
    "compute_audio_condition_masks_parallel",
    "clear_native_audio_cache",
    "ProvenancePayload",
    "ProvenanceRegistry",
    "estimate_compact_provenance_bytes",
    "encode_compact_provenance_payload",
    "compute_image_latent_fingerprint",
    "SMALL_REF_EXEMPT_TOKENS",
    "SMALL_REF_EXEMPT_MAX_PIXELS",
    "MULTI_REF_MIN_KEEP_RATIO",
    "AUTO_BIND_MIN_DROP_FRAC",
    "build_spatial_anchor_mask",
    "is_small_ref_exempt",
    "apply_multi_ref_fair_quota",
]

_OWNERS = build_symbol_owner_map(_ycbcra_dct, _motion_mb, _spatial_anchor, _audio_provider)
for _alias in ("_y", "_mb", "_sa"):
    _OWNERS.pop(_alias, None)
# Route ycbcra_dct-owned symbols explicitly (for tests monkeypatching cache/numpy/torch helpers)
for _sym in (
    "_NATIVE_MB_CACHE_LOCK",
    "_NATIVE_MB_SCORE_CACHE",
    "_compute_pixels_content_digest",
    "_compute_intra_macroblock_signals",
    "_compute_intra_ycbcra_macroblock_signals",
    "_to_numpy_array",
    "_try_import_torch",
    "_import_numpy",
    "_release_cuda_cache_if_needed",
    "_PROVENANCE_MAX_ENTRY_BYTES",
    "_PROVENANCE_MAX_TOTAL_BYTES",
    "ProvenancePayload",
    "ProvenanceRegistry",
):
    if hasattr(_ycbcra_dct, _sym):
        _OWNERS[_sym] = _ycbcra_dct
for _sym in (
    "_compute_inter_macroblock_signals",
    "_select_gpu_execution",
    "_compute_signals_torch",
):
    if hasattr(_motion_mb, _sym):
        _OWNERS[_sym] = _motion_mb
for _sym in (
    "_NATIVE_AUDIO_CACHE_LOCK",
    "_NATIVE_AUDIO_SCORE_CACHE",
    "_select_audio_execution_device",
):
    if hasattr(_audio_provider, _sym):
        _OWNERS[_sym] = _audio_provider

install_facade(__name__, _OWNERS, default_owner=_spatial_anchor)
