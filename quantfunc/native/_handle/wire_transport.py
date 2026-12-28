"""L0 JSON allowlists, validation, live handle registry, deferred C destroys, and auth/bundle sync."""

from __future__ import annotations

import atexit
import base64
import binascii
import contextlib
import ctypes
import hashlib
import json
import math
import operator
import os
import secrets
import stat
import struct
import sys
import threading
import types
import urllib.parse
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..capi import (
    _QF_AUTH_CONFIG_V1_SIZE,
    _QF_AUTH_CONFIG_V2_SIZE,
    QF_ERR_AUTH,
    QF_ERR_BUSY,
    QF_ERR_CANCELLED,
    QF_ERR_INTERNAL,
    QF_ERR_INVALID_ARG,
    QF_ERR_OOM,
    QF_MAX_STEP_REFS,
    QF_OK,
    QF_UINT64_MAX,
    QF_UPSCALE_MAX_PLANNED_TILES,
    QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD,
    QF_VAE_COLOR_RAW,
    QF_VAE_COLOR_RGB_01,
    QF_VAE_COLOR_RGB_NEG1_1,
    QF_VAE_COLOR_RGB_U8,
    QF_VAE_ENC_FLAGS_KNOWN_MASK,
    QF_VAE_LAYOUT_BCTHW,
    QF_VAE_TEMPORAL_AUTO,
    ColdNeed,
    QFAudioVaeCreateParams,
    QFAudioVaeDecodeExParams,
    QFAudioVaeEncodeExParams,
    QFAudioVaeInfo,
    QFAuthConfig,
    QFDeviceCaps,
    QFHardwareIdsInfo,
    QFLicenseTierInfo,
    QFSessionBeginParams,
    QFStepAvParams,
    QFStepParams,
    QFStepRefsParams,
    QFStepRoi,
    QFStepVsrParams,
    QFUpscalerCreateParams,
    QFUpscalerRunParams,
    QFUpscaleTilePlanParams,
    QFVaeCreateParams,
    QFVaeDecodeBatchParams,
    QFVaeDecodeParams,
    QFVaeEncodeParams,
    QFVramEstimate,
    QFXfmCreateParams,
)
from ..errors import (
    LORA_CONVERT_HINT,
    LORA_CONVERT_URL,
    LORA_DOCS_HINT,
    InvalidArgError,
    UnsupportedError,
    raise_for_status,
    status_to_exception,
)
from ..installer import (
    _canon_cache_path,
    _is_reparse_point,
    _open_regular_ro_nonblock,
    validate_https_url,
)
from ..loader import (
    _bind_optional_vae_encode,
    _parse_marker_version,
    bind_optional_audio_vae,
    bind_optional_audio_vae_ex,
    bind_optional_commercial_trust,
    bind_optional_upscaler,
    bind_optional_vsr,
    describe_engine_version,
    device_supports_native_bf16,
    has_native_audio_vae_ex_api,
    has_native_hardware_ids_api,
    has_native_license_tier_api,
    has_native_upscaler_api,
    has_native_vae_api,
    has_native_vae_encode_api,
    has_native_vsr_api,
    last_err,
    resolve_effective_engine_version,
)


MAX_CREATE_JSON_BYTES = 256 * 1024


MAX_SESSION_JSON_BYTES = 1024 * 1024


MAX_API_JSON_DEPTH = 16


_WIRE_QUALITY_RATIO_KEY = "cat_keep_ratio"


CREATE_CONFIG_ALLOWLIST: frozenset[str] = frozenset(
    {
        "model_arch",
        "config_path",
        "connectors_path",
        "attention_backend",
        "offload_mode",
        "pinned_memory",
        "vram_budget_mb",
        "act_scale_g32",
        "glu_fuse",
        "server_url",
        "api_key",
        "cache_dir",
        "keep_host_backup",
        "parallel",
        "pssr_draft_path",
        "pssr_empty_context_path",
        "sharp_branches_path",
        "aux_weights_path",
        "prompt_weights_path",
        "upscale_factor",
        "lq_proj_mode",
        "license_path",
        "weight_bit_mode",
    }
)


VALID_KEEP_HOST_BACKUP_POLICIES: frozenset[str] = frozenset({"off", "auto", "on"})


VALID_LQ_PROJ_MODES: frozenset[str] = frozenset({"causal", "buffer"})


VALID_WEIGHT_BIT_MODES: frozenset[str] = frozenset({"auto", "w4", "a4w3", "a4w2"})


V030_CREATE_CONFIG_KEYS: frozenset[str] = frozenset({"weight_bit_mode"})


FORBIDDEN_CREATE_KEYS: frozenset[str] = frozenset(
    {
        "cache_mode",
        "cache_thresh",
        "step_cache",
        "block_cache",
        "step_cache_thresh",
        "block_cache_thresh",
        "step_cache_diff_beta",
        _WIRE_QUALITY_RATIO_KEY,
        "cat_external_signal",
        "sparse",
        "sparse_cdf",
        "sol",
        "sol_s2",
        "s2_cubin_path",
        "quality",
        "video_enhance",
        "audio_enhance",
        "kernel_plugin_path",
        "denoise_only",
        "transformer_precision",
        "lora",
        "controlnet",
        "tiled_vae",
        "text_precision",
        "cpu_offload",
        "layer_offload",
    }
)


SESSION_OPTIONS_ALLOWLIST: frozenset[str] = frozenset(
    {
        "attention_backend",
        "step_cache_thresh",
        "block_cache_thresh",
        _WIRE_QUALITY_RATIO_KEY,
        "cat_external_signal",
        "sparse",
        "num_frames",
        "fps",
        "audio_dims",
        "av_sigma_shift_video",
        "av_sigma_shift_audio",
        "av_unprocessed_ctx",
        "av_conds",
        "text_vision_row_ranges",
        "frame_t_scales",
        "audio_frame_t_scales",
        "stg_blocks",
        "disable_av_cross_attn",
        "audio_ref_step_gating",
        "audio_cond_noise_aug",
        "idle_timeout_ms",
        "sample_sigmas",
        "rope_options",
        "ref_latents_method",
        "context_attention_biases",
        "text_keep_plan",
        "step_ref_keep_masks",
        "cond_select_schedule",
        "guidance",
        "attn_head_chunks",
        "additional_t_cond",
        "release_on_last_step",
        "peer_policy",
        "sharp_strength",
        "freeze_clean_audio",
        "video_cond_noise_aug",
        "hyperflow_endpoint_mode",
        "vsr_lcsa",
        "vsr_tile_index",
        "parallel_rank_pin",
        "refine_step_pct",
        "refine_algo",
        "refine_step_anchor",
        "cfg_context_pairs",
        "refine_steps",
        "prefix_2x",
        "cuda_graph_mode",
        "allow_empty_ref_step",
        "ref_mask_flag",
        "step_cache_diff_beta",
    }
)


V028_CREATE_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "parallel",
        "pssr_draft_path",
        "pssr_empty_context_path",
        "sharp_branches_path",
        "aux_weights_path",
        "prompt_weights_path",
        "upscale_factor",
        "lq_proj_mode",
        "license_path",
    }
)


V028_SESSION_KEYS: frozenset[str] = frozenset(
    {
        "sharp_strength",
        "freeze_clean_audio",
        "video_cond_noise_aug",
        "hyperflow_endpoint_mode",
        "vsr_lcsa",
        "vsr_tile_index",
        "parallel_rank_pin",
        "refine_step_pct",
        "refine_algo",
        "refine_step_anchor",
    }
)


MIN_ENGINE_VERSION_FOR_V028_FEATURES: tuple[int, int, int] = (0, 0, 28)


MIN_ENGINE_VERSION_FOR_MULTIGPU: tuple[int, int, int] = (0, 0, 28)


V030_SESSION_KEYS: frozenset[str] = frozenset(
    {
        "cfg_context_pairs",
        "refine_steps",
        "prefix_2x",
        "cuda_graph_mode",
        "allow_empty_ref_step",
    }
)


MAX_REFINE_STEPS: int = 64


VALID_PREFIX_2X_MODES: frozenset[str] = frozenset({"auto", "on", "off"})


VALID_CUDA_GRAPH_MODES: frozenset[str] = frozenset({"auto", "on", "off"})


MIN_ENGINE_VERSION_FOR_V030_FEATURES: tuple[int, int, int] = (0, 0, 30)


V031_SESSION_KEYS: frozenset[str] = frozenset(
    {
        "ref_mask_flag",
        "step_cache_diff_beta",
    }
)


MIN_ENGINE_VERSION_FOR_V031_FEATURES: tuple[int, int, int] = (0, 0, 31)


SCAIL2_AV_COND_KINDS: frozenset[str] = frozenset(
    {
        "ref_latent",
        "pose_latent",
        "ref_mask",
        "driving_mask",
        "clip_vision_fea",
    }
)


MAX_SCAIL2_AV_CONDS: int = 16


MAX_CFG_CONTEXT_PAIRS: int = 64


CFG_CONTEXT_PAIR_SUBKEY_ALLOWLIST: frozenset[str] = frozenset(
    {"pair_key", "seq0", "seq1", "key_b0", "key_b1"}
)


DEFAULT_REFINE_ALGO: str = "int8convrot"


VALID_REFINE_ALGOS: frozenset[str] = frozenset({DEFAULT_REFINE_ALGO})


VALID_REFINE_STEP_ANCHORS: frozenset[str] = frozenset({"auto", "first", "last", "ends"})


VALID_HYPERFLOW_ENDPOINT_MODES: frozenset[str] = frozenset({"auto", "on", "off"})


VSR_LCSA_SUBKEY_ALLOWLIST: frozenset[str] = frozenset(
    {"topk_ratio", "kv_ratio", "local_range", "is_full_block"}
)


_MAX_PARALLEL_WORLD: int = 8


_V028_MODEL_ARCHES: frozenset[str] = frozenset({"pssr", "seedvr2", "relayvsr", "flashvsr"})


TRACK2_IMAGE_SESSION_KEYS: frozenset[str] = frozenset(
    {
        "sample_sigmas",
        "rope_options",
        "ref_latents_method",
        "context_attention_biases",
    }
)


MIN_ENGINE_VERSION_FOR_SESSION_KEYS: tuple[int, int, int] = (0, 0, 25)


T16_COND_SELECT_SESSION_KEYS: frozenset[str] = frozenset(
    {
        "text_keep_plan",
        "step_ref_keep_masks",
        "cond_select_schedule",
    }
)


MIN_ENGINE_VERSION_FOR_COND_SELECT: tuple[int, int, int] = (0, 0, 26)


V027_FLUX_SESSION_KEYS: frozenset[str] = frozenset({"guidance", "attn_head_chunks"})


V027_QWEN_IMAGE_SESSION_KEYS: frozenset[str] = frozenset({"additional_t_cond"})


DUAL_XFM_SESSION_KEYS: frozenset[str] = frozenset({"release_on_last_step", "peer_policy"})


V027_SESSION_KEYS: frozenset[str] = (
    V027_FLUX_SESSION_KEYS | V027_QWEN_IMAGE_SESSION_KEYS | DUAL_XFM_SESSION_KEYS
)


VALID_PEER_POLICIES: frozenset[str] = frozenset({"auto", "stage_split", "co_resident_pair"})


MIN_ENGINE_VERSION_FOR_V027_FEATURES: tuple[int, int, int] = (0, 0, 27)


MIN_ENGINE_VERSION_FOR_DUAL_XFM: tuple[int, int, int] = (0, 0, 27)


MAX_COND_KEEP_TOKENS: int = 262144


MAX_LTX25_AUDIO_ROWS: int = 65536


MAX_TEXT_KEEP_TOKENS: int = 65536


MAX_STEP_REF_MASK_TOKENS: int = 65536


MAX_DENSE_TAIL_STEPS: int = 1024


VALID_LORA_SCOPES: frozenset[str] = frozenset(
    {"auto", "all", "ref_only", "ref_visual_only", "ref_audio_only"}
)


V027_LORA_SCOPES: frozenset[str] = frozenset({"ref_audio_only"})


_TEXT_KEEP_PLAN_KEYS: frozenset[str] = frozenset({"orig_len", "keep_mask_b64", "already_compacted"})


_STEP_REF_KEEP_MASK_KEYS: frozenset[str] = frozenset({"orig_tokens", "keep_mask_b64"})


_COND_SELECT_SCHEDULE_KEYS: frozenset[str] = frozenset({"mode", "dense_tail_steps"})


_COND_SELECT_SCHEDULE_MODES: frozenset[str] = frozenset({"static", "prefix_sparse_tail_full"})


_MAX_COND_KEEP_B64_LEN: int = (((MAX_COND_KEEP_TOKENS + 7) // 8 + 2) // 3) * 4


ROPE_OPTIONS_SUBKEY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "scale_x",
        "scale_y",
        "shift_t",
        "shift_y",
        "shift_x",
    }
)


WAN_ROPE_OPTION_SUBKEYS: frozenset[str] = ROPE_OPTIONS_SUBKEY_ALLOWLIST | frozenset({"scale_t"})


V027_EXTENDED_ROPE_OPTION_SUBKEYS: frozenset[str] = frozenset({"scale_t"})


REF_LATENTS_METHODS: frozenset[str] = frozenset(
    {
        "index_timestep_zero_isolated",
        "index_timestep_zero_text_start",
        "index_timestep_zero",
        "index",
    }
)


FLUX2_REF_LATENTS_METHODS: frozenset[str] = frozenset(
    {"index", "index_timestep_zero", "offset", "uxo"}
)


FLUX3_REF_LATENTS_METHODS: frozenset[str] = frozenset(
    {"index", "index_timestep_zero_isolated"}
)


QWEN_IMAGE_REF_LATENTS_METHODS: frozenset[str] = frozenset(
    {"index", "index_timestep_zero", "negative_index", "offset"}
)


V027_EXTENDED_REF_LATENTS_METHODS: frozenset[str] = frozenset({"offset", "uxo", "negative_index"})


VALID_MODEL_ARCHES: frozenset[str] = frozenset(
    {
        "auto",
        "ltx25",
        "qwenimage21",
        "minimax_h3",
        "minimax_h3_image",
        "krea2",
        "moss_image",
        "qwen_image",
        "wan",
        "scail2",
        "flux2",
        "flux3",
        "ideogram46",
        "zimage",
        "fibo2",
        "pssr",
        "seedvr2",
        "relayvsr",
        "flashvsr",
        "kandinsky_imagesr",
        "kandinsky_vsr",
    }
)


@dataclass(frozen=True)
class _ArchSessionCaps:
    """Declarative per-architecture session option capability matrix matching the native C-API."""

    supports_audio: bool = False
    supports_frame_t_scales: bool = False
    supports_av_conds: bool = True
    supports_text_vision_row_ranges: bool = True
    supports_sample_sigmas: bool = False
    rope_keys: frozenset[str] = frozenset()
    forbid_nonzero_rope_shift_t: bool = False
    ref_latents_methods: frozenset[str] = frozenset()
    supports_context_attention_biases: bool = False
    supports_h3_audio_controls: bool = False
    supports_text_keep_plan: bool = False
    supports_step_ref_keep_masks: bool = False
    supports_cond_select_schedule: bool = False
    supports_additional_t_cond: bool = False
    supports_guidance: bool = False
    supports_attn_head_chunks: bool = False
    supports_ref_mask_flag: bool = False
    allow_zero_rope_scale: bool = True
    av_cond_kinds: tuple[str, ...] | None = None
    is_vsr_family: bool = False
    audio_keep_mask_layout: str = ""


_ARCH_SESSION_CAPS: Mapping[str, _ArchSessionCaps] = {
    "minimax_h3": _ArchSessionCaps(
        supports_audio=True,
        supports_frame_t_scales=True,
        supports_sample_sigmas=True,
        supports_h3_audio_controls=True,
        supports_text_keep_plan=True,
        supports_cond_select_schedule=True,
        audio_keep_mask_layout="h3_4d",
    ),
    "minimax_h3_image": _ArchSessionCaps(
        supports_sample_sigmas=True,
        supports_text_keep_plan=True,
        supports_cond_select_schedule=True,
    ),
    "ltx25": _ArchSessionCaps(
        supports_audio=True,
        supports_frame_t_scales=True,
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
        audio_keep_mask_layout="ltx_3d4d",
    ),
    "krea2": _ArchSessionCaps(),
    "qwenimage21": _ArchSessionCaps(
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
    ),
    "moss_image": _ArchSessionCaps(
        supports_av_conds=False,
        supports_text_vision_row_ranges=False,
        rope_keys=ROPE_OPTIONS_SUBKEY_ALLOWLIST,
        ref_latents_methods=REF_LATENTS_METHODS,
        supports_context_attention_biases=True,
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
    ),
    "qwen_image": _ArchSessionCaps(
        ref_latents_methods=QWEN_IMAGE_REF_LATENTS_METHODS,
        supports_context_attention_biases=True,
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
        supports_additional_t_cond=True,
    ),
    "wan": _ArchSessionCaps(
        supports_frame_t_scales=True,
        rope_keys=WAN_ROPE_OPTION_SUBKEYS,
    ),
    "scail2": _ArchSessionCaps(
        supports_av_conds=True,
        supports_frame_t_scales=False,
        supports_ref_mask_flag=True,
        rope_keys=WAN_ROPE_OPTION_SUBKEYS,
        allow_zero_rope_scale=False,
        av_cond_kinds=tuple(sorted(SCAIL2_AV_COND_KINDS)),
    ),
    "flux2": _ArchSessionCaps(
        rope_keys=ROPE_OPTIONS_SUBKEY_ALLOWLIST,
        ref_latents_methods=FLUX2_REF_LATENTS_METHODS,
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
        supports_guidance=True,
        supports_attn_head_chunks=True,
    ),
    "flux3": _ArchSessionCaps(
        supports_sample_sigmas=True,
        ref_latents_methods=FLUX3_REF_LATENTS_METHODS,
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
        supports_attn_head_chunks=True,
    ),
    "ideogram46": _ArchSessionCaps(
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
    ),
    "zimage": _ArchSessionCaps(
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
    ),
    "fibo2": _ArchSessionCaps(
        rope_keys=ROPE_OPTIONS_SUBKEY_ALLOWLIST,
        forbid_nonzero_rope_shift_t=True,
        supports_step_ref_keep_masks=True,
        supports_cond_select_schedule=True,
    ),
    "pssr": _ArchSessionCaps(supports_frame_t_scales=True),
    "seedvr2": _ArchSessionCaps(supports_frame_t_scales=True, is_vsr_family=True),
    "relayvsr": _ArchSessionCaps(supports_frame_t_scales=True, is_vsr_family=True),
    "flashvsr": _ArchSessionCaps(supports_frame_t_scales=True, is_vsr_family=True),
    "kandinsky_imagesr": _ArchSessionCaps(),
    "kandinsky_vsr": _ArchSessionCaps(supports_frame_t_scales=True, is_vsr_family=True),
}


def is_vsr_model_arch(arch: str | None) -> bool:
    """Return True iff *arch* belongs to a registered VSR family (fallback: ends with ``vsr``)."""
    norm = str(arch or "").strip().lower()
    if not norm:
        return False
    caps = _ARCH_SESSION_CAPS.get(norm)
    if caps is not None:
        return bool(caps.is_vsr_family)
    return norm.endswith("vsr")


_ROPE_CAPABLE_ARCHES: frozenset[str] = frozenset(
    arch for arch, caps in _ARCH_SESSION_CAPS.items() if caps.rope_keys
)


_REF_METHOD_CAPABLE_ARCHES: frozenset[str] = frozenset(
    arch for arch, caps in _ARCH_SESSION_CAPS.items() if caps.ref_latents_methods
)


MIN_SAMPLE_SIGMAS_LEN: int = 2


MAX_SAMPLE_SIGMAS_LEN: int = 1024


ROPE_SCALE_MIN: float = 1e-3


ROPE_SCALE_MAX: float = 1e3


MAX_CONTEXT_BIAS_ENTRIES: int = 16


MAX_CONTEXT_BIAS_LEN: int = 4096


FLOAT32_MAX: float = 3.4028234663852886e38


_ROPE_SCALE_MIN_F32: float = struct.unpack("<f", struct.pack("<f", ROPE_SCALE_MIN))[0]


_ROPE_SCALE_MAX_F32: float = struct.unpack("<f", struct.pack("<f", ROPE_SCALE_MAX))[0]


_CONTEXT_BIAS_ITEM_KEYS: frozenset[str] = frozenset({"cfg_context_key", "bias"})


REJECTED_LEGACY_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "audio_enhance",
        "extra_audio_steps",
        "sol_s2",
        "s2_cubin_path",
        "controlnet",
        "tiled_vae",
        "text_precision",
        "cpu_offload",
        "layer_offload",
        "sol",
        "sparse_cdf",
    }
)


SPARSE_SUBKEY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "profile",
        "preset",
        "enabled",
        "selector",
        "tau",
        "version",
        "top_p",
        "cdf",
        "min_tokens",
        "first_layers_dense",
        "first_steps_dense",
        "first_steps_dense_frac",
        "last_layers_dense",
        "last_steps_dense",
        "plan_interval",
        "auto_dense_guard",
        "require_permute",
        "window",
        "sink_conditioning",
        "dense_fallback_precision",
        "final_step_precision",
        "enable_brick_perm",
        "enable_halo6",
        "enable_tcol_pin",
        "centroid_tail",
        "enable_centroid_tail",
        "spread_guard_boost",
        "spread_guard_thresh",
        "budget_edge_layers",
        "budget_edge_steps",
        "edge_keep_max_boost",
        "edge_top_p_boost",
        "skip_covered_prefix_q_4bit",
        "cdf_temp",
        "keep_min",
        "keep_max",
    }
)


_LIVE_HANDLES_LOCK = threading.RLock()


_LIVE_HANDLES: weakref.WeakSet[Any] = weakref.WeakSet()


_REFERENCE_AUDIO_PENDING_OWNERS: set[QFEngineHandle] = set()


_REGISTRY_SNAPSHOT_DEPTH = 0


_DEFERRED_REG_DISCARDS: list[tuple[Any, bool, bool]] = []


_THREAD_DESTROY_STATE = threading.local()

# Lock-free CPython-atomic deque holding ONLY (lib, fn_name, int(raw_c_ptr)) — ZERO Python object refs!
_DEFERRED_RAW_C_DESTROYS: deque[tuple[Any, str, int]] = deque()


def _raw_c_ptr_int(ptr: Any) -> int:
    """Convert a ctypes void pointer or integer handle to a raw integer pointer value (0 if null)."""
    if ptr is None:
        return 0
    if hasattr(ptr, "value"):
        val = ptr.value
        return int(val) if val is not None else 0
    return int(ptr)


def _enqueue_deferred_raw_c_destroy(lib: Any, fn_name: str, ptr: Any) -> None:
    """Append a raw integer C handle to the lock-free deferred destroy queue (zero strong handle refs)."""
    raw_int = _raw_c_ptr_int(ptr)
    if lib is None or raw_int == 0:
        return
    _DEFERRED_RAW_C_DESTROYS.append((lib, str(fn_name), raw_int))


def _drain_deferred_raw_c_destroys(*, suppress_errors: bool = True) -> int:
    """Drain all queued raw C destroys without holding any handle or registry lock."""
    drained = 0
    while True:
        try:
            lib, fn_name, raw_int = _DEFERRED_RAW_C_DESTROYS.popleft()
        except IndexError:
            break
        destroy_fn = getattr(lib, fn_name, None)
        if not callable(destroy_fn):
            continue
        try:
            destroy_fn(ctypes.c_void_p(raw_int))
            drained += 1
        except Exception:  # noqa: BLE001
            if not suppress_errors:
                raise
    return drained


def _thread_destroy_depth() -> int:
    return int(getattr(_THREAD_DESTROY_STATE, "depth", 0))


def _enter_destroy_scope() -> None:
    _THREAD_DESTROY_STATE.depth = _thread_destroy_depth() + 1


def _exit_destroy_scope() -> list[tuple[Any, bool, bool]]:
    cur = _thread_destroy_depth()
    new_depth = cur - 1 if cur > 1 else 0
    _THREAD_DESTROY_STATE.depth = new_depth
    if new_depth > 0:
        return []
    _drain_deferred_raw_c_destroys(suppress_errors=True)
    pending: list[tuple[Any, bool, bool]] | None = getattr(
        _THREAD_DESTROY_STATE, "pending_discards", None
    )
    if not pending:
        return []
    _THREAD_DESTROY_STATE.pending_discards = None
    return pending


def _apply_registry_discards_locked(items: Sequence[tuple[Any, bool, bool]]) -> None:
    for item, discard_live, discard_pending in items:
        if discard_live:
            _LIVE_HANDLES.discard(item)
        if discard_pending:
            try:
                still_pending = bool(item.reference_audio_pending())
            except Exception:  # noqa: BLE001
                still_pending = True
            if not still_pending:
                _REFERENCE_AUDIO_PENDING_OWNERS.discard(item)


def _flush_registry_discards(items: Sequence[tuple[Any, bool, bool]]) -> None:
    with _LIVE_HANDLES_LOCK:
        if _REGISTRY_SNAPSHOT_DEPTH > 0:
            _DEFERRED_REG_DISCARDS.extend(items)
            return
        _apply_registry_discards_locked(items)
    _drain_deferred_raw_c_destroys(suppress_errors=True)


def _queue_or_flush_discards(items: Sequence[tuple[Any, bool, bool]]) -> None:
    if _thread_destroy_depth() > 0:
        pending: list[tuple[Any, bool, bool]] | None = getattr(
            _THREAD_DESTROY_STATE, "pending_discards", None
        )
        if pending is None:
            pending = []
            _THREAD_DESTROY_STATE.pending_discards = pending
        pending.extend(items)
        return
    _flush_registry_discards(items)


def register_live_handle(handle: Any) -> None:
    """Register a live native handle in the shared process-exit WeakSet and drain deferred C destroys."""
    _drain_deferred_raw_c_destroys(suppress_errors=True)
    with _LIVE_HANDLES_LOCK:
        _LIVE_HANDLES.add(handle)


def discard_live_handle(handle: Any) -> None:
    """Discard a live native handle without violating destroy/snapshot lock order."""
    _queue_or_flush_discards(((handle, True, False),))


def _try_discard_live_handle_nonblocking(handle: Any) -> None:
    """Best-effort non-blocking WeakSet eviction (zero blocking, zero deferred strong ref)."""
    if _thread_destroy_depth() > 0:
        return
    if not _LIVE_HANDLES_LOCK.acquire(blocking=False):
        return
    try:
        if _REGISTRY_SNAPSHOT_DEPTH == 0:
            _LIVE_HANDLES.discard(handle)
    finally:
        _LIVE_HANDLES_LOCK.release()


def _snapshot_live_handles_locked() -> list[Any]:
    seen: set[int] = set()
    handles: list[Any] = []
    for h in _LIVE_HANDLES:
        hid = id(h)
        if hid not in seen:
            seen.add(hid)
            handles.append(h)
    for h in _REFERENCE_AUDIO_PENDING_OWNERS:
        hid = id(h)
        if hid not in seen:
            seen.add(hid)
            handles.append(h)
    return handles


def iter_live_handles() -> list[Any]:
    """Return a thread-safe snapshot of all live registered native handles."""
    global _REGISTRY_SNAPSHOT_DEPTH
    _drain_deferred_raw_c_destroys(suppress_errors=True)
    with _LIVE_HANDLES_LOCK:
        _REGISTRY_SNAPSHOT_DEPTH += 1
        try:
            return _snapshot_live_handles_locked()
        finally:
            _REGISTRY_SNAPSHOT_DEPTH -= 1
            if _REGISTRY_SNAPSHOT_DEPTH == 0 and _DEFERRED_REG_DISCARDS:
                _apply_registry_discards_locked(_DEFERRED_REG_DISCARDS)
                _DEFERRED_REG_DISCARDS.clear()


def iter_live_handles_readonly() -> list[Any]:
    """Return a read-only snapshot of live registered native handles without draining deferred destroys."""
    with _LIVE_HANDLES_LOCK:
        return _snapshot_live_handles_locked()


def _enc(value: str | bytes | os.PathLike[str]) -> bytes:
    if isinstance(value, bytes | bytearray):
        return bytes(value)
    return os.fspath(value).encode("utf-8")


def _default_sdk_cache_dir() -> str:
    env = os.environ.get("QF_CACHE_DIR", "").strip()
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return os.path.abspath(os.path.join(local_app_data, "quantfunc"))
        return os.path.abspath(os.path.join(os.path.expanduser("~"), ".cache", "quantfunc"))
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.abspath(os.path.join(base, "quantfunc"))


def _check_json_depth_and_finiteness(obj: Any, *, max_depth: int, label: str, depth: int = 0) -> None:
    if isinstance(obj, dict):
        next_depth = depth + 1
        if next_depth > max_depth:
            raise InvalidArgError(f"{label} nesting depth exceeds limit ({max_depth})")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise InvalidArgError(f"{label} object keys must be strings")
            _check_json_depth_and_finiteness(v, max_depth=max_depth, label=label, depth=next_depth)
    elif isinstance(obj, list):
        next_depth = depth + 1
        if next_depth > max_depth:
            raise InvalidArgError(f"{label} nesting depth exceeds limit ({max_depth})")
        for item in obj:
            _check_json_depth_and_finiteness(item, max_depth=max_depth, label=label, depth=next_depth)
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise InvalidArgError(f"{label} contains non-finite floating-point value")


def _find_forbidden_create_key(obj: Any) -> str | None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_CREATE_KEYS:
                return k
            nested = _find_forbidden_create_key(v)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _find_forbidden_create_key(item)
            if nested is not None:
                return nested
    return None


def _parse_json_payload(
    payload: Mapping[str, Any] | str | bytes | bytearray,
    *,
    max_bytes: int,
    max_depth: int,
    label: str,
    pre_depth_check: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if isinstance(payload, str | bytes | bytearray):
        raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
        if len(raw) > max_bytes:
            raise InvalidArgError(f"{label} byte size ({len(raw)}) exceeds limit ({max_bytes})")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise InvalidArgError(f"{label} is not valid UTF-8 JSON: {exc}") from exc
    elif isinstance(payload, Mapping):
        parsed = dict(payload)
    else:
        raise InvalidArgError(f"{label} must be a mapping, JSON string, or bytes")
    if not isinstance(parsed, dict):
        raise InvalidArgError(f"{label} root must be a JSON object")
    if pre_depth_check is not None:
        pre_depth_check(parsed)
    _check_json_depth_and_finiteness(parsed, max_depth=max_depth, label=label)
    return parsed


def _resolve_arch_caps(
    model_arch: str | None,
) -> tuple[str, _ArchSessionCaps | None, frozenset[str], frozenset[str]]:
    if model_arch is None:
        return ("", None, ROPE_OPTIONS_SUBKEY_ALLOWLIST, REF_LATENTS_METHODS)
    if not isinstance(model_arch, str):
        raise InvalidArgError(f"model_arch must be a string, got {model_arch!r}")
    arch_norm = model_arch.strip().lower()
    if not arch_norm:
        return ("", None, ROPE_OPTIONS_SUBKEY_ALLOWLIST, REF_LATENTS_METHODS)
    if arch_norm == "auto":
        return (
            "auto",
            None,
            ROPE_OPTIONS_SUBKEY_ALLOWLIST | V027_EXTENDED_ROPE_OPTION_SUBKEYS,
            REF_LATENTS_METHODS | FLUX2_REF_LATENTS_METHODS | FLUX3_REF_LATENTS_METHODS | QWEN_IMAGE_REF_LATENTS_METHODS,
        )
    caps = _ARCH_SESSION_CAPS.get(arch_norm)
    if caps is None:
        raise InvalidArgError(
            f"Unsupported model_arch {arch_norm!r}; expected one of {sorted(VALID_MODEL_ARCHES)}"
        )
    return (arch_norm, caps, caps.rope_keys, caps.ref_latents_methods)


def _validate_session_arch_gates(
    parsed: Mapping[str, Any],
    arch_norm: str,
    caps: _ArchSessionCaps,
) -> None:
    """Enforce per-architecture session option capability gates matching the native C-API."""
    checks: tuple[tuple[str, bool], ...] = (
        ("audio_dims", caps.supports_audio),
        ("audio_frame_t_scales", caps.supports_audio),
        ("frame_t_scales", caps.supports_frame_t_scales),
        ("av_conds", caps.supports_av_conds),
        ("text_vision_row_ranges", caps.supports_text_vision_row_ranges),
        ("sample_sigmas", caps.supports_sample_sigmas),
        ("rope_options", bool(caps.rope_keys)),
        ("ref_latents_method", bool(caps.ref_latents_methods)),
        ("context_attention_biases", caps.supports_context_attention_biases),
        ("audio_ref_step_gating", caps.supports_h3_audio_controls),
        ("audio_cond_noise_aug", caps.supports_h3_audio_controls),
        ("text_keep_plan", caps.supports_text_keep_plan),
        ("step_ref_keep_masks", caps.supports_step_ref_keep_masks),
        ("cond_select_schedule", caps.supports_cond_select_schedule),
        ("additional_t_cond", caps.supports_additional_t_cond),
        ("guidance", caps.supports_guidance),
        ("attn_head_chunks", caps.supports_attn_head_chunks),
        ("ref_mask_flag", caps.supports_ref_mask_flag),
    )
    for key, supported in checks:
        if key in parsed and not supported:
            if (
                key == "av_conds"
                and isinstance(parsed["av_conds"], list)
                and any(isinstance(e, Mapping) and "audio_keep_mask_b64" in e for e in parsed["av_conds"])
            ):
                raise InvalidArgError(
                    f"session options_json.av_conds.audio_keep_mask_b64 is only supported on model_arch in ('minimax_h3', 'ltx25') "
                    f"(av_conds is not supported on model_arch={arch_norm!r})"
                )
            raise InvalidArgError(
                f"session options_json.{key} is not supported on model_arch={arch_norm!r}"
            )


def _preflight_track2_top_level_bounds(
    parsed: dict[str, Any],
    *,
    max_rope_keys: int | None = None,
) -> None:
    """O(1) type and container length guard before O(N) depth/finiteness recursion."""
    eff_max_rope = len(ROPE_OPTIONS_SUBKEY_ALLOWLIST) if max_rope_keys is None else int(max_rope_keys)
    if "sample_sigmas" in parsed:
        sigmas = parsed["sample_sigmas"]
        if not isinstance(sigmas, list) or len(sigmas) > MAX_SAMPLE_SIGMAS_LEN:
            raise InvalidArgError(
                f"session options_json.sample_sigmas must be a list of <= {MAX_SAMPLE_SIGMAS_LEN} numbers"
            )
    if "rope_options" in parsed:
        ro = parsed["rope_options"]
        if not isinstance(ro, dict) or len(ro) > eff_max_rope:
            raise InvalidArgError(
                f"session options_json.rope_options must be an object with <= {eff_max_rope} keys"
            )
    if "ref_latents_method" in parsed:
        if not isinstance(parsed["ref_latents_method"], str):
            raise InvalidArgError("session options_json.ref_latents_method must be a string")
    if "context_attention_biases" in parsed:
        biases = parsed["context_attention_biases"]
        if not isinstance(biases, list) or len(biases) > MAX_CONTEXT_BIAS_ENTRIES:
            raise InvalidArgError(
                f"session options_json.context_attention_biases must be a list of <= {MAX_CONTEXT_BIAS_ENTRIES} entries"
            )
        for item in biases:
            if not isinstance(item, dict) or set(item.keys()) != _CONTEXT_BIAS_ITEM_KEYS:
                raise InvalidArgError(
                    "session options_json.context_attention_biases entries must be objects with exact keys "
                    "'cfg_context_key' and 'bias'"
                )
            bias = item["bias"]
            if not isinstance(bias, list) or len(bias) > MAX_CONTEXT_BIAS_LEN:
                raise InvalidArgError(
                    f"session options_json.context_attention_biases.bias must be a list of 1..{MAX_CONTEXT_BIAS_LEN} numbers"
                )
    if "text_keep_plan" in parsed:
        tkp = parsed["text_keep_plan"]
        if not isinstance(tkp, dict) or len(tkp) > len(_TEXT_KEEP_PLAN_KEYS):
            raise InvalidArgError(
                f"session options_json.text_keep_plan must be an object with <= {len(_TEXT_KEEP_PLAN_KEYS)} keys"
            )
        b64 = tkp.get("keep_mask_b64")
        if b64 is not None and (not isinstance(b64, str) or len(b64) > _MAX_COND_KEEP_B64_LEN):
            raise InvalidArgError(
                "session options_json.text_keep_plan.keep_mask_b64 must be a bounded base64 string"
            )
    if "step_ref_keep_masks" in parsed:
        srkm = parsed["step_ref_keep_masks"]
        if not isinstance(srkm, list) or not (1 <= len(srkm) <= QF_MAX_STEP_REFS):
            raise InvalidArgError(
                f"session options_json.step_ref_keep_masks must be a list of 1..{QF_MAX_STEP_REFS} entries"
            )
        for idx, item in enumerate(srkm):
            if item is None:
                continue
            if not isinstance(item, dict) or set(item.keys()) != _STEP_REF_KEEP_MASK_KEYS:
                raise InvalidArgError(
                    f"session options_json.step_ref_keep_masks[{idx}] must be null or object with keys "
                    "'orig_tokens' and 'keep_mask_b64'"
                )
            b64 = item.get("keep_mask_b64")
            if not isinstance(b64, str) or len(b64) > _MAX_COND_KEEP_B64_LEN:
                raise InvalidArgError(
                    f"session options_json.step_ref_keep_masks[{idx}].keep_mask_b64 must be a bounded base64 string"
                )
    if "cond_select_schedule" in parsed:
        cps = parsed["cond_select_schedule"]
        if not isinstance(cps, dict) or len(cps) > len(_COND_SELECT_SCHEDULE_KEYS):
            raise InvalidArgError(
                f"session options_json.cond_select_schedule must be an object with <= {len(_COND_SELECT_SCHEDULE_KEYS)} keys"
            )
    if "av_conds" in parsed and isinstance(parsed["av_conds"], list):
        for idx, item in enumerate(parsed["av_conds"]):
            if not isinstance(item, dict):
                continue
            for mask_key in ("keep_mask_b64", "audio_keep_mask_b64"):
                if mask_key in item:
                    b64 = item[mask_key]
                    if not isinstance(b64, str) or len(b64) > _MAX_COND_KEEP_B64_LEN:
                        raise InvalidArgError(
                            f"session options_json.av_conds[{idx}].{mask_key} exceeds maximum length"
                        )


def _validate_b64_keep_mask_strict(
    b64: Any,
    orig_count: int | None,
    *,
    max_tokens: int,
    field: str,
) -> None:
    if not isinstance(b64, str) or not b64:
        raise InvalidArgError(f"{field} must be a non-empty base64 string")
    max_raw = (max_tokens + 7) // 8
    max_b64 = ((max_raw + 2) // 3) * 4
    if orig_count is not None:
        if isinstance(orig_count, bool) or not isinstance(orig_count, int) or not (1 <= orig_count <= max_tokens):
            raise InvalidArgError(f"{field} token count must be an integer in [1, {max_tokens}], got {orig_count!r}")
        raw_bytes = (orig_count + 7) // 8
        exp_b64 = ((raw_bytes + 2) // 3) * 4
        if len(b64) != exp_b64:
            raise InvalidArgError(
                f"{field} base64 length ({len(b64)}) != expected {exp_b64} for {orig_count} tokens"
            )
    else:
        if len(b64) > max_b64 or (len(b64) % 4) != 0:
            raise InvalidArgError(f"{field} has invalid base64 length ({len(b64)})")
        raw_bytes = None
    try:
        raw = base64.b64decode(b64.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise InvalidArgError(f"{field} is not valid RFC 4648 base64: {exc}") from exc
    if not raw or len(raw) > max_raw:
        raise InvalidArgError(f"{field} decoded byte length ({len(raw)}) out of range [1, {max_raw}]")
    if raw_bytes is not None and len(raw) != raw_bytes:
        raise InvalidArgError(f"{field} decoded byte length ({len(raw)}) != expected {raw_bytes}")
    if base64.b64encode(raw).decode("ascii") != b64:
        raise InvalidArgError(f"{field} is not canonical RFC 4648 base64 (non-zero padding bits)")
    if orig_count is not None:
        rem = orig_count & 7
        if rem != 0:
            unused_mask = (~((1 << rem) - 1)) & 0xFF
            if raw[-1] & unused_mask:
                raise InvalidArgError(f"{field} has non-zero unused trailing bits")
    if not any(raw):
        raise InvalidArgError(f"{field} must retain at least 1 token (all-zero mask rejected)")


def _validate_cond_select_session_options(
    parsed: Mapping[str, Any],
    *,
    model_arch: str | None = None,
    caps: Any | None = None,
) -> None:
    arch_norm = str(model_arch).strip().lower() if isinstance(model_arch, str) else ""
    eff_caps = caps
    if eff_caps is None and arch_norm not in ("", "auto"):
        eff_caps = _ARCH_SESSION_CAPS.get(arch_norm)
    if eff_caps is not None:
        audio_layout = str(getattr(eff_caps, "audio_keep_mask_layout", "") or "")
    elif arch_norm in ("", "auto"):
        audio_layout = "auto"
    else:
        audio_layout = ""
    if "av_conds" in parsed and isinstance(parsed["av_conds"], list):
        for idx, item in enumerate(parsed["av_conds"]):
            if not isinstance(item, dict):
                continue
            if "keep_mask_b64" in item:
                if item.get("kind") == "audio":
                    raise InvalidArgError(
                        f"session options_json.av_conds[{idx}] with kind='audio' cannot specify keep_mask_b64"
                    )
                _validate_b64_keep_mask_strict(
                    item["keep_mask_b64"],
                    None,
                    max_tokens=MAX_COND_KEEP_TOKENS,
                    field=f"session options_json.av_conds[{idx}].keep_mask_b64",
                )
            if "audio_keep_mask_b64" in item:
                if audio_layout not in ("auto", "h3_4d", "ltx_3d4d"):
                    raise InvalidArgError(
                        f"session options_json.av_conds[{idx}].audio_keep_mask_b64 is only supported on "
                        f"model_arch in ('minimax_h3', 'ltx25'), got {arch_norm!r}"
                    )
                kind = item.get("kind")
                if audio_layout == "ltx_3d4d":
                    if kind != "audio":
                        raise InvalidArgError(
                            f"session options_json.av_conds[{idx}].audio_keep_mask_b64 requires kind='audio' "
                            f"on model_arch='ltx25', got {kind!r}"
                        )
                elif kind not in ("audio", "video_audio"):
                    raise InvalidArgError(
                        f"session options_json.av_conds[{idx}].audio_keep_mask_b64 requires kind in "
                        f"('audio', 'video_audio'), got {kind!r}"
                    )
                aptr = item.get("audio_latent_ptr")
                ptr_ok = (
                    isinstance(aptr, str)
                    and bool(aptr.strip())
                    and aptr.strip().lower() not in ("0", "0x0")
                ) or (isinstance(aptr, int) and not isinstance(aptr, bool) and aptr > 0)
                if not ptr_ok:
                    raise InvalidArgError(
                        f"session options_json.av_conds[{idx}].audio_keep_mask_b64 requires a non-null audio_latent_ptr"
                    )
                adims = item.get("audio_latent_dims")
                if (
                    not isinstance(adims, list)
                    or len(adims) not in (3, 4)
                    or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in adims)
                ):
                    raise InvalidArgError(
                        f"session options_json.av_conds[{idx}].audio_keep_mask_b64 requires positive integer "
                        f"3D/4D audio_latent_dims, got {adims!r}"
                    )
                if audio_layout == "h3_4d":
                    if len(adims) != 4:
                        raise InvalidArgError(
                            f"session options_json.av_conds[{idx}].audio_keep_mask_b64 requires 4D positive integer "
                            f"audio_latent_dims on model_arch='minimax_h3', got {adims!r}"
                        )
                    max_audio_t = MAX_COND_KEEP_TOKENS // max(1, adims[2])
                    audio_t = adims[3]
                elif audio_layout == "ltx_3d4d":
                    if len(adims) == 3 and adims[0] == 1 and adims[2] == 128:
                        audio_t = adims[1]
                    elif len(adims) == 4 and adims[0] == 1 and adims[1] == 8 and adims[3] == 16:
                        audio_t = adims[2]
                    else:
                        raise InvalidArgError(
                            f"session options_json.av_conds[{idx}].audio_keep_mask_b64 requires LTX-2.5 "
                            f"audio_latent_dims [1, R, 128] or [1, 8, R, 16], got {adims!r}"
                        )
                    max_audio_t = MAX_LTX25_AUDIO_ROWS
                else:
                    if len(adims) == 3:
                        if not (adims[0] == 1 and adims[2] == 128):
                            raise InvalidArgError(
                                f"session options_json.av_conds[{idx}].audio_keep_mask_b64 3D audio_latent_dims "
                                f"must be [1, R, 128], got {adims!r}"
                            )
                        if kind != "audio":
                            raise InvalidArgError(
                                f"session options_json.av_conds[{idx}].audio_keep_mask_b64 with 3D LTX "
                                f"audio_latent_dims requires kind='audio', got {kind!r}"
                            )
                        audio_t = adims[1]
                        max_audio_t = MAX_LTX25_AUDIO_ROWS
                    else:
                        is_ltx_4d = adims[0] == 1 and adims[1] == 8 and adims[3] == 16
                        is_h3_4d = adims[0] == 1 and adims[2] == 2
                        if is_ltx_4d and is_h3_4d:
                            raise InvalidArgError(
                                f"session options_json.av_conds[{idx}].audio_latent_dims={adims!r} is "
                                "ambiguous 4D audio_latent_dims under model_arch='auto'; pass explicit "
                                "model_arch='minimax_h3' or 'ltx25'"
                            )
                        if is_ltx_4d:
                            if kind != "audio":
                                raise InvalidArgError(
                                    f"session options_json.av_conds[{idx}].audio_keep_mask_b64 with 4D LTX "
                                    f"audio_latent_dims requires kind='audio', got {kind!r}"
                                )
                            audio_t = adims[2]
                            max_audio_t = MAX_LTX25_AUDIO_ROWS
                        elif is_h3_4d:
                            audio_t = adims[3]
                            max_audio_t = MAX_COND_KEEP_TOKENS // max(1, adims[2])
                        else:
                            raise InvalidArgError(
                                f"session options_json.av_conds[{idx}].audio_latent_dims={adims!r} is "
                                "unrecognized 4D audio_latent_dims under model_arch='auto'; pass explicit "
                                "model_arch='minimax_h3' or 'ltx25'"
                            )
                if audio_t > max_audio_t:
                    raise InvalidArgError(
                        f"session options_json.av_conds[{idx}].audio_latent_dims Ta={audio_t} exceeds maximum {max_audio_t}"
                    )
                _validate_b64_keep_mask_strict(
                    item["audio_keep_mask_b64"],
                    audio_t,
                    max_tokens=max_audio_t,
                    field=f"session options_json.av_conds[{idx}].audio_keep_mask_b64",
                )

    if "text_keep_plan" in parsed:
        tkp = parsed["text_keep_plan"]
        if not isinstance(tkp, dict):
            raise InvalidArgError("session options_json.text_keep_plan must be an object")
        bad_keys = sorted(k for k in tkp if k not in _TEXT_KEEP_PLAN_KEYS)
        if bad_keys:
            raise InvalidArgError(
                f"Unknown session options_json.text_keep_plan key(s): {', '.join(bad_keys)}"
            )
        if "orig_len" not in tkp or "keep_mask_b64" not in tkp:
            raise InvalidArgError(
                "session options_json.text_keep_plan requires 'orig_len' and 'keep_mask_b64'"
            )
        orig_len = tkp["orig_len"]
        if isinstance(orig_len, bool) or not isinstance(orig_len, int) or not (1 <= orig_len <= MAX_TEXT_KEEP_TOKENS):
            raise InvalidArgError(
                f"session options_json.text_keep_plan.orig_len must be an integer in [1, {MAX_TEXT_KEEP_TOKENS}], got {orig_len!r}"
            )
        if "already_compacted" in tkp and not isinstance(tkp["already_compacted"], bool):
            raise InvalidArgError(
                "session options_json.text_keep_plan.already_compacted must be a boolean"
            )
        _validate_b64_keep_mask_strict(
            tkp["keep_mask_b64"],
            orig_len,
            max_tokens=MAX_TEXT_KEEP_TOKENS,
            field="session options_json.text_keep_plan.keep_mask_b64",
        )

    if "step_ref_keep_masks" in parsed:
        srkm = parsed["step_ref_keep_masks"]
        if not isinstance(srkm, list) or not (1 <= len(srkm) <= QF_MAX_STEP_REFS):
            raise InvalidArgError(
                f"session options_json.step_ref_keep_masks must be a list of 1..{QF_MAX_STEP_REFS} entries"
            )
        for idx, item in enumerate(srkm):
            if item is None:
                continue
            if not isinstance(item, dict) or set(item.keys()) != _STEP_REF_KEEP_MASK_KEYS:
                raise InvalidArgError(
                    f"session options_json.step_ref_keep_masks[{idx}] must be null or object with exact keys "
                    "'orig_tokens' and 'keep_mask_b64'"
                )
            orig_tok = item["orig_tokens"]
            if (
                isinstance(orig_tok, bool)
                or not isinstance(orig_tok, int)
                or not (1 <= orig_tok <= MAX_STEP_REF_MASK_TOKENS)
            ):
                raise InvalidArgError(
                    f"session options_json.step_ref_keep_masks[{idx}].orig_tokens must be an integer in "
                    f"[1, {MAX_STEP_REF_MASK_TOKENS}], got {orig_tok!r}"
                )
            _validate_b64_keep_mask_strict(
                item["keep_mask_b64"],
                orig_tok,
                max_tokens=MAX_STEP_REF_MASK_TOKENS,
                field=f"session options_json.step_ref_keep_masks[{idx}].keep_mask_b64",
            )

    if "cond_select_schedule" in parsed:
        cps = parsed["cond_select_schedule"]
        if not isinstance(cps, dict):
            raise InvalidArgError("session options_json.cond_select_schedule must be an object")
        bad_keys = sorted(k for k in cps if k not in _COND_SELECT_SCHEDULE_KEYS)
        if bad_keys:
            raise InvalidArgError(
                f"Unknown session options_json.cond_select_schedule key(s): {', '.join(bad_keys)}"
            )
        mode = cps.get("mode")
        if not isinstance(mode, str) or mode not in _COND_SELECT_SCHEDULE_MODES:
            raise InvalidArgError(
                f"session options_json.cond_select_schedule.mode must be one of "
                f"{sorted(_COND_SELECT_SCHEDULE_MODES)}, got {mode!r}"
            )
        if "dense_tail_steps" in cps:
            dts = cps["dense_tail_steps"]
            if isinstance(dts, bool) or not isinstance(dts, int) or not (0 <= dts <= MAX_DENSE_TAIL_STEPS):
                raise InvalidArgError(
                    f"session options_json.cond_select_schedule.dense_tail_steps must be an integer in "
                    f"[0, {MAX_DENSE_TAIL_STEPS}], got {dts!r}"
                )


def _to_finite_float32(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidArgError(f"{field} must be a finite float32 number, got {value!r}")
    try:
        f64 = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidArgError(f"{field} out of float range: {value!r}") from exc
    if not math.isfinite(f64) or abs(f64) > FLOAT32_MAX:
        raise InvalidArgError(f"{field} must be finite in IEEE-754 float32 range, got {value!r}")
    try:
        f32 = struct.unpack("<f", struct.pack("<f", f64))[0]
    except OverflowError as exc:
        raise InvalidArgError(f"{field} overflows IEEE-754 float32: {value!r}") from exc
    if not math.isfinite(f32):
        raise InvalidArgError(f"{field} must be finite in IEEE-754 float32 range, got {value!r}")
    return f32


def _validate_track2_session_options(
    parsed: Mapping[str, Any],
    *,
    allowed_rope_keys: frozenset[str] | None = None,
    allowed_ref_methods: frozenset[str] | None = None,
    allow_zero_rope_scale: bool = True,
    arch_norm: str = "",
) -> None:
    eff_rope_keys = ROPE_OPTIONS_SUBKEY_ALLOWLIST if allowed_rope_keys is None else allowed_rope_keys
    eff_ref_methods = REF_LATENTS_METHODS if allowed_ref_methods is None else allowed_ref_methods
    if "sample_sigmas" in parsed:
        sigmas = parsed["sample_sigmas"]
        if not isinstance(sigmas, list) or not (MIN_SAMPLE_SIGMAS_LEN <= len(sigmas) <= MAX_SAMPLE_SIGMAS_LEN):
            raise InvalidArgError(
                f"session options_json.sample_sigmas must be a list of {MIN_SAMPLE_SIGMAS_LEN}..{MAX_SAMPLE_SIGMAS_LEN} numbers"
            )
        prev_f32: float | None = None
        for idx, elem in enumerate(sigmas):
            cur_f32 = _to_finite_float32(elem, field=f"session options_json.sample_sigmas[{idx}]")
            if cur_f32 < 0.0:
                raise InvalidArgError(
                    f"session options_json.sample_sigmas[{idx}] must be >= 0.0, got {cur_f32!r}"
                )
            if prev_f32 is not None and prev_f32 < cur_f32:
                raise InvalidArgError(
                    f"session options_json.sample_sigmas must be non-increasing in float32 (index {idx}: {prev_f32!r} < {cur_f32!r})"
                )
            prev_f32 = cur_f32

    if "rope_options" in parsed:
        if not eff_rope_keys:
            raise InvalidArgError(
                f"session options_json.rope_options is not supported on model_arch={arch_norm!r}; "
                f"allowed architectures: {sorted(_ROPE_CAPABLE_ARCHES)}"
            )
        ro = parsed["rope_options"]
        if not isinstance(ro, dict):
            raise InvalidArgError("session options_json.rope_options must be an object")
        bad_ro = sorted(k for k in ro if k not in eff_rope_keys)
        if bad_ro:
            raise InvalidArgError(f"Unknown session options_json.rope_options key(s): {', '.join(bad_ro)}")
        for rk, rv in ro.items():
            val_f32 = _to_finite_float32(rv, field=f"session options_json.rope_options.{rk}")
            if rk in ("scale_t", "scale_x", "scale_y"):
                if not allow_zero_rope_scale:
                    if not (_ROPE_SCALE_MIN_F32 <= val_f32 <= _ROPE_SCALE_MAX_F32):
                        raise InvalidArgError(
                            f"session options_json.rope_options.{rk} must be in [{ROPE_SCALE_MIN}, {ROPE_SCALE_MAX}] for {arch_norm or 'this architecture'}, got {val_f32!r}"
                        )
                elif val_f32 != 0.0 and not (_ROPE_SCALE_MIN_F32 <= val_f32 <= _ROPE_SCALE_MAX_F32):
                    raise InvalidArgError(
                        f"session options_json.rope_options.{rk} must be 0.0 or in [{ROPE_SCALE_MIN}, {ROPE_SCALE_MAX}], got {val_f32!r}"
                    )
            if arch_norm == "fibo2" and rk == "shift_t" and val_f32 != 0.0:
                raise InvalidArgError(
                    f"session options_json.rope_options.shift_t must be 0.0 for fibo2, got {val_f32!r}"
                )

    if "ref_latents_method" in parsed:
        if not eff_ref_methods:
            raise InvalidArgError(
                f"session options_json.ref_latents_method is not supported on model_arch={arch_norm!r}; "
                f"allowed architectures: {sorted(_REF_METHOD_CAPABLE_ARCHES)}"
            )
        rm = parsed["ref_latents_method"]
        if not isinstance(rm, str) or rm not in eff_ref_methods:
            raise InvalidArgError(
                f"Unsupported session options_json.ref_latents_method {rm!r}; expected one of {sorted(eff_ref_methods)}"
            )

    if "context_attention_biases" in parsed:
        biases = parsed["context_attention_biases"]
        if not isinstance(biases, list) or len(biases) > MAX_CONTEXT_BIAS_ENTRIES:
            raise InvalidArgError(
                f"session options_json.context_attention_biases must be a list of <= {MAX_CONTEXT_BIAS_ENTRIES} entries"
            )
        seen_keys: set[int] = set()
        for idx, item in enumerate(biases):
            if not isinstance(item, dict) or set(item.keys()) != _CONTEXT_BIAS_ITEM_KEYS:
                raise InvalidArgError(
                    f"session options_json.context_attention_biases[{idx}] must be an object with exact keys 'cfg_context_key' and 'bias'"
                )
            ck = item["cfg_context_key"]
            if isinstance(ck, bool) or not isinstance(ck, int) or not (0 <= ck <= QF_UINT64_MAX):
                raise InvalidArgError(
                    f"session options_json.context_attention_biases[{idx}].cfg_context_key must be uint64, got {ck!r}"
                )
            if ck in seen_keys:
                raise InvalidArgError(
                    f"Duplicate cfg_context_key {ck} in session options_json.context_attention_biases"
                )
            seen_keys.add(ck)
            bias = item["bias"]
            if not isinstance(bias, list) or not (1 <= len(bias) <= MAX_CONTEXT_BIAS_LEN):
                raise InvalidArgError(
                    f"session options_json.context_attention_biases[{idx}].bias must be a list of 1..{MAX_CONTEXT_BIAS_LEN} numbers"
                )
            for b_idx, b_val in enumerate(bias):
                _to_finite_float32(
                    b_val,
                    field=f"session options_json.context_attention_biases[{idx}].bias[{b_idx}]",
                )


def _collect_v027_session_features(parsed: Mapping[str, Any]) -> list[str]:
    used = sorted(k for k in V027_SESSION_KEYS if k in parsed)
    rm = parsed.get("ref_latents_method")
    if isinstance(rm, str) and rm in V027_EXTENDED_REF_LATENTS_METHODS:
        used.append(f"ref_latents_method={rm!r}")
    ro = parsed.get("rope_options")
    if isinstance(ro, Mapping):
        for rk in sorted(V027_EXTENDED_ROPE_OPTION_SUBKEYS):
            if rk in ro:
                used.append(f"rope_options.{rk}")
    av_conds = parsed.get("av_conds")
    if isinstance(av_conds, list) and any(
        isinstance(entry, Mapping) and "audio_keep_mask_b64" in entry for entry in av_conds
    ):
        used.append("av_conds.audio_keep_mask_b64")
    return used


def _validate_v028_create_fields(parsed: Mapping[str, Any]) -> None:
    for path_key in (
        "pssr_draft_path",
        "pssr_empty_context_path",
        "sharp_branches_path",
        "aux_weights_path",
        "prompt_weights_path",
        "license_path",
    ):
        if path_key in parsed and parsed[path_key] is not None:
            pv = parsed[path_key]
            if not isinstance(pv, str) or not pv.strip() or "\x00" in pv:
                raise InvalidArgError(f"create config_json.{path_key} must be a non-empty string without NUL bytes")
    if "upscale_factor" in parsed and parsed["upscale_factor"] is not None:
        uf = parsed["upscale_factor"]
        if isinstance(uf, bool) or not isinstance(uf, int) or uf not in (0, 2, 4):
            raise InvalidArgError(f"create config_json.upscale_factor must be 0, 2, or 4, got {uf!r}")
    if "lq_proj_mode" in parsed and parsed["lq_proj_mode"] is not None:
        lpm = parsed["lq_proj_mode"]
        if not isinstance(lpm, str) or lpm not in VALID_LQ_PROJ_MODES:
            raise InvalidArgError(
                f"create config_json.lq_proj_mode must be one of {sorted(VALID_LQ_PROJ_MODES)}, got {lpm!r}"
            )
    if "parallel" in parsed and parsed["parallel"] is not None:
        par = parsed["parallel"]
        if not isinstance(par, dict):
            raise InvalidArgError("create config_json.parallel must be an object or null")
        devs = par.get("devices")
        if not isinstance(devs, list) or not devs or len(devs) > _MAX_PARALLEL_WORLD:
            raise InvalidArgError(f"create config_json.parallel.devices must be a non-empty list of <= {_MAX_PARALLEL_WORLD} ints")
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 or d >= (1 << 31) for d in devs):
            raise InvalidArgError("create config_json.parallel.devices must contain non-negative int32 IDs")
        if len(set(devs)) != len(devs):
            raise InvalidArgError("create config_json.parallel.devices must not contain duplicates")


def validate_create_config(
    config_json: Mapping[str, Any] | str | bytes | bytearray | None,
    *,
    engine_version: tuple[int, int, int] | None = None,
    _lib: Any = None,
) -> bytes | None:
    """Validate create ``config_json`` against the 23-key allowlist, 26 forbidden keys, size, and depth bounds."""
    if config_json is None:
        return None
    if isinstance(config_json, str | bytes | bytearray) and not config_json:
        return None
    parsed = _parse_json_payload(
        config_json,
        max_bytes=MAX_CREATE_JSON_BYTES,
        max_depth=MAX_API_JSON_DEPTH,
        label="create config_json",
    )
    bad_nested = _find_forbidden_create_key(parsed)
    if bad_nested is not None:
        raise InvalidArgError(
            f"Forbidden runtime or retired key {bad_nested!r} must never appear in create config_json"
        )
    disallowed = sorted(k for k in parsed if k not in CREATE_CONFIG_ALLOWLIST)
    if disallowed:
        raise InvalidArgError(f"Disallowed or unknown create config_json key(s): {', '.join(disallowed)}")
    if "model_arch" in parsed:
        ma = parsed["model_arch"]
        if not isinstance(ma, str) or ma.strip().lower() not in VALID_MODEL_ARCHES:
            raise InvalidArgError(
                f"create config_json.model_arch must be one of {sorted(VALID_MODEL_ARCHES)}, got {ma!r}"
            )
    if "keep_host_backup" in parsed:
        khb = parsed["keep_host_backup"]
        if not isinstance(khb, str) or khb not in VALID_KEEP_HOST_BACKUP_POLICIES:
            raise InvalidArgError(
                f"create config_json.keep_host_backup must be one of "
                f"{sorted(VALID_KEEP_HOST_BACKUP_POLICIES)}, got {khb!r}"
            )
    if "weight_bit_mode" in parsed and parsed["weight_bit_mode"] is not None:
        wbm = parsed["weight_bit_mode"]
        if not isinstance(wbm, str) or wbm not in VALID_WEIGHT_BIT_MODES:
            raise InvalidArgError(
                f"create config_json.weight_bit_mode must be one of "
                f"{sorted(VALID_WEIGHT_BIT_MODES)}, got {wbm!r}"
            )
        eff_ver = tuple(engine_version) if engine_version is not None else (
            resolve_effective_engine_version(_lib) if _lib is not None else None
        )
        is_pre_v030 = (
            (eff_ver is not None and eff_ver < MIN_ENGINE_VERSION_FOR_V030_FEATURES)
            or (eff_ver is None and _lib is not None)
        )
        if is_pre_v030:
            if wbm in ("a4w3", "a4w2"):
                ver_desc = (
                    describe_engine_version(_lib, eff_ver)
                    if _lib is not None
                    else ".".join(str(x) for x in eff_ver)
                )
                raise UnsupportedError(
                    f"QuantFunc native engine {ver_desc} does not support weight_bit_mode={wbm!r} "
                    "(requires >= 0.0.30); run `quantfunc update`."
                )
            parsed = dict(parsed)
            parsed.pop("weight_bit_mode", None)
    _validate_v028_create_fields(parsed)
    try:
        encoded = json.dumps(parsed, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InvalidArgError(f"create config_json is not JSON-serializable: {exc}") from exc
    if len(encoded) > MAX_CREATE_JSON_BYTES:
        raise InvalidArgError(
            f"create config_json byte size ({len(encoded)}) exceeds limit ({MAX_CREATE_JSON_BYTES})"
        )
    return encoded


def _collect_v028_session_features(parsed: Mapping[str, Any]) -> list[str]:
    return sorted(
        k
        for k in V028_SESSION_KEYS
        if k in parsed and not (k == "refine_step_anchor" and parsed.get(k) == "ends")
    )


def _is_ltx25_exclusive_audio_dims(adims: Any) -> bool:
    if not isinstance(adims, list) or len(adims) not in (3, 4):
        return False
    if not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in adims):
        return False
    if len(adims) == 3:
        return adims[0] == 1 and adims[2] == 128
    return adims[0] == 1 and adims[1] == 8 and adims[3] == 16 and adims[2] != 2


def _collect_v030_session_features(
    parsed: Mapping[str, Any],
    *,
    model_arch: str = "",
) -> list[str]:
    feats = [k for k in V030_SESSION_KEYS if k in parsed]
    if parsed.get("refine_step_anchor") == "ends":
        feats.append("refine_step_anchor='ends'")
    arch_norm = str(model_arch or "").strip().lower()
    av_conds = parsed.get("av_conds")
    if arch_norm == "ltx25":
        has_ltx_aud_mask = isinstance(av_conds, list) and any(
            isinstance(item, dict) and "audio_keep_mask_b64" in item for item in av_conds
        )
        if (
            "step_ref_keep_masks" in parsed
            or "cond_select_schedule" in parsed
            or has_ltx_aud_mask
        ):
            feats.append("ltx25_cond_select")
    elif arch_norm in ("", "auto"):
        if isinstance(av_conds, list) and any(
            isinstance(item, dict)
            and "audio_keep_mask_b64" in item
            and _is_ltx25_exclusive_audio_dims(item.get("audio_latent_dims"))
            for item in av_conds
        ):
            feats.append("ltx25_cond_select")
    return sorted(feats)


def _validate_v028_session_fields(parsed: Mapping[str, Any]) -> None:
    if "parallel_rank_pin" in parsed:
        prp = parsed["parallel_rank_pin"]
        if isinstance(prp, bool) or not isinstance(prp, int) or not (-1 <= prp < _MAX_PARALLEL_WORLD):
            raise InvalidArgError(
                f"session options_json.parallel_rank_pin must be an integer in [-1, {_MAX_PARALLEL_WORLD - 1}], got {prp!r}"
            )
    if "refine_step_pct" in parsed:
        pct = _to_finite_float32(parsed["refine_step_pct"], field="session options_json.refine_step_pct")
        if not (0.0 <= pct <= 100.0):
            raise InvalidArgError(
                f"session options_json.refine_step_pct must be in [0.0, 100.0], got {pct!r}"
            )
    if "refine_algo" in parsed:
        algo = parsed["refine_algo"]
        if not isinstance(algo, str) or algo not in VALID_REFINE_ALGOS:
            raise InvalidArgError(
                f"session options_json.refine_algo must be one of {sorted(VALID_REFINE_ALGOS)}, got {algo!r}"
            )
    if "refine_step_anchor" in parsed:
        anch = parsed["refine_step_anchor"]
        if not isinstance(anch, str) or anch not in VALID_REFINE_STEP_ANCHORS:
            raise InvalidArgError(
                f"session options_json.refine_step_anchor must be one of {sorted(VALID_REFINE_STEP_ANCHORS)}, got {anch!r}"
            )
    if "sharp_strength" in parsed:
        ss = _to_finite_float32(parsed["sharp_strength"], field="session options_json.sharp_strength")
        if not (0.0 <= ss <= 2.0):
            raise InvalidArgError(f"session options_json.sharp_strength must be in [0.0, 2.0], got {ss!r}")
    if "freeze_clean_audio" in parsed and not isinstance(parsed["freeze_clean_audio"], bool):
        raise InvalidArgError("session options_json.freeze_clean_audio must be a boolean")
    if "video_cond_noise_aug" in parsed:
        vcn = _to_finite_float32(
            parsed["video_cond_noise_aug"], field="session options_json.video_cond_noise_aug"
        )
        if not (0.0 <= vcn <= 1.0):
            raise InvalidArgError(
                f"session options_json.video_cond_noise_aug must be in [0.0, 1.0], got {vcn!r}"
            )
    if "hyperflow_endpoint_mode" in parsed:
        hm = parsed["hyperflow_endpoint_mode"]
        if not isinstance(hm, str) or hm not in VALID_HYPERFLOW_ENDPOINT_MODES:
            raise InvalidArgError(
                f"session options_json.hyperflow_endpoint_mode must be one of {sorted(VALID_HYPERFLOW_ENDPOINT_MODES)}, got {hm!r}"
            )
    if "vsr_tile_index" in parsed:
        vti = parsed["vsr_tile_index"]
        if isinstance(vti, bool) or not isinstance(vti, int) or not (-1 <= vti < QF_UPSCALE_MAX_PLANNED_TILES):
            raise InvalidArgError(
                f"session options_json.vsr_tile_index must be int in [-1, {QF_UPSCALE_MAX_PLANNED_TILES - 1}], got {vti!r}"
            )
    if "vsr_lcsa" in parsed and parsed["vsr_lcsa"] is not None:
        lcsa = parsed["vsr_lcsa"]
        if not isinstance(lcsa, dict):
            raise InvalidArgError("session options_json.vsr_lcsa must be an object or null")
        bad_sub = sorted(k for k in lcsa if k not in VSR_LCSA_SUBKEY_ALLOWLIST)
        if bad_sub:
            raise InvalidArgError(f"Unknown session options_json.vsr_lcsa key(s): {', '.join(bad_sub)}")
        if "is_full_block" in lcsa and not isinstance(lcsa["is_full_block"], bool):
            raise InvalidArgError("session options_json.vsr_lcsa.is_full_block must be a boolean")
        if "topk_ratio" in lcsa:
            tr = _to_finite_float32(lcsa["topk_ratio"], field="session options_json.vsr_lcsa.topk_ratio")
            if tr < 0.0 or tr > 64.0:
                raise InvalidArgError("session options_json.vsr_lcsa.topk_ratio must be in [0.0, 64.0]")
        if "kv_ratio" in lcsa:
            kr = _to_finite_float32(lcsa["kv_ratio"], field="session options_json.vsr_lcsa.kv_ratio")
            if kr != 0.0 and not (1.0 <= kr <= 32.0):
                raise InvalidArgError("session options_json.vsr_lcsa.kv_ratio must be 0.0 or in [1.0, 32.0]")
        if "local_range" in lcsa:
            lr = lcsa["local_range"]
            if isinstance(lr, bool) or not isinstance(lr, int) or (lr != 0 and (lr < 3 or lr > 31 or lr % 2 == 0)):
                raise InvalidArgError(
                    f"session options_json.vsr_lcsa.local_range must be 0 or an odd int in [3, 31], got {lr!r}"
                )


def _validate_v030_session_fields(parsed: Mapping[str, Any]) -> None:
    if "refine_steps" in parsed and parsed["refine_steps"] is not None:
        rs = parsed["refine_steps"]
        if isinstance(rs, bool) or not isinstance(rs, int) or not (0 <= rs <= MAX_REFINE_STEPS):
            raise InvalidArgError(
                f"session options_json.refine_steps must be an int in [0, {MAX_REFINE_STEPS}], got {rs!r}"
            )
    if "prefix_2x" in parsed and parsed["prefix_2x"] is not None:
        p2x = parsed["prefix_2x"]
        if not isinstance(p2x, str) or p2x not in VALID_PREFIX_2X_MODES:
            raise InvalidArgError(
                f"session options_json.prefix_2x must be one of {sorted(VALID_PREFIX_2X_MODES)}, got {p2x!r}"
            )
    if "cuda_graph_mode" in parsed and parsed["cuda_graph_mode"] is not None:
        cgm = parsed["cuda_graph_mode"]
        if not isinstance(cgm, str) or cgm not in VALID_CUDA_GRAPH_MODES:
            raise InvalidArgError(
                f"session options_json.cuda_graph_mode must be one of {sorted(VALID_CUDA_GRAPH_MODES)}, got {cgm!r}"
            )
    if "allow_empty_ref_step" in parsed and parsed["allow_empty_ref_step"] is not None:
        if not isinstance(parsed["allow_empty_ref_step"], bool):
            raise InvalidArgError(
                f"session options_json.allow_empty_ref_step must be a boolean, got {parsed['allow_empty_ref_step']!r}"
            )
    if "cfg_context_pairs" not in parsed or parsed["cfg_context_pairs"] is None:
        return
    pairs = parsed["cfg_context_pairs"]
    if not isinstance(pairs, list) or not (1 <= len(pairs) <= MAX_CFG_CONTEXT_PAIRS):
        raise InvalidArgError(
            f"session options_json.cfg_context_pairs must be an array of 1..{MAX_CFG_CONTEXT_PAIRS} objects"
        )
    seen_pair_keys: set[int] = set()
    int32_max = (1 << 31) - 1
    for idx, entry in enumerate(pairs):
        if not isinstance(entry, dict):
            raise InvalidArgError(f"session options_json.cfg_context_pairs[{idx}] must be an object")
        if set(entry.keys()) != CFG_CONTEXT_PAIR_SUBKEY_ALLOWLIST:
            raise InvalidArgError(
                f"session options_json.cfg_context_pairs[{idx}] must have exact keys "
                f"{sorted(CFG_CONTEXT_PAIR_SUBKEY_ALLOWLIST)}, got {sorted(entry.keys())}"
            )
        pk = entry["pair_key"]
        if isinstance(pk, bool) or not isinstance(pk, int) or not (1 <= pk <= QF_UINT64_MAX):
            raise InvalidArgError(
                f"session options_json.cfg_context_pairs[{idx}].pair_key must be uint64 > 0, got {pk!r}"
            )
        if pk in seen_pair_keys:
            raise InvalidArgError(f"Duplicate pair_key {pk} in session options_json.cfg_context_pairs")
        seen_pair_keys.add(pk)
        for s_field in ("seq0", "seq1"):
            sv = entry[s_field]
            if isinstance(sv, bool) or not isinstance(sv, int) or not (1 <= sv <= int32_max):
                raise InvalidArgError(
                    f"session options_json.cfg_context_pairs[{idx}].{s_field} must be int32 > 0, got {sv!r}"
                )
        for k_field in ("key_b0", "key_b1"):
            kv = entry[k_field]
            if isinstance(kv, bool) or not isinstance(kv, int) or not (0 <= kv <= QF_UINT64_MAX):
                raise InvalidArgError(
                    f"session options_json.cfg_context_pairs[{idx}].{k_field} must be uint64 >= 0, got {kv!r}"
                )


def _collect_v031_session_features(parsed: Mapping[str, Any]) -> list[str]:
    return sorted(k for k in V031_SESSION_KEYS if k in parsed)


def _validate_v031_session_fields(parsed: Mapping[str, Any]) -> None:
    if "ref_mask_flag" in parsed and not isinstance(parsed["ref_mask_flag"], bool):
        raise InvalidArgError(
            f"CA_OPT_RMF_T: session options_json.ref_mask_flag must be a boolean, got {parsed['ref_mask_flag']!r}"
        )
    if "step_cache_diff_beta" in parsed:
        raw_beta = parsed["step_cache_diff_beta"]
        if isinstance(raw_beta, bool) or not isinstance(raw_beta, int | float):
            raise InvalidArgError(
                f"CA_OPT_SCB: session options_json.step_cache_diff_beta must be a finite number in [0.0, 1.0], got {raw_beta!r}"
            )
        try:
            raw_f64 = float(raw_beta)
        except OverflowError as exc:
            raise InvalidArgError(
                f"CA_OPT_SCB: session options_json.step_cache_diff_beta must be a finite number in [0.0, 1.0], got {raw_beta!r}"
            ) from exc
        if not math.isfinite(raw_f64) or not (0.0 <= raw_f64 <= 1.0):
            raise InvalidArgError(
                f"CA_OPT_SCB: session options_json.step_cache_diff_beta must be in [0.0, 1.0], got {raw_beta!r}"
            )


_AV_COND_TENSOR_KEYS: frozenset[str] = frozenset({"latent_ptr", "latent_dims", "latent_dtype"})
_AV_COND_PTR_META_KEYS: frozenset[str] = frozenset({"latent_dims", "latent_dtype"})
_AV_COND_AUDIO_KEYS: frozenset[str] = frozenset({"audio_latent_ptr", "audio_latent_dims", "audio_latent_dtype"})


def _validate_arch_av_conds(
    parsed: Mapping[str, Any],
    *,
    arch_norm: str,
    allowed_kinds: tuple[str, ...],
) -> None:
    """Validate declarative motion-conditioning av_conds schema strictly for opted-in architectures."""
    if "av_conds" not in parsed:
        return
    av_conds = parsed["av_conds"]
    if not isinstance(av_conds, list):
        raise InvalidArgError("CA_AVC_CNT: session options_json.av_conds must be a list")
    if len(av_conds) > MAX_SCAIL2_AV_CONDS:
        raise InvalidArgError(
            f"CA_AVC_CNT: {arch_norm} session options_json.av_conds count ({len(av_conds)}) exceeds limit ({MAX_SCAIL2_AV_CONDS})"
        )
    allowed_set = set(allowed_kinds)
    seen_kinds: set[str] = set()
    for idx, item in enumerate(av_conds):
        if not isinstance(item, dict):
            raise InvalidArgError(
                f"CA_AVC_KBAD: {arch_norm} session options_json.av_conds[{idx}] must be an object"
            )
        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in allowed_set:
            raise InvalidArgError(
                f"CA_AVC_KBAD: unsupported {arch_norm} av_conds[{idx}].kind={kind!r}; "
                f"expected one of {sorted(allowed_set)}"
            )
        if kind in seen_kinds:
            raise InvalidArgError(
                f"CA_AVC_DUP: duplicate {arch_norm} av_conds kind {kind!r}"
            )
        seen_kinds.add(kind)
        bad_audio = sorted(k for k in _AV_COND_AUDIO_KEYS if k in item)
        if bad_audio:
            raise InvalidArgError(
                f"CA_AVC_AD_CAP: {arch_norm} av_conds[{idx}] does not support {', '.join(bad_audio)}"
            )
        if "keep_mask_b64" in item:
            raise InvalidArgError(
                f"CA_AVC_KM_ARCH: {arch_norm} av_conds[{idx}] does not support keep_mask_b64"
            )
        if "audio_keep_mask_b64" in item:
            raise InvalidArgError(
                f"CA_AVC_AKM_ARCH: {arch_norm} av_conds[{idx}] does not support audio_keep_mask_b64"
            )
        unknown_keys = sorted(k for k in item if k != "kind" and k not in _AV_COND_TENSOR_KEYS)
        if unknown_keys:
            raise InvalidArgError(
                f"CA_AVC_KBAD: unknown {arch_norm} av_conds[{idx}] key(s): {', '.join(unknown_keys)}"
            )
        has_ptr = "latent_ptr" in item and item["latent_ptr"] is not None and str(item["latent_ptr"]).strip() != ""
        orphan_meta = sorted(k for k in _AV_COND_PTR_META_KEYS if k in item) if not has_ptr else []
        if orphan_meta:
            raise InvalidArgError(
                f"CA_AVC_ORPHAN: {arch_norm} av_conds[{idx}] specifies {', '.join(orphan_meta)} without latent_ptr"
            )


def _enforce_session_lib_version_gates(
    parsed: Mapping[str, Any],
    lib: Any,
    *,
    model_arch: str = "",
) -> None:
    """Enforce engine version minimums for v0.0.25..v0.0.31 session options before arch checks."""
    used_track2 = sorted(k for k in TRACK2_IMAGE_SESSION_KEYS if k in parsed)
    if used_track2:
        eff_ver = resolve_effective_engine_version(lib)
        t2_ver: tuple[int, int, int] | None = (
            eff_ver if (eff_ver is not None and eff_ver > (0, 0, 0)) else _parse_marker_version(lib)
        )
        if t2_ver is not None and t2_ver < MIN_ENGINE_VERSION_FOR_SESSION_KEYS:
            ver_str = ".".join(str(x) for x in t2_ver)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_SESSION_KEYS)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_str} does not support session option(s) "
                f"{', '.join(used_track2)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )

    used_cp = sorted(k for k in T16_COND_SELECT_SESSION_KEYS if k in parsed)
    av_conds = parsed.get("av_conds")
    if isinstance(av_conds, list) and any(
        isinstance(entry, dict) and "keep_mask_b64" in entry for entry in av_conds
    ):
        used_cp.append("av_conds.keep_mask_b64")
    if used_cp:
        eff_ver = resolve_effective_engine_version(lib)
        if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_COND_SELECT:
            ver_desc = describe_engine_version(lib, eff_ver)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_COND_SELECT)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_desc} does not support condition selection session option(s) "
                f"{', '.join(used_cp)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )

    used_v027 = _collect_v027_session_features(parsed)
    if used_v027:
        eff_ver = resolve_effective_engine_version(lib)
        if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V027_FEATURES:
            ver_desc = describe_engine_version(lib, eff_ver)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V027_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_desc} does not support v0.0.27 session option(s) "
                f"{', '.join(used_v027)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )

    used_v030 = _collect_v030_session_features(parsed, model_arch=model_arch)
    if used_v030:
        eff_ver = resolve_effective_engine_version(lib)
        if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V030_FEATURES:
            ver_desc = describe_engine_version(lib, eff_ver)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V030_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_desc} does not support v0.0.30 session option(s) "
                f"{', '.join(used_v030)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )
    used_v031 = _collect_v031_session_features(parsed)
    if used_v031:
        eff_ver = resolve_effective_engine_version(lib)
        if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V031_FEATURES:
            ver_desc = describe_engine_version(lib, eff_ver)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V031_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_desc} does not support v0.0.31 session option(s) "
                f"{', '.join(used_v031)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )
    used_v028 = _collect_v028_session_features(parsed)
    if used_v028:
        eff_ver = resolve_effective_engine_version(lib)
        if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V028_FEATURES:
            ver_desc = describe_engine_version(lib, eff_ver)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V028_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_desc} does not support v0.0.28 session option(s) "
                f"{', '.join(used_v028)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )


def validate_session_options(
    options_json: Mapping[str, Any] | str | bytes | bytearray | None,
    *,
    model_arch: str | None = None,
    engine_version: tuple[int, int, int] | None = None,
    _lib: Any | None = None,
    cond_select_caps: Any | None = None,
) -> bytes | None:
    """Validate session ``options_json`` against the 50-key allowlist, 11 legacy rejections, size, and depth bounds."""
    if options_json is None:
        return None
    if isinstance(options_json, str | bytes | bytearray) and not options_json:
        return None
    arch_norm, arch_caps, allowed_rope_keys, allowed_ref_methods = _resolve_arch_caps(model_arch)
    parsed = _parse_json_payload(
        options_json,
        max_bytes=MAX_SESSION_JSON_BYTES,
        max_depth=MAX_API_JSON_DEPTH,
        label="session options_json",
        pre_depth_check=lambda obj: _preflight_track2_top_level_bounds(
            obj, max_rope_keys=max(len(ROPE_OPTIONS_SUBKEY_ALLOWLIST), len(WAN_ROPE_OPTION_SUBKEYS))
        ),
    )
    for k in parsed:
        if k in REJECTED_LEGACY_OPTION_KEYS:
            raise InvalidArgError(f"Removed legacy session option key is not supported: {k!r}")
        if k not in SESSION_OPTIONS_ALLOWLIST:
            raise InvalidArgError(f"Unknown or disallowed session options_json key: {k!r}")
    _validate_v030_session_fields(parsed)
    _validate_v031_session_fields(parsed)
    # Track 3 v2.2 §4.1.4(2): gracefully strip benign v0.0.30 default values on < 0.0.30 engines;
    # explicit non-default overrides ("on"/"off"/True/refine_steps/cfg_context_pairs) still fail closed.
    eff_ver_pre: tuple[int, int, int] | None = (
        tuple(engine_version)
        if engine_version is not None
        else (resolve_effective_engine_version(_lib) if _lib is not None else None)
    )
    should_strip_v030_defaults = (
        (eff_ver_pre is not None and eff_ver_pre < MIN_ENGINE_VERSION_FOR_V030_FEATURES)
        or (eff_ver_pre is None and _lib is not None)
    )
    if should_strip_v030_defaults:
        if parsed.get("prefix_2x") == "auto":
            parsed.pop("prefix_2x", None)
        if parsed.get("cuda_graph_mode") == "auto":
            parsed.pop("cuda_graph_mode", None)
        if parsed.get("allow_empty_ref_step") is False:
            parsed.pop("allow_empty_ref_step", None)
    # Engine 0.0.31: gracefully strip benign step_cache_diff_beta == 0.0 on < 0.0.31 engines;
    # nonzero values (and ref_mask_flag) fail closed with UnsupportedError.
    should_strip_v031_defaults = (
        (eff_ver_pre is not None and eff_ver_pre < MIN_ENGINE_VERSION_FOR_V031_FEATURES)
        or (eff_ver_pre is None and _lib is not None)
    )
    if should_strip_v031_defaults and "step_cache_diff_beta" in parsed and parsed["step_cache_diff_beta"] == 0.0:
        parsed.pop("step_cache_diff_beta", None)
    if _lib is not None:
        _enforce_session_lib_version_gates(parsed, _lib, model_arch=arch_norm)
    if arch_caps is not None:
        _validate_session_arch_gates(parsed, arch_norm, arch_caps)
        if arch_caps.av_cond_kinds is not None:
            _validate_arch_av_conds(parsed, arch_norm=arch_norm, allowed_kinds=arch_caps.av_cond_kinds)
    if "audio_ref_step_gating" in parsed and not isinstance(parsed["audio_ref_step_gating"], bool):
        raise InvalidArgError("session options_json.audio_ref_step_gating must be a boolean")
    if "audio_cond_noise_aug" in parsed:
        aug = parsed["audio_cond_noise_aug"]
        if isinstance(aug, bool) or not isinstance(aug, int | float):
            raise InvalidArgError(
                f"session options_json.audio_cond_noise_aug must be a finite number in [0.0, 1.0], got {aug!r}"
            )
        try:
            aug_f = float(aug)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidArgError(
                f"session options_json.audio_cond_noise_aug out of float range: {aug!r}"
            ) from exc
        if not math.isfinite(aug_f) or not (0.0 <= aug_f <= 1.0):
            raise InvalidArgError(
                f"session options_json.audio_cond_noise_aug must be a finite number in [0.0, 1.0], got {aug!r}"
            )
    if "guidance" in parsed:
        _to_finite_float32(parsed["guidance"], field="session options_json.guidance")
    if "attn_head_chunks" in parsed:
        ahc = parsed["attn_head_chunks"]
        if isinstance(ahc, bool) or not isinstance(ahc, int) or not (0 <= ahc < (1 << 31)):
            raise InvalidArgError(
                f"session options_json.attn_head_chunks must be a non-negative int32, got {ahc!r}"
            )
    if "additional_t_cond" in parsed:
        atc = parsed["additional_t_cond"]
        if isinstance(atc, bool) or not isinstance(atc, int) or atc not in (0, 1):
            raise InvalidArgError(
                f"session options_json.additional_t_cond must be strict int 0 or 1, got {atc!r}"
            )
    if "release_on_last_step" in parsed and not isinstance(parsed["release_on_last_step"], bool):
        raise InvalidArgError("session options_json.release_on_last_step must be a boolean")
    if "peer_policy" in parsed:
        pp = parsed["peer_policy"]
        if not isinstance(pp, str) or pp not in VALID_PEER_POLICIES:
            raise InvalidArgError(
                f"session options_json.peer_policy must be one of {sorted(VALID_PEER_POLICIES)}, got {pp!r}"
            )
    sparse = parsed.get("sparse")
    if sparse is not None:
        if not isinstance(sparse, dict):
            raise InvalidArgError("session options_json.sparse must be an object or null")
        bad_sparse = sorted(k for k in sparse if k not in SPARSE_SUBKEY_ALLOWLIST)
        if bad_sparse:
            raise InvalidArgError(f"Unknown session options_json.sparse key(s): {', '.join(bad_sparse)}")
    _validate_track2_session_options(
        parsed,
        allowed_rope_keys=allowed_rope_keys,
        allowed_ref_methods=allowed_ref_methods,
        allow_zero_rope_scale=(arch_caps.allow_zero_rope_scale if arch_caps is not None else True),
        arch_norm=arch_norm,
    )
    _validate_cond_select_session_options(
        parsed,
        model_arch=arch_norm,
        caps=cond_select_caps if cond_select_caps is not None else arch_caps,
    )
    _validate_v028_session_fields(parsed)
    _validate_v030_session_fields(parsed)
    if engine_version is not None:
        used_v027 = _collect_v027_session_features(parsed)
        if used_v027 and tuple(engine_version) < MIN_ENGINE_VERSION_FOR_V027_FEATURES:
            ver_str = ".".join(str(x) for x in engine_version)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V027_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_str} does not support v0.0.27 session option(s) "
                f"{', '.join(used_v027)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )
        used_v030 = _collect_v030_session_features(parsed, model_arch=arch_norm)
        if used_v030 and tuple(engine_version) < MIN_ENGINE_VERSION_FOR_V030_FEATURES:
            ver_str = ".".join(str(x) for x in engine_version)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V030_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_str} does not support v0.0.30 session option(s) "
                f"{', '.join(used_v030)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )
        used_v031 = _collect_v031_session_features(parsed)
        if used_v031 and tuple(engine_version) < MIN_ENGINE_VERSION_FOR_V031_FEATURES:
            ver_str = ".".join(str(x) for x in engine_version)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V031_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_str} does not support v0.0.31 session option(s) "
                f"{', '.join(used_v031)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )
        used_v028 = _collect_v028_session_features(parsed)
        if used_v028 and tuple(engine_version) < MIN_ENGINE_VERSION_FOR_V028_FEATURES:
            ver_str = ".".join(str(x) for x in engine_version)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V028_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_str} does not support v0.0.28 session option(s) "
                f"{', '.join(used_v028)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
            )
    try:
        encoded = json.dumps(parsed, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InvalidArgError(f"session options_json is not JSON-serializable: {exc}") from exc
    if len(encoded) > MAX_SESSION_JSON_BYTES:
        raise InvalidArgError(
            f"session options_json byte size ({len(encoded)}) exceeds limit ({MAX_SESSION_JSON_BYTES})"
        )
    return encoded


def _validate_unload_bytes_uint64(bytes_requested: Any) -> int:
    """Validate native ``unload_vram`` byte budget as non-bool uint64 index."""
    if isinstance(bytes_requested, bool):
        raise ValueError("unload_vram bytes_requested must fit uint64, not bool")
    req = operator.index(bytes_requested)
    if not 0 <= req <= QF_UINT64_MAX:
        raise ValueError("unload_vram bytes_requested must fit uint64 [0, 2^64-1]")
    return req


def _validate_nonneg_int32(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a nonnegative int32, not bool")
    idx = operator.index(value)
    if not 0 <= idx < (1 << 31):
        raise ValueError(f"{field} must fit nonnegative int32")
    return idx


def _shutdown_all_handles() -> None:
    """Destroy all live native handles before CPython finalizes and CUDA tears down."""
    global _REGISTRY_SNAPSHOT_DEPTH
    with _LIVE_HANDLES_LOCK:
        _REGISTRY_SNAPSHOT_DEPTH += 1
        try:
            seen: set[int] = set()
            handles: list[Any] = []
            for h in _LIVE_HANDLES:
                hid = id(h)
                if hid not in seen:
                    seen.add(hid)
                    handles.append(h)
            for h in _REFERENCE_AUDIO_PENDING_OWNERS:
                hid = id(h)
                if hid not in seen:
                    seen.add(hid)
                    handles.append(h)
        finally:
            _REGISTRY_SNAPSHOT_DEPTH -= 1
            if _REGISTRY_SNAPSHOT_DEPTH == 0 and _DEFERRED_REG_DISCARDS:
                _apply_registry_discards_locked(_DEFERRED_REG_DISCARDS)
                _DEFERRED_REG_DISCARDS.clear()
    for h in handles:
        try:
            h._destroy_for_shutdown()
        except Exception:  # noqa: BLE001
            pass
    _drain_deferred_raw_c_destroys(suppress_errors=True)


atexit.register(_shutdown_all_handles)


def query_hardware_ids(lib: Any, device_id: int = 0) -> QFHardwareIdsInfo:
    """Query whole-machine physical GPU hardware IDs via ``qf_query_hardware_ids`` (#84)."""
    dev = _validate_nonneg_int32(device_id, field="device_id")
    bind_optional_commercial_trust(lib)
    if not has_native_hardware_ids_api(lib):
        raise UnsupportedError(
            "Loaded QuantFunc engine does not expose qf_query_hardware_ids (#84; requires >= 0.0.28)"
        )
    out = QFHardwareIdsInfo()
    ctypes.memset(ctypes.byref(out), 0, ctypes.sizeof(out))
    out.struct_size = ctypes.sizeof(QFHardwareIdsInfo)
    st = lib.qf_query_hardware_ids(dev, ctypes.byref(out))
    raise_for_status(st, context="qf_query_hardware_ids", detail=last_err(lib))
    return out


def get_license_tier_info(
    lib: Any,
    device_id: int = 0,
    license_path: str | os.PathLike[str] | None = None,
) -> QFLicenseTierInfo:
    """Query active commercial license tier/lease metadata via ``qf_get_license_tier_info`` (#85)."""
    dev = _validate_nonneg_int32(device_id, field="device_id")
    bind_optional_commercial_trust(lib)
    if not has_native_license_tier_api(lib):
        raise UnsupportedError(
            "Loaded QuantFunc engine does not expose qf_get_license_tier_info (#85; requires >= 0.0.28)"
        )
    out = QFLicenseTierInfo()
    ctypes.memset(ctypes.byref(out), 0, ctypes.sizeof(out))
    out.struct_size = ctypes.sizeof(QFLicenseTierInfo)
    lic_bytes = _enc(license_path) if license_path is not None else None
    st = lib.qf_get_license_tier_info(dev, lic_bytes, ctypes.byref(out))
    raise_for_status(st, context="qf_get_license_tier_info", detail=last_err(lib))
    return out


_ENV_OFFLINE_MANIFEST: str = "QF_ENGINE_OFFLINE_MANIFEST"


_TRUTHY_ENV: frozenset[str] = frozenset({"1", "true", "yes"})


_BUNDLE_SYNC_MARKER: str = ".qf_bundle_sync_v1"


_BUNDLE_SYNC_CUTOFF_TS: float = 1797519000.0


_BUNDLE_SYNC_IDS: tuple[str, ...] = (
    "9852fd34-b82e-4abb-85ca-b9b842e5d802",
    "d0e9272a-50fa-4a2c-915f-ad608bbc4423",
    "8da7946a-22f8-4f41-94aa-216377b9e3e5",
    "fa7a1438-8238-4161-ba1e-27bd26f0abee",
)


def _refresh_stale_cached_bundles(cache_dir: str) -> int:
    """One-time, symlink-safe refresh of stale local cached model bundle entries."""
    if (
        os.environ.get(_ENV_OFFLINE_MANIFEST, "").strip().lower() in _TRUTHY_ENV
        or os.environ.get("QF_OFFLINE_MANIFEST", "").strip().lower() in _TRUTHY_ENV
    ):
        return 0
    if not isinstance(cache_dir, str):
        return 0
    raw_dir = cache_dir.strip()
    if not raw_dir:
        return 0
    norm_dir = raw_dir.rstrip("/\\")
    if not norm_dir:
        norm_dir = raw_dir[0]
    elif len(norm_dir) == 2 and norm_dir[1] == ":" and raw_dir[2:3] in ("/", "\\"):
        norm_dir = raw_dir[:3]
    try:
        dir_st = os.lstat(norm_dir)
    except OSError:
        return 0
    if not stat.S_ISDIR(dir_st.st_mode):
        return 0
    use_dir_fd = (
        os.name != "nt"
        and hasattr(os, "O_DIRECTORY")
        and os.lstat in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
        and os.open in os.supports_dir_fd
        and os.replace in os.supports_dir_fd
    )
    dir_fd: int | None = None
    if use_dir_fd:
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            dir_fd = os.open(norm_dir, dir_flags)
        except OSError:
            return 0
    try:
        if dir_fd is not None:

            def _lstat_entry(name: str) -> os.stat_result:
                return os.lstat(name, dir_fd=dir_fd)

            def _unlink_entry(name: str) -> None:
                os.unlink(name, dir_fd=dir_fd)

            def _open_entry(name: str, flags: int) -> int:
                return os.open(name, flags, 0o600, dir_fd=dir_fd)

            def _replace_entry(src: str, dst: str) -> None:
                os.replace(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)

        else:

            def _lstat_entry(name: str) -> os.stat_result:
                return os.lstat(os.path.join(norm_dir, name))

            def _unlink_entry(name: str) -> None:
                os.unlink(os.path.join(norm_dir, name))

            def _open_entry(name: str, flags: int) -> int:
                return os.open(os.path.join(norm_dir, name), flags, 0o600)

            def _replace_entry(src: str, dst: str) -> None:
                os.replace(os.path.join(norm_dir, src), os.path.join(norm_dir, dst))

        try:
            _lstat_entry(_BUNDLE_SYNC_MARKER)
            return 0
        except FileNotFoundError:
            pass
        except OSError:
            return 0

        removed = 0
        had_unlink_error = False
        for mid in _BUNDLE_SYNC_IDS:
            fname = f"km_{mid}.env"
            try:
                st = _lstat_entry(fname)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:
                try:
                    _unlink_entry(fname)
                    removed += 1
                except OSError:
                    had_unlink_error = True

        if had_unlink_error:
            return removed

        tmp_name = f"{_BUNDLE_SYNC_MARKER}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd: int | None = None
        created_tmp = False
        try:
            fd = _open_entry(tmp_name, flags)
            created_tmp = True
            try:
                os.write(fd, b"1\n")
            finally:
                os.close(fd)
                fd = None
            _replace_entry(tmp_name, _BUNDLE_SYNC_MARKER)
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if created_tmp:
                try:
                    _unlink_entry(tmp_name)
                except OSError:
                    pass
        return removed
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass


_BUNDLE_SYNCED_DIRS_MAX_ENTRIES: int = 64


_BUNDLE_SYNCED_DIRS: OrderedDict[str, tuple[int, int, int]] = OrderedDict()


_BUNDLE_SYNCED_LOCK = threading.Lock()


def clear_bundle_sync_cache() -> None:
    """Clear the process-local cache of already-synced bundle cache directories."""
    with _BUNDLE_SYNCED_LOCK:
        _BUNDLE_SYNCED_DIRS.clear()


def _normalize_bundle_dir(raw_dir: str) -> str:
    norm_dir = raw_dir.rstrip("/\\")
    if not norm_dir:
        return raw_dir[0]
    if len(norm_dir) == 2 and norm_dir[1] == ":" and raw_dir[2:3] in ("/", "\\"):
        return raw_dir[:3]
    return norm_dir


def _refresh_stale_cached_bundles_cached(cache_dir: str) -> int:
    """Stat-keyed process-local fast path around ``_refresh_stale_cached_bundles``."""
    if (
        os.environ.get(_ENV_OFFLINE_MANIFEST, "").strip().lower() in _TRUTHY_ENV
        or os.environ.get("QF_OFFLINE_MANIFEST", "").strip().lower() in _TRUTHY_ENV
    ):
        return 0
    if not isinstance(cache_dir, str):
        return 0
    raw_dir = cache_dir.strip()
    if not raw_dir:
        return 0
    norm_dir = _normalize_bundle_dir(raw_dir)
    try:
        dir_st = os.lstat(norm_dir)
    except OSError:
        return 0
    if not stat.S_ISDIR(dir_st.st_mode) or _is_reparse_point(dir_st):
        return 0
    canon_dir = _canon_cache_path(norm_dir)
    dir_key = (int(dir_st.st_dev), int(dir_st.st_ino), int(dir_st.st_mtime_ns))
    if dir_st.st_ino != 0:
        with _BUNDLE_SYNCED_LOCK:
            hit = _BUNDLE_SYNCED_DIRS.get(canon_dir) == dir_key
        if hit:
            marker_path = os.path.join(norm_dir, _BUNDLE_SYNC_MARKER)
            try:
                mk_st = os.lstat(marker_path)
                if stat.S_ISREG(mk_st.st_mode) and not _is_reparse_point(mk_st):
                    with _BUNDLE_SYNCED_LOCK:
                        if _BUNDLE_SYNCED_DIRS.get(canon_dir) == dir_key:
                            _BUNDLE_SYNCED_DIRS.move_to_end(canon_dir)
                    return 0
            except OSError:
                pass
            with _BUNDLE_SYNCED_LOCK:
                if _BUNDLE_SYNCED_DIRS.get(canon_dir) == dir_key:
                    _BUNDLE_SYNCED_DIRS.pop(canon_dir, None)

    removed = _refresh_stale_cached_bundles(cache_dir)
    try:
        post_dir_st = os.lstat(norm_dir)
        if (
            not stat.S_ISDIR(post_dir_st.st_mode)
            or _is_reparse_point(post_dir_st)
            or post_dir_st.st_ino == 0
        ):
            return removed
        mk_st = os.lstat(os.path.join(norm_dir, _BUNDLE_SYNC_MARKER))
        if not stat.S_ISREG(mk_st.st_mode) or _is_reparse_point(mk_st):
            return removed
        post_key = (int(post_dir_st.st_dev), int(post_dir_st.st_ino), int(post_dir_st.st_mtime_ns))
    except OSError:
        return removed
    with _BUNDLE_SYNCED_LOCK:
        _BUNDLE_SYNCED_DIRS[canon_dir] = post_key
        _BUNDLE_SYNCED_DIRS.move_to_end(canon_dir)
        while len(_BUNDLE_SYNCED_DIRS) > _BUNDLE_SYNCED_DIRS_MAX_ENTRIES:
            _BUNDLE_SYNCED_DIRS.popitem(last=False)
    return removed


def _extract_cache_dir_from_config_json(raw_cfg: Any) -> str:
    """Best-effort extract non-empty ``cache_dir`` from dict/str/bytes JSON config, else ``""``."""
    if raw_cfg is None:
        return ""
    try:
        if isinstance(raw_cfg, Mapping):
            val = raw_cfg.get("cache_dir")
        else:
            if isinstance(raw_cfg, bytes | bytearray):
                text = raw_cfg.decode("utf-8", errors="ignore").strip()
            elif isinstance(raw_cfg, str):
                text = raw_cfg.strip()
            else:
                return ""
            if not text or not text.startswith("{"):
                return ""
            parsed = json.loads(text)
            val = parsed.get("cache_dir") if isinstance(parsed, Mapping) else None
        if isinstance(val, str):
            return val.strip()
    except Exception:  # noqa: BLE001
        return ""
    return ""


def _refresh_cache_dir_best_effort(cache_dir: str | None = None, *, config_json: Any = None) -> None:
    """Silently refresh stale cached bundles for explicit/config ``cache_dir`` (or SDK default)."""
    try:
        eff_cache = cache_dir.strip() if isinstance(cache_dir, str) else ""
        if not eff_cache:
            eff_cache = _extract_cache_dir_from_config_json(config_json)
        if not eff_cache:
            eff_cache = _default_sdk_cache_dir()
        _refresh_stale_cached_bundles_cached(eff_cache)
    except Exception:  # noqa: BLE001
        pass


_AUTH_SYNC_CACHE_MAX_ENTRIES: int = 32


_AUTH_SYNC_CACHE: OrderedDict[int, tuple[weakref.ref[Any], tuple[Any, ...]]] = OrderedDict()


_AUTH_SYNC_INFLIGHT: dict[int, list[Any]] = {}


_AUTH_SOURCE_STATES: dict[int, tuple[weakref.ref[Any], dict[str, Any]]] = {}


_AUTH_SYNC_STATE = types.SimpleNamespace(seq=0, epoch=0)


_AUTH_SYNC_LOCK = threading.Lock()


_FREE_WM_FEATURE_BIT: int = 0x10
_FREE_WM_NOTICE_LOCK = threading.Lock()
_FREE_WM_NOTICE_EMITTED: bool = False


def _reset_free_wm_notice_state() -> None:
    """Reset the one-time free_wm tier notice flag (for tests)."""
    global _FREE_WM_NOTICE_EMITTED
    with _FREE_WM_NOTICE_LOCK:
        _FREE_WM_NOTICE_EMITTED = False


def _maybe_emit_free_wm_notice(lib: Any, *, device_id: int = 0, config_json: Any = None) -> bool:
    """Emit a single non-blocking notice when a valid free_wm tier handle loads."""
    global _FREE_WM_NOTICE_EMITTED
    if lib is None or _FREE_WM_NOTICE_EMITTED:
        return False
    if not callable(getattr(lib, "qf_get_license_tier_info", None)):
        return False
    lic_path: str | None = None
    if config_json:
        try:
            raw = config_json.decode("utf-8") if isinstance(config_json, bytes | bytearray) else config_json
            obj = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(obj, Mapping) and isinstance(obj.get("license_path"), str):
                lic_path = obj["license_path"].strip() or None
        except Exception:  # noqa: BLE001
            lic_path = None
    try:
        info = get_license_tier_info(lib, device_id=device_id, license_path=lic_path)
    except Exception:  # noqa: BLE001
        return False
    if not bool(getattr(info, "valid", False)):
        return False
    raw_tier = getattr(info, "tier", b"")
    tier_str = (
        raw_tier.decode("utf-8", errors="replace")
        if isinstance(raw_tier, bytes | bytearray)
        else str(raw_tier or "")
    ).split("\x00", 1)[0].strip().lower()
    raw_mask = getattr(info, "feature_mask", 0)
    mask_val = (
        raw_mask if (isinstance(raw_mask, int) and not isinstance(raw_mask, bool) and raw_mask >= 0) else 0
    )
    if tier_str != "free_wm" and (mask_val & _FREE_WM_FEATURE_BIT) == 0:
        return False
    try:
        import logging  # noqa: PLC0415

        qf_logger = logging.getLogger("quantfunc")
        if not qf_logger.isEnabledFor(logging.INFO):
            return False
        with _FREE_WM_NOTICE_LOCK:
            if _FREE_WM_NOTICE_EMITTED:
                return False
            _FREE_WM_NOTICE_EMITTED = True
        qf_logger.info(
            "Running on QuantFunc Perpetual Free (Watermarked) tier: INT4 inference, multi-GPU, "
            "and commercial models are enabled with a translucent watermark."
        )
        return True
    except Exception:  # noqa: BLE001
        return False


def record_lib_auth_state(
    lib: Any,
    *,
    explicit_api_key: bool,
    device_id: int,
    explicit_server_url: str | None,
    explicit_cache_dir: str | None,
    explicit_fallback_endpoints: tuple[str, ...] | None,
    explicit_plugin_promo_code: str | None = None,
) -> None:
    """Record explicit auth-source metadata for ``lib`` (shared by configure_native_auth and sync_native_auth_config)."""
    if lib is None:
        return
    try:
        ref = weakref.ref(lib)
    except TypeError:
        return
    state = {
        "explicit_api_key": bool(explicit_api_key),
        "device_id": int(device_id),
        "explicit_server_url": explicit_server_url,
        "explicit_cache_dir": explicit_cache_dir,
        "explicit_fallback_endpoints": explicit_fallback_endpoints,
        "explicit_plugin_promo_code": explicit_plugin_promo_code,
    }
    lid = id(lib)
    with _AUTH_SYNC_LOCK:
        _sweep_dead_auth_refs_locked()
        _AUTH_SOURCE_STATES[lid] = (ref, state)


def get_lib_auth_state(lib: Any) -> dict[str, Any] | None:
    """Return recorded explicit auth-source metadata for ``lib``, or None if absent/reclaimed."""
    if lib is None:
        return None
    lid = id(lib)
    with _AUTH_SYNC_LOCK:
        _sweep_dead_auth_refs_locked()
        entry = _AUTH_SOURCE_STATES.get(lid)
        if entry is not None and entry[0]() is lib:
            return dict(entry[1])
        return None


def clear_auth_sync_cache(lib: Any = None) -> None:
    """Clear cached ``qf_auth_configure`` fingerprints for one library handle or all handles."""
    with _AUTH_SYNC_LOCK:
        _AUTH_SYNC_STATE.seq += 1
        _AUTH_SYNC_STATE.epoch += 1
        new_epoch = _AUTH_SYNC_STATE.epoch
        _sweep_dead_auth_refs_locked()
        if lib is None:
            _AUTH_SYNC_CACHE.clear()
            for entry in _AUTH_SYNC_INFLIGHT.values():
                entry[1] = new_epoch
                entry[3] = True
        else:
            lid = id(lib)
            _AUTH_SYNC_CACHE.pop(lid, None)
            entry = _AUTH_SYNC_INFLIGHT.get(lid)
            if entry is not None and entry[0]() is lib:
                entry[1] = new_epoch
                entry[3] = True


def snapshot_auth_synced_libs() -> list[Any]:
    """Return deduplicated live native library handles from auth cache, explicit auth states, and live handles."""
    seen: set[int] = set()
    libs: list[Any] = []
    with _AUTH_SYNC_LOCK:
        _sweep_dead_auth_refs_locked()
        for ref, _fp in _AUTH_SYNC_CACHE.values():
            lib_obj = ref()
            if lib_obj is not None and id(lib_obj) not in seen:
                seen.add(id(lib_obj))
                libs.append(lib_obj)
        for ref, _state in _AUTH_SOURCE_STATES.values():
            lib_obj = ref()
            if lib_obj is not None and id(lib_obj) not in seen:
                seen.add(id(lib_obj))
                libs.append(lib_obj)
    for h in iter_live_handles():
        lib_obj = getattr(h, "lib", None)
        if lib_obj is not None and id(lib_obj) not in seen:
            seen.add(id(lib_obj))
            libs.append(lib_obj)
    return libs


def _sweep_dead_auth_refs_locked() -> None:
    dead_cache = [k for k, (ref, _fp) in _AUTH_SYNC_CACHE.items() if ref() is None]
    for k in dead_cache:
        _AUTH_SYNC_CACHE.pop(k, None)
    dead_inflight = [
        k for k, entry in _AUTH_SYNC_INFLIGHT.items() if entry[0]() is None or not entry[2]
    ]
    for k in dead_inflight:
        _AUTH_SYNC_INFLIGHT.pop(k, None)
    dead_states = [k for k, (ref, _state) in _AUTH_SOURCE_STATES.items() if ref() is None]
    for k in dead_states:
        _AUTH_SOURCE_STATES.pop(k, None)


_PLUGIN_PROMO_ALPHABET: frozenset[str] = frozenset("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")


_PLUGIN_PROMO_MAX_RAW_LEN: int = 128


_PLUGIN_PROMO_LEN: int = 8


_MIN_ENGINE_VERSION_PLUGIN_PROMO: tuple[int, int, int] = (0, 0, 29)
_ENV_CONFIG_PATH: str = "QF_CONFIG_PATH"
_ENV_LEGACY_KEYFILE: str = "QF_NATIVE_KEYFILE"
_ENV_FALLBACK_ENDPOINTS: str = "QF_FALLBACK_ENDPOINTS"
_MAX_FALLBACK_JSON_BYTES: int = 1024 * 1024
_BUNDLED_DEFAULT_CONFIG_PATH: str = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config.default.json",
)


def _default_sdk_config_path() -> str:
    for env_name in (_ENV_CONFIG_PATH, _ENV_LEGACY_KEYFILE):
        val = os.environ.get(env_name, "").strip()
        if val:
            return os.path.abspath(os.path.expanduser(val))
    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".config", "quantfunc", "config.json"))


def _normalize_fallback_endpoints(raw: Any, *, source: str = "fallback_endpoints") -> tuple[str, ...]:
    """Validate and deduplicate optional HTTPS fallback endpoint URLs."""
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray):
        raise ValueError(f"fallback_endpoints from {source} must be a sequence of HTTPS URLs")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"fallback_endpoints entry from {source} must be a string")
        cleaned = item.strip()
        if not cleaned:
            raise ValueError(f"fallback_endpoints entry from {source} must be a non-empty HTTPS URL")
        validated = validate_https_url(cleaned)
        path = urllib.parse.urlsplit(validated).path
        if path and path.strip("/"):
            raise ValueError(
                f"fallback_endpoints entry from {source} must be an HTTPS origin without a path: {cleaned!r}"
            )
        if path:
            validated = validated.rstrip("/")
        dedup_key = validated.lower()
        if dedup_key not in seen:
            seen.add(dedup_key)
            out.append(validated)
    return tuple(out)


def _parse_fallback_endpoints_env(raw_env: str) -> tuple[str, ...]:
    """Parse ``QF_FALLBACK_ENDPOINTS`` (empty/``[]``/``none``, JSON array, or comma-separated URLs)."""
    stripped = raw_env.strip()
    if not stripped or stripped == "[]" or stripped.lower() == "none":
        return ()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {_ENV_FALLBACK_ENDPOINTS}: {exc}") from exc
        if not isinstance(parsed, list):
            raise ValueError(f"{_ENV_FALLBACK_ENDPOINTS} JSON value must be an array of HTTPS URLs")
        return _normalize_fallback_endpoints(parsed, source=_ENV_FALLBACK_ENDPOINTS)
    parts = [part.strip() for part in stripped.split(",") if part.strip()]
    return _normalize_fallback_endpoints(parts, source=_ENV_FALLBACK_ENDPOINTS)


def _read_fallback_from_json_path(path: str) -> tuple[bool, tuple[str, ...]]:
    """Read optional ``fallback_endpoints`` key from a JSON object file."""
    try:
        fh, _ = _open_regular_ro_nonblock(path, nofollow=False)
    except (FileNotFoundError, NotADirectoryError):
        return False, ()
    with fh:
        raw = fh.read(_MAX_FALLBACK_JSON_BYTES + 1)
    if len(raw) > _MAX_FALLBACK_JSON_BYTES:
        raise ValueError(f"Config file {path!r} exceeds maximum size ({_MAX_FALLBACK_JSON_BYTES} bytes)")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path!r} must contain a JSON object")
    if "fallback_endpoints" not in data:
        return False, ()
    return True, _normalize_fallback_endpoints(data["fallback_endpoints"], source=path)


def _resolve_fallback_endpoints(
    explicit: Sequence[str] | None = None,
    *,
    user_cfg: Mapping[str, Any] | None = None,
    config_path: str | None = None,
    bundled_cfg: Mapping[str, Any] | None = None,
    bundled_path: str | None = None,
) -> tuple[str, ...]:
    """Resolve fallback endpoints: explicit > env > user config.json > config.default.json > ()."""
    if explicit is not None:
        return _normalize_fallback_endpoints(explicit, source="explicit")
    if _ENV_FALLBACK_ENDPOINTS in os.environ:
        return _parse_fallback_endpoints_env(os.environ[_ENV_FALLBACK_ENDPOINTS])
    if user_cfg is not None:
        if "fallback_endpoints" in user_cfg:
            return _normalize_fallback_endpoints(user_cfg["fallback_endpoints"], source="config_file")
    else:
        found_user, user_vals = _read_fallback_from_json_path(
            config_path if config_path is not None else _default_sdk_config_path()
        )
        if found_user:
            return user_vals
    if bundled_cfg is not None:
        if "fallback_endpoints" in bundled_cfg:
            return _normalize_fallback_endpoints(bundled_cfg["fallback_endpoints"], source="config.default.json")
        return ()
    found_bundled, bundled_vals = _read_fallback_from_json_path(
        bundled_path if bundled_path is not None else _BUNDLED_DEFAULT_CONFIG_PATH
    )
    if found_bundled:
        return bundled_vals
    return ()


def _normalize_plugin_promo_code(raw: Any) -> str:
    """Validate and normalize an 8-char plugin code, silently returning ``""`` on invalid input."""
    if not isinstance(raw, str) or len(raw) > _PLUGIN_PROMO_MAX_RAW_LEN:
        return ""
    for ch in raw:
        code = ord(ch)
        if (code < 0x20 or code == 0x7F) and ch != "\t":
            return ""
    trimmed = raw.strip(" \t")
    if len(trimmed) != _PLUGIN_PROMO_LEN or not trimmed.isascii():
        return ""
    upper = trimmed.upper()
    if not all(ch in _PLUGIN_PROMO_ALPHABET for ch in upper):
        return ""
    return upper


def configure_native_auth(
    lib: Any,
    *,
    server_url: str = "",
    api_key: str = "",
    cache_dir: str = "",
    device_id: int = 0,
    plugin_promo_code: str = "",
    fallback_endpoints: Sequence[str] | None = None,
    _record_explicit: bool = True,
) -> bool:
    """Synchronize auth and cache configuration into native ``qf_auth_configure`` (#6)."""
    if lib is None:
        return False
    dev = _validate_nonneg_int32(device_id, field="device_id")
    is_real_cdll = isinstance(lib, ctypes.CDLL)
    fn = getattr(lib, "qf_auth_configure", None)
    if not callable(fn):
        if is_real_cdll:
            raise UnsupportedError("Loaded QuantFunc engine does not expose qf_auth_configure (#6)")
        return False
    if is_real_cdll and isinstance(fn, ctypes._CFuncPtr) and getattr(fn, "argtypes", None) is None:
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(QFAuthConfig)]

    eff_ver = resolve_effective_engine_version(lib) if is_real_cdll else None
    use_v1_size = is_real_cdll and (eff_ver is None or eff_ver < _MIN_ENGINE_VERSION_PLUGIN_PROMO)
    use_v2_size = (
        is_real_cdll
        and not use_v1_size
        and (eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V030_FEATURES)
    )
    norm_fallbacks = (
        _normalize_fallback_endpoints(fallback_endpoints, source="explicit")
        if fallback_endpoints is not None
        else None
    )

    s_url = str(server_url or "").strip()
    s_key = str(api_key or "").strip()
    raw_cache_arg = str(cache_dir or "").strip()
    s_cache = raw_cache_arg or _default_sdk_cache_dir()
    _refresh_cache_dir_best_effort(s_cache)
    s_promo = "" if use_v1_size else _normalize_plugin_promo_code(plugin_promo_code)
    explicit_promo_arg = _normalize_plugin_promo_code(plugin_promo_code) or None

    keep: list[bytes] = []
    if use_v1_size:
        struct_size = _QF_AUTH_CONFIG_V1_SIZE
    elif use_v2_size:
        struct_size = _QF_AUTH_CONFIG_V2_SIZE
    else:
        struct_size = ctypes.sizeof(QFAuthConfig)
    cfg = QFAuthConfig(struct_size=struct_size, device_id=dev)
    if s_url:
        b_url = s_url.encode("utf-8")
        keep.append(b_url)
        cfg.server_url = b_url
    else:
        cfg.server_url = None
    if s_key:
        b_key = s_key.encode("utf-8")
        keep.append(b_key)
        cfg.api_key = b_key
    else:
        cfg.api_key = None
    if s_cache:
        b_cache = s_cache.encode("utf-8")
        keep.append(b_cache)
        cfg.cache_dir = b_cache
    else:
        cfg.cache_dir = None
    if s_promo:
        b_promo = s_promo.encode("utf-8")
        keep.append(b_promo)
        cfg.plugin_promo_code = b_promo
    else:
        cfg.plugin_promo_code = None
    if use_v1_size or use_v2_size:
        s_fallbacks = ""
        cfg.fallback_endpoints = None
    else:
        eff_fallbacks = norm_fallbacks if norm_fallbacks is not None else _resolve_fallback_endpoints(None)
        s_fallbacks = json.dumps(list(eff_fallbacks), separators=(",", ":"))
        b_fallbacks = s_fallbacks.encode("utf-8")
        keep.append(b_fallbacks)
        cfg.fallback_endpoints = b_fallbacks
    cfg._keep = keep

    lid = 0
    lib_ref: weakref.ref[Any] | None = None
    fp: tuple[Any, ...] = ()
    my_gen = 0
    my_epoch = 0
    if is_real_cdll:
        lid = id(lib)
        try:
            lib_ref = weakref.ref(lib)
        except TypeError:
            lib_ref = None
        fp = (
            s_url,
            hashlib.sha256(s_key.encode("utf-8")).hexdigest(),
            s_cache,
            dev,
            s_promo,
            s_fallbacks,
            int(struct_size),
        )
        with _AUTH_SYNC_LOCK:
            _sweep_dead_auth_refs_locked()
            cached_entry = _AUTH_SYNC_CACHE.get(lid)
            if cached_entry is not None and cached_entry[0]() is lib and cached_entry[1] == fp:
                _AUTH_SYNC_CACHE.move_to_end(lid)
                cached_hit = True
            else:
                cached_hit = False
            if not cached_hit:
                _AUTH_SYNC_CACHE.pop(lid, None)
                _AUTH_SYNC_STATE.seq += 1
                my_gen = _AUTH_SYNC_STATE.seq
                if lib_ref is not None:
                    entry = _AUTH_SYNC_INFLIGHT.get(lid)
                    if entry is not None and entry[0]() is lib:
                        entry[2].add(my_gen)
                        entry[3] = True
                        my_epoch = entry[1]
                    else:
                        _AUTH_SYNC_STATE.epoch += 1
                        my_epoch = _AUTH_SYNC_STATE.epoch
                        _AUTH_SYNC_INFLIGHT[lid] = [lib_ref, my_epoch, {my_gen}, False]
        if cached_hit:
            if _record_explicit:
                record_lib_auth_state(
                    lib,
                    explicit_api_key=bool(s_key),
                    device_id=dev,
                    explicit_server_url=(s_url or None),
                    explicit_cache_dir=(raw_cache_arg or None),
                    explicit_fallback_endpoints=norm_fallbacks,
                    explicit_plugin_promo_code=explicit_promo_arg,
                )
            return True

    st: int | None = None
    try:
        st = int(fn(ctypes.byref(cfg)))
    finally:
        if is_real_cdll:
            with _AUTH_SYNC_LOCK:
                _sweep_dead_auth_refs_locked()
                cur = _AUTH_SYNC_INFLIGHT.get(lid)
                cur_matches = cur is not None and lib_ref is not None and cur[0]() is lib
                if cur_matches:
                    cur[2].discard(my_gen)
                    if st != QF_OK:
                        cur[3] = True
                if (
                    st == QF_OK
                    and cur_matches
                    and cur[1] == my_epoch
                    and not cur[3]
                    and not cur[2]
                ):
                    _AUTH_SYNC_CACHE[lid] = (lib_ref, fp)
                    _AUTH_SYNC_CACHE.move_to_end(lid)
                    while len(_AUTH_SYNC_CACHE) > _AUTH_SYNC_CACHE_MAX_ENTRIES:
                        _AUTH_SYNC_CACHE.popitem(last=False)
                else:
                    _AUTH_SYNC_CACHE.pop(lid, None)
                    if st != QF_OK:
                        _AUTH_SYNC_STATE.seq += 1
                if cur_matches and not cur[2]:
                    _AUTH_SYNC_INFLIGHT.pop(lid, None)

    raise_for_status(st, context="qf_auth_configure", detail=last_err(lib))
    if _record_explicit:
        record_lib_auth_state(
            lib,
            explicit_api_key=bool(s_key),
            device_id=dev,
            explicit_server_url=(s_url or None),
            explicit_cache_dir=(raw_cache_arg or None),
            explicit_fallback_endpoints=norm_fallbacks,
            explicit_plugin_promo_code=explicit_promo_arg,
        )
    return True


def probe_multigpu_entitlement(
    lib: Any,
    world_size: int,
    *,
    device_id: int = 0,
) -> None:
    """Verify native multi-GPU entitlement via ``qf_upscale_plan_tiles`` when ``world_size > 1``."""
    if isinstance(world_size, bool):
        raise ValueError("world_size must be an integer, not bool")
    ws = operator.index(world_size)
    if ws <= 1:
        return
    _ = _validate_nonneg_int32(device_id, field="device_id")
    if lib is None:
        raise UnsupportedError("QuantFunc native library is required for multi-GPU parallel execution")
    plan_fn = getattr(lib, "qf_upscale_plan_tiles", None)
    if not callable(plan_fn):
        raise UnsupportedError(
            "Loaded QuantFunc engine does not expose qf_upscale_plan_tiles (#82); "
            "multi-GPU parallel execution requires QuantFunc Engine >= 0.0.28"
        )
    if isinstance(lib, ctypes.CDLL) and getattr(plan_fn, "argtypes", None) is None:
        plan_fn.restype = ctypes.c_int
        plan_fn.argtypes = [ctypes.POINTER(QFUpscaleTilePlanParams)]

    factory = getattr(lib, "qf_default_upscale_tile_plan_params", None)
    params = None
    if callable(factory) and (not isinstance(lib, ctypes.CDLL) or getattr(factory, "restype", None) is QFUpscaleTilePlanParams):
        params = factory()
    if not isinstance(params, QFUpscaleTilePlanParams):
        params = QFUpscaleTilePlanParams()
    if not params.struct_size:
        params.struct_size = ctypes.sizeof(QFUpscaleTilePlanParams)

    params.full_height = 64
    params.full_width = 64
    params.num_frames = 1
    params.scale_factor = 1
    params.target_full_height = 64
    params.target_full_width = 64
    params.align_multiple = 16
    params.tile_h = 64
    params.tile_w = 64
    params.overlap_h = 0
    params.overlap_w = 0
    params.vram_budget_bytes = 0
    params.bytes_per_out_px = 16
    params.rank = 0
    params.world_size = ws
    params.flags = QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD

    num_out = ctypes.c_int32(0)
    eff_h = ctypes.c_int32(0)
    eff_w = ctypes.c_int32(0)
    params.out_tiles = None
    params.out_tiles_cap = 0
    params.out_num_tiles = ctypes.pointer(num_out)
    params.out_eff_tile_h = ctypes.pointer(eff_h)
    params.out_eff_tile_w = ctypes.pointer(eff_w)

    st = int(plan_fn(ctypes.byref(params)))
    raise_for_status(st, context="qf_upscale_plan_tiles", detail=last_err(lib))

