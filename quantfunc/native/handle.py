"""RAII native transformer handle, strict C-API JSON allowlists, and VRAM/session bindings."""

from __future__ import annotations

import atexit
import base64
import binascii
import ctypes
import json
import math
import operator
import os
import struct
import sys
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .capi import (
    QF_ERR_INTERNAL,
    QF_ERR_INVALID_ARG,
    QF_MAX_STEP_REFS,
    QF_OK,
    QF_UINT64_MAX,
    QF_VAE_COLOR_RAW,
    QF_VAE_COLOR_RGB_01,
    QF_VAE_COLOR_RGB_NEG1_1,
    QF_VAE_COLOR_RGB_U8,
    QF_VAE_ENC_FLAGS_KNOWN_MASK,
    QF_VAE_LAYOUT_BCTHW,
    QF_VAE_TEMPORAL_AUTO,
    ColdNeed,
    QFDeviceCaps,
    QFSessionBeginParams,
    QFStepAvParams,
    QFStepParams,
    QFStepRefsParams,
    QFVaeCreateParams,
    QFVaeDecodeBatchParams,
    QFVaeDecodeParams,
    QFVaeEncodeParams,
    QFVramEstimate,
    QFXfmCreateParams,
)
from .errors import InvalidArgError, UnsupportedError, raise_for_status, status_to_exception
from .loader import (
    _bind_optional_vae_encode,
    _parse_marker_version,
    describe_engine_version,
    device_supports_native_bf16,
    has_native_vae_api,
    has_native_vae_encode_api,
    last_err,
    resolve_effective_engine_version,
)

MAX_CREATE_JSON_BYTES = 256 * 1024
MAX_SESSION_JSON_BYTES = 1024 * 1024
MAX_API_JSON_DEPTH = 16

_WIRE_QUALITY_RATIO_KEY = "cat_keep_ratio"

# Strict 13-key create config_json allowlist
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
    }
)
VALID_KEEP_HOST_BACKUP_POLICIES: frozenset[str] = frozenset({"off", "auto", "on"})

# 25 runtime/retired keys forbidden anywhere inside create config_json (including nested structures)
FORBIDDEN_CREATE_KEYS: frozenset[str] = frozenset(
    {
        "cache_mode",
        "cache_thresh",
        "step_cache",
        "block_cache",
        "step_cache_thresh",
        "block_cache_thresh",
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

# Strict 33-key session options_json allowlist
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
    }
)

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
        "flux2",
        "flux3",
        "ideogram46",
        "zimage",
        "fibo2",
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


_ARCH_SESSION_CAPS: Mapping[str, _ArchSessionCaps] = {
    "minimax_h3": _ArchSessionCaps(
        supports_audio=True,
        supports_frame_t_scales=True,
        supports_sample_sigmas=True,
        supports_h3_audio_controls=True,
        supports_text_keep_plan=True,
        supports_cond_select_schedule=True,
    ),
    "minimax_h3_image": _ArchSessionCaps(
        supports_sample_sigmas=True,
        supports_text_keep_plan=True,
        supports_cond_select_schedule=True,
    ),
    "ltx25": _ArchSessionCaps(
        supports_audio=True,
        supports_frame_t_scales=True,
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
}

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

# 11 legacy session option keys explicitly rejected before hitting C-API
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

# 36 allowed subkeys inside session options_json["sparse"] (Engine 0.0.22 parseSparseObject)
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

# Pending reference-audio owners survive handle GC until explicit native cleanup completes.
# Strict acyclic lock invariant: no path holding _destroy_lock ever acquires _LIVE_HANDLES_LOCK;
# both are RLock, and registry discards while any _destroy_lock is held defer via _THREAD_DESTROY_STATE.
_LIVE_HANDLES_LOCK = threading.RLock()
_LIVE_HANDLES: weakref.WeakSet[Any] = weakref.WeakSet()
_REFERENCE_AUDIO_PENDING_OWNERS: set[QFEngineHandle] = set()
_REGISTRY_SNAPSHOT_DEPTH = 0
_DEFERRED_REG_DISCARDS: list[tuple[Any, bool, bool]] = []
_THREAD_DESTROY_STATE = threading.local()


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
        if discard_pending and not item.reference_audio_pending():
            _REFERENCE_AUDIO_PENDING_OWNERS.discard(item)


def _flush_registry_discards(items: Sequence[tuple[Any, bool, bool]]) -> None:
    with _LIVE_HANDLES_LOCK:
        if _REGISTRY_SNAPSHOT_DEPTH > 0:
            _DEFERRED_REG_DISCARDS.extend(items)
            return
        _apply_registry_discards_locked(items)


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
    """Register a live native handle in the shared process-exit WeakSet."""
    with _LIVE_HANDLES_LOCK:
        _LIVE_HANDLES.add(handle)


def discard_live_handle(handle: Any) -> None:
    """Discard a live native handle without violating destroy/snapshot lock order."""
    _queue_or_flush_discards(((handle, True, False),))


def _enc(value: str | bytes | os.PathLike[str]) -> bytes:
    if isinstance(value, bytes | bytearray):
        return bytes(value)
    return os.fspath(value).encode("utf-8")


def _default_sdk_cache_dir() -> str:
    env = os.environ.get("QF_CACHE_DIR", "").strip()
    if env:
        return os.path.abspath(os.path.expanduser(env))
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
    ref_methods = REF_LATENTS_METHODS if arch_norm == "moss_image" else caps.ref_latents_methods
    return (arch_norm, caps, caps.rope_keys, ref_methods)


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
    )
    for key, supported in checks:
        if key in parsed and not supported:
            if (
                key == "av_conds"
                and isinstance(parsed["av_conds"], list)
                and any(isinstance(e, Mapping) and "audio_keep_mask_b64" in e for e in parsed["av_conds"])
            ):
                raise InvalidArgError(
                    f"session options_json.av_conds.audio_keep_mask_b64 is only supported on model_arch='minimax_h3' "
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
) -> None:
    arch_norm = str(model_arch).strip().lower() if isinstance(model_arch, str) else ""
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
                if arch_norm not in ("", "auto", "minimax_h3"):
                    raise InvalidArgError(
                        f"session options_json.av_conds[{idx}].audio_keep_mask_b64 is only supported on "
                        f"model_arch='minimax_h3', got {arch_norm!r}"
                    )
                kind = item.get("kind")
                if kind not in ("audio", "video_audio"):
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
                    or len(adims) != 4
                    or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in adims)
                ):
                    raise InvalidArgError(
                        f"session options_json.av_conds[{idx}].audio_keep_mask_b64 requires 4D positive integer "
                        f"audio_latent_dims, got {adims!r}"
                    )
                max_audio_t = MAX_COND_KEEP_TOKENS // max(1, adims[2])
                audio_t = adims[3]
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
                if val_f32 != 0.0 and not (_ROPE_SCALE_MIN_F32 <= val_f32 <= _ROPE_SCALE_MAX_F32):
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


def validate_create_config(
    config_json: Mapping[str, Any] | str | bytes | bytearray | None,
) -> bytes | None:
    """Validate create ``config_json`` against the 13-key allowlist, 25 forbidden keys, size, and depth bounds."""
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
    try:
        encoded = json.dumps(parsed, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InvalidArgError(f"create config_json is not JSON-serializable: {exc}") from exc
    if len(encoded) > MAX_CREATE_JSON_BYTES:
        raise InvalidArgError(
            f"create config_json byte size ({len(encoded)}) exceeds limit ({MAX_CREATE_JSON_BYTES})"
        )
    return encoded


def _enforce_session_lib_version_gates(parsed: Mapping[str, Any], lib: Any) -> None:
    """Enforce engine version minimums for v0.0.25 / v0.0.26 / v0.0.27 session options before arch checks."""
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


def validate_session_options(
    options_json: Mapping[str, Any] | str | bytes | bytearray | None,
    *,
    model_arch: str | None = None,
    engine_version: tuple[int, int, int] | None = None,
    _lib: Any | None = None,
) -> bytes | None:
    """Validate session ``options_json`` against the 33-key allowlist, 11 legacy rejections, size, and depth bounds."""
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
    if _lib is not None:
        _enforce_session_lib_version_gates(parsed, _lib)
    if arch_caps is not None:
        _validate_session_arch_gates(parsed, arch_norm, arch_caps)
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
        arch_norm=arch_norm,
    )
    _validate_cond_select_session_options(parsed, model_arch=arch_norm)
    if engine_version is not None:
        used_v027 = _collect_v027_session_features(parsed)
        if used_v027 and tuple(engine_version) < MIN_ENGINE_VERSION_FOR_V027_FEATURES:
            ver_str = ".".join(str(x) for x in engine_version)
            min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V027_FEATURES)
            raise UnsupportedError(
                f"QuantFunc native engine {ver_str} does not support v0.0.27 session option(s) "
                f"{', '.join(used_v027)} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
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


def make_create_params(
    *,
    weights_path: str | os.PathLike[str] | None = None,
    model_path: str | os.PathLike[str] | None = None,
    device_id: int = 0,
    config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
    config: Mapping[str, Any] | str | bytes | bytearray | None = None,
) -> QFXfmCreateParams:
    """Build a validated ``QFXfmCreateParams`` without loading a native library or mutating caller dicts."""
    if isinstance(device_id, bool):
        raise ValueError("device_id must be a nonnegative int32, not bool")
    dev = operator.index(device_id)
    if not 0 <= dev < (1 << 31):
        raise ValueError("device_id must fit nonnegative int32")
    eff_weights = weights_path if weights_path is not None else model_path
    if eff_weights is None:
        raise ValueError("weights_path is required")
    wpath_bytes = _enc(eff_weights)
    if not wpath_bytes:
        raise ValueError("weights_path must be non-empty")

    eff_cfg = config_json if config_json is not None else config
    # Validate caller payload first before injecting default cache_dir so size/depth/allowlist errors trigger cleanly.
    validated = validate_create_config(eff_cfg)
    cfg_dict: dict[str, Any] = json.loads(validated.decode("utf-8")) if validated is not None else {}
    if "cache_dir" not in cfg_dict:
        cfg_dict["cache_dir"] = _default_sdk_cache_dir()
    final_cfg = validate_create_config(cfg_dict)

    params = QFXfmCreateParams(struct_size=ctypes.sizeof(QFXfmCreateParams), device_id=dev)
    keep = [wpath_bytes]
    params.weights_path = keep[0]
    if final_cfg is not None:
        keep.append(final_cfg)
        params.config_json = keep[-1]
    params._keep = keep
    return params


def estimate_vram(lib: Any, create_params: QFXfmCreateParams) -> ColdNeed:
    """Header-only cold VRAM estimate via ``qf_xfm_estimate_vram`` (zero GPU allocation)."""
    if not isinstance(create_params, QFXfmCreateParams):
        raise TypeError("estimate_vram requires QFXfmCreateParams")
    fn = getattr(lib, "qf_xfm_estimate_vram", None)
    if fn is None:
        return ColdNeed(None, "qf_xfm_estimate_vram symbol unavailable")
    est = QFVramEstimate(struct_size=ctypes.sizeof(QFVramEstimate))
    st = fn(ctypes.byref(create_params), ctypes.byref(est))
    if st == QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
        return ColdNeed(
            int(est.resident_weight_bytes),
            None,
            int(est.min_offload_bytes),
            int(est.working_set_floor_bytes),
            int(est.recommended_offload_mode),
        )
    if st == QF_ERR_INVALID_ARG:
        exc = status_to_exception(st, context="qf_xfm_estimate_vram", detail=last_err(lib))
        assert exc is not None
        raise exc
    return ColdNeed(None, f"status {st}: {last_err(lib)}")


def create_transformer(
    lib: Any,
    *,
    create_params: QFXfmCreateParams | None = None,
    **create_kwargs: Any,
) -> ctypes.c_void_p:
    """Create a native ``qf_xfm_t`` handle via ``qf_xfm_create``."""
    if create_params is not None and create_kwargs:
        raise ValueError("Pass either create_params or create keywords, not both")
    params = make_create_params(**create_kwargs) if create_params is None else create_params
    if not isinstance(params, QFXfmCreateParams):
        raise TypeError("create_transformer requires QFXfmCreateParams")
    if params.config_json:
        validated_cfg = validate_create_config(params.config_json)
        if validated_cfg is not None:
            cfg_obj = json.loads(validated_cfg.decode("utf-8"))
            if "keep_host_backup" in cfg_obj:
                eff_ver = resolve_effective_engine_version(lib)
                if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_DUAL_XFM:
                    ver_desc = describe_engine_version(lib, eff_ver)
                    min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_DUAL_XFM)
                    raise UnsupportedError(
                        f"QuantFunc native engine {ver_desc} does not support create config option "
                        f"'keep_host_backup' (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                    )
    handle = ctypes.c_void_p()
    st = lib.qf_xfm_create(ctypes.byref(params), ctypes.byref(handle))
    if st != QF_OK or not handle:
        eff_status = st if st != QF_OK else QF_ERR_INTERNAL
        raise_for_status(eff_status, context="qf_xfm_create", detail=last_err(lib))
    return handle


def _normalize_lora_payload(loras: Sequence[Any] | None) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for item in loras or ():
        scope: Any = "auto"
        if isinstance(item, Mapping):
            path = os.fspath(item["path"])
            scale = float(item.get("scale", 1.0))
            if "scope" in item:
                scope = item["scope"]
        elif hasattr(item, "path") and hasattr(item, "scale"):
            path = os.fspath(item.path)
            scale = float(item.scale)
            scope = getattr(item, "scope", "auto")
        elif isinstance(item, tuple | list) and len(item) == 2:
            path = os.fspath(item[0])
            scale = float(item[1])
        elif isinstance(item, tuple | list) and len(item) == 3:
            path = os.fspath(item[0])
            scale = float(item[1])
            scope = item[2]
        else:
            raise TypeError(f"Unsupported LoRA entry specification: {item!r}")
        if not math.isfinite(scale):
            raise ValueError(f"LoRA scale must be finite, got {scale!r}")
        if not isinstance(scope, str) or scope not in VALID_LORA_SCOPES:
            raise InvalidArgError(
                f"LoRA scope must be one of {sorted(VALID_LORA_SCOPES)}, got {scope!r}"
            )
        entry_dict: dict[str, Any] = {"path": path, "scale": scale}
        if scope != "auto":
            entry_dict["scope"] = scope
        payload.append(entry_dict)
    return payload


def _extract_model_arch_from_config(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        val = raw.get("model_arch")
        return str(val).strip().lower() or None if isinstance(val, str) else None
    if isinstance(raw, str | bytes | bytearray) and raw:
        try:
            text = raw.decode("utf-8") if isinstance(raw, bytes | bytearray) else raw
            obj = json.loads(text)
        except (UnicodeDecodeError, ValueError):
            return None
        if isinstance(obj, Mapping):
            val = obj.get("model_arch")
            return str(val).strip().lower() or None if isinstance(val, str) else None
    return None


class QFEngineHandle:
    """RAII owner of a native ``qf_xfm_t`` handle and its single active session."""

    @classmethod
    def create(
        cls,
        lib: Any,
        weights_path: str | os.PathLike[str] | None = None,
        create_cfg: Mapping[str, Any] | str | bytes | None = None,
        device_id: int = 0,
        *,
        config_json: Mapping[str, Any] | str | bytes | None = None,
        create_params: QFXfmCreateParams | None = None,
        capacity_bytes: int = 0,
        host_weight_bytes: int = 0,
    ) -> QFEngineHandle:
        eff_cfg = create_cfg if create_cfg is not None else config_json
        if create_params is not None:
            if weights_path is not None or eff_cfg is not None:
                raise ValueError("Pass either create_params or weights_path/create_cfg, not both")
            xfm = create_transformer(lib, create_params=create_params)
            eff_dev = int(create_params.device_id)
            eff_arch = _extract_model_arch_from_config(create_params.config_json)
        else:
            if weights_path is None:
                raise ValueError("weights_path is required when create_params is not provided")
            xfm = create_transformer(
                lib,
                weights_path=weights_path,
                device_id=device_id,
                config_json=eff_cfg,
            )
            eff_dev = int(device_id)
            eff_arch = _extract_model_arch_from_config(eff_cfg)
        return cls(
            lib,
            xfm,
            device_id=eff_dev,
            capacity_bytes=capacity_bytes,
            host_weight_bytes=host_weight_bytes,
            model_arch=eff_arch,
        )

    def __init__(
        self,
        lib: Any,
        xfm: ctypes.c_void_p | int | None,
        *,
        device_id: int = 0,
        capacity_bytes: int = 0,
        host_weight_bytes: int = 0,
        model_arch: str | None = None,
    ) -> None:
        self.lib = lib
        self.xfm = xfm
        self.device_id = int(device_id)
        self.capacity_bytes = int(capacity_bytes)
        self.host_weight_bytes = int(host_weight_bytes if host_weight_bytes else capacity_bytes)
        self._model_arch: str | None = (
            str(model_arch).strip().lower() or None if isinstance(model_arch, str) else None
        )
        self.current_session: ctypes.c_void_p | None = None
        self.step_count: int = 0
        self.applied_lora_sig: str = "[]"
        self._begin_keep: QFSessionBeginParams | None = None
        self._reference_audio_owner: Any = None
        self._reference_audio_pending: bool = False
        self._destroy_lock = threading.RLock()
        self._destroying: bool = False
        self._sys = sys
        if self.xfm is not None:
            register_live_handle(self)

    @property
    def model_arch(self) -> str | None:
        return self._model_arch

    @property
    def arch_code(self) -> int | None:
        lib = getattr(self, "lib", None)
        if lib is None:
            return None
        for fn_name in ("qf_query_device_caps", "qf_device_query_caps"):
            qfn = getattr(lib, fn_name, None)
            if callable(qfn):
                caps = QFDeviceCaps()
                ctypes.memset(ctypes.byref(caps), 0, ctypes.sizeof(caps))
                caps.struct_size = ctypes.sizeof(QFDeviceCaps)
                try:
                    st = int(qfn(int(self.device_id), ctypes.byref(caps)))
                except Exception:  # noqa: BLE001
                    st = -1
                if st == QF_OK and int(caps.arch_code) > 0:
                    return int(caps.arch_code)
        return None

    @property
    def supports_native_bf16(self) -> bool:
        return device_supports_native_bf16(self.device_id, lib=self.lib, device_id=self.device_id)

    def __enter__(self) -> QFEngineHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()

    def __del__(self) -> None:
        sys_mod = getattr(self, "_sys", None) or globals().get("sys")
        if sys_mod is None or getattr(sys_mod, "is_finalizing", lambda: True)():
            return
        if (
            getattr(self, "_destroying", False)
            or getattr(self, "_reference_audio_pending", False)
            or getattr(self, "xfm", None) is None
        ):
            return
        self._run_destroy_scope(
            self._destroy_unlocked,
            nonblocking=True,
            suppress_errors=True,
            guard=lambda: (
                getattr(self, "xfm", None) is not None
                and not getattr(self, "_reference_audio_pending", False)
            ),
        )

    def _require_live(self, op: str) -> None:
        if self.xfm is None:
            raise RuntimeError(f"QFEngineHandle.{op}: no live native transformer handle")

    def _require_session(self, op: str) -> ctypes.c_void_p:
        if self.current_session is None:
            raise RuntimeError(f"QFEngineHandle.{op}: no active native session")
        return self.current_session

    def set_api_key(self, api_key: str) -> None:
        """Hot-switch the active API key in place via ``qf_auth_set_api_key``."""
        self._require_live("set_api_key")
        if not isinstance(api_key, str) or not api_key:
            raise InvalidArgError("api_key must be a non-empty string")
        st = self.lib.qf_auth_set_api_key(self.xfm, api_key.encode("utf-8"))
        raise_for_status(st, context="qf_auth_set_api_key", detail=last_err(self.lib))

    def set_loras(self, loras: Sequence[Any] | None) -> None:
        """Hot-swap the active LoRA stack via ``qf_xfm_set_loras`` (``[]`` clears)."""
        self._require_live("set_loras")
        payload = _normalize_lora_payload(loras)
        scoped = [item["scope"] for item in payload if "scope" in item and item["scope"] != "auto"]
        if scoped:
            eff_ver = resolve_effective_engine_version(self.lib)
            v027_scopes = [sc for sc in scoped if sc in V027_LORA_SCOPES]
            if v027_scopes:
                if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V027_FEATURES:
                    ver_desc = describe_engine_version(self.lib, eff_ver)
                    min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V027_FEATURES)
                    raise UnsupportedError(
                        f"QuantFunc native engine {ver_desc} does not support LoRA scope "
                        f"{v027_scopes!r} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                    )
                if self._model_arch and self._model_arch not in ("auto", "minimax_h3"):
                    raise InvalidArgError(
                        f"LoRA scope {v027_scopes!r} is only supported on model_arch='minimax_h3', "
                        f"got {self._model_arch!r}"
                    )
            if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_COND_SELECT:
                ver_desc = describe_engine_version(self.lib, eff_ver)
                min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_COND_SELECT)
                raise UnsupportedError(
                    f"QuantFunc native engine {ver_desc} does not support explicit LoRA scope "
                    f"{scoped!r} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                )
        serialized = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        st = self.lib.qf_xfm_set_loras(self.xfm, serialized.encode("utf-8"))
        raise_for_status(st, context="qf_xfm_set_loras", detail=last_err(self.lib))
        self.applied_lora_sig = serialized

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        """Release up to ``bytes_requested`` bytes of engine VRAM via ``qf_xfm_unload_vram``."""
        if self.xfm is None:
            return 0
        if isinstance(bytes_requested, bool):
            raise ValueError("unload_vram bytes_requested must fit uint64, not bool")
        req = operator.index(bytes_requested)
        if not 0 <= req <= QF_UINT64_MAX:
            raise ValueError("unload_vram bytes_requested must fit uint64 [0, 2^64-1]")
        freed = ctypes.c_uint64(0)
        st = self.lib.qf_xfm_unload_vram(self.xfm, req, ctypes.byref(freed))
        raise_for_status(st, context="qf_xfm_unload_vram", detail=last_err(self.lib))
        return int(freed.value)

    def unload_sync(self) -> int:
        """Explicit synchronization fence via ``qf_xfm_unload_vram(0)`` releasing pending reference-audio borrows."""
        self._require_live("unload_sync")
        self.unload_vram(0)
        self.reference_audio_copy_completed()
        self._reference_audio_owner = None
        return QF_OK

    def resident_vram_bytes(self) -> int:
        """Query currently resident engine VRAM bytes via ``qf_xfm_resident_vram_bytes``."""
        if self.xfm is None:
            return 0
        out = ctypes.c_uint64(0)
        st = self.lib.qf_xfm_resident_vram_bytes(self.xfm, ctypes.byref(out))
        raise_for_status(st, context="qf_xfm_resident_vram_bytes", detail=last_err(self.lib))
        return int(out.value)

    def vram_need_bytes(self, latent_shape: Sequence[int]) -> int:
        """Query additional VRAM required for ``latent_shape`` via ``qf_xfm_vram_need_bytes``."""
        if self.xfm is None:
            return 0
        dims = [int(d) for d in latent_shape]
        if not dims or any(d <= 0 for d in dims):
            return 0
        arr = (ctypes.c_int64 * len(dims))(*dims)
        out = ctypes.c_uint64(0)
        st = self.lib.qf_xfm_vram_need_bytes(self.xfm, arr, len(dims), ctypes.byref(out))
        raise_for_status(st, context="qf_xfm_vram_need_bytes", detail=last_err(self.lib))
        return int(out.value)

    def session_begin(
        self,
        width: int,
        height: int,
        num_steps: int,
        max_context_dims: Sequence[int],
        cond_dtype: int,
        options_dict: Mapping[str, Any] | str | bytes | None = None,
        *,
        producer_stream: int = 0,
    ) -> ctypes.c_void_p:
        """Begin a native denoising session with strict ``options_json`` allowlist validation."""
        self._require_live("session_begin")
        if len(max_context_dims) != 3:
            raise InvalidArgError(f"max_context_dims must have length 3, got {len(max_context_dims)}")
        eff_arch = self._model_arch if self._model_arch else "auto"
        encoded_opts = validate_session_options(options_dict, model_arch=eff_arch, _lib=self.lib)
        bpx = QFSessionBeginParams()
        ctypes.memset(ctypes.byref(bpx), 0, ctypes.sizeof(bpx))
        bpx.struct_size = ctypes.sizeof(QFSessionBeginParams)
        bpx.width = int(width)
        bpx.height = int(height)
        bpx.num_steps = int(num_steps)
        bpx.max_context_dims = (ctypes.c_int32 * 3)(*(int(v) for v in max_context_dims))
        bpx.cond_dtype = int(cond_dtype)
        bpx.producer_stream = int(producer_stream)
        if encoded_opts is not None:
            bpx._opts = encoded_opts
            bpx.options_json = bpx._opts
        session = ctypes.c_void_p()
        self._begin_keep = bpx
        st = self.lib.qf_xfm_session_begin(self.xfm, ctypes.byref(bpx), ctypes.byref(session))
        raise_for_status(st, context="qf_xfm_session_begin", detail=last_err(self.lib))
        self.current_session = session
        return session

    def step(self, params: QFStepParams) -> None:
        """Execute a single denoising step via ``qf_xfm_step``."""
        sess = self._require_session("step")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFStepParams)
        st = self.lib.qf_xfm_step(sess, ctypes.byref(params))
        raise_for_status(st, context="qf_xfm_step", detail=last_err(self.lib))
        self.step_count += 1

    def step_av(self, params: QFStepAvParams) -> None:
        """Execute a joint audio-video denoising step via ``qf_xfm_step_av``."""
        sess = self._require_session("step_av")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFStepAvParams)
        if not params.base.struct_size:
            params.base.struct_size = ctypes.sizeof(QFStepParams)
        st = self.lib.qf_xfm_step_av(sess, ctypes.byref(params))
        raise_for_status(st, context="qf_xfm_step_av", detail=last_err(self.lib))
        self.step_count += 1

    def step_refs(self, params: QFStepRefsParams) -> None:
        """Execute a reference-image denoising step via ``qf_xfm_step_refs``."""
        sess = self._require_session("step_refs")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFStepRefsParams)
        if not params.base.struct_size:
            params.base.struct_size = ctypes.sizeof(QFStepParams)
        st = self.lib.qf_xfm_step_refs(sess, ctypes.byref(params))
        raise_for_status(st, context="qf_xfm_step_refs", detail=last_err(self.lib))
        self.step_count += 1

    def session_end(self) -> None:
        """Close the active session strictly; raises on native failure and retains session handle."""
        if self.current_session is None:
            return
        st = self.lib.qf_xfm_session_end(self.current_session)
        raise_for_status(st, context="qf_xfm_session_end", detail=last_err(self.lib))
        self.current_session = None
        self._reference_audio_owner = None
        self.reference_audio_copy_completed()

    def end_session_if_open(self) -> tuple[bool, bool]:
        """Close any open session cleanly; returns ``(was_open, succeeded)``."""
        sess = getattr(self, "current_session", None)
        if sess is None:
            return (False, True)
        ok = True
        try:
            lib = getattr(self, "lib", None)
            end_fn = getattr(lib, "qf_xfm_session_end", None)
            if not callable(end_fn):
                ok = False
            else:
                st = end_fn(sess)
                if st != QF_OK:
                    ok = False
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            self.current_session = None
            self._reference_audio_owner = None
            self.reference_audio_copy_completed()
        return (True, ok)

    def retain_reference_audio(self, owner: Any) -> None:
        """Pin a borrowed reference-audio owner until native async copy completion is proven."""
        if self.reference_audio_pending():
            raise RuntimeError("quantfunc: prior reference-audio begin has no proven copy completion")
        self._reference_audio_owner = owner
        self._reference_audio_pending = owner is not None
        if owner is not None:
            with _LIVE_HANDLES_LOCK:
                _REFERENCE_AUDIO_PENDING_OWNERS.add(self)

    def reference_audio_pending(self) -> bool:
        return bool(getattr(self, "_reference_audio_pending", False))

    def reference_audio_copy_completed(self) -> None:
        self._reference_audio_pending = False
        if not getattr(self, "_destroying", False):
            _queue_or_flush_discards(((self, False, True),))

    def _destroy_unlocked(self) -> None:
        """Close any active session and destroy ``xfm``; caller must hold ``_destroy_lock`` if present."""
        try:
            self.end_session_if_open()
        finally:
            xfm = getattr(self, "xfm", None)
            self.xfm = None
            if xfm is not None:
                destroy_fn = getattr(getattr(self, "lib", None), "qf_xfm_destroy", None)
                if callable(destroy_fn):
                    destroy_fn(xfm)

    def _run_destroy_scope(
        self,
        body: Callable[[], None],
        *,
        nonblocking: bool = False,
        suppress_errors: bool = False,
        guard: Callable[[], bool] | None = None,
    ) -> None:
        destroyed = False
        _enter_destroy_scope()
        try:
            lock = getattr(self, "_destroy_lock", None)
            acquired = False
            if lock is not None:
                acquired = lock.acquire(blocking=False) if nonblocking else lock.acquire()
                if not acquired:
                    return
            try:
                if getattr(self, "_destroying", False):
                    return
                if guard is not None and not guard():
                    return
                self._destroying = True
                destroyed = True
                try:
                    body()
                except Exception:  # noqa: BLE001
                    if not suppress_errors:
                        raise
                finally:
                    self._destroying = False
            finally:
                if acquired and lock is not None:
                    lock.release()
        finally:
            pending_flush = _exit_destroy_scope()
            if destroyed:
                pending_flush.append((self, True, not self.reference_audio_pending()))
            if pending_flush:
                _queue_or_flush_discards(pending_flush)

    def _require_no_pending_audio(self) -> bool:
        if self.reference_audio_pending():
            raise RuntimeError(
                "quantfunc: reference-audio copy is still pending; call unload_sync() or complete session close first"
            )
        return True

    def destroy(self) -> None:
        """Close any active session and destroy the native ``qf_xfm_t`` handle."""
        self._run_destroy_scope(self._destroy_unlocked, guard=self._require_no_pending_audio)

    def _release_pending_for_shutdown(self) -> Any:
        if not self.reference_audio_pending():
            return None
        for step in (self.unload_sync, self.end_session_if_open):
            try:
                step()
            except Exception:  # noqa: BLE001
                pass
            if not self.reference_audio_pending():
                return None
        owner_keep = getattr(self, "_reference_audio_owner", None)
        self.reference_audio_copy_completed()
        self._reference_audio_owner = None
        return owner_keep

    def _destroy_for_shutdown(self) -> None:
        """Force-retire the handle during interpreter exit while CUDA and Python are healthy."""

        def _body() -> None:
            owner_keep = self._release_pending_for_shutdown()
            try:
                self._destroy_unlocked()
            finally:
                if owner_keep is not None:
                    owner_keep = None

        self._run_destroy_scope(_body)


def _validate_nonneg_int32(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a nonnegative int32, not bool")
    idx = operator.index(value)
    if not 0 <= idx < (1 << 31):
        raise ValueError(f"{field} must fit nonnegative int32")
    return idx


def make_vae_create_params(
    lib: Any | None = None,
    *,
    weights_path: str | os.PathLike[str],
    device_id: int = 0,
    config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
) -> QFVaeCreateParams:
    """Build a ``QFVaeCreateParams`` struct owning its UTF-8 buffers without requiring torch."""
    dev = _validate_nonneg_int32(device_id, field="device_id")
    wpath_bytes = _enc(weights_path)
    if not wpath_bytes:
        raise ValueError("weights_path must be non-empty")
    factory = getattr(lib, "qf_default_vae_create_params", None) if lib is not None else None
    params = factory() if callable(factory) else None
    if not isinstance(params, QFVaeCreateParams):
        params = QFVaeCreateParams()
    if not params.struct_size:
        params.struct_size = ctypes.sizeof(QFVaeCreateParams)
    keep: list[bytes] = [wpath_bytes]
    params.weights_path = keep[0]
    params.device_id = dev
    if config_json is not None:
        if isinstance(config_json, Mapping):
            cfg_bytes = json.dumps(dict(config_json), allow_nan=False, separators=(",", ":")).encode("utf-8")
        elif isinstance(config_json, str | bytes | bytearray):
            cfg_bytes = config_json.encode("utf-8") if isinstance(config_json, str) else bytes(config_json)
        else:
            raise InvalidArgError("VAE config_json must be a mapping, JSON string, or bytes")
        if cfg_bytes:
            keep.append(cfg_bytes)
            params.config_json = keep[-1]
        else:
            params.config_json = None
    else:
        params.config_json = None
    params._keep = keep
    return params


class NativeVaeHandle:
    """Model-agnostic L0 RAII owner of a native ``qf_vae_t`` handle (decode, decode_batch, encode)."""

    @classmethod
    def create(
        cls,
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
        config_dict: Mapping[str, Any] | None = None,
        require_v027: bool = False,
    ) -> NativeVaeHandle:
        if not has_native_vae_api(lib):
            raise UnsupportedError("Loaded QuantFunc engine library does not expose the native VAE C-API")
        if require_v027:
            eff_ver = resolve_effective_engine_version(lib)
            if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V027_FEATURES:
                ver_desc = describe_engine_version(lib, eff_ver)
                min_str = ".".join(str(x) for x in MIN_ENGINE_VERSION_FOR_V027_FEATURES)
                raise UnsupportedError(
                    f"QuantFunc native engine {ver_desc} does not support universal native VAE "
                    f"(requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                )
        _bind_optional_vae_encode(lib)
        eff_cfg = config_json if config_json is not None else config_dict
        params = make_vae_create_params(
            lib,
            weights_path=weights_path,
            device_id=device_id,
            config_json=eff_cfg,
        )
        handle = ctypes.c_void_p()
        st = lib.qf_vae_create(ctypes.byref(params), ctypes.byref(handle))
        if st != QF_OK or not handle:
            eff_st = st if st != QF_OK else QF_ERR_INTERNAL
            raise_for_status(eff_st, context="qf_vae_create", detail=last_err(lib))
        return cls(
            lib,
            handle,
            device_id=device_id,
            weights_path=os.fspath(weights_path),
            create_cfg=dict(eff_cfg) if isinstance(eff_cfg, Mapping) else None,
        )

    @staticmethod
    def estimate_vram(
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_json: Mapping[str, Any] | str | bytes | bytearray | None = None,
    ) -> ColdNeed:
        fn = getattr(lib, "qf_vae_estimate_vram", None)
        if not callable(fn):
            return ColdNeed(None, "qf_vae_estimate_vram symbol unavailable")
        params = make_vae_create_params(
            lib,
            weights_path=weights_path,
            device_id=device_id,
            config_json=config_json,
        )
        est = QFVramEstimate(struct_size=ctypes.sizeof(QFVramEstimate))
        st = fn(ctypes.byref(params), ctypes.byref(est))
        if st == QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
            return ColdNeed(
                int(est.resident_weight_bytes),
                None,
                int(est.min_offload_bytes),
                int(est.working_set_floor_bytes),
                int(est.recommended_offload_mode),
            )
        if st == QF_ERR_INVALID_ARG:
            exc = status_to_exception(st, context="qf_vae_estimate_vram", detail=last_err(lib))
            assert exc is not None
            raise exc
        return ColdNeed(None, f"status {st}: {last_err(lib)}")

    def __init__(
        self,
        lib: Any,
        vae: ctypes.c_void_p | int | None,
        *,
        device_id: int = 0,
        weights_path: str = "",
        create_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        self.lib = lib
        self.vae = vae
        self.device_id = _validate_nonneg_int32(device_id, field="device_id")
        self.weights_path = weights_path
        self.create_cfg: dict[str, Any] = dict(create_cfg) if create_cfg is not None else {}
        self._destroy_lock = threading.RLock()
        self._destroying: bool = False
        self._sys = sys
        if self.vae is not None:
            register_live_handle(self)

    def __enter__(self) -> NativeVaeHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()

    def __del__(self) -> None:
        sys_mod = getattr(self, "_sys", None) or globals().get("sys")
        if sys_mod is None or getattr(sys_mod, "is_finalizing", lambda: True)():
            return
        if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
            return
        self._run_destroy_scope(nonblocking=True, suppress_errors=True)

    def _require_live(self, op: str) -> ctypes.c_void_p | int:
        if self.vae is None:
            raise RuntimeError(f"NativeVaeHandle.{op}: native VAE handle is closed")
        return self.vae

    def new_decode_params(self) -> QFVaeDecodeParams:
        factory = getattr(self.lib, "qf_default_vae_decode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeParams):
            params = QFVaeDecodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def new_decode_batch_params(self) -> QFVaeDecodeBatchParams:
        factory = getattr(self.lib, "qf_default_vae_decode_batch_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeBatchParams):
            params = QFVaeDecodeBatchParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeBatchParams)
        if not params.base.struct_size:
            params.base.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def new_encode_params(self) -> QFVaeEncodeParams:
        factory = getattr(self.lib, "qf_default_vae_encode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeEncodeParams):
            params = QFVaeEncodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        return params

    def has_encoder(self) -> bool:
        vae = self._require_live("has_encoder")
        if not has_native_vae_encode_api(self.lib):
            return False
        out = ctypes.c_int32(0)
        st = self.lib.qf_vae_has_encoder(vae, ctypes.byref(out))
        raise_for_status(st, context="qf_vae_has_encoder", detail=last_err(self.lib))
        return bool(out.value)

    def query_output_shape(self, params: QFVaeDecodeParams) -> tuple[tuple[int, int, int, int, int], int]:
        vae = self._require_live("query_output_shape")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        dims = (ctypes.c_int32 * 5)()
        out_bytes = ctypes.c_uint64(0)
        st = self.lib.qf_vae_query_output_shape(
            vae, ctypes.byref(params), dims, ctypes.byref(out_bytes)
        )
        raise_for_status(st, context="qf_vae_query_output_shape", detail=last_err(self.lib))
        return ((int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3]), int(dims[4])), int(out_bytes.value))

    def query_encode_output_shape(
        self, params: QFVaeEncodeParams
    ) -> tuple[tuple[int, int, int, int, int], int]:
        vae = self._require_live("query_encode_output_shape")
        if not has_native_vae_encode_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine does not expose native VAE encode C-API")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        dims = (ctypes.c_int32 * 5)()
        out_bytes = ctypes.c_uint64(0)
        st = self.lib.qf_vae_query_encode_output_shape(
            vae, ctypes.byref(params), dims, ctypes.byref(out_bytes)
        )
        raise_for_status(st, context="qf_vae_query_encode_output_shape", detail=last_err(self.lib))
        return ((int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3]), int(dims[4])), int(out_bytes.value))

    def decode(self, params: QFVaeDecodeParams) -> None:
        vae = self._require_live("decode")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        st = self.lib.qf_vae_decode(vae, ctypes.byref(params))
        raise_for_status(st, context="qf_vae_decode", detail=last_err(self.lib))

    def decode_batch(self, params: QFVaeDecodeBatchParams) -> None:
        vae = self._require_live("decode_batch")
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeBatchParams)
        st = self.lib.qf_vae_decode_batch(vae, ctypes.byref(params))
        raise_for_status(st, context="qf_vae_decode_batch", detail=last_err(self.lib))

    def encode(
        self,
        params: QFVaeEncodeParams | None = None,
        *,
        pixels_ptr: int | ctypes.c_void_p | None = None,
        latent_out_ptr: int | ctypes.c_void_p | None = None,
        latent_out_capacity: int = 0,
        dims: Sequence[int] | None = None,
        pixels_dtype: int = 0,
        out_dtype: int = 0,
        in_layout: int = QF_VAE_LAYOUT_BCTHW,
        color_space: int = QF_VAE_COLOR_RGB_NEG1_1,
        flags: int = 0,
        tile_h: int = 0,
        tile_w: int = 0,
        tile_overlap: int = 0,
        producer_stream: int = 0,
        options_json: Mapping[str, Any] | str | bytes | None = None,
    ) -> None:
        vae = self._require_live("encode")
        if not has_native_vae_encode_api(self.lib):
            raise UnsupportedError("Loaded QuantFunc engine does not expose native VAE encode C-API")
        if params is None:
            if dims is None or len(dims) != 5:
                raise InvalidArgError("NativeVaeHandle.encode requires 5-element dims (B,C,T,H,W)")
            if flags & ~QF_VAE_ENC_FLAGS_KNOWN_MASK:
                raise InvalidArgError(f"Unknown VAE encode flag bits: 0x{flags:x}")
            if color_space not in (
                QF_VAE_COLOR_RGB_01,
                QF_VAE_COLOR_RGB_U8,
                QF_VAE_COLOR_RAW,
                QF_VAE_COLOR_RGB_NEG1_1,
            ):
                raise InvalidArgError(f"Unsupported VAE encode color_space: {color_space!r}")
            factory = getattr(self.lib, "qf_default_vae_encode_params", None)
            p = factory() if callable(factory) else None
            if not isinstance(p, QFVaeEncodeParams):
                p = QFVaeEncodeParams()
            if not p.struct_size:
                p.struct_size = ctypes.sizeof(QFVaeEncodeParams)
            p.pixels_in = pixels_ptr
            p.latent_out = latent_out_ptr
            p.latent_out_capacity = int(latent_out_capacity)
            p.dims = (ctypes.c_int32 * 5)(*(int(d) for d in dims))
            p.pixels_dtype = int(pixels_dtype)
            p.out_dtype = int(out_dtype)
            p.in_layout = int(in_layout)
            p.color_space = int(color_space)
            p.flags = int(flags)
            p.tile_h = int(tile_h)
            p.tile_w = int(tile_w)
            p.tile_overlap = int(tile_overlap)
            p.producer_stream = int(producer_stream)
            opt_bytes: bytes | None = None
            if options_json is not None:
                if isinstance(options_json, Mapping):
                    opt_bytes = json.dumps(
                        dict(options_json), allow_nan=False, separators=(",", ":")
                    ).encode("utf-8")
                elif isinstance(options_json, str):
                    opt_bytes = options_json.encode("utf-8")
                else:
                    opt_bytes = bytes(options_json)
            p._opts = opt_bytes
            p.options_json = opt_bytes
            params = p
        elif not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        st = self.lib.qf_vae_encode(vae, ctypes.byref(params))
        raise_for_status(st, context="qf_vae_encode", detail=last_err(self.lib))

    def resident_vram_bytes(self) -> int:
        if self.vae is None:
            return 0
        out = ctypes.c_uint64(0)
        st = self.lib.qf_vae_resident_vram_bytes(self.vae, ctypes.byref(out))
        raise_for_status(st, context="qf_vae_resident_vram_bytes", detail=last_err(self.lib))
        return int(out.value)

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        if self.vae is None:
            return 0
        if isinstance(bytes_requested, bool):
            raise ValueError("unload_vram bytes_requested must fit uint64, not bool")
        req = operator.index(bytes_requested)
        if not 0 <= req <= QF_UINT64_MAX:
            raise ValueError("unload_vram bytes_requested must fit uint64 [0, 2^64-1]")
        freed = ctypes.c_uint64(0)
        st = self.lib.qf_vae_unload_vram(self.vae, req, ctypes.byref(freed))
        raise_for_status(st, context="qf_vae_unload_vram", detail=last_err(self.lib))
        return int(freed.value)

    def _run_destroy_scope(self, *, nonblocking: bool = False, suppress_errors: bool = False) -> None:
        destroyed = False
        _enter_destroy_scope()
        try:
            lock = getattr(self, "_destroy_lock", None)
            acquired = False
            if lock is not None:
                acquired = lock.acquire(blocking=False) if nonblocking else lock.acquire()
                if not acquired:
                    return
            try:
                if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
                    return
                self._destroying = True
                destroyed = True
                try:
                    vae = self.vae
                    self.vae = None
                    if vae is not None:
                        destroy_fn = getattr(getattr(self, "lib", None), "qf_vae_destroy", None)
                        if callable(destroy_fn):
                            destroy_fn(vae)
                except Exception:  # noqa: BLE001
                    if not suppress_errors:
                        raise
                finally:
                    self._destroying = False
            finally:
                if acquired and lock is not None:
                    lock.release()
        finally:
            pending_flush = _exit_destroy_scope()
            if destroyed:
                pending_flush.append((self, True, False))
            if pending_flush:
                _queue_or_flush_discards(pending_flush)

    def destroy(self) -> None:
        """Destroy the native ``qf_vae_t`` handle."""
        self._run_destroy_scope()

    def _destroy_for_shutdown(self) -> None:
        self._run_destroy_scope(suppress_errors=True)


class LazyNativeVaeHandle:
    """Deferred RAII owner that creates ``NativeVaeHandle`` on first native operation."""

    def __init__(
        self,
        lib: Any,
        *,
        weights_path: str | os.PathLike[str],
        device_id: int = 0,
        config_json: Mapping[str, Any] | None = None,
        config_dict: Mapping[str, Any] | None = None,
        require_v027: bool = False,
        real_handle: NativeVaeHandle | None = None,
    ) -> None:
        eff_cfg = config_json if config_json is not None else config_dict
        self.lib = lib
        self.weights_path = os.fspath(weights_path)
        self.device_id = _validate_nonneg_int32(device_id, field="device_id")
        self.config_json: dict[str, Any] = dict(eff_cfg) if eff_cfg is not None else {}
        self.require_v027 = bool(require_v027)
        self._handle: NativeVaeHandle | None = real_handle
        self._lock = threading.RLock()
        self._closed: bool = False
        self._temporal_mode: int = QF_VAE_TEMPORAL_AUTO
        self._sys = sys

    @property
    def create_cfg(self) -> dict[str, Any]:
        return self.config_json

    @property
    def is_materialized(self) -> bool:
        return (not self._closed) and self._handle is not None and self._handle.vae is not None

    @property
    def materialized(self) -> bool:
        return self.is_materialized

    @property
    def vae(self) -> ctypes.c_void_p | int | None:
        h = self._handle
        return None if (self._closed or h is None) else h.vae

    def materialize(self) -> NativeVaeHandle:
        with self._lock:
            if self._closed or (self._handle is not None and self._handle.vae is None):
                raise RuntimeError("LazyNativeVaeHandle is already closed")
            if self._handle is None:
                self._handle = NativeVaeHandle.create(
                    self.lib,
                    weights_path=self.weights_path,
                    device_id=self.device_id,
                    config_json=self.config_json or None,
                    require_v027=self.require_v027,
                )
            return self._handle

    def ensure(self) -> NativeVaeHandle:
        return self.materialize()

    def migrate_device(self, new_dev_id: int) -> None:
        dev = _validate_nonneg_int32(new_dev_id, field="device_id")
        with self._lock:
            if self._closed or (self._handle is not None and self._handle.vae is None):
                raise RuntimeError("LazyNativeVaeHandle.migrate_device(): native VAE handle is closed")
            if dev == self.device_id:
                return
            old_real = self._handle
            if old_real is None:
                self.device_id = dev
                return
            lib = old_real.lib
            wpath = old_real.weights_path
            cfg = dict(old_real.create_cfg)
            self._handle = None
            old_real.destroy()
            new_real = NativeVaeHandle.create(
                lib,
                weights_path=wpath,
                device_id=dev,
                config_json=cfg or None,
                require_v027=self.require_v027,
            )
            if self._closed:
                new_real.destroy()
                raise RuntimeError("LazyNativeVaeHandle.migrate_device(): native VAE handle is closed")
            self.device_id = dev
            self._handle = new_real

    def estimate_vram(self) -> ColdNeed:
        return NativeVaeHandle.estimate_vram(
            self.lib,
            weights_path=self.weights_path,
            device_id=self.device_id,
            config_json=self.config_json or None,
        )

    def resident_vram_bytes(self) -> int:
        with self._lock:
            return 0 if (self._closed or self._handle is None) else self._handle.resident_vram_bytes()

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        if isinstance(bytes_requested, bool):
            raise ValueError("unload_vram bytes_requested must fit uint64, not bool")
        req = operator.index(bytes_requested)
        if not 0 <= req <= QF_UINT64_MAX:
            raise ValueError("unload_vram bytes_requested must fit uint64 [0, 2^64-1]")
        with self._lock:
            return 0 if (self._closed or self._handle is None) else self._handle.unload_vram(req)

    def new_decode_params(self) -> QFVaeDecodeParams:
        if self._handle is not None:
            return self._handle.new_decode_params()
        factory = getattr(self.lib, "qf_default_vae_decode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeParams):
            params = QFVaeDecodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def new_decode_batch_params(self) -> QFVaeDecodeBatchParams:
        if self._handle is not None:
            return self._handle.new_decode_batch_params()
        factory = getattr(self.lib, "qf_default_vae_decode_batch_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeDecodeBatchParams):
            params = QFVaeDecodeBatchParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeDecodeBatchParams)
        if not params.base.struct_size:
            params.base.struct_size = ctypes.sizeof(QFVaeDecodeParams)
        return params

    def new_encode_params(self) -> QFVaeEncodeParams:
        if self._handle is not None:
            return self._handle.new_encode_params()
        factory = getattr(self.lib, "qf_default_vae_encode_params", None)
        params = factory() if callable(factory) else None
        if not isinstance(params, QFVaeEncodeParams):
            params = QFVaeEncodeParams()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(QFVaeEncodeParams)
        return params

    def query_output_shape(self, params: QFVaeDecodeParams) -> tuple[tuple[int, int, int, int, int], int]:
        return self.materialize().query_output_shape(params)

    def decode(self, params: QFVaeDecodeParams) -> None:
        self.materialize().decode(params)

    def decode_batch(self, params: QFVaeDecodeBatchParams) -> None:
        self.materialize().decode_batch(params)

    def has_encoder(self) -> bool:
        return self.materialize().has_encoder()

    def query_encode_output_shape(
        self, params: QFVaeEncodeParams
    ) -> tuple[tuple[int, int, int, int, int], int]:
        return self.materialize().query_encode_output_shape(params)

    def encode(self, params: QFVaeEncodeParams | None = None, **kwargs: Any) -> None:
        self.materialize().encode(params, **kwargs)

    def destroy(self) -> None:
        with self._lock:
            self._closed = True
            h = self._handle
            self._handle = None
        if h is not None:
            h.destroy()

    def __del__(self) -> None:
        try:
            sys_mod = getattr(self, "_sys", None) or globals().get("sys")
            if sys_mod is None or getattr(sys_mod, "is_finalizing", lambda: True)():
                return
            h = getattr(self, "_handle", None)
            if h is not None:
                h.__del__()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> LazyNativeVaeHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()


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


atexit.register(_shutdown_all_handles)


__all__ = [
    "MAX_CREATE_JSON_BYTES",
    "MAX_SESSION_JSON_BYTES",
    "MAX_API_JSON_DEPTH",
    "FORBIDDEN_CREATE_KEYS",
    "CREATE_CONFIG_ALLOWLIST",
    "VALID_KEEP_HOST_BACKUP_POLICIES",
    "VALID_MODEL_ARCHES",
    "SESSION_OPTIONS_ALLOWLIST",
    "TRACK2_IMAGE_SESSION_KEYS",
    "MIN_ENGINE_VERSION_FOR_SESSION_KEYS",
    "T16_COND_SELECT_SESSION_KEYS",
    "MIN_ENGINE_VERSION_FOR_COND_SELECT",
    "V027_FLUX_SESSION_KEYS",
    "V027_QWEN_IMAGE_SESSION_KEYS",
    "DUAL_XFM_SESSION_KEYS",
    "V027_SESSION_KEYS",
    "VALID_PEER_POLICIES",
    "MIN_ENGINE_VERSION_FOR_V027_FEATURES",
    "MIN_ENGINE_VERSION_FOR_DUAL_XFM",
    "MAX_COND_KEEP_TOKENS",
    "MAX_TEXT_KEEP_TOKENS",
    "MAX_STEP_REF_MASK_TOKENS",
    "MAX_DENSE_TAIL_STEPS",
    "VALID_LORA_SCOPES",
    "ROPE_OPTIONS_SUBKEY_ALLOWLIST",
    "WAN_ROPE_OPTION_SUBKEYS",
    "V027_EXTENDED_ROPE_OPTION_SUBKEYS",
    "REF_LATENTS_METHODS",
    "FLUX2_REF_LATENTS_METHODS",
    "FLUX3_REF_LATENTS_METHODS",
    "QWEN_IMAGE_REF_LATENTS_METHODS",
    "V027_EXTENDED_REF_LATENTS_METHODS",
    "MIN_SAMPLE_SIGMAS_LEN",
    "MAX_SAMPLE_SIGMAS_LEN",
    "ROPE_SCALE_MIN",
    "ROPE_SCALE_MAX",
    "MAX_CONTEXT_BIAS_ENTRIES",
    "MAX_CONTEXT_BIAS_LEN",
    "FLOAT32_MAX",
    "REJECTED_LEGACY_OPTION_KEYS",
    "SPARSE_SUBKEY_ALLOWLIST",
    "device_supports_native_bf16",
    "validate_create_config",
    "validate_session_options",
    "make_create_params",
    "make_vae_create_params",
    "estimate_vram",
    "create_transformer",
    "QFEngineHandle",
    "NativeVaeHandle",
    "LazyNativeVaeHandle",
]
