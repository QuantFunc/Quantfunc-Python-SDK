"""Frozen QuantFunc C-API ABI declarations (25 required core + optional VAE/callback/enhance extensions) and ColdNeed value object.

Pure stdlib (ctypes + typing) with zero side effects at import time.
Structs and function signatures match the native qf_capi.h header verbatim.
"""

from __future__ import annotations

import ctypes
from typing import NamedTuple

# qf_status_t
QF_OK = 0
QF_ERR_INVALID_ARG = 1
QF_ERR_BACKEND = 2
QF_ERR_OOM = 3
QF_ERR_IO = 4
QF_ERR_INTERNAL = 5
QF_ERR_BUSY = 6
QF_ERR_AUTH = 7
QF_ERR_UNSUPPORTED = 8
QF_ERR_CANCELLED = 9

# qf_dtype_t
QF_DTYPE_FP32 = 0
QF_DTYPE_FP16 = 1
QF_DTYPE_BF16 = 2
QF_DTYPE_INT8 = 3
QF_DTYPE_INT32 = 4
QF_DTYPE_FP8_E4M3 = 5
QF_DTYPE_INT4_PACKED = 6
QF_DTYPE_E2M1_PACKED = 7
QF_DTYPE_UINT8 = 9
QF_FP32, QF_FP16, QF_BF16 = QF_DTYPE_FP32, QF_DTYPE_FP16, QF_DTYPE_BF16

# Native Video VAE C-API enums & flags (optional 11-symbol extension)
QF_VAE_LAYOUT_BCTHW = 0
QF_VAE_LAYOUT_BTHWC = 1

QF_VAE_COLOR_RAW = 0
QF_VAE_COLOR_RGB_01 = 1
QF_VAE_COLOR_RGB_U8 = 2
QF_VAE_COLOR_RGB_NEG1_1 = 3

QF_VAE_TEMPORAL_AUTO = 0
QF_VAE_TEMPORAL_SOL_ALIGNED = 1
QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS = 2

QF_VAE_FLAG_APPLY_LATENT_DENORM = 1 << 0
QF_VAE_FLAG_LATENT_IS_HOST = 1 << 1
QF_VAE_FLAG_OUTPUT_IS_HOST = 1 << 2
QF_VAE_FLAG_STILL_FRAME_SINGLE = 1 << 3
QF_VAE_FLAG_FIRST_FRAME_DWD = 1 << 4
QF_VAE_FLAGS_KNOWN_MASK = 0x1F

# Optional 4-symbol VAE Encode C-API flags
QF_VAE_ENC_FLAG_APPLY_LATENT_NORM = 1 << 0
QF_VAE_ENC_FLAG_PIXELS_IS_HOST = 1 << 1
QF_VAE_ENC_FLAG_OUTPUT_IS_HOST = 1 << 2
QF_VAE_ENC_FLAG_RETURN_MOMENTS = 1 << 3
QF_VAE_ENC_FLAGS_KNOWN_MASK = 0x0F

# Optional 4-symbol Enhance C-API flags, modes, and curve presets
QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL = 1 << 0
QF_ENHANCE_PLAN_FLAGS_KNOWN_MASK = 0x01

QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK = 1 << 0
QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK = 1 << 1
QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE = 1 << 2
QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK = 0x07

QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS = 0
QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV = 1

QF_ENHANCE_CURVE_SIMPLE = 0
QF_ENHANCE_CURVE_CURVED_4STEP = 1
QF_ENHANCE_CURVE_FLEX_STD = 2
QF_ENHANCE_CURVE_FLEX_SHARP = 3

# Capability bits & limits
QF_ATTN_CAP_FP16 = 1 << 0
QF_ATTN_CAP_INT8 = 1 << 1
QF_ATTN_CAP_INT4 = 1 << 2
QF_MAX_STEP_REFS = 16
QF_MAX_STEP_REF_AREA = 1 << 24
QF_UINT64_MAX = (1 << 64) - 1


# ── Frozen 8 C structs ───────────────────────────────────────────────────────


class QFAuthConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("server_url", ctypes.c_char_p),
        ("api_key", ctypes.c_char_p),
        ("cache_dir", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
    ]


class QFDeviceCaps(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("backend_type", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("arch_code", ctypes.c_int32),
        ("compute_unit_count", ctypes.c_int32),
        ("total_vram_bytes", ctypes.c_uint64),
        ("free_vram_bytes", ctypes.c_uint64),
        ("attn_caps_mask", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("backend_feature_flags", ctypes.c_uint64),
        ("device_name", ctypes.c_char * 128),
        ("uuid_hex", ctypes.c_char * 65),
        ("plugin_path", ctypes.c_char * 512),
    ]


class QFXfmCreateParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("weights_path", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
        ("config_json", ctypes.c_char_p),
    ]


class QFVramEstimate(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("resident_weight_bytes", ctypes.c_uint64),
        ("min_offload_bytes", ctypes.c_uint64),
        ("working_set_floor_bytes", ctypes.c_uint64),
        ("recommended_offload_mode", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class QFSessionBeginParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("num_steps", ctypes.c_int32),
        ("max_context_dims", ctypes.c_int32 * 3),
        ("cond_dtype", ctypes.c_int32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFStepParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("latent_in", ctypes.c_void_p),
        ("velocity_out", ctypes.c_void_p),
        ("velocity_out_capacity", ctypes.c_uint64),
        ("dims", ctypes.c_int32 * 5),
        ("dtype", ctypes.c_int32),
        ("sigma", ctypes.c_float),
        ("step_index", ctypes.c_int32),
        ("total_steps", ctypes.c_int32),
        ("context", ctypes.c_void_p),
        ("context_dims", ctypes.c_int32 * 3),
        ("context_dtype", ctypes.c_int32),
        ("cfg_context_key", ctypes.c_uint64),
        ("producer_stream", ctypes.c_size_t),
    ]


class QFStepAvParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("base", QFStepParams),
        ("audio_latent_in", ctypes.c_void_p),
        ("audio_velocity_out", ctypes.c_void_p),
        ("audio_velocity_out_capacity", ctypes.c_uint64),
        ("audio_dims", ctypes.c_int32 * 4),
        ("audio_dtype", ctypes.c_int32),
        ("audio_scale", ctypes.c_float),
        ("audio_reference_active", ctypes.c_uint32),
    ]


class QFStepRefsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("base", QFStepParams),
        ("num_refs", ctypes.c_int32),
        ("ref_latents", ctypes.POINTER(ctypes.c_void_p)),
        ("ref_dims", ctypes.POINTER(ctypes.c_int32)),
        ("image_slots", ctypes.POINTER(ctypes.c_int32)),
    ]


class ColdNeed(NamedTuple):
    """Cold create-time VRAM estimate from qf_xfm_estimate_vram."""

    bytes: int | None
    note: str | None = None
    min_offload_bytes: int | None = None
    working_set_floor_bytes: int | None = None
    recommended_offload_mode: int | None = None

    @property
    def resident_weight_bytes(self) -> int | None:
        return self.bytes

    def effective_model_bytes(
        self,
        total_vram_bytes: int | None = None,
        vram_budget_bytes: int = 0,
    ) -> int:
        """Budget- and VRAM-aware effective model bytes for pre-create eviction planning."""
        if self.bytes is None:
            return 0
        resident = int(self.bytes)
        min_off = int(self.min_offload_bytes or 0)
        work = int(self.working_set_floor_bytes or 0)
        phys = int(total_vram_bytes) if (total_vram_bytes is not None and total_vram_bytes > 0) else 0
        budget = int(vram_budget_bytes) if (vram_budget_bytes is not None and vram_budget_bytes > 0) else 0
        eff_total = min(phys, budget) if (phys > 0 and budget > 0) else (phys or budget)
        fits_phys = eff_total > 0 and (resident + work) <= (eff_total * 9) // 10
        is_offload = (self.recommended_offload_mode == 1) or (eff_total > 0 and min_off > 0 and not fits_phys)
        if not is_offload or min_off <= 0:
            return resident
        if eff_total > 0 and not fits_phys:
            target = (eff_total * 17) // 20 - work
            return min(resident, max(min_off, target))
        return min(resident, min_off)


# ── Core 25-symbol C-API signatures (57-symbol frozen ABI: 25 core + optional VAE/callback/4 enhance extensions) ──

_V = ctypes.c_void_p
QF_CANCEL_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, _V)
_CAPI_SIGNATURES = (
    ("qf_version", ctypes.c_char_p, []),
    ("qf_last_error", ctypes.c_char_p, []),
    ("qf_set_log_level", None, [ctypes.c_int]),
    ("qf_get_log_level", ctypes.c_int, []),
    ("qf_set_log_stderr", None, [ctypes.c_int]),
    ("qf_auth_configure", ctypes.c_int, [ctypes.POINTER(QFAuthConfig)]),
    ("qf_auth_set_api_key", ctypes.c_int, [_V, ctypes.c_char_p]),
    ("qf_device_query_caps", ctypes.c_int, [ctypes.c_int32, ctypes.POINTER(QFDeviceCaps)]),
    ("qf_xfm_estimate_vram", ctypes.c_int, [ctypes.POINTER(QFXfmCreateParams), ctypes.POINTER(QFVramEstimate)]),
    ("qf_default_xfm_create_params", QFXfmCreateParams, []),
    ("qf_xfm_create", ctypes.c_int, [ctypes.POINTER(QFXfmCreateParams), ctypes.POINTER(_V)]),
    ("qf_xfm_destroy", None, [_V]),
    ("qf_xfm_set_loras", ctypes.c_int, [_V, ctypes.c_char_p]),
    ("qf_xfm_unload_vram", ctypes.c_int, [_V, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_xfm_resident_vram_bytes", ctypes.c_int, [_V, ctypes.POINTER(ctypes.c_uint64)]),
    (
        "qf_xfm_vram_need_bytes",
        ctypes.c_int,
        [_V, ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)],
    ),
    ("qf_default_session_begin_params", QFSessionBeginParams, []),
    ("qf_default_step_params", QFStepParams, []),
    ("qf_default_step_av_params", QFStepAvParams, []),
    ("qf_default_step_refs_params", QFStepRefsParams, []),
    ("qf_xfm_session_begin", ctypes.c_int, [_V, ctypes.POINTER(QFSessionBeginParams), ctypes.POINTER(_V)]),
    ("qf_xfm_step", ctypes.c_int, [_V, ctypes.POINTER(QFStepParams)]),
    ("qf_xfm_step_av", ctypes.c_int, [_V, ctypes.POINTER(QFStepAvParams)]),
    ("qf_xfm_step_refs", ctypes.c_int, [_V, ctypes.POINTER(QFStepRefsParams)]),
    ("qf_xfm_session_end", ctypes.c_int, [_V]),
)


# ── Optional 11-symbol Native Video VAE C structs & signatures ───────────────


class QFVaeCreateParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("weights_path", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
        ("config_json", ctypes.c_char_p),
    ]


class QFVaeDecodeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("latent_in", ctypes.c_void_p),
        ("pixels_out", ctypes.c_void_p),
        ("pixels_out_capacity", ctypes.c_uint64),
        ("dims", ctypes.c_int32 * 5),
        ("latent_dtype", ctypes.c_int32),
        ("out_dtype", ctypes.c_int32),
        ("out_layout", ctypes.c_int32),
        ("color_space", ctypes.c_int32),
        ("temporal_mode", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("t_global_offset", ctypes.c_int32),
        ("tile_h", ctypes.c_int32),
        ("tile_w", ctypes.c_int32),
        ("tile_overlap", ctypes.c_int32),
        ("tile_t", ctypes.c_int32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFVaeDecodeBatchParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("base", QFVaeDecodeParams),
        ("num_items", ctypes.c_int32),
        ("latents_in", ctypes.POINTER(ctypes.c_void_p)),
        ("pixels_out", ctypes.POINTER(ctypes.c_void_p)),
        ("out_capacities", ctypes.POINTER(ctypes.c_uint64)),
    ]


class QFVaeEncodeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("pixels_in", ctypes.c_void_p),
        ("latent_out", ctypes.c_void_p),
        ("latent_out_capacity", ctypes.c_uint64),
        ("dims", ctypes.c_int32 * 5),
        ("pixels_dtype", ctypes.c_int32),
        ("out_dtype", ctypes.c_int32),
        ("in_layout", ctypes.c_int32),
        ("color_space", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("tile_h", ctypes.c_int32),
        ("tile_w", ctypes.c_int32),
        ("tile_overlap", ctypes.c_int32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


_OPTIONAL_VAE_CAPI_SIGNATURES = (
    ("qf_default_vae_create_params", QFVaeCreateParams, []),
    ("qf_default_vae_decode_params", QFVaeDecodeParams, []),
    ("qf_default_vae_decode_batch_params", QFVaeDecodeBatchParams, []),
    ("qf_vae_estimate_vram", ctypes.c_int, [ctypes.POINTER(QFVaeCreateParams), ctypes.POINTER(QFVramEstimate)]),
    ("qf_vae_create", ctypes.c_int, [ctypes.POINTER(QFVaeCreateParams), ctypes.POINTER(_V)]),
    ("qf_vae_destroy", None, [_V]),
    (
        "qf_vae_query_output_shape",
        ctypes.c_int,
        [_V, ctypes.POINTER(QFVaeDecodeParams), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)],
    ),
    ("qf_vae_decode", ctypes.c_int, [_V, ctypes.POINTER(QFVaeDecodeParams)]),
    ("qf_vae_decode_batch", ctypes.c_int, [_V, ctypes.POINTER(QFVaeDecodeBatchParams)]),
    ("qf_vae_unload_vram", ctypes.c_int, [_V, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_vae_resident_vram_bytes", ctypes.c_int, [_V, ctypes.POINTER(ctypes.c_uint64)]),
)

_OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES = (
    ("qf_default_vae_encode_params", QFVaeEncodeParams, []),
    ("qf_vae_has_encoder", ctypes.c_int, [_V, ctypes.POINTER(ctypes.c_int32)]),
    (
        "qf_vae_query_encode_output_shape",
        ctypes.c_int,
        [_V, ctypes.POINTER(QFVaeEncodeParams), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)],
    ),
    ("qf_vae_encode", ctypes.c_int, [_V, ctypes.POINTER(QFVaeEncodeParams)]),
)


# ── Optional 4-symbol Host Enhance C structs & signatures ────────────────────


class QFRegionDet(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_float),
        ("y0", ctypes.c_float),
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("frame_index", ctypes.c_int32),
        ("has_kpts", ctypes.c_uint32),
        ("kpts", ctypes.c_float * 10),
    ]


class QFEnhancePlanRegionsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("num_frames", ctypes.c_int32),
        ("frame_width", ctypes.c_int32),
        ("frame_height", ctypes.c_int32),
        ("detections", ctypes.POINTER(QFRegionDet)),
        ("num_detections", ctypes.c_int32),
        ("max_regions", ctypes.c_int32),
        ("crop_factor", ctypes.c_float),
        ("min_region_px", ctypes.c_float),
        ("max_region_ratio", ctypes.c_float),
        ("min_confidence", ctypes.c_float),
        ("smooth_pos_window", ctypes.c_int32),
        ("smooth_size_window", ctypes.c_int32),
        ("smooth_weight_window", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
        ("out_crop_boxes", ctypes.POINTER(ctypes.c_float)),
        ("out_crop_boxes_capacity", ctypes.c_size_t),
        ("out_region_rects_norm", ctypes.POINTER(ctypes.c_float)),
        ("out_region_rects_capacity", ctypes.c_size_t),
        ("out_frame_weights", ctypes.POINTER(ctypes.c_float)),
        ("out_frame_weights_capacity", ctypes.c_size_t),
        ("out_roll_angles", ctypes.POINTER(ctypes.c_float)),
        ("out_roll_angles_capacity", ctypes.c_size_t),
        ("out_track_areas", ctypes.POINTER(ctypes.c_float)),
        ("out_track_areas_capacity", ctypes.c_size_t),
        ("out_num_tracks", ctypes.POINTER(ctypes.c_int32)),
    ]


class QFEnhanceCropRegionsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("src_frames", ctypes.c_void_p),
        ("src_frames_bytes", ctypes.c_size_t),
        ("num_frames", ctypes.c_int32),
        ("src_height", ctypes.c_int32),
        ("src_width", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("crop_boxes", ctypes.POINTER(ctypes.c_float)),
        ("roll_angles", ctypes.POINTER(ctypes.c_float)),
        ("canvas_height", ctypes.c_int32),
        ("canvas_width", ctypes.c_int32),
        ("pad_to_frames", ctypes.c_int32),
        ("out_crops", ctypes.c_void_p),
        ("out_crops_capacity", ctypes.c_size_t),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
    ]


class QFEnhanceStitchRegionsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("base_frames", ctypes.c_void_p),
        ("base_frames_bytes", ctypes.c_size_t),
        ("refined_crops", ctypes.c_void_p),
        ("refined_crops_bytes", ctypes.c_size_t),
        ("out_frames", ctypes.c_void_p),
        ("out_frames_capacity", ctypes.c_size_t),
        ("num_frames", ctypes.c_int32),
        ("frame_height", ctypes.c_int32),
        ("frame_width", ctypes.c_int32),
        ("canvas_height", ctypes.c_int32),
        ("canvas_width", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("crop_boxes", ctypes.POINTER(ctypes.c_float)),
        ("region_rects_norm", ctypes.POINTER(ctypes.c_float)),
        ("frame_weights", ctypes.POINTER(ctypes.c_float)),
        ("roll_angles", ctypes.POINTER(ctypes.c_float)),
        ("mask_dilation_px", ctypes.c_int32),
        ("feather_px", ctypes.c_int32),
        ("color_match", ctypes.c_float),
        ("blend", ctypes.c_float),
        ("de_shine_strength", ctypes.c_float),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
    ]


class QFEnhanceProgressiveStepParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("mode", ctypes.c_int32),
        ("curve_preset", ctypes.c_int32),
        ("num_steps", ctypes.c_int32),
        ("shift_video", ctypes.c_float),
        ("shift_audio", ctypes.c_float),
        ("sigma_km1", ctypes.c_float),
        ("sigma_k", ctypes.c_float),
        ("noise_scale", ctypes.c_float),
        ("audio_scale", ctypes.c_float),
        ("out_video_sigmas", ctypes.POINTER(ctypes.c_float)),
        ("out_audio_sigmas", ctypes.POINTER(ctypes.c_float)),
        ("sigmas_capacity", ctypes.c_size_t),
        ("video_x0_high", ctypes.c_void_p),
        ("video_noise_high", ctypes.c_void_p),
        ("out_video_resume", ctypes.c_void_p),
        ("video_numel", ctypes.c_size_t),
        ("audio_x_km1", ctypes.c_void_p),
        ("audio_x0_km1", ctypes.c_void_p),
        ("out_audio_resume", ctypes.c_void_p),
        ("audio_numel", ctypes.c_size_t),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
    ]


_OPTIONAL_ENHANCE_CAPI_SIGNATURES = (
    ("qf_enhance_plan_regions", ctypes.c_int, [ctypes.POINTER(QFEnhancePlanRegionsParams)]),
    ("qf_enhance_crop_regions", ctypes.c_int, [ctypes.POINTER(QFEnhanceCropRegionsParams)]),
    ("qf_enhance_stitch_regions", ctypes.c_int, [ctypes.POINTER(QFEnhanceStitchRegionsParams)]),
    ("qf_enhance_progressive_step", ctypes.c_int, [ctypes.POINTER(QFEnhanceProgressiveStepParams)]),
)

__all__ = [
    "QF_OK",
    "QF_ERR_INVALID_ARG",
    "QF_ERR_BACKEND",
    "QF_ERR_OOM",
    "QF_ERR_IO",
    "QF_ERR_INTERNAL",
    "QF_ERR_BUSY",
    "QF_ERR_AUTH",
    "QF_ERR_UNSUPPORTED",
    "QF_ERR_CANCELLED",
    "QF_DTYPE_FP32",
    "QF_DTYPE_FP16",
    "QF_DTYPE_BF16",
    "QF_DTYPE_INT8",
    "QF_DTYPE_INT32",
    "QF_DTYPE_FP8_E4M3",
    "QF_DTYPE_INT4_PACKED",
    "QF_DTYPE_E2M1_PACKED",
    "QF_DTYPE_UINT8",
    "QF_FP32",
    "QF_FP16",
    "QF_BF16",
    "QF_VAE_LAYOUT_BCTHW",
    "QF_VAE_LAYOUT_BTHWC",
    "QF_VAE_COLOR_RAW",
    "QF_VAE_COLOR_RGB_01",
    "QF_VAE_COLOR_RGB_U8",
    "QF_VAE_COLOR_RGB_NEG1_1",
    "QF_VAE_TEMPORAL_AUTO",
    "QF_VAE_TEMPORAL_SOL_ALIGNED",
    "QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS",
    "QF_VAE_FLAG_APPLY_LATENT_DENORM",
    "QF_VAE_FLAG_LATENT_IS_HOST",
    "QF_VAE_FLAG_OUTPUT_IS_HOST",
    "QF_VAE_FLAG_STILL_FRAME_SINGLE",
    "QF_VAE_FLAG_FIRST_FRAME_DWD",
    "QF_VAE_FLAGS_KNOWN_MASK",
    "QF_VAE_ENC_FLAG_APPLY_LATENT_NORM",
    "QF_VAE_ENC_FLAG_PIXELS_IS_HOST",
    "QF_VAE_ENC_FLAG_OUTPUT_IS_HOST",
    "QF_VAE_ENC_FLAG_RETURN_MOMENTS",
    "QF_VAE_ENC_FLAGS_KNOWN_MASK",
    "QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL",
    "QF_ENHANCE_PLAN_FLAGS_KNOWN_MASK",
    "QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK",
    "QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK",
    "QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE",
    "QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK",
    "QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS",
    "QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV",
    "QF_ENHANCE_CURVE_SIMPLE",
    "QF_ENHANCE_CURVE_CURVED_4STEP",
    "QF_ENHANCE_CURVE_FLEX_STD",
    "QF_ENHANCE_CURVE_FLEX_SHARP",
    "QF_ATTN_CAP_FP16",
    "QF_ATTN_CAP_INT8",
    "QF_ATTN_CAP_INT4",
    "QF_MAX_STEP_REFS",
    "QF_MAX_STEP_REF_AREA",
    "QF_UINT64_MAX",
    "QFAuthConfig",
    "QFDeviceCaps",
    "QFXfmCreateParams",
    "QFVramEstimate",
    "QFSessionBeginParams",
    "QFStepParams",
    "QFStepAvParams",
    "QFStepRefsParams",
    "QFVaeCreateParams",
    "QFVaeDecodeParams",
    "QFVaeDecodeBatchParams",
    "QFVaeEncodeParams",
    "QFRegionDet",
    "QFEnhancePlanRegionsParams",
    "QFEnhanceCropRegionsParams",
    "QFEnhanceStitchRegionsParams",
    "QFEnhanceProgressiveStepParams",
    "ColdNeed",
    "QF_CANCEL_CB_TYPE",
    "_CAPI_SIGNATURES",
    "_OPTIONAL_VAE_CAPI_SIGNATURES",
    "_OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES",
    "_OPTIONAL_ENHANCE_CAPI_SIGNATURES",
]
