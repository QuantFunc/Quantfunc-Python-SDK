"""L0 RAII transformer handle (QFEngineHandle) and rank-pinned proxy (RankPinnedEngineHandle)."""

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
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..capi import (
    _QF_AUTH_CONFIG_V1_SIZE,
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
from ..installer import _canon_cache_path, _is_reparse_point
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

from . import wire_transport as _w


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
    wpath_bytes = _w._enc(eff_weights)
    if not wpath_bytes:
        raise ValueError("weights_path must be non-empty")

    eff_cfg = config_json if config_json is not None else config
    # Validate caller payload first before injecting default cache_dir so size/depth/allowlist errors trigger cleanly.
    validated = _w.validate_create_config(eff_cfg)
    cfg_dict: dict[str, Any] = json.loads(validated.decode("utf-8")) if validated is not None else {}
    if "cache_dir" not in cfg_dict:
        cfg_dict["cache_dir"] = _w._default_sdk_cache_dir()
    final_cfg = _w.validate_create_config(cfg_dict)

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
    _w._refresh_cache_dir_best_effort(config_json=create_params.config_json)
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


_FREE_WM_FEATURE_BIT: int = _w._FREE_WM_FEATURE_BIT
_FREE_WM_NOTICE_LOCK = _w._FREE_WM_NOTICE_LOCK
_reset_free_wm_notice_state = _w._reset_free_wm_notice_state
_maybe_emit_free_wm_notice = _w._maybe_emit_free_wm_notice


def __getattr__(name: str) -> Any:
    if name == "_FREE_WM_NOTICE_EMITTED":
        return _w._FREE_WM_NOTICE_EMITTED
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
        validated_cfg = _w.validate_create_config(params.config_json, _lib=lib)
        if validated_cfg is not None:
            params.config_json = validated_cfg
            if hasattr(params, "_keep") and isinstance(params._keep, list):
                params._keep.append(validated_cfg)
            cfg_obj = json.loads(validated_cfg.decode("utf-8"))
            if "parallel" in cfg_obj:
                eff_ver = resolve_effective_engine_version(lib)
                if eff_ver is None or eff_ver < _w.MIN_ENGINE_VERSION_FOR_MULTIGPU:
                    ver_desc = describe_engine_version(lib, eff_ver)
                    min_str = ".".join(str(x) for x in _w.MIN_ENGINE_VERSION_FOR_MULTIGPU)
                    raise UnsupportedError(
                        f"QuantFunc native engine {ver_desc} does not support multi-GPU 'parallel' "
                        f"config (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                    )
            if "keep_host_backup" in cfg_obj:
                eff_ver = resolve_effective_engine_version(lib)
                if eff_ver is None or eff_ver < _w.MIN_ENGINE_VERSION_FOR_DUAL_XFM:
                    ver_desc = describe_engine_version(lib, eff_ver)
                    min_str = ".".join(str(x) for x in _w.MIN_ENGINE_VERSION_FOR_DUAL_XFM)
                    raise UnsupportedError(
                        f"QuantFunc native engine {ver_desc} does not support create config option "
                        f"'keep_host_backup' (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                    )
    _w._refresh_cache_dir_best_effort(config_json=params.config_json)
    handle = ctypes.c_void_p()
    st = lib.qf_xfm_create(ctypes.byref(params), ctypes.byref(handle))
    if st != QF_OK or not handle:
        eff_status = st if st != QF_OK else QF_ERR_INTERNAL
        raise_for_status(eff_status, context="qf_xfm_create", detail=last_err(lib))
    _maybe_emit_free_wm_notice(lib, device_id=params.device_id, config_json=params.config_json)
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
        if not isinstance(scope, str) or scope not in _w.VALID_LORA_SCOPES:
            raise InvalidArgError(
                f"LoRA scope must be one of {sorted(_w.VALID_LORA_SCOPES)}, got {scope!r}"
            )
        entry_dict: dict[str, Any] = {"path": path, "scale": scale}
        if scope != "auto":
            entry_dict["scope"] = scope
        payload.append(entry_dict)
    return payload


_LORA_CONVERT_EXCLUDED_STATUSES: frozenset[int] = frozenset(
    {QF_ERR_AUTH, QF_ERR_OOM, QF_ERR_BUSY, QF_ERR_CANCELLED}
)


_LORA_DOCS_DIAG_CODES: frozenset[str] = frozenset(
    {
        "QF:UL_DIFF_UNSUP",
        "QF:SM_HDR_LEN",
        "QF:SM_HDR_JSON",
        "QF:SM_DTYPE",
        "QF:SM_DUP_KEY",
        "QF:SM_MD_OBJ",
        "QF:SM_MD_STR",
        "QF:SM_T_MAL",
        "QF:SM_T_RANK",
        "QF:SM_T_DIM_R",
        "QF:SM_T_DIM_T",
        "QF:SM_T_OFF_T",
        "QF:SM_T_OFF_B",
        "QF:SM_T_OFF_S",
        "QF:SM_T_OVF",
    }
)


_LORA_DOCS_DEV_EXACT: frozenset[str] = frozenset(
    {
        "invalid or incomplete safetensors header JSON",
        "safetensors header root is not a JSON object",
        "unexpected object in safetensors header",
        "unexpected key in skipped value",
        "unexpected key in safetensors header",
        "unbalanced closing object in safetensors header",
        "unbalanced skipped object in safetensors header",
        "unexpected end_object in safetensors header",
        "unexpected array in safetensors header",
        "unbalanced closing array in safetensors header",
        "unbalanced skipped array in safetensors header",
        "unexpected end_array in safetensors header",
        "unexpected value in safetensors header",
        "duplicate __metadata__ key in safetensors header",
        "safetensors __metadata__ is not a JSON object",
    }
)


_LORA_CONVERT_DEV_PREFIXES: tuple[str, ...] = (
    "LoRA file matched zero model slots: ",
    "Kohya LoRA format is not supported (convert to Diffusers/PEFT) (key: ",
    "unsupported or unrecognized LoRA key: ",
)


_LORA_DOCS_DEV_PREFIXES: tuple[str, ...] = (
    # Non-convertible adapter kinds & structural/tensor-shape errors
    "LoRA safetensors contains no adapter tensors: ",
    "incomplete LoRA A/B pair for slot: ",
    "LoRA A/B tensors must be 2D for slot: ",
    "LoRA (N,K) shape mismatch for slot ",
    "LoHa adapter format is not supported (key: ",
    "LoKr adapter format is not supported (key: ",
    "DoRA adapter format is not supported (key: ",
    "OFT/BOFT adapter format is not supported (key: ",
    "diff/diff_b weight-delta LoRA format is not supported (key: ",
    # safetensors header/tensor format errors
    "safetensors header_len out of bounds (",
    "invalid safetensors header JSON: ",
    "invalid safetensors header JSON at byte ",
    "unsupported safetensors dtype: ",
    "duplicate __metadata__ key: ",
    "duplicate tensor key in safetensors header: ",
    "duplicate dtype key for tensor: ",
    "duplicate shape key for tensor: ",
    "duplicate data_offsets key for tensor: ",
    "safetensors __metadata__ value is not string for key: ",
    "malformed tensor entry in safetensors header: ",
    "tensor rank exceeds kMaxRank for: ",
    "shape dim out of int32 range for: ",
    "non-integer shape dim for: ",
    "negative or non-integer data_offsets for: ",
    "data_offsets out of payload bounds for: ",
    "data_offsets span does not match checkedBytes for: ",
    "tensor byte size overflow for ",
)


def _append_lora_convert_hint(status: int, detail: str) -> str:
    """Append docs-only or convert-lora hint for allowlisted LoRA/safetensors errors."""
    code = int(status)
    if code in _LORA_CONVERT_EXCLUDED_STATUSES:
        return detail
    text = (detail or "").strip()
    if not text or text == "(none)":
        return detail
    if LORA_CONVERT_URL in text:
        return text
    if text.startswith(_LORA_CONVERT_DEV_PREFIXES):
        hint = LORA_CONVERT_HINT
    elif (
        text in _LORA_DOCS_DIAG_CODES
        or text in _LORA_DOCS_DEV_EXACT
        or text.startswith(_LORA_DOCS_DEV_PREFIXES)
    ):
        hint = LORA_DOCS_HINT
    else:
        return detail
    sep = " " if text.endswith((".", "!", "?", ";")) else ". "
    return f"{text}{sep}{hint}"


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
        self._lock = self._destroy_lock
        self._active_native_calls: int = 0
        self._last_resident_vram_bytes: int = 0
        self._retire_when_idle: bool = False
        self._destroying: bool = False
        self._sys = sys
        if self.xfm is not None:
            _w.register_live_handle(self)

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

    def _begin_native_call_locked(self, *, allow_during_shutdown: bool = False) -> None:
        if not allow_during_shutdown and (
            getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False)
        ):
            raise RuntimeError("QFEngineHandle: native handle is retiring or closed")
        self._active_native_calls = int(getattr(self, "_active_native_calls", 0)) + 1

    def _end_native_call_locked(self) -> bool:
        self._active_native_calls = max(0, int(getattr(self, "_active_native_calls", 1)) - 1)
        if (
            self._active_native_calls == 0
            and getattr(self, "_retire_when_idle", False)
            and not getattr(self, "_destroying", False)
            and not self.reference_audio_pending()
        ):
            return self._enqueue_raw_c_retirement_locked()
        return False

    @contextlib.contextmanager
    def _native_call_guard(self, target: Any = None, *, allow_during_shutdown: bool = False):
        owner = self if target is None else target
        enqueued = False
        lock = getattr(owner, "_destroy_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            owner._begin_native_call_locked(allow_during_shutdown=allow_during_shutdown)
        try:
            yield
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = owner._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if (
                not allow_during_shutdown
                and getattr(owner, "_retire_when_idle", False)
                and not getattr(owner, "_destroying", False)
            ):
                owner.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def _enqueue_raw_c_retirement_locked(self) -> bool:
        if getattr(self, "_destroying", False):
            return False
        sess = getattr(self, "current_session", None)
        xfm = getattr(self, "xfm", None)
        if sess is None and xfm is None:
            return False
        self._destroying = True
        try:
            self.current_session = None
            self.step_count = 0
            self._begin_keep = None
            self.xfm = None
            lib = getattr(self, "lib", None)
            if sess is not None:
                _w._enqueue_deferred_raw_c_destroy(lib, "qf_xfm_session_end", sess)
            if xfm is not None:
                _w._enqueue_deferred_raw_c_destroy(lib, "qf_xfm_destroy", xfm)
            return True
        finally:
            self._destroying = False

    def destroy_nonblocking(self) -> None:
        """CWE-416-safe Dekker non-blocking retirement (zero _LIVE_HANDLES_LOCK acquisition or sync C destroy)."""
        if getattr(self, "_destroying", False) or self.reference_audio_pending():
            return
        if getattr(self, "xfm", None) is None and getattr(self, "current_session", None) is None:
            return
        # Dekker store-before-trylock: publish retirement intent BEFORE acquire(blocking=False)
        self._retire_when_idle = True
        lock = getattr(self, "_destroy_lock", None)
        acquired = lock.acquire(blocking=False) if lock is not None else True
        if not acquired:
            return
        try:
            if getattr(self, "_destroying", False) or int(getattr(self, "_active_native_calls", 0)) > 0:
                return
            if self.reference_audio_pending():
                self._retire_when_idle = False
                return
            if getattr(self, "xfm", None) is None and getattr(self, "current_session", None) is None:
                self._retire_when_idle = False
                return
            self._enqueue_raw_c_retirement_locked()
        finally:
            if acquired and lock is not None:
                lock.release()

    def __del__(self) -> None:
        try:
            sys_mod = getattr(self, "_sys", None) or globals().get("sys")
            if sys_mod is None or sys_mod.is_finalizing():
                return
            self.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass

    def _require_live(self, op: str) -> ctypes.c_void_p | int:
        if self.xfm is None:
            raise RuntimeError(f"QFEngineHandle.{op}: no live native transformer handle")
        return self.xfm

    def _require_session(self, op: str) -> ctypes.c_void_p:
        if self.current_session is None:
            raise RuntimeError(f"QFEngineHandle.{op}: no active native session")
        return self.current_session

    def set_api_key(self, api_key: str) -> None:
        """Hot-switch the active API key in place via ``qf_auth_set_api_key``."""
        if not isinstance(api_key, str) or not api_key:
            raise InvalidArgError("api_key must be a non-empty string")
        with self._native_call_guard():
            xfm = self._require_live("set_api_key")
            st = self.lib.qf_auth_set_api_key(xfm, api_key.encode("utf-8"))
            raise_for_status(st, context="qf_auth_set_api_key", detail=last_err(self.lib))
            _w.clear_auth_sync_cache(self.lib)

    def set_loras(self, loras: Sequence[Any] | None) -> None:
        """Hot-swap the active LoRA stack via ``qf_xfm_set_loras`` (``[]`` clears)."""
        payload = _normalize_lora_payload(loras)
        scoped = [item["scope"] for item in payload if "scope" in item and item["scope"] != "auto"]
        if scoped:
            eff_ver = resolve_effective_engine_version(self.lib)
            v027_scopes = [sc for sc in scoped if sc in _w.V027_LORA_SCOPES]
            if v027_scopes:
                if eff_ver is None or eff_ver < _w.MIN_ENGINE_VERSION_FOR_V027_FEATURES:
                    ver_desc = describe_engine_version(self.lib, eff_ver)
                    min_str = ".".join(str(x) for x in _w.MIN_ENGINE_VERSION_FOR_V027_FEATURES)
                    raise UnsupportedError(
                        f"QuantFunc native engine {ver_desc} does not support LoRA scope "
                        f"{v027_scopes!r} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                    )
                if self._model_arch and self._model_arch not in ("auto", "minimax_h3"):
                    raise InvalidArgError(
                        f"LoRA scope {v027_scopes!r} is only supported on model_arch='minimax_h3', "
                        f"got {self._model_arch!r}"
                    )
            if eff_ver is None or eff_ver < _w.MIN_ENGINE_VERSION_FOR_COND_SELECT:
                ver_desc = describe_engine_version(self.lib, eff_ver)
                min_str = ".".join(str(x) for x in _w.MIN_ENGINE_VERSION_FOR_COND_SELECT)
                raise UnsupportedError(
                    f"QuantFunc native engine {ver_desc} does not support explicit LoRA scope "
                    f"{scoped!r} (requires >= {min_str}); run `quantfunc update` (or `quantfunc update-engine`)."
                )
        serialized = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        with self._native_call_guard():
            xfm = self._require_live("set_loras")
            st = self.lib.qf_xfm_set_loras(xfm, serialized.encode("utf-8"))
            if st != QF_OK:
                detail = last_err(self.lib)
                if payload:
                    detail = _append_lora_convert_hint(st, detail)
                raise_for_status(st, context="qf_xfm_set_loras", detail=detail)
            self.applied_lora_sig = serialized

    def unload_vram(self, bytes_requested: int = QF_UINT64_MAX) -> int:
        """Release up to ``bytes_requested`` bytes of engine VRAM via ``qf_xfm_unload_vram``."""
        req = _w._validate_unload_bytes_uint64(bytes_requested)
        parent = getattr(self, "_parent", None)
        owner = parent if parent is not None else self
        lock = getattr(owner, "_destroy_lock", None)
        enqueued = False
        freed_val = 0
        is_shutdown_sync = req == 0 and getattr(owner, "_destroying", False)
        with lock if lock is not None else contextlib.nullcontext():
            ptr = getattr(owner, "xfm", None)
            if ptr is None:
                return 0
            if not is_shutdown_sync and (
                getattr(owner, "_destroying", False) or getattr(owner, "_retire_when_idle", False)
            ):
                return 0
            owner._begin_native_call_locked(allow_during_shutdown=is_shutdown_sync)
        try:
            freed = ctypes.c_uint64(0)
            st = self.lib.qf_xfm_unload_vram(ptr, req, ctypes.byref(freed))
            raise_for_status(st, context="qf_xfm_unload_vram", detail=last_err(self.lib))
            freed_val = int(freed.value)
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = owner._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(owner, "_retire_when_idle", False) and not getattr(owner, "_destroying", False):
                owner.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
        return freed_val

    def unload_sync(self) -> int:
        """Explicit synchronization fence via ``qf_xfm_unload_vram(0)`` releasing pending reference-audio borrows."""
        self._require_live("unload_sync")
        self.unload_vram(0)
        self.reference_audio_copy_completed()
        self._reference_audio_owner = None
        return QF_OK

    def resident_vram_bytes(self) -> int:
        """Query currently resident engine VRAM bytes via ``qf_xfm_resident_vram_bytes``."""
        parent = getattr(self, "_parent", None)
        owner = parent if parent is not None else self
        lock = getattr(owner, "_destroy_lock", None)
        enqueued = False
        res_val = 0
        with lock if lock is not None else contextlib.nullcontext():
            ptr = getattr(owner, "xfm", None)
            if ptr is None or getattr(owner, "_destroying", False) or getattr(owner, "_retire_when_idle", False):
                return 0
            owner._begin_native_call_locked()
        try:
            out = ctypes.c_uint64(0)
            st = self.lib.qf_xfm_resident_vram_bytes(ptr, ctypes.byref(out))
            raise_for_status(st, context="qf_xfm_resident_vram_bytes", detail=last_err(self.lib))
            res_val = int(out.value)
            owner._last_resident_vram_bytes = res_val
            if owner is not self:
                self._last_resident_vram_bytes = res_val
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = owner._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(owner, "_retire_when_idle", False) and not getattr(owner, "_destroying", False):
                owner.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
        return res_val

    def vram_need_bytes(self, latent_shape: Sequence[int]) -> int:
        """Query additional VRAM required for ``latent_shape`` via ``qf_xfm_vram_need_bytes``."""
        dims = [int(d) for d in latent_shape]
        if not dims or any(d <= 0 for d in dims):
            return 0
        parent = getattr(self, "_parent", None)
        owner = parent if parent is not None else self
        lock = getattr(owner, "_destroy_lock", None)
        enqueued = False
        res_val = 0
        with lock if lock is not None else contextlib.nullcontext():
            ptr = getattr(owner, "xfm", None)
            if ptr is None or getattr(owner, "_destroying", False) or getattr(owner, "_retire_when_idle", False):
                return 0
            owner._begin_native_call_locked()
        try:
            arr = (ctypes.c_int64 * len(dims))(*dims)
            out = ctypes.c_uint64(0)
            st = self.lib.qf_xfm_vram_need_bytes(ptr, arr, len(dims), ctypes.byref(out))
            raise_for_status(st, context="qf_xfm_vram_need_bytes", detail=last_err(self.lib))
            res_val = int(out.value)
        finally:
            with lock if lock is not None else contextlib.nullcontext():
                enqueued = owner._end_native_call_locked()
            if enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if getattr(owner, "_retire_when_idle", False) and not getattr(owner, "_destroying", False):
                owner.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
        return res_val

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
        if len(max_context_dims) != 3:
            raise InvalidArgError(f"max_context_dims must have length 3, got {len(max_context_dims)}")
        eff_arch = self._model_arch if self._model_arch else "auto"
        encoded_opts = _w.validate_session_options(options_dict, model_arch=eff_arch, _lib=self.lib)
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
        with self._native_call_guard():
            xfm = self._require_live("session_begin")
            session = ctypes.c_void_p()
            self._begin_keep = bpx
            st = self.lib.qf_xfm_session_begin(xfm, ctypes.byref(bpx), ctypes.byref(session))
            raise_for_status(st, context="qf_xfm_session_begin", detail=last_err(self.lib))
            self.current_session = session
            return session

    def step(self, params: QFStepParams) -> None:
        """Execute a single denoising step via ``qf_xfm_step``."""
        with self._native_call_guard():
            sess = self._require_session("step")
            if not params.struct_size:
                params.struct_size = ctypes.sizeof(QFStepParams)
            st = self.lib.qf_xfm_step(sess, ctypes.byref(params))
            raise_for_status(st, context="qf_xfm_step", detail=last_err(self.lib))
            self.step_count += 1

    def step_av(self, params: QFStepAvParams) -> None:
        """Execute a joint audio-video denoising step via ``qf_xfm_step_av``."""
        with self._native_call_guard():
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
        with self._native_call_guard():
            sess = self._require_session("step_refs")
            if not params.struct_size:
                params.struct_size = ctypes.sizeof(QFStepRefsParams)
            if not params.base.struct_size:
                params.base.struct_size = ctypes.sizeof(QFStepParams)
            st = self.lib.qf_xfm_step_refs(sess, ctypes.byref(params))
            raise_for_status(st, context="qf_xfm_step_refs", detail=last_err(self.lib))
            self.step_count += 1

    def step_vsr(self, params: QFStepVsrParams) -> None:
        """Execute a Track 4 VSR denoising step via ``qf_xfm_step_vsr`` (#76)."""
        with self._native_call_guard():
            sess = self._require_session("step_vsr")
            bind_optional_vsr(self.lib)
            if not has_native_vsr_api(self.lib):
                raise UnsupportedError("Loaded QuantFunc engine does not expose VSR C-API (#75..#82)")
            if not params.struct_size:
                params.struct_size = ctypes.sizeof(QFStepVsrParams)
            if not params.base.struct_size:
                params.base.struct_size = ctypes.sizeof(QFStepParams)
            st = self.lib.qf_xfm_step_vsr(sess, ctypes.byref(params))
            raise_for_status(st, context="qf_xfm_step_vsr", detail=last_err(self.lib))
            self.step_count += 1

    def set_sharp_branches(
        self,
        sharp_path: str | os.PathLike[str] | None,
        curve_path: str | os.PathLike[str] | None,
        strength: float,
    ) -> None:
        """Configure or clear Open-H3-Regenerate sharp branches on this transformer (#72)."""
        fn = getattr(self.lib, "qf_xfm_set_sharp_branches", None)
        if not callable(fn):
            raise UnsupportedError("Loaded QuantFunc engine lacks qf_xfm_set_sharp_branches (#72)")
        s_bytes = _w._enc(sharp_path) if sharp_path is not None else None
        c_bytes = _w._enc(curve_path) if curve_path is not None else None
        with self._native_call_guard():
            xfm = self._require_live("set_sharp_branches")
            st = fn(xfm, s_bytes, c_bytes, ctypes.c_float(float(strength)))
            raise_for_status(st, context="qf_xfm_set_sharp_branches", detail=last_err(self.lib))

    def set_step_roi(self, roi: QFStepRoi | None) -> None:
        """Configure or clear step RoI tile crop for Open-H3-Regenerate (#73)."""
        fn = getattr(self.lib, "qf_xfm_set_step_roi", None)
        if not callable(fn):
            raise UnsupportedError("Loaded QuantFunc engine lacks qf_xfm_set_step_roi (#73)")
        if roi is not None and not roi.struct_size:
            roi.struct_size = ctypes.sizeof(QFStepRoi)
        with self._native_call_guard():
            xfm = self._require_live("set_step_roi")
            st = fn(xfm, ctypes.byref(roi) if roi is not None else None)
            raise_for_status(st, context="qf_xfm_set_step_roi", detail=last_err(self.lib))

    def session_end(self) -> None:
        """Close the active session strictly; raises on native failure and retains session handle."""
        in_shutdown = bool(getattr(self, "_destroying", False))
        lock = getattr(self, "_destroy_lock", None)
        with self._native_call_guard(allow_during_shutdown=in_shutdown):
            with lock if lock is not None else contextlib.nullcontext():
                sess = self.current_session
                if sess is None:
                    return
                # Atomically detach session pointer under lock so concurrent callers cannot double-free sess.
                self.current_session = None
            try:
                st = self.lib.qf_xfm_session_end(sess)
                raise_for_status(st, context="qf_xfm_session_end", detail=last_err(self.lib))
            except BaseException:
                with lock if lock is not None else contextlib.nullcontext():
                    if self.current_session is None and not getattr(self, "_destroying", False):
                        self.current_session = sess
                raise
            self._reference_audio_owner = None
            self.reference_audio_copy_completed()

    def end_session_if_open(self) -> tuple[bool, bool]:
        """Close any open session cleanly; returns ``(was_open, succeeded)``."""
        in_shutdown = bool(getattr(self, "_destroying", False))
        lock = getattr(self, "_destroy_lock", None)
        with self._native_call_guard(allow_during_shutdown=in_shutdown):
            with lock if lock is not None else contextlib.nullcontext():
                sess = getattr(self, "current_session", None)
                if sess is None:
                    return (False, True)
                self.current_session = None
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
                self._reference_audio_owner = None
                self.reference_audio_copy_completed()
            else:
                with lock if lock is not None else contextlib.nullcontext():
                    if getattr(self, "current_session", None) is None and not getattr(self, "_destroying", False):
                        self.current_session = sess
            return (True, ok)

    def retain_reference_audio(self, owner: Any) -> None:
        """Pin a borrowed reference-audio owner until native async copy completion is proven."""
        if self.reference_audio_pending():
            raise RuntimeError("quantfunc: prior reference-audio begin has no proven copy completion")
        self._reference_audio_owner = owner
        self._reference_audio_pending = owner is not None
        if owner is not None:
            with _w._LIVE_HANDLES_LOCK:
                _w._REFERENCE_AUDIO_PENDING_OWNERS.add(self)

    def reference_audio_pending(self) -> bool:
        return bool(getattr(self, "_reference_audio_pending", False))

    def reference_audio_copy_completed(self) -> None:
        self._reference_audio_pending = False
        if not getattr(self, "_destroying", False):
            _w._queue_or_flush_discards(((self, False, True),))
            if getattr(self, "_retire_when_idle", False) and int(getattr(self, "_active_native_calls", 0)) == 0:
                self.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)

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
        _w._enter_destroy_scope()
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
                if int(getattr(self, "_active_native_calls", 0)) > 0:
                    self._retire_when_idle = True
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
            pending_flush = _w._exit_destroy_scope()
            if destroyed:
                try:
                    still_pending = bool(self.reference_audio_pending())
                except Exception:  # noqa: BLE001
                    still_pending = True
                pending_flush.append((self, True, not still_pending))
            if pending_flush:
                _w._queue_or_flush_discards(pending_flush)
            _w._drain_deferred_raw_c_destroys(suppress_errors=True)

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

    def fork_rank_view(self, rank: int, *, device_id: int | None = None) -> RankPinnedEngineHandle:
        """Return a thread-local rank-pinned handle view sharing ``xfm`` without owning its destruction."""
        self._require_live("fork_rank_view")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ValueError(f"rank must be a non-negative integer, got {rank!r}")
        eff_dev_id = self.device_id if device_id is None else _w._validate_nonneg_int32(device_id, field="device_id")
        return RankPinnedEngineHandle(self, rank=rank, device_id=eff_dev_id)


class RankPinnedEngineHandle(QFEngineHandle):
    """Lightweight rank-local handle proxy sharing a read-only ``qf_xfm_t`` without destroying it."""

    def __init__(self, parent: QFEngineHandle, *, rank: int, device_id: int) -> None:
        self._parent: QFEngineHandle | None = parent
        self.rank: int = int(rank)
        self.lib = parent.lib
        self.xfm = parent.xfm
        self.device_id = int(device_id)
        self.capacity_bytes = parent.capacity_bytes
        self.host_weight_bytes = parent.host_weight_bytes
        self._model_arch = parent._model_arch
        self.current_session = None
        self.step_count = 0
        self.applied_lora_sig = parent.applied_lora_sig
        self._begin_keep = None
        self._reference_audio_owner = None
        self._reference_audio_pending = False
        self._destroy_lock = threading.RLock()
        self._lock = self._destroy_lock
        self._active_native_calls = 0
        self._retire_when_idle = False
        self._destroying = False
        self._sys = sys

    def _require_live(self, op: str) -> ctypes.c_void_p | int:
        parent = getattr(self, "_parent", None)
        if getattr(self, "_destroying", False) or parent is None or getattr(parent, "xfm", None) is None:
            raise RuntimeError(f"RankPinnedEngineHandle.{op}: parent native transformer handle is closed")
        self.xfm = parent.xfm
        return self.xfm

    @contextlib.contextmanager
    def _native_call_guard(self, target: Any = None, *, allow_during_shutdown: bool = False):
        owner = self if target is None else target
        parent = getattr(self, "_parent", None) if owner is self else None
        parent_enqueued = False
        child_enqueued = False
        parent_lock = getattr(parent, "_destroy_lock", None) if parent is not None else None
        child_lock = getattr(owner, "_destroy_lock", None)
        # Short-critical-section Dekker refcount: NEVER hold parent._destroy_lock or self._destroy_lock
        # across yield / C++ GPU kernels so concurrent Multi-GPU rank-pinned views run 100% in parallel!
        parent_acquired_ref = False
        if parent is not None:
            with parent_lock if parent_lock is not None else contextlib.nullcontext():
                parent._begin_native_call_locked(allow_during_shutdown=allow_during_shutdown)
                parent_acquired_ref = True
        try:
            with child_lock if child_lock is not None else contextlib.nullcontext():
                owner._begin_native_call_locked(allow_during_shutdown=allow_during_shutdown)
            try:
                yield
            finally:
                with child_lock if child_lock is not None else contextlib.nullcontext():
                    child_enqueued = owner._end_native_call_locked()
        finally:
            if parent is not None and parent_acquired_ref:
                with parent_lock if parent_lock is not None else contextlib.nullcontext():
                    parent_enqueued = parent._end_native_call_locked()
            if child_enqueued or parent_enqueued:
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if (
                not allow_during_shutdown
                and getattr(owner, "_retire_when_idle", False)
                and not getattr(owner, "_destroying", False)
            ):
                owner.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)
            if (
                parent is not None
                and not allow_during_shutdown
                and getattr(parent, "_retire_when_idle", False)
                and not getattr(parent, "_destroying", False)
            ):
                parent.destroy_nonblocking()
                _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    def _enqueue_raw_c_retirement_locked(self) -> bool:
        """RankPinnedEngineHandle does NOT own xfm: enqueue qf_xfm_session_end ONLY."""
        if getattr(self, "_destroying", False):
            return False
        sess = getattr(self, "current_session", None)
        self._destroying = True
        try:
            self.current_session = None
            self.step_count = 0
            self._begin_keep = None
            self._parent = None
            self.xfm = None
            if sess is not None:
                _w._enqueue_deferred_raw_c_destroy(getattr(self, "lib", None), "qf_xfm_session_end", sess)
                return True
            return False
        finally:
            self._destroying = False

    def _destroy_unlocked(self) -> None:
        try:
            self.end_session_if_open()
        finally:
            self._parent = None
            self.xfm = None

    def __del__(self) -> None:
        try:
            sys_mod = getattr(self, "_sys", None) or globals().get("sys")
            if sys_mod is None or sys_mod.is_finalizing():
                return
            self.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass

