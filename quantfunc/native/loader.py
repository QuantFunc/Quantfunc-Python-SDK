"""Dynamic library loader, C-API binder (25 required core + optional VAE/callback/enhance extensions), Linux dlinfo CUDA guard, and Windows DLL directory registration."""

from __future__ import annotations

import atexit
import ctypes
import glob
import hashlib
import inspect
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import warnings
from collections.abc import Callable, Sequence
from typing import Any

from . import installer
from .capi import (
    _CAPI_SIGNATURES,
    _OPTIONAL_AUDIO_VAE_CAPI_SIGNATURES,
    _OPTIONAL_AUDIO_VAE_EX_CAPI_SIGNATURES,
    _OPTIONAL_CLIP_CAPI_SIGNATURES,
    _OPTIONAL_COMMERCIAL_TRUST_CAPI_SIGNATURES,
    _OPTIONAL_ENHANCE_CAPI_SIGNATURES,
    _OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES,
    _OPTIONAL_INTROSPECTION_CAPI_SIGNATURES,
    _OPTIONAL_OPENH3_REGEN_CAPI_SIGNATURES,
    _OPTIONAL_OPENH3_REGEN_VSR_POST_CAPI_SIGNATURES,
    _OPTIONAL_PSSR_CAPI_SIGNATURES,
    _OPTIONAL_UPSCALER_CAPI_SIGNATURES,
    _OPTIONAL_VAE_CAPI_SIGNATURES,
    _OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES,
    _OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES,
    _OPTIONAL_VSR_CAPI_SIGNATURES,
    QF_ABI_VERSION,
    QF_CANCEL_CB_TYPE,
    QF_OK,
    QF_SDK_EXPECTED_ENGINE_VERSION,
    QFDeviceCaps,
    QFHardwareIdsInfo,
)
from . import dll_hygiene as _dll_hygiene
from .errors import EngineNotInstallable, console_safe, raise_for_status
from .installer import (
    _BIN_SUBDIR,
    _ENGINE_KERNEL_RE,
    _ENV_KERNEL_PLUGIN_DIR,
    _IS_WINDOWS,
    _engine_load_failed,
    _engine_load_ok,
    _engine_local_choice,
    _engine_platform,
    _select_kernel_plugin,
    _torch_cuda_major,
    assert_toolchain_compatible,
    elf_needed,
    install_engine,
    resolve_so_path,
)
from .installer import has_ready_so as has_ready_so

EXPECTED_ENGINE_VERSION: str = QF_SDK_EXPECTED_ENGINE_VERSION

_LIB: Any = None
_LIB_PATH: str | None = None
_LIB_LOCK = threading.Lock()
_LOG_LEVEL: int | None = None
_LOG_STDERR: int | None = None
_DLL_DIR_HANDLES: list[Any] = []
_CACHED_DEVICE_ID: str | None = None
_DEVICE_ID_LOGGED: bool = False
_LOGGER = logging.getLogger("quantfunc")
_DEVICE_ID_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

_ENV_LOG_LEVEL = "QF_LOG_LEVEL"
_DEFAULT_LOG_LEVEL = 3
_RTLD_DI_LINKMAP = 2
_CUDA_LIB_RE = re.compile(
    r"lib(?:cudart|cublas|cublasLt|cusolver|cusolverMg|cusparse|cufft|cufftw|curand|nvrtc|nvJitLink|cudnn\w*)\.so\.\d+"
)
_STRICT_ENGINE_SEMVER_RE = re.compile(
    r"^v?(\d+)\.(\d+)\.(\d+)(?:\+[A-Za-z0-9._-]+)?$",
    re.ASCII,
)
_LEGACY_PC_PLACEHOLDER_SUFFIX = "-pc"


class _LinkMap(ctypes.Structure):
    _fields_ = [("l_addr", ctypes.c_void_p), ("l_name", ctypes.c_char_p)]


def library_identity(lib: Any) -> tuple[str, Any]:
    """Return process-unique identity of a loaded library image (not just its filename)."""
    handle = getattr(lib, "_handle", None)
    return ("dso", int(handle)) if handle is not None else ("library", lib)


def loaded_so_path() -> str | None:
    """Return the loaded native host library path, or ``None`` before ``load_lib``."""
    return _LIB_PATH


def set_log_level(level: int) -> None:
    """Set process-wide engine log verbosity without triggering dynamic library loading."""
    global _LOG_LEVEL
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValueError(f"log level must be an integer, got {level!r}")
    _LOG_LEVEL = int(level)
    if _LIB is not None:
        _LIB.qf_set_log_level(_LOG_LEVEL)


def get_log_level() -> int:
    """Return active engine log level without triggering library loading."""
    if _LIB is not None:
        return int(_LIB.qf_get_log_level())
    if _LOG_LEVEL is not None:
        return int(_LOG_LEVEL)
    env_val = os.environ.get(_ENV_LOG_LEVEL, "").strip()
    if env_val:
        try:
            return int(env_val)
        except ValueError:
            pass
    return _DEFAULT_LOG_LEVEL


def set_log_stderr(level: int) -> None:
    """Configure stderr log mirroring without triggering library loading."""
    global _LOG_STDERR
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValueError(f"stderr log level must be an integer, got {level!r}")
    _LOG_STDERR = int(level)
    if _LIB is not None:
        _LIB.qf_set_log_stderr(_LOG_STDERR)


def last_err(lib: Any) -> str:
    """Return the engine's last error string, sanitized for the active console."""
    fn = getattr(lib, "qf_last_error", None)
    if not callable(fn):
        return "(none)"
    try:
        raw = fn()
    except Exception:  # noqa: BLE001
        return "(none)"
    if isinstance(raw, bytes):
        return console_safe(raw.decode("utf-8", "replace")) if raw else "(none)"
    return console_safe(str(raw)) if raw else "(none)"


def last_error_detail(lib: Any) -> str:
    """Return formatted ``': <qf_last_error>'`` suffix when engine recorded a diagnostic."""
    err = last_err(lib)
    return f": {err}" if err and err != "(none)" else ""


_HOST_OOM_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_HOST_OOM_CB_LOCK = threading.Lock()
_HOST_OOM_CB_REF: Any = None
_HOST_OOM_CB_FN: Any = None
_HOST_OOM_CB_ATEXIT_REGISTERED: bool = False


def _host_oom_reclaim_trampoline(_user_data: Any) -> None:
    """Host OOM reclaim callback invoked by the engine outside allocator locks; never raises into C."""
    try:
        _sys = sys
        if _sys is None or _sys.is_finalizing():
            return
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except BaseException:  # noqa: BLE001
        pass


def _unregister_host_oom_reclaim_cb() -> None:
    """Unregister host OOM callback so C++ drains in-flight calls before dropping the trampoline ref."""
    global _HOST_OOM_CB_REF, _HOST_OOM_CB_FN
    with _HOST_OOM_CB_LOCK:
        fn = _HOST_OOM_CB_FN
        _HOST_OOM_CB_FN = None
        if fn is not None:
            try:
                fn(None, None)
            except BaseException:  # noqa: BLE001
                pass
        _HOST_OOM_CB_REF = None


def _register_host_oom_reclaim_cb(lib: Any) -> bool:
    """Optionally probe and register qf_set_host_oom_reclaim_cb (backward compatible with legacy 25-symbol 0.0.24 engines; part of the 57-symbol C-API)."""
    global _HOST_OOM_CB_REF, _HOST_OOM_CB_FN, _HOST_OOM_CB_ATEXIT_REGISTERED
    fn = getattr(lib, "qf_set_host_oom_reclaim_cb", None)
    if fn is None or not callable(fn):
        return False
    try:
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    except (AttributeError, TypeError):
        pass
    with _HOST_OOM_CB_LOCK:
        if _HOST_OOM_CB_REF is None:
            _HOST_OOM_CB_REF = _HOST_OOM_CB_TYPE(_host_oom_reclaim_trampoline)
        cb = _HOST_OOM_CB_REF
        try:
            st = fn(cb, None)
        except Exception:  # noqa: BLE001
            return False
        if st is not None and st != QF_OK:
            return False
        _HOST_OOM_CB_FN = fn
        if not _HOST_OOM_CB_ATEXIT_REGISTERED:
            atexit.register(_unregister_host_oom_reclaim_cb)
            _HOST_OOM_CB_ATEXIT_REGISTERED = True
        return True


def _bind_optional_vae(lib: Any) -> bool:
    """Non-intrusively probe and bind all 11 optional ``qf_vae_*`` symbols; sets ``lib._qf_has_vae_api``."""
    fns: list[tuple[Any, Any, Any]] = []
    for name, restype, argtypes in _OPTIONAL_VAE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_vae_api = False
            except (AttributeError, TypeError):
                pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        lib._qf_has_vae_api = True
    except (AttributeError, TypeError):
        pass
    return True


def has_native_vae_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or the process-wide loaded ``_LIB``) exposes all 11 ``qf_vae_*`` symbols."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_vae_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_VAE_CAPI_SIGNATURES)


def _bind_optional_vae_encode(lib: Any) -> bool:
    """Non-intrusively probe and bind all 4 optional ``qf_vae_encode*`` symbols; sets ``lib._qf_has_vae_encode_api``."""
    fns: list[tuple[Any, Any, Any]] = []
    for name, restype, argtypes in _OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_vae_encode_api = False
            except (AttributeError, TypeError):
                pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        lib._qf_has_vae_encode_api = True
    except (AttributeError, TypeError):
        pass
    return True


def has_native_vae_encode_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or the process-wide loaded ``_LIB``) exposes base VAE + all 4 ``qf_vae_encode*`` symbols."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    if not has_native_vae_api(target):
        return False
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES)


def bind_optional_enhance(lib: Any) -> bool:
    """Non-intrusively probe and bind all 4 optional ``qf_enhance_*`` symbols; sets ``lib._qf_has_enhance_api``.

    Legacy engines lacking any of the 4 symbols continue to load and operate normally
    with ``has_native_enhance_api(lib) == False``.
    """
    if lib is None:
        return False
    fns: list[tuple[Any, Any, Any]] = []
    for name, restype, argtypes in _OPTIONAL_ENHANCE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_enhance_api = False
            except (AttributeError, TypeError):
                pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        lib._qf_has_enhance_api = True
    except (AttributeError, TypeError):
        pass
    return True


def has_native_enhance_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or the process-wide loaded ``_LIB``) exposes all 4 ``qf_enhance_*`` symbols."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_ENHANCE_CAPI_SIGNATURES)


def _bind_optional_signature_group(
    lib: Any,
    signatures: tuple[tuple[str, Any, list[Any]], ...],
    attr_name: str,
) -> bool:
    """Non-intrusively probe and bind an optional C-API signature group without failing legacy engines."""
    if lib is None:
        return False
    cached = getattr(lib, attr_name, None)
    if isinstance(cached, bool):
        return cached
    fns: list[tuple[Any, Any, Any]] = []
    for name, restype, argtypes in signatures:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                setattr(lib, attr_name, False)
            except (AttributeError, TypeError):
                pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        setattr(lib, attr_name, True)
    except (AttributeError, TypeError):
        pass
    return True


def _has_optional_signature_group(
    lib: Any,
    signatures: tuple[tuple[str, Any, list[Any]], ...],
) -> bool:
    target = _LIB if lib is None else lib
    if target is None:
        return False
    return all(callable(getattr(target, name, None)) for name, _, _ in signatures)


def bind_optional_audio_vae(lib: Any) -> bool:
    return _bind_optional_signature_group(lib, _OPTIONAL_AUDIO_VAE_CAPI_SIGNATURES, "_qf_has_audio_vae_api")


def has_native_audio_vae_api(lib: Any = None) -> bool:
    return _has_optional_signature_group(lib, _OPTIONAL_AUDIO_VAE_CAPI_SIGNATURES)


def bind_optional_audio_vae_ex(lib: Any) -> bool:
    return _bind_optional_signature_group(lib, _OPTIONAL_AUDIO_VAE_EX_CAPI_SIGNATURES, "_qf_has_audio_vae_ex_api")


def has_native_audio_vae_ex_api(lib: Any = None) -> bool:
    return _has_optional_signature_group(lib, _OPTIONAL_AUDIO_VAE_EX_CAPI_SIGNATURES)


def bind_optional_upscaler(lib: Any) -> bool:
    return _bind_optional_signature_group(lib, _OPTIONAL_UPSCALER_CAPI_SIGNATURES, "_qf_has_upscaler_api")


def has_native_upscaler_api(lib: Any = None) -> bool:
    return _has_optional_signature_group(lib, _OPTIONAL_UPSCALER_CAPI_SIGNATURES)


def bind_optional_openh3_regen_vsr_post(lib: Any) -> bool:
    return _bind_optional_signature_group(
        lib,
        _OPTIONAL_OPENH3_REGEN_VSR_POST_CAPI_SIGNATURES,
        "_qf_has_openh3_regen_vsr_post_api",
    )


def has_native_openh3_regen_vsr_post_api(lib: Any = None) -> bool:
    return _has_optional_signature_group(lib, _OPTIONAL_OPENH3_REGEN_VSR_POST_CAPI_SIGNATURES)


def bind_optional_openh3_regen(lib: Any) -> bool:
    return _bind_optional_signature_group(
        lib,
        _OPTIONAL_OPENH3_REGEN_CAPI_SIGNATURES,
        "_qf_has_openh3_regen_api",
    )


def has_native_openh3_regen_api(lib: Any = None) -> bool:
    return _has_optional_signature_group(lib, _OPTIONAL_OPENH3_REGEN_CAPI_SIGNATURES)


def bind_optional_pssr(lib: Any) -> bool:
    return _bind_optional_signature_group(
        lib,
        _OPTIONAL_PSSR_CAPI_SIGNATURES,
        "_qf_has_pssr_api",
    )


def has_native_pssr_api(lib: Any = None) -> bool:
    return _has_optional_signature_group(lib, _OPTIONAL_PSSR_CAPI_SIGNATURES)


def bind_optional_vsr(lib: Any) -> bool:
    return _bind_optional_signature_group(lib, _OPTIONAL_VSR_CAPI_SIGNATURES, "_qf_has_vsr_api")


def has_native_vsr_api(lib: Any = None) -> bool:
    return _has_optional_signature_group(lib, _OPTIONAL_VSR_CAPI_SIGNATURES)


def bind_optional_flow_lock(lib: Any) -> bool:
    return _bind_optional_signature_group(lib, _OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES, "_qf_has_flow_lock_api")


def has_native_flow_lock_api(lib: Any = None) -> bool:
    return _has_optional_signature_group(lib, _OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES)


def bind_optional_commercial_trust(lib: Any) -> bool:
    return _bind_optional_signature_group(
        lib,
        _OPTIONAL_COMMERCIAL_TRUST_CAPI_SIGNATURES,
        "_qf_has_commercial_trust_api",
    )


def bind_optional_clip(lib: Any) -> bool:
    """Non-intrusively probe and bind all 9 optional ``qf_clip_*`` symbols (#86..#94)."""
    return _bind_optional_signature_group(
        lib,
        _OPTIONAL_CLIP_CAPI_SIGNATURES,
        "_qf_has_clip_api",
    )


def has_native_clip_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or loaded ``_LIB``) exposes all 9 ``qf_clip_*`` symbols."""
    return _has_optional_signature_group(lib, _OPTIONAL_CLIP_CAPI_SIGNATURES)


def bind_optional_introspection(lib: Any) -> bool:
    """Non-intrusively probe and bind v0.0.30 introspection symbols (#95..#96)."""
    return _bind_optional_signature_group(
        lib,
        _OPTIONAL_INTROSPECTION_CAPI_SIGNATURES,
        "_qf_has_introspection_api",
    )


def has_native_introspection_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or loaded ``_LIB``) exposes #95 and #96 introspection symbols."""
    return _has_optional_signature_group(lib, _OPTIONAL_INTROSPECTION_CAPI_SIGNATURES)


def bind_optional_vram_telemetry(lib: Any) -> bool:
    """Non-intrusively probe and bind v0.0.31 VRAM telemetry symbol (#97) independently of #95/#96."""
    return _bind_optional_signature_group(
        lib,
        _OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES,
        "_qf_has_vram_telemetry_api",
    )


def has_native_vram_telemetry_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or loaded ``_LIB``) exposes #97 VRAM telemetry symbol."""
    return _has_optional_signature_group(lib, _OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES)


def has_native_hardware_ids_api(lib: Any = None) -> bool:
    target = _LIB if lib is None else lib
    return target is not None and callable(getattr(target, "qf_query_hardware_ids", None))


def has_native_license_tier_api(lib: Any = None) -> bool:
    target = _LIB if lib is None else lib
    return target is not None and callable(getattr(target, "qf_get_license_tier_info", None))


_MIN_NATIVE_BF16_SM: int = 80
_MIN_NATIVE_BF16_MAJOR: int = 8


def _parse_device_index_and_type(device: Any, device_id: int | None) -> tuple[str, int]:
    if isinstance(device_id, int) and not isinstance(device_id, bool) and device_id >= 0:
        eff_idx = int(device_id)
    else:
        eff_idx = 0
    if device is None:
        return ("auto", eff_idx)
    if isinstance(device, int) and not isinstance(device, bool):
        return ("cuda", max(0, int(device)))
    if isinstance(device, str):
        raw = device.strip().lower()
        if raw == "cpu":
            return ("cpu", eff_idx)
        if raw.startswith("cuda"):
            if ":" in raw:
                tail = raw.split(":", 1)[1].strip()
                if tail.isdigit():
                    return ("cuda", int(tail))
            return ("cuda", eff_idx)
        return (raw, eff_idx)
    dev_type = str(getattr(device, "type", "cpu")).lower()
    dev_idx_attr = getattr(device, "index", None)
    if dev_idx_attr is not None and isinstance(dev_idx_attr, int) and not isinstance(dev_idx_attr, bool):
        eff_idx = max(0, int(dev_idx_attr))
    return (dev_type, eff_idx)


def device_supports_native_bf16(
    device: Any = None,
    *,
    lib: Any = None,
    device_id: int | None = None,
) -> bool:
    """Return True iff target device natively supports BF16 tensor compute (SM >= 80; False on SM75)."""
    dev_type, dev_idx = _parse_device_index_and_type(device, device_id)
    if lib is not None:
        for fn_name in ("qf_query_device_caps", "qf_device_query_caps"):
            qfn = getattr(lib, fn_name, None)
            if callable(qfn):
                caps = QFDeviceCaps()
                ctypes.memset(ctypes.byref(caps), 0, ctypes.sizeof(caps))
                caps.struct_size = ctypes.sizeof(QFDeviceCaps)
                try:
                    st = int(qfn(int(dev_idx), ctypes.byref(caps)))
                except Exception:  # noqa: BLE001
                    st = -1
                if st == QF_OK and int(caps.arch_code) > 0:
                    return int(caps.arch_code) >= _MIN_NATIVE_BF16_SM

    if dev_type == "cpu":
        return True

    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return True

    if torch.cuda.is_available():
        is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16):
            try:
                return bool(is_bf16(including_emulation=False))
            except TypeError:
                pass
        try:
            major, _ = torch.cuda.get_device_capability(dev_idx)
            return int(major) >= _MIN_NATIVE_BF16_MAJOR
        except Exception:  # noqa: BLE001
            return False
    return dev_type != "cuda"


def resolve_native_compute_dtype(
    lib: Any = None,
    *,
    device: Any = None,
    device_id: int | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
    torch_mod: Any = None,
) -> Any:
    """Return native engine compute dtype: ``float16`` for SM < 80, ``bfloat16`` otherwise."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    _, eff_id = _parse_device_index_and_type(device, device_id)
    if sm_probe is not None:
        probed = sm_probe(eff_id)
        if probed is not None:
            return torch_mod.float16 if int(probed) < _MIN_NATIVE_BF16_SM else torch_mod.bfloat16
    return torch_mod.bfloat16 if device_supports_native_bf16(device, lib=lib, device_id=eff_id) else torch_mod.float16


_CANCEL_CB_LOCK = threading.RLock()
_CANCEL_RETIRE_LOCK = threading.Lock()
_CANCEL_CB_REF: Any = None
_CANCEL_CB_FN: Any = None
_CANCEL_CB_LIB: Any = None
_CANCEL_CB_USER_DATA: Any = None
_CANCEL_CB_ATEXIT_REGISTERED: bool = False
_CANCEL_CB_ACTIVE_DEPTH: int = 0
_CANCEL_CB_RETIRED: list[Any] = []


def _callable_accepts_arg(cb: Any) -> bool:
    if isinstance(cb, ctypes._CFuncPtr):
        return bool(getattr(cb, "argtypes", None))
    try:
        sig = inspect.signature(cb)
    except (ValueError, TypeError):
        return False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


def _retire_cancel_refs_locked(ref: Any, user_data: Any) -> None:
    """Keep replaced/unregistered refs alive until all active callback frames unwind."""
    with _CANCEL_RETIRE_LOCK:
        if _CANCEL_CB_ACTIVE_DEPTH > 0:
            if ref is not None:
                _CANCEL_CB_RETIRED.append(ref)
            if user_data is not None:
                _CANCEL_CB_RETIRED.append(user_data)


def _make_cancel_trampoline(cb: Callable[..., Any]) -> Callable[[Any], int]:
    accepts_arg = _callable_accepts_arg(cb)

    def _cancel_trampoline(user_data: Any) -> int:
        global _CANCEL_CB_ACTIVE_DEPTH
        with _CANCEL_RETIRE_LOCK:
            _CANCEL_CB_ACTIVE_DEPTH += 1
        try:
            _sys = sys
            if _sys is None or _sys.is_finalizing():
                return 0
            res = cb(user_data) if accepts_arg else cb()
            if isinstance(res, bool):
                return 1 if res else 0
            if isinstance(res, int):
                return int(res)
            return 1 if res else 0
        except BaseException:  # noqa: BLE001
            return 0
        finally:
            to_drop: list[Any] | None = None
            with _CANCEL_RETIRE_LOCK:
                if _CANCEL_CB_ACTIVE_DEPTH > 0:
                    _CANCEL_CB_ACTIVE_DEPTH -= 1
                if _CANCEL_CB_ACTIVE_DEPTH == 0 and _CANCEL_CB_RETIRED:
                    to_drop = list(_CANCEL_CB_RETIRED)
                    _CANCEL_CB_RETIRED.clear()
            if to_drop:
                to_drop.clear()

    return _cancel_trampoline


def _drain_cancel_cb_locked() -> None:
    """Drain C++ in-flight cancel callbacks via fn(None, None) before dropping strong refs."""
    global _CANCEL_CB_REF, _CANCEL_CB_FN, _CANCEL_CB_LIB, _CANCEL_CB_USER_DATA
    fn = _CANCEL_CB_FN
    _CANCEL_CB_FN = None
    _CANCEL_CB_LIB = None
    if fn is not None:
        try:
            fn(None, None)
        except BaseException:  # noqa: BLE001
            pass
    prev_ref = _CANCEL_CB_REF
    prev_ud = _CANCEL_CB_USER_DATA
    _CANCEL_CB_REF = None
    _CANCEL_CB_USER_DATA = None
    _retire_cancel_refs_locked(prev_ref, prev_ud)


def _unregister_cancel_cb() -> None:
    """Unregister process cancel callback so C++ drains in-flight calls before dropping the trampoline ref."""
    with _CANCEL_CB_LOCK:
        _drain_cancel_cb_locked()


def _bind_optional_cb_symbol(lib: Any, symbol_name: str, flag_attr: str) -> bool:
    """Non-intrusively probe and bind an optional ``int (*)(void*, void*)`` callback setter."""
    if lib is None:
        return False
    fn = getattr(lib, symbol_name, None)
    if fn is None or not callable(fn):
        try:
            setattr(lib, flag_attr, False)
        except (AttributeError, TypeError):
            pass
        return False
    try:
        fn.restype = ctypes.c_int
        # c_void_p accepts both CFUNCTYPE callbacks and None (NULL) on real CDLLs;
        # CFUNCTYPE.from_param rejects None during unregister drain.
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    except (AttributeError, TypeError):
        pass
    try:
        setattr(lib, flag_attr, True)
    except (AttributeError, TypeError):
        pass
    return True


def _has_optional_symbol(lib: Any, symbol_name: str) -> bool:
    target = _LIB if lib is None else lib
    return target is not None and callable(getattr(target, symbol_name, None))


def bind_optional_cancel_cb(lib: Any) -> bool:
    """Non-intrusively probe and bind optional 38th symbol ``qf_set_cancel_cb`` (25/37-sym engines stay valid)."""
    return _bind_optional_cb_symbol(lib, "qf_set_cancel_cb", "_qf_has_cancel_cb_api")


def has_cancel_callback_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or the process-wide loaded ``_LIB``) exposes ``qf_set_cancel_cb``."""
    return _has_optional_symbol(lib, "qf_set_cancel_cb")


def set_cancel_callback(
    lib: Any,
    cb: Callable[..., Any] | None,
    user_data: Any = None,
) -> bool:
    """Register or unregister (``cb=None``) an optional cancel callback on ``lib``.

    Returns ``False`` gracefully on 25/37-symbol legacy engines lacking ``qf_set_cancel_cb``.
    """
    global _CANCEL_CB_REF, _CANCEL_CB_FN, _CANCEL_CB_LIB, _CANCEL_CB_USER_DATA, _CANCEL_CB_ATEXIT_REGISTERED
    if cb is not None and not callable(cb):
        raise TypeError(f"cancel callback must be callable or None, got {type(cb).__name__}")
    if cb is not None and user_data is not None:
        ctypes.c_void_p.from_param(user_data)
    target = _LIB if lib is None else lib
    if not bind_optional_cancel_cb(target):
        return False
    fn = target.qf_set_cancel_cb

    if cb is None:
        with _CANCEL_CB_LOCK:
            prev_fn = _CANCEL_CB_FN
            prev_lib = _CANCEL_CB_LIB
            prev_ref = _CANCEL_CB_REF
            prev_ud = _CANCEL_CB_USER_DATA
            try:
                st = fn(None, None)
            except Exception:  # noqa: BLE001
                return False
            if st is not None and st != QF_OK:
                return False
            if prev_fn is fn or prev_lib is target:
                _CANCEL_CB_FN = None
                _CANCEL_CB_LIB = None
                _CANCEL_CB_REF = None
                _CANCEL_CB_USER_DATA = None
                _retire_cancel_refs_locked(prev_ref, prev_ud)
            return True

    cb_ref = QF_CANCEL_CB_TYPE(_make_cancel_trampoline(cb))
    with _CANCEL_CB_LOCK:
        prev_ref = _CANCEL_CB_REF
        prev_ud = _CANCEL_CB_USER_DATA
        prev_fn = _CANCEL_CB_FN
        prev_lib = _CANCEL_CB_LIB
        if prev_fn is not None and prev_fn is not fn and prev_lib is not target:
            _drain_cancel_cb_locked()
            prev_ref = None
            prev_ud = None
            prev_fn = None
            prev_lib = None
        _CANCEL_CB_REF = cb_ref
        _CANCEL_CB_USER_DATA = user_data
        try:
            st = fn(cb_ref, user_data)
        except Exception:  # noqa: BLE001
            _CANCEL_CB_REF = prev_ref
            _CANCEL_CB_USER_DATA = prev_ud
            _CANCEL_CB_FN = prev_fn
            _CANCEL_CB_LIB = prev_lib
            return False
        if st is not None and st != QF_OK:
            _CANCEL_CB_REF = prev_ref
            _CANCEL_CB_USER_DATA = prev_ud
            _CANCEL_CB_FN = prev_fn
            _CANCEL_CB_LIB = prev_lib
            return False
        _CANCEL_CB_FN = fn
        _CANCEL_CB_LIB = target
        _retire_cancel_refs_locked(prev_ref, prev_ud)
        if not _CANCEL_CB_ATEXIT_REGISTERED:
            atexit.register(_unregister_cancel_cb)
            _CANCEL_CB_ATEXIT_REGISTERED = True
        return True


QF_LOAD_PROGRESS_CB_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_void_p,
)
_LOAD_PROGRESS_CB_LOCK = threading.RLock()
_LOAD_PROGRESS_RETIRE_LOCK = threading.Lock()
_LOAD_PROGRESS_CB_REF: Any = None
_LOAD_PROGRESS_CB_FN: Any = None
_LOAD_PROGRESS_CB_LIB: Any = None
_LOAD_PROGRESS_CB_USER_DATA: Any = None
_LOAD_PROGRESS_CB_ATEXIT_REGISTERED: bool = False
_LOAD_PROGRESS_CB_ACTIVE_DEPTH: int = 0
_LOAD_PROGRESS_CB_RETIRED: list[Any] = []


def _load_progress_cb_kind(cb: Any) -> tuple[bool, int]:
    """Return ``(is_cfunc, positional_arity)`` for a load-progress callback."""
    if isinstance(cb, ctypes._CFuncPtr):
        argtypes = getattr(cb, "argtypes", None)
        return (True, len(argtypes) if argtypes else 4)
    try:
        sig = inspect.signature(cb)
    except (ValueError, TypeError):
        return (False, 3)
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return (False, 4)
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return (False, positional)


def _retire_load_progress_refs_locked(ref: Any, user_data: Any) -> None:
    """Keep replaced/unregistered progress callback refs alive until active frames unwind."""
    with _LOAD_PROGRESS_RETIRE_LOCK:
        if _LOAD_PROGRESS_CB_ACTIVE_DEPTH > 0:
            if ref is not None:
                _LOAD_PROGRESS_CB_RETIRED.append(ref)
            if user_data is not None:
                _LOAD_PROGRESS_CB_RETIRED.append(user_data)


def _make_load_progress_trampoline(cb: Callable[..., Any]) -> Callable[[int, int, Any, Any], None]:
    is_cfunc, arity = _load_progress_cb_kind(cb)

    def _load_progress_trampoline(current: int, total: int, stage: Any, user_data: Any) -> None:
        global _LOAD_PROGRESS_CB_ACTIVE_DEPTH
        with _LOAD_PROGRESS_RETIRE_LOCK:
            _LOAD_PROGRESS_CB_ACTIVE_DEPTH += 1
        try:
            _sys = sys
            if _sys is None or _sys.is_finalizing():
                return
            cur_i = int(current)
            tot_i = int(total)
            if is_cfunc:
                stage_arg: Any = stage.encode("utf-8") if isinstance(stage, str) else stage
            elif stage is None:
                stage_arg = ""
            elif isinstance(stage, bytes | bytearray):
                stage_arg = stage.decode("utf-8", "replace")
            else:
                stage_arg = str(stage)
            if arity == 2:
                cb(cur_i, tot_i)
            elif arity == 3:
                cb(cur_i, tot_i, stage_arg)
            else:
                cb(cur_i, tot_i, stage_arg, user_data)
        except BaseException:  # noqa: BLE001
            return
        finally:
            to_drop: list[Any] | None = None
            with _LOAD_PROGRESS_RETIRE_LOCK:
                if _LOAD_PROGRESS_CB_ACTIVE_DEPTH > 0:
                    _LOAD_PROGRESS_CB_ACTIVE_DEPTH -= 1
                if _LOAD_PROGRESS_CB_ACTIVE_DEPTH == 0 and _LOAD_PROGRESS_CB_RETIRED:
                    to_drop = list(_LOAD_PROGRESS_CB_RETIRED)
                    _LOAD_PROGRESS_CB_RETIRED.clear()
            if to_drop:
                to_drop.clear()

    return _load_progress_trampoline


def _drain_load_progress_cb_locked() -> None:
    """Drain native in-flight load-progress callbacks via fn(None, None) before dropping strong refs."""
    global _LOAD_PROGRESS_CB_REF, _LOAD_PROGRESS_CB_FN, _LOAD_PROGRESS_CB_LIB, _LOAD_PROGRESS_CB_USER_DATA
    fn = _LOAD_PROGRESS_CB_FN
    _LOAD_PROGRESS_CB_FN = None
    _LOAD_PROGRESS_CB_LIB = None
    if fn is not None:
        try:
            fn(None, None)
        except BaseException:  # noqa: BLE001
            pass
    prev_ref = _LOAD_PROGRESS_CB_REF
    prev_ud = _LOAD_PROGRESS_CB_USER_DATA
    _LOAD_PROGRESS_CB_REF = None
    _LOAD_PROGRESS_CB_USER_DATA = None
    _retire_load_progress_refs_locked(prev_ref, prev_ud)


def _unregister_load_progress_cb() -> None:
    """Unregister process load-progress callback so the engine drains in-flight calls before ref drop."""
    with _LOAD_PROGRESS_CB_LOCK:
        _drain_load_progress_cb_locked()


def bind_optional_load_progress_cb(lib: Any) -> bool:
    """Non-intrusively probe and bind optional 53rd symbol ``qf_set_load_progress_cb``.

    Legacy 25/26/37/38/52-symbol native libraries without this symbol remain valid and return ``False``.
    """
    return _bind_optional_cb_symbol(lib, "qf_set_load_progress_cb", "_qf_has_load_progress_cb_api")


def has_load_progress_callback_api(lib: Any = None) -> bool:
    """Return True iff ``lib`` (or the process-wide loaded ``_LIB``) exposes ``qf_set_load_progress_cb``."""
    return _has_optional_symbol(lib, "qf_set_load_progress_cb")


def set_load_progress_callback(
    lib: Any,
    cb: Callable[..., Any] | None,
    user_data: Any = None,
) -> bool:
    """Register or unregister (``cb=None``) an optional weight-loading progress callback on ``lib``.

    Returns ``False`` gracefully on older native libraries lacking ``qf_set_load_progress_cb``.
    """
    global _LOAD_PROGRESS_CB_REF, _LOAD_PROGRESS_CB_FN, _LOAD_PROGRESS_CB_LIB
    global _LOAD_PROGRESS_CB_USER_DATA, _LOAD_PROGRESS_CB_ATEXIT_REGISTERED
    if cb is not None and not callable(cb):
        raise TypeError(f"load progress callback must be callable or None, got {type(cb).__name__}")
    if cb is not None and user_data is not None:
        ctypes.c_void_p.from_param(user_data)
    target = _LIB if lib is None else lib
    if not bind_optional_load_progress_cb(target):
        return False
    fn = target.qf_set_load_progress_cb

    if cb is None:
        with _LOAD_PROGRESS_CB_LOCK:
            prev_fn = _LOAD_PROGRESS_CB_FN
            prev_lib = _LOAD_PROGRESS_CB_LIB
            prev_ref = _LOAD_PROGRESS_CB_REF
            prev_ud = _LOAD_PROGRESS_CB_USER_DATA
            try:
                st = fn(None, None)
            except Exception:  # noqa: BLE001
                return False
            if st is not None and st != QF_OK:
                return False
            if prev_fn is fn or prev_lib is target:
                _LOAD_PROGRESS_CB_FN = None
                _LOAD_PROGRESS_CB_LIB = None
                _LOAD_PROGRESS_CB_REF = None
                _LOAD_PROGRESS_CB_USER_DATA = None
                _retire_load_progress_refs_locked(prev_ref, prev_ud)
            return True

    cb_ref = QF_LOAD_PROGRESS_CB_TYPE(_make_load_progress_trampoline(cb))
    with _LOAD_PROGRESS_CB_LOCK:
        prev_ref = _LOAD_PROGRESS_CB_REF
        prev_ud = _LOAD_PROGRESS_CB_USER_DATA
        prev_fn = _LOAD_PROGRESS_CB_FN
        prev_lib = _LOAD_PROGRESS_CB_LIB
        if prev_fn is not None and prev_fn is not fn and prev_lib is not target:
            _drain_load_progress_cb_locked()
            prev_ref = None
            prev_ud = None
            prev_fn = None
            prev_lib = None
        _LOAD_PROGRESS_CB_REF = cb_ref
        _LOAD_PROGRESS_CB_USER_DATA = user_data
        try:
            st = fn(cb_ref, user_data)
        except Exception:  # noqa: BLE001
            _LOAD_PROGRESS_CB_REF = prev_ref
            _LOAD_PROGRESS_CB_USER_DATA = prev_ud
            _LOAD_PROGRESS_CB_FN = prev_fn
            _LOAD_PROGRESS_CB_LIB = prev_lib
            return False
        if st is not None and st != QF_OK:
            _LOAD_PROGRESS_CB_REF = prev_ref
            _LOAD_PROGRESS_CB_USER_DATA = prev_ud
            _LOAD_PROGRESS_CB_FN = prev_fn
            _LOAD_PROGRESS_CB_LIB = prev_lib
            return False
        _LOAD_PROGRESS_CB_FN = fn
        _LOAD_PROGRESS_CB_LIB = target
        _retire_load_progress_refs_locked(prev_ref, prev_ud)
        if not _LOAD_PROGRESS_CB_ATEXIT_REGISTERED:
            atexit.register(_unregister_load_progress_cb)
            _LOAD_PROGRESS_CB_ATEXIT_REGISTERED = True
        return True


def parse_engine_version_string(raw: Any) -> tuple[int, int, int] | None:
    """Strictly parse a runtime ``qf_version()`` string into a ``(major, minor, patch)`` tuple.

    - Legacy pre-0.0.26 placeholder strings containing ``-pc`` (e.g. ``"1.0.0-pc"``) map
      explicitly to ``(0, 0, 0)`` so they can never bypass ``>= (0, 0, 26)`` checks.
    - Release strings must strictly match ``^v?(\\d+)\\.(\\d+)\\.(\\d+)(?:\\+[A-Za-z0-9._-]+)?$``.
    - Any unparseable or unknown suffix string returns ``None``.
    """
    if isinstance(raw, bytes | bytearray):
        text = raw.decode("utf-8", errors="replace").strip()
    elif isinstance(raw, str):
        text = raw.strip()
    else:
        return None
    if not text:
        return None
    if _LEGACY_PC_PLACEHOLDER_SUFFIX in text.lower():
        return (0, 0, 0)
    match = _STRICT_ENGINE_SEMVER_RE.fullmatch(text)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _read_runtime_version_string(lib: Any) -> str | None:
    """Best-effort decode of ``lib.qf_version()`` into a stripped string, or ``None``."""
    try:
        fn = getattr(lib, "qf_version", None)
    except (AttributeError, TypeError):
        return None
    if not callable(fn):
        return None
    if isinstance(fn, ctypes._CFuncPtr):
        fn.restype = ctypes.c_char_p
        fn.argtypes = []
    try:
        raw = fn()
    except Exception:  # noqa: BLE001
        return None
    if isinstance(raw, bytes | bytearray):
        return raw.decode("utf-8", errors="replace").strip()
    if isinstance(raw, str):
        return raw.strip()
    return None


def _parse_marker_version(lib: Any) -> tuple[int, int, int] | None:
    """Read a valid 3-int ``lib._qf_engine_version`` tuple if attached, else ``None``."""
    if isinstance(lib, ctypes.CDLL):
        raw = lib.__dict__.get("_qf_engine_version")
    else:
        try:
            raw = getattr(lib, "_qf_engine_version", None)
        except (AttributeError, TypeError):
            return None
    if not isinstance(raw, tuple | list) or len(raw) != 3:
        return None
    parts: list[int] = []
    for elem in raw:
        if isinstance(elem, bool) or not isinstance(elem, int) or elem < 0:
            return None
        parts.append(int(elem))
    return (parts[0], parts[1], parts[2])


def resolve_effective_engine_version(lib: Any) -> tuple[int, int, int] | None:
    """Resolve the effective engine version tuple from managed marker and runtime ``qf_version()``.

    Requires a parseable runtime ``lib.qf_version()`` (strict fail-closed: returns ``None``
    whenever ``qf_version()`` is missing, raises, or returns an empty/unparseable string,
    even if a managed marker claims ``>= 0.0.26``). When both marker and runtime yield valid
    3-int tuples, returns ``min(marker_ver, runtime_ver)`` so neither side can over-report.
    """
    if lib is None:
        return None
    marker_ver = _parse_marker_version(lib)
    raw_runtime = _read_runtime_version_string(lib)
    runtime_ver = parse_engine_version_string(raw_runtime) if raw_runtime is not None else None
    if runtime_ver is None:
        return None
    if marker_ver is not None:
        return min(marker_ver, runtime_ver)
    return runtime_ver


def describe_engine_version(lib: Any, eff_ver: tuple[int, int, int] | None) -> str:
    """Format a clear diagnostic version label including raw ``qf_version()`` when helpful."""
    raw_runtime = _read_runtime_version_string(lib) if lib is not None else None
    if eff_ver is None:
        if raw_runtime:
            return f"unknown (qf_version={raw_runtime!r})"
        return "unknown (qf_version unavailable)"
    if eff_ver == (0, 0, 0):
        if raw_runtime:
            return f"legacy pre-0.0.26 (qf_version={raw_runtime!r})"
        return "0.0.0"
    ver_str = ".".join(str(x) for x in eff_ver)
    if raw_runtime and parse_engine_version_string(raw_runtime) != eff_ver:
        return f"{ver_str} (qf_version={raw_runtime!r})"
    return ver_str


def _parse_engine_version_tuple(raw: Any) -> tuple[int, int, int] | None:
    if not isinstance(raw, str):
        return None
    if installer._ENGINE_VERSION_RE.fullmatch(raw) is None:
        return None
    parts = raw.split(".")
    if len(parts) != 3:
        return None
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _is_under_managed_cache(resolved: str) -> bool:
    try:
        cache_root = os.path.realpath(installer.default_engine_dir())
        resolved_real = os.path.realpath(resolved)
        return os.path.commonpath([cache_root, resolved_real]) == cache_root and resolved_real != cache_root
    except (OSError, ValueError):
        return False


def _resolve_engine_version(resolved: str, *, explicit_or_local: bool) -> tuple[int, int, int] | None:
    if explicit_or_local:
        return None
    _, marker = installer._marker_of(resolved)
    if isinstance(marker, dict):
        ver = _parse_engine_version_tuple(marker.get("version"))
        if ver is not None:
            return ver
    if _is_under_managed_cache(resolved):
        parent_name = os.path.basename(os.path.dirname(resolved))
        match = installer._ENGINE_PAIR_RE.fullmatch(parent_name)
        if match is not None:
            return _parse_engine_version_tuple(match.group(1))
        rel_match = re.match(r"^(\d+\.\d+\.\d+)(?:\+[A-Za-z0-9._-]+)?-[a-z][a-z0-9_]{0,31}-cu(?:12|13)-[0-9a-f]{12}$", parent_name)
        if rel_match is not None:
            return _parse_engine_version_tuple(rel_match.group(1))
    return None


def _bind(lib: Any) -> Any:
    """Bind exact 25 frozen C-API symbols (plus optional OOM reclaim cb, native VAE API, cancel cb, load progress cb, and enhance API); fail-closed if required symbol is absent."""
    missing = [name for name, _, _ in _CAPI_SIGNATURES if not hasattr(lib, name)]
    if missing:
        raise RuntimeError(
            "QuantFunc native library ABI mismatch: missing required C-API symbol(s): "
            + ", ".join(missing[:8])
        )
    for name, restype, argtypes in _CAPI_SIGNATURES:
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = argtypes
    _register_host_oom_reclaim_cb(lib)
    _bind_optional_vae(lib)
    _bind_optional_vae_encode(lib)
    bind_optional_audio_vae(lib)
    bind_optional_cancel_cb(lib)
    bind_optional_load_progress_cb(lib)
    bind_optional_enhance(lib)
    bind_optional_audio_vae_ex(lib)
    bind_optional_upscaler(lib)
    bind_optional_openh3_regen_vsr_post(lib)
    bind_optional_vsr(lib)
    bind_optional_flow_lock(lib)
    bind_optional_commercial_trust(lib)
    bind_optional_clip(lib)
    bind_optional_introspection(lib)
    bind_optional_vram_telemetry(lib)
    return lib


def _linker_path(soname: str) -> str | None:
    if _BIN_SUBDIR != "linux":
        return None
    try:
        lib = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
        dlinfo = ctypes.CDLL(None).dlinfo
    except (OSError, AttributeError):
        return None
    dlinfo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    dlinfo.restype = ctypes.c_int
    lm = ctypes.POINTER(_LinkMap)()
    if dlinfo(lib._handle, _RTLD_DI_LINKMAP, ctypes.byref(lm)) != 0 or not lm or not lm.contents.l_name:
        return None
    return os.fsdecode(lm.contents.l_name)


def _sidecar_preloads(so_path: str) -> list[str]:
    d = os.path.dirname(so_path)
    try:
        present = set(os.listdir(d))
    except OSError:
        return []
    never = set((_engine_platform() or {}).get("hosts", {}).values()) | {os.path.basename(so_path)}
    want: set[str] = set()
    todo = [os.path.basename(so_path)]
    while todo:
        for n in elf_needed(os.path.join(d, todo.pop())):
            if n in present and n not in want and n not in never and not _ENGINE_KERNEL_RE.fullmatch(n):
                want.add(n)
                todo.append(n)
    return sorted(want)


def _engine_cuda_needs(so_path: str) -> set[str]:
    seeds = [so_path]
    plugin = _select_kernel_plugin(so_path)
    if plugin is not None:
        seeds.append(plugin)
    seen = {os.path.realpath(p) for p in seeds}
    todo = list(seeds)
    cuda: set[str] = set()
    while todo:
        cur = todo.pop()
        cur_dir = os.path.dirname(cur)
        for n in elf_needed(cur):
            if _CUDA_LIB_RE.fullmatch(n):
                cuda.add(n)
            else:
                cand = os.path.join(cur_dir, n)
                rp = os.path.realpath(cand)
                if rp not in seen and os.path.isfile(cand):
                    seen.add(rp)
                    todo.append(cand)
    return cuda


def _torch_cuda_plan(needs: set[str], linker, major: int | None):
    if major is None:
        return set(), set(), []
    anchors = {
        os.path.dirname(os.path.realpath(p))
        for p in (
            linker(f"libcudart.so.{major}"),
            linker(f"libcublas.so.{major}"),
            linker(f"libcublasLt.so.{major}"),
        )
        if p
    }
    dirs = set(anchors)
    parents = [os.path.dirname(os.path.dirname(a)) for a in anchors if os.path.basename(a) == "lib"]
    for parent in {p for p in parents if parents.count(p) > 1}:
        dirs.update(os.path.realpath(d) for d in glob.glob(os.path.join(parent, "*", "lib")))
    provided: set[str] = set()
    preloads: list[str] = []
    for soname in sorted(needs):
        bound = linker(soname)
        if bound and os.path.dirname(os.path.realpath(bound)) in dirs:
            provided.add(soname)
            continue
        path = next(
            (os.path.join(d, soname) for d in sorted(dirs) if os.path.exists(os.path.join(d, soname))),
            None,
        )
        if path:
            provided.add(soname)
            if not bound:
                preloads.append(path)
            dirs.add(os.path.dirname(os.path.realpath(path)))
    return dirs, provided, preloads


def _assert_torch_cuda_family(provided: set[str], dirs: set[str], linker) -> None:
    """Refuse loading if the process dynamic linker resolves a CUDA soname outside PyTorch's CUDA tree."""
    for soname in sorted(provided):
        bound = linker(soname)
        if bound and os.path.dirname(os.path.realpath(bound)) not in dirs:
            raise RuntimeError(
                f"quantfunc: refusing engine — it links {soname}, and this process resolves it to "
                f"{os.path.realpath(bound)}, outside PyTorch's CUDA library set ({', '.join(sorted(dirs))}). "
                "One process must use a single CUDA/cuBLAS library family."
            )


def _register_windows_dll_dirs(so_path: str) -> None:
    """Register DLL search directories on Windows (so_dir, QF_KERNEL_PLUGIN_DIR, torch/lib, CUDA_PATH/bin)."""
    _dll_hygiene.register_windows_dll_dirs(
        so_path,
        _DLL_DIR_HANDLES,
        is_windows_flag=bool(_IS_WINDOWS),
    )


def load_lib(
    device_id: int | None = None,
    so_path: str | os.PathLike[str] | None = None,
    auto_install: bool = False,
    check_updates: bool = False,
) -> Any:
    """Load and bind the 97-symbol QuantFunc native host library (25 required core + optional VAE/callback/enhance/VSR/CLIP/introspection/telemetry extensions) once per process.

    - Never runs on bare ``import quantfunc``.
    - Default offline fail-closed: performs zero network requests and launches zero background
      update threads (run ``quantfunc update`` or ``quantfunc install-engine`` explicitly).
    - Passing ``auto_install=True`` is deprecated and performs synchronous install only.
    - Passing ``check_updates=True`` is deprecated and performs no network requests.
    """
    global _LIB, _LIB_PATH
    if check_updates:
        warnings.warn(
            "load_lib(check_updates=True) is deprecated and performs no network requests; "
            "run `quantfunc update --check` explicitly.",
            DeprecationWarning,
            stacklevel=2,
        )
    if auto_install:
        warnings.warn(
            "load_lib(auto_install=True) is deprecated; install the native engine explicitly via "
            "`quantfunc update` or `quantfunc install-engine`.",
            DeprecationWarning,
            stacklevel=2,
        )
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        explicit_or_local = (so_path is not None) or (_engine_local_choice() is not None)
        if so_path is not None:
            resolved = os.fspath(so_path)
            if not os.path.isfile(resolved):
                raise RuntimeError(f"quantfunc: explicit so_path does not exist: {resolved!r}")
            resolved = os.path.realpath(resolved)
        else:
            try:
                resolved = resolve_so_path(device_id=device_id, trigger_self_heal=False)
            except RuntimeError:
                if not auto_install or explicit_or_local:
                    raise
                install_engine(device_idx=device_id)
                resolved = resolve_so_path(device_id=device_id, trigger_self_heal=False)

        assert_toolchain_compatible(resolved)
        _register_windows_dll_dirs(resolved)

        cuda_dirs: set[str] = set()
        cuda_provided: set[str] = set()
        if not (_IS_WINDOWS or os.name == "nt"):
            torch_major = _torch_cuda_major() if "torch" in sys.modules else None
            cuda_dirs, cuda_provided, cuda_preloads = _torch_cuda_plan(
                _engine_cuda_needs(resolved),
                _linker_path,
                torch_major,
            )
            for p in cuda_preloads:
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_LOCAL)
                except OSError as exc:
                    raise RuntimeError(f"quantfunc: could not preload PyTorch CUDA library {p}: {exc}") from exc
            so_dir = os.path.dirname(resolved)
            pending = [f for f in _sidecar_preloads(resolved) if f not in cuda_provided]
            for _ in range(max(1, len(pending))):
                still = []
                for f in pending:
                    try:
                        ctypes.CDLL(os.path.join(so_dir, f), mode=ctypes.RTLD_LOCAL)
                    except OSError:
                        still.append(f)
                if not still:
                    break
                pending = still

        cdll_kwargs = {} if (_IS_WINDOWS or os.name == "nt") else {"mode": ctypes.RTLD_GLOBAL}
        try:
            lib = ctypes.CDLL(resolved, **cdll_kwargs)
        except OSError as exc:
            msg = _engine_load_failed(resolved, exc, trigger_reinstall=False)
            raise RuntimeError(f"quantfunc: {msg}") from exc
        _engine_load_ok(resolved)

        if not (_IS_WINDOWS or os.name == "nt"):
            _assert_torch_cuda_family(cuda_provided, cuda_dirs, _linker_path)

        bound = _bind(lib)
        engine_ver = _resolve_engine_version(resolved, explicit_or_local=explicit_or_local)
        try:
            bound._qf_engine_version = engine_ver
        except (AttributeError, TypeError):
            pass
        _LIB_PATH = resolved
        _LIB = bound

        eff_level = _LOG_LEVEL
        if eff_level is None:
            env_lvl = os.environ.get(_ENV_LOG_LEVEL, "").strip()
            if env_lvl:
                try:
                    eff_level = int(env_lvl)
                except ValueError:
                    eff_level = None
        if eff_level is not None:
            _LIB.qf_set_log_level(int(eff_level))
        if _LOG_STDERR is not None:
            _LIB.qf_set_log_stderr(int(_LOG_STDERR))

        loaded = _LIB

    try:
        _announce_device_id_once(loaded, device_id=0 if device_id is None else max(0, int(device_id)))
    except Exception:
        pass

    return loaded


def sanitize_device_id(raw: Any) -> str | None:
    """Return canonical lowercase anonymous Device ID (36-char UUID), or ``None`` for invalid values."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    return cleaned if _DEVICE_ID_UUID_RE.fullmatch(cleaned) is not None else None


def _normalize_gpu_uuid(raw: str) -> str:
    cleaned = str(raw or "").strip().lower()
    if cleaned.startswith("gpu-"):
        cleaned = cleaned[4:]
    return cleaned


def compute_machine_gpu_uuid(raw_uuids: Sequence[str]) -> tuple[str, str, list[str]]:
    """Compute canonical anonymous whole-machine UUIDv5 from physical GPU UUIDs."""
    normalized = sorted({_normalize_gpu_uuid(u) for u in raw_uuids if str(u or "").strip()})
    buf = bytearray(b"QF-MACHINE-GPU-V1\x00")
    buf.extend(struct.pack("<I", len(normalized)))
    for u in normalized:
        ub = u.encode("ascii")
        buf.extend(struct.pack("<I", len(ub)))
        buf.extend(ub)
    digest = hashlib.sha256(buf).digest()
    raw16 = bytearray(digest[:16])
    raw16[6] = (raw16[6] & 0x0F) | 0x50
    raw16[8] = (raw16[8] & 0x3F) | 0x80
    hx = raw16.hex()
    uuid_str = f"{hx[0:8]}-{hx[8:12]}-{hx[12:16]}-{hx[16:20]}-{hx[20:32]}"
    return uuid_str, digest.hex(), normalized


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if _IS_WINDOWS or os.name == "nt":
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        for cand in (
            os.path.join(sys_root, "System32", "nvidia-smi.exe"),
            os.path.join(prog_files, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
        ):
            if os.path.isfile(cand):
                return cand
    return None


def probe_machine_gpu_uuid(
    lib: Any = None,
    device_id: int = 0,
    *,
    allow_load: bool = False,
) -> dict[str, Any]:
    """Probe canonical anonymous whole-machine Device ID via native ABI 17 or offline nvidia-smi fallback."""
    dev = max(0, int(device_id))
    target = _LIB if lib is None else lib
    try:
        if target is None and allow_load:
            so_path = resolve_so_path()
            if so_path:
                target = load_lib(so_path=so_path)
        if target is not None:
            bind_optional_commercial_trust(target)
            if has_native_hardware_ids_api(target):
                info = QFHardwareIdsInfo()
                ctypes.memset(ctypes.byref(info), 0, ctypes.sizeof(info))
                info.struct_size = ctypes.sizeof(QFHardwareIdsInfo)
                st = int(target.qf_query_hardware_ids(dev, ctypes.byref(info)))
                if st == QF_OK:
                    raw_uuid = info.machine_gpu_uuid.decode("utf-8", errors="replace").split("\x00", 1)[0]
                    cand = sanitize_device_id(raw_uuid)
                    fp_hex = (
                        info.machine_fingerprint_sha256.decode("utf-8", errors="replace")
                        .split("\x00", 1)[0]
                        .strip()
                        .lower()
                    )
                    if cand is not None:
                        return {
                            "machine_gpu_uuid": cand,
                            "machine_fingerprint_sha256": fp_hex,
                            "physical_gpu_count": int(info.physical_gpu_count),
                            "visible_gpu_count": int(info.visible_gpu_count),
                            "used_nvml": bool(info.used_nvml),
                            "source": "native_abi17",
                        }
    except Exception:
        pass

    nvsmi = _find_nvidia_smi()
    if nvsmi:
        try:
            popen_kwargs: dict[str, Any] = {}
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            out = subprocess.check_output(
                [nvsmi, "--query-gpu=uuid", "--format=csv,noheader"],
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                timeout=5,
                **popen_kwargs,
            )
            uuids = [
                norm_u
                for line in out.splitlines()
                if (norm_u := _normalize_gpu_uuid(line)) and _DEVICE_ID_UUID_RE.fullmatch(norm_u) is not None
            ]
            if uuids:
                mach_uuid, fp_hex, norm = compute_machine_gpu_uuid(uuids)
                cand = sanitize_device_id(mach_uuid)
                if cand is not None:
                    return {
                        "machine_gpu_uuid": cand,
                        "machine_fingerprint_sha256": fp_hex,
                        "physical_gpu_count": len(norm),
                        "visible_gpu_count": len(norm),
                        "used_nvml": False,
                        "source": "nvidia_smi",
                    }
        except Exception:
            pass

    return {
        "machine_gpu_uuid": None,
        "machine_fingerprint_sha256": None,
        "physical_gpu_count": 0,
        "visible_gpu_count": 0,
        "used_nvml": False,
        "source": "unavailable",
    }


def get_device_id(lib: Any = None, device_id: int = 0, *, force_refresh: bool = False) -> str | None:
    """Return canonical anonymous Device ID (UUIDv5) for this machine without OS hostname or network calls."""
    global _CACHED_DEVICE_ID
    if not force_refresh and lib is None and _CACHED_DEVICE_ID:
        return _CACHED_DEVICE_ID
    hw = probe_machine_gpu_uuid(lib=lib, device_id=device_id, allow_load=False)
    cand = sanitize_device_id(hw.get("machine_gpu_uuid"))
    if cand is not None and (lib is None or lib is _LIB):
        _CACHED_DEVICE_ID = cand
    return cand


def _announce_device_id_once(lib: Any = None, device_id: int = 0) -> str | None:
    global _DEVICE_ID_LOGGED
    dev_id = get_device_id(lib=lib, device_id=device_id)
    if dev_id and not _DEVICE_ID_LOGGED:
        _DEVICE_ID_LOGGED = True
        _LOGGER.info(
            "QuantFunc Device ID: %s (match this anonymous ID at https://www.quantfunc.com/account)",
            dev_id,
        )
    return dev_id


def try_load_lib(device_id: int | None = None) -> tuple[Any | None, Exception | None]:
    """Attempt offline ``load_lib`` auto-discovery without failing on missing uninstalled engines."""
    try:
        return load_lib(device_id=device_id, auto_install=False, check_updates=False), None
    except (FileNotFoundError, OSError, EngineNotInstallable, RuntimeError) as exc:
        return None, exc


def query_device_caps(lib: Any, device_id: int = 0) -> QFDeviceCaps:
    """Query hardware capabilities via ``qf_device_query_caps``."""
    caps = QFDeviceCaps(struct_size=ctypes.sizeof(QFDeviceCaps))
    st = lib.qf_device_query_caps(int(device_id), ctypes.byref(caps))
    raise_for_status(st, context="qf_device_query_caps", detail=last_err(lib))
    return caps


__all__ = [
    "QF_ABI_VERSION",
    "EXPECTED_ENGINE_VERSION",
    "load_lib",
    "try_load_lib",
    "loaded_so_path",
    "library_identity",
    "sanitize_device_id",
    "compute_machine_gpu_uuid",
    "probe_machine_gpu_uuid",
    "get_device_id",
    "set_log_level",
    "get_log_level",
    "set_log_stderr",
    "last_err",
    "last_error_detail",
    "parse_engine_version_string",
    "resolve_effective_engine_version",
    "describe_engine_version",
    "query_device_caps",
    "device_supports_native_bf16",
    "resolve_native_compute_dtype",
    "has_native_vae_api",
    "has_native_vae_encode_api",
    "bind_optional_audio_vae",
    "has_native_audio_vae_api",
    "bind_optional_audio_vae_ex",
    "has_native_audio_vae_ex_api",
    "bind_optional_upscaler",
    "has_native_upscaler_api",
    "bind_optional_openh3_regen_vsr_post",
    "has_native_openh3_regen_vsr_post_api",
    "bind_optional_openh3_regen",
    "has_native_openh3_regen_api",
    "bind_optional_pssr",
    "has_native_pssr_api",
    "bind_optional_vsr",
    "has_native_vsr_api",
    "bind_optional_flow_lock",
    "has_native_flow_lock_api",
    "bind_optional_commercial_trust",
    "bind_optional_clip",
    "has_native_clip_api",
    "bind_optional_introspection",
    "has_native_introspection_api",
    "bind_optional_vram_telemetry",
    "has_native_vram_telemetry_api",
    "has_native_hardware_ids_api",
    "has_native_license_tier_api",
    "bind_optional_enhance",
    "has_native_enhance_api",
    "has_cancel_callback_api",
    "set_cancel_callback",
    "bind_optional_cancel_cb",
    "QF_LOAD_PROGRESS_CB_TYPE",
    "has_load_progress_callback_api",
    "set_load_progress_callback",
    "bind_optional_load_progress_cb",
    "_bind",
    "_bind_optional_vae",
    "_bind_optional_vae_encode",
    "_linker_path",
    "_torch_cuda_plan",
    "_assert_torch_cuda_family",
    "_DLL_DIR_HANDLES",
]
