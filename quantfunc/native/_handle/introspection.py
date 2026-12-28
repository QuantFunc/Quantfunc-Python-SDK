"""L0 Engine v0.0.30/v0.0.31 Introspection & Telemetry C-API bindings (#95, #96 & #97).

Implements:
  - #95/#96 frozen Phase-0 buffer protocol (`QF_ERR_BUFFER_TOO_SMALL = 10` with
    NUL-inclusive `*out_len = strlen(json) + 1` retry, `< 0.0.30` `QF_ERR_INVALID_ARG`
    defensive fallback, 1 MiB payload safety cap, and 30-second stat4 TTL caching).
  - #97 `qf_get_vram_telemetry_json` with bounded <=4 resize retries, 1 MiB cap, and
    strictly zero caching so consecutive polls always reflect live state.
"""

from __future__ import annotations

import copy
import ctypes
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any

from ..capi import QF_ERR_BUFFER_TOO_SMALL, QF_ERR_INVALID_ARG, QF_OK
from ..errors import raise_for_status
from ..loader import bind_optional_introspection, bind_optional_vram_telemetry, last_err

_INTROSPECTION_INITIAL_CAP: int = 16384
_INTROSPECTION_MAX_BYTES: int = 1 << 20
_VRAM_TELEMETRY_INITIAL_CAP: int = 32768
_VRAM_TELEMETRY_RETRY_HEADROOM: int = 4096
_VRAM_TELEMETRY_MAX_RETRIES: int = 4
_INT32_MAX: int = 0x7FFFFFFF
_PROBE_CACHE_TTL_S: float = 30.0
_PROBE_CACHE_MAX_ENTRIES: int = 256

_INTROSPECTION_CACHE_LOCK = threading.Lock()
_LIB_UID_COUNTER: int = 0
_PROBE_CAP_CACHE: OrderedDict[tuple[Any, ...], tuple[float, dict[str, Any]]] = OrderedDict()
_POLICY_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def _lib_cache_id(lib: Any) -> int:
    """Return a monotonic per-library-instance cache ID immune to Python GC id() reuse."""
    global _LIB_UID_COUNTER
    uid = getattr(lib, "_qf_introspection_lib_uid", None)
    if isinstance(uid, int):
        return uid
    with _INTROSPECTION_CACHE_LOCK:
        uid = getattr(lib, "_qf_introspection_lib_uid", None)
        if isinstance(uid, int):
            return uid
        _LIB_UID_COUNTER += 1
        uid = _LIB_UID_COUNTER
        try:
            setattr(lib, "_qf_introspection_lib_uid", uid)
            return uid
        except (AttributeError, TypeError):
            return id(lib)


def clear_introspection_caches() -> None:
    """Clear #95 checkpoint capability and #96 runtime policy caches."""
    with _INTROSPECTION_CACHE_LOCK:
        _PROBE_CAP_CACHE.clear()
        _POLICY_CACHE.clear()


def _decode_json_dict(buf: Any, out_len: int, fn_name: str) -> dict[str, Any]:
    n_valid = min(len(buf), max(0, int(out_len)))
    raw = buf.raw[:n_valid].split(b"\x00", 1)[0]
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{fn_name} must return a JSON object")
    return parsed


def _call_json_introspection(
    lib: Any,
    fn: Any,
    fn_name: str,
    *prefix_args: Any,
) -> dict[str, Any]:
    """Invoke a v0.0.30 JSON introspection C-API function with exact NUL-inclusive retry."""
    cap = _INTROSPECTION_INITIAL_CAP
    buf = ctypes.create_string_buffer(cap)
    out_len = ctypes.c_size_t(0)
    st = int(fn(*prefix_args, buf, ctypes.c_size_t(cap), ctypes.byref(out_len)))
    if st == QF_ERR_BUFFER_TOO_SMALL or (st == QF_ERR_INVALID_ARG and int(out_len.value) >= cap):
        need = int(out_len.value) if st == QF_ERR_BUFFER_TOO_SMALL else int(out_len.value) + 1
        need = max(need, cap + 1)
        if need > _INTROSPECTION_MAX_BYTES:
            raise RuntimeError(
                f"{fn_name} JSON payload exceeds 1 MiB safety cap ({need} B)"
            )
        buf = ctypes.create_string_buffer(need)
        out_len = ctypes.c_size_t(0)
        st = int(fn(*prefix_args, buf, ctypes.c_size_t(need), ctypes.byref(out_len)))
    if st != QF_OK:
        raise_for_status(st, context=fn_name, detail=last_err(lib))
    return _decode_json_dict(buf, int(out_len.value), fn_name)


def _stat4_key(path: str) -> tuple[int, int, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def probe_checkpoint_capabilities(
    lib: Any,
    checkpoint_path: str | os.PathLike[str],
    *,
    hint_arch: str = "",
    use_cache: bool = True,
) -> dict[str, Any] | None:
    """Query #95 ``qf_probe_checkpoint_capabilities_json``; returns ``None`` if absent on *lib*."""
    if lib is None:
        return None
    bind_optional_introspection(lib)
    if isinstance(lib, ctypes.CDLL) and getattr(lib, "_qf_has_introspection_api", None) is False:
        return None
    fn = getattr(lib, "qf_probe_checkpoint_capabilities_json", None)
    if not callable(fn):
        return None

    path_str = os.fspath(checkpoint_path)
    hint_str = str(hint_arch or "").strip()
    cache_key: tuple[Any, ...] | None = None
    now = time.monotonic()
    if use_cache:
        s4 = _stat4_key(path_str)
        if s4 is not None:
            cache_key = (_lib_cache_id(lib), os.path.realpath(path_str), s4, hint_str)
            with _INTROSPECTION_CACHE_LOCK:
                entry = _PROBE_CAP_CACHE.get(cache_key)
                if entry is not None:
                    ts, val = entry
                    if (now - ts) <= _PROBE_CACHE_TTL_S:
                        _PROBE_CAP_CACHE.move_to_end(cache_key)
                        return copy.deepcopy(val)
                    _PROBE_CAP_CACHE.pop(cache_key, None)

    result = _call_json_introspection(
        lib,
        fn,
        "qf_probe_checkpoint_capabilities_json",
        path_str.encode("utf-8"),
        hint_str.encode("utf-8") if hint_str else None,
    )
    if cache_key is not None:
        with _INTROSPECTION_CACHE_LOCK:
            _PROBE_CAP_CACHE[cache_key] = (time.monotonic(), copy.deepcopy(result))
            _PROBE_CAP_CACHE.move_to_end(cache_key)
            while len(_PROBE_CAP_CACHE) > _PROBE_CACHE_MAX_ENTRIES:
                _PROBE_CAP_CACHE.popitem(last=False)
    return copy.deepcopy(result)


def query_model_runtime_policy(
    lib: Any,
    arch_id: str,
    *,
    sm_arch: int = 0,
    use_cache: bool = True,
) -> dict[str, Any] | None:
    """Query #96 ``qf_query_model_runtime_policy_json``; returns ``None`` if absent on *lib*."""
    if lib is None:
        return None
    bind_optional_introspection(lib)
    if isinstance(lib, ctypes.CDLL) and getattr(lib, "_qf_has_introspection_api", None) is False:
        return None
    fn = getattr(lib, "qf_query_model_runtime_policy_json", None)
    if not callable(fn):
        return None

    arch_str = str(arch_id or "").strip().lower()
    if not arch_str:
        raise ValueError("arch_id must be a non-empty string")
    sm_i32 = int(sm_arch)
    cache_key = (_lib_cache_id(lib), arch_str, sm_i32)
    if use_cache:
        with _INTROSPECTION_CACHE_LOCK:
            cached = _POLICY_CACHE.get(cache_key)
            if cached is not None:
                _POLICY_CACHE.move_to_end(cache_key)
                return copy.deepcopy(cached)

    result = _call_json_introspection(
        lib,
        fn,
        "qf_query_model_runtime_policy_json",
        arch_str.encode("utf-8"),
        ctypes.c_int32(sm_i32),
    )
    if use_cache:
        with _INTROSPECTION_CACHE_LOCK:
            _POLICY_CACHE[cache_key] = copy.deepcopy(result)
            _POLICY_CACHE.move_to_end(cache_key)
            while len(_POLICY_CACHE) > _PROBE_CACHE_MAX_ENTRIES:
                _POLICY_CACHE.popitem(last=False)
    return copy.deepcopy(result)


def call_vram_telemetry_json(lib: Any, device_id: int = -1) -> dict[str, Any] | None:
    """Invoke #97 ``qf_get_vram_telemetry_json`` with bounded <=4 resize retries; returns ``None`` if absent."""
    if isinstance(device_id, bool) or not isinstance(device_id, int) or not (-1 <= device_id <= _INT32_MAX):
        raise ValueError(f"device_id must be an integer in [-1, {_INT32_MAX}], got {device_id!r}")
    if lib is None:
        return None
    bind_optional_vram_telemetry(lib)
    if getattr(lib, "_qf_has_vram_telemetry_api", None) is False:
        return None
    fn = getattr(lib, "qf_get_vram_telemetry_json", None)
    if not callable(fn):
        return None

    cap = _VRAM_TELEMETRY_INITIAL_CAP
    attempts = 0
    while True:
        buf = ctypes.create_string_buffer(cap)
        out_len = ctypes.c_size_t(0)
        st = int(fn(ctypes.c_int32(device_id), buf, ctypes.c_size_t(cap), ctypes.byref(out_len)))
        if st == QF_ERR_BUFFER_TOO_SMALL:
            out_need = int(out_len.value)
            if out_need > _INTROSPECTION_MAX_BYTES or cap >= _INTROSPECTION_MAX_BYTES:
                raise RuntimeError(
                    f"qf_get_vram_telemetry_json JSON payload exceeds 1 MiB safety cap ({out_need} B)"
                )
            if attempts >= _VRAM_TELEMETRY_MAX_RETRIES:
                raise RuntimeError(
                    f"qf_get_vram_telemetry_json exceeded {_VRAM_TELEMETRY_MAX_RETRIES} buffer resize retries "
                    f"(last_need={out_need} B)"
                )
            next_cap = max(out_need + _VRAM_TELEMETRY_RETRY_HEADROOM, cap * 2)
            cap = min(next_cap, _INTROSPECTION_MAX_BYTES)
            attempts += 1
            continue
        break

    if st != QF_OK:
        raise_for_status(st, context="qf_get_vram_telemetry_json", detail=last_err(lib))
    parsed = _decode_json_dict(buf, int(out_len.value), "qf_get_vram_telemetry_json")
    parsed.setdefault("telemetry_source", "engine_capi_97")
    return parsed


__all__ = [
    "_PROBE_CAP_CACHE",
    "_POLICY_CACHE",
    "clear_introspection_caches",
    "_call_json_introspection",
    "probe_checkpoint_capabilities",
    "query_model_runtime_policy",
    "call_vram_telemetry_json",
]
