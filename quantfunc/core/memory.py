"""L1 model-agnostic VRAM offload and release helpers.

Zero top-level optional dependencies: ``torch`` is imported lazily inside
cache-flushing helpers only so this module stays importable in minimal
environments without optional runtime packages.
"""

from __future__ import annotations

import ctypes
import inspect
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from quantfunc.native.capi import QF_UINT64_MAX
from quantfunc.native.errors import OutOfMemoryError
from quantfunc.native.handle import (
    _drain_deferred_raw_c_destroys,
    call_vram_telemetry_json,
    clear_introspection_caches,
    is_vsr_model_arch,
    iter_live_handles,
    iter_live_handles_readonly,
)

logger = logging.getLogger(__name__)

VALID_UNLOAD_MODES: tuple[str, ...] = ("offload_to_ram", "release_all")
_INT32_MAX: int = 0x7FFFFFFF
PUBLIC_PIPELINE_COMPONENT_ATTRS: tuple[str, ...] = (
    "text_encoder",
    "text_encoder_2",
    "vae",
    "audio_vae",
    "upscaler",
    "transformer",
    "transformer_2",
    "transformer_ref",
    "high_noise_transformer",
    "low_noise_transformer",
)
_PIPELINE_COMPONENT_ATTRS: tuple[str, ...] = (
    *PUBLIC_PIPELINE_COMPONENT_ATTRS,
    "_xfm_ctx",
    "_vae_ctx",
    "_upscaler_ctx",
)
_CACHE_CLEANERS_LOCK = threading.Lock()
_GLOBAL_VRAM_CACHE_CLEANERS: dict[str, Callable[[str, int | None], Any]] = {}
_UNSET_UNLOAD_MODE = object()


def register_vram_cache_cleaner(
    name: str,
    cleaner: Callable[[str, int | None], Any],
) -> None:
    """Register or replace an idempotent model-agnostic global VRAM cache cleaner callback."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Cache cleaner name must be a non-empty string, got {name!r}")
    if not callable(cleaner):
        raise TypeError(f"Cache cleaner for {name!r} must be callable, got {type(cleaner).__name__}")
    with _CACHE_CLEANERS_LOCK:
        _GLOBAL_VRAM_CACHE_CLEANERS[name] = cleaner


register_vram_cache_cleaner(
    "native_introspection",
    lambda mode, dev_id: clear_introspection_caches() if (mode == "release_all" and dev_id is None) else None,
)


def _invoke_cache_cleaner(
    cleaner: Callable[..., Any],
    *,
    mode: str,
    device_id: int | None,
    bytes_requested: int,
) -> int:
    pass_pos_bytes = False
    pass_kw_bytes = False
    try:
        sig = inspect.signature(cleaner)
        pos_params: list[inspect.Parameter] = []
        has_var_pos = False
        has_var_kw = False
        has_kw_bytes = False
        for param in sig.parameters.values():
            if param.kind == inspect.Parameter.VAR_POSITIONAL:
                has_var_pos = True
            elif param.kind == inspect.Parameter.VAR_KEYWORD:
                has_var_kw = True
            elif param.kind == inspect.Parameter.KEYWORD_ONLY:
                if param.name == "bytes_requested":
                    has_kw_bytes = True
            elif param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                idx = len(pos_params)
                pos_params.append(param)
                if (
                    idx >= 2
                    and param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                    and param.name == "bytes_requested"
                ):
                    has_kw_bytes = True
        if has_kw_bytes:
            pass_kw_bytes = True
        elif (
            len(pos_params) >= 3
            and pos_params[2].kind == inspect.Parameter.POSITIONAL_ONLY
            and pos_params[2].name == "bytes_requested"
        ):
            pass_pos_bytes = True
        elif has_var_kw:
            pass_kw_bytes = True
        elif has_var_pos and len(pos_params) <= 2:
            pass_pos_bytes = True
    except (TypeError, ValueError):
        pass_pos_bytes = False
        pass_kw_bytes = False
    if pass_kw_bytes:
        res = cleaner(mode, device_id, bytes_requested=bytes_requested)
    elif pass_pos_bytes:
        res = cleaner(mode, device_id, bytes_requested)
    else:
        res = cleaner(mode, device_id)
    if isinstance(res, int) and not isinstance(res, bool) and res > 0:
        return int(res)
    return 0


def _run_global_vram_cache_cleaners(
    *,
    mode: str,
    device_id: int | None,
    bytes_requested: int = QF_UINT64_MAX,
) -> int:
    with _CACHE_CLEANERS_LOCK:
        cleaners = list(_GLOBAL_VRAM_CACHE_CLEANERS.items())
    total_freed = 0
    is_bounded_offload = mode == "offload_to_ram" and bytes_requested < QF_UINT64_MAX
    remaining = int(bytes_requested)
    for name, cleaner in cleaners:
        if is_bounded_offload and remaining <= 0:
            break
        try:
            c_freed = _invoke_cache_cleaner(
                cleaner,
                mode=mode,
                device_id=device_id,
                bytes_requested=remaining if is_bounded_offload else bytes_requested,
            )
            if c_freed > 0:
                total_freed += c_freed
                if is_bounded_offload:
                    remaining = max(0, remaining - c_freed)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Global VRAM cache cleaner %r failed: %s", name, exc)
    return int(total_freed)


def validate_unload_mode(mode: Any) -> str:
    """Validate and return a canonical VRAM unload mode."""
    if not isinstance(mode, str) or mode not in VALID_UNLOAD_MODES:
        raise ValueError(
            f"Unsupported unload_vram mode {mode!r}; expected one of {VALID_UNLOAD_MODES}"
        )
    return mode


def validate_unload_bytes(bytes_requested: Any) -> int:
    """Validate ``bytes_requested`` as None (full offload) or uint64 int."""
    if bytes_requested is None:
        return QF_UINT64_MAX
    if isinstance(bytes_requested, bool) or not isinstance(bytes_requested, int):
        raise ValueError(
            f"unload_vram bytes_requested must fit uint64 [0, {QF_UINT64_MAX}], got {bytes_requested!r}"
        )
    if not 0 <= bytes_requested <= QF_UINT64_MAX:
        raise ValueError(
            f"unload_vram bytes_requested must fit uint64 [0, {QF_UINT64_MAX}], got {bytes_requested!r}"
        )
    return int(bytes_requested)


def _validate_device_id(device_id: Any) -> int | None:
    if device_id is None:
        return None
    if isinstance(device_id, bool) or not isinstance(device_id, int) or not (0 <= device_id <= _INT32_MAX):
        raise ValueError(f"unload_vram device_id must be a non-negative int32, got {device_id!r}")
    return int(device_id)


def _is_oom_exception(exc: BaseException) -> bool:
    if isinstance(exc, OutOfMemoryError):
        return True
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return False
    cuda_oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    return cuda_oom is not None and isinstance(exc, cuda_oom)


def _best_effort_empty_cuda_cache(device_id: int | None) -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None:
            return
        is_init = getattr(cuda_mod, "is_initialized", None)
        if callable(is_init) and not is_init():
            return
        is_avail = getattr(cuda_mod, "is_available", None)
        if not callable(is_avail) or not is_avail():
            return
        empty_fn = getattr(cuda_mod, "empty_cache", None)
        if not callable(empty_fn):
            return
        mem_res_fn = getattr(cuda_mod, "memory_reserved", None)
        dev_ctx_fn = getattr(cuda_mod, "device", None)
        if device_id is not None:
            if callable(mem_res_fn) and int(mem_res_fn(device_id)) <= 0:
                return
            if callable(dev_ctx_fn):
                with dev_ctx_fn(device_id):
                    empty_fn()
            else:
                empty_fn()
            return
        dev_count_fn = getattr(cuda_mod, "device_count", None)
        dev_count = int(dev_count_fn()) if callable(dev_count_fn) else 0
        if dev_count <= 0 or not callable(dev_ctx_fn) or not callable(mem_res_fn):
            empty_fn()
            return
        for idx in range(dev_count):
            try:
                if int(mem_res_fn(idx)) > 0:
                    with dev_ctx_fn(idx):
                        empty_fn()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass


def cleanup_on_oom(obj: Any, exc: BaseException, *, device_id: int | None = None) -> bool:
    """Best-effort full VRAM offload + device-scoped CUDA cache flush when ``exc`` is an OOM error."""
    if not _is_oom_exception(exc):
        return False
    eff_dev = device_id if device_id is not None else _resolve_obj_device_id(obj)
    unload_fn = getattr(obj, "unload_vram", None)
    if callable(unload_fn):
        try:
            unload_fn(QF_UINT64_MAX)
        except Exception:  # noqa: BLE001
            pass
    _best_effort_empty_cuda_cache(eff_dev)
    return True


_AMBIGUOUS_DEVICE = object()


def _iter_component_attrs(obj: Any) -> tuple[str, ...]:
    """Return static pipeline component attrs plus any model-declared ``_native_ctx_attrs``."""
    extra = getattr(obj, "_native_ctx_attrs", None)
    if not isinstance(extra, tuple | list) or not extra:
        return _PIPELINE_COMPONENT_ATTRS
    merged: list[str] = list(_PIPELINE_COMPONENT_ATTRS)
    seen: set[str] = set(merged)
    for raw_name in extra:
        if isinstance(raw_name, str) and raw_name and raw_name not in seen:
            seen.add(raw_name)
            merged.append(raw_name)
    return tuple(merged)


def _resolve_obj_device_id_inner(obj: Any, _depth: int = 0) -> Any:
    if obj is None or _depth > 3:
        return None
    # Inspect composite child handles FIRST so cross-GPU wrappers (e.g. VSR with _primary_device=0,
    # _xfm_ctx on dev 0, _vae_ctx on dev 1; or dual-expert routers across 2 GPUs) return None and
    # delegate per-component device filtering instead of collapsing to _primary_device.
    found_devs: set[int] = set()
    for attr in ("_handle", "_native_handle", *_iter_component_attrs(obj)):
        sub = getattr(obj, attr, None)
        if sub is not None and sub is not obj:
            found = _resolve_obj_device_id_inner(sub, _depth + 1)
            if found is _AMBIGUOUS_DEVICE:
                return _AMBIGUOUS_DEVICE
            if found is not None:
                found_devs.add(found)
    if len(found_devs) > 1:
        return _AMBIGUOUS_DEVICE
    if len(found_devs) == 1:
        return next(iter(found_devs))
    for attr in ("device_id", "_device_id", "_primary_device"):
        val = getattr(obj, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return int(val)
    for attr in ("device", "_native_device"):
        dev = getattr(obj, attr, None)
        if dev is not None and getattr(dev, "type", None) == "cuda":
            idx = getattr(dev, "index", None)
            if isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0:
                return int(idx)
    return None


def _resolve_obj_device_id(obj: Any, _depth: int = 0) -> int | None:
    resolved = _resolve_obj_device_id_inner(obj, _depth)
    return None if resolved is _AMBIGUOUS_DEVICE else resolved


def _is_reference_audio_pending(
    obj: Any,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> bool:
    """Check reference-audio pending state BEFORE closing any open session (fail-closed)."""
    if obj is None or _depth > 2:
        return False
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return False
    _seen.add(oid)
    fn = getattr(obj, "reference_audio_pending", None)
    if callable(fn):
        try:
            if bool(fn()):
                return True
        except Exception:  # noqa: BLE001
            return True
    for attr in ("_handle", *_PIPELINE_COMPONENT_ATTRS):
        sub = getattr(obj, attr, None)
        if sub is not None and sub is not obj:
            if _is_reference_audio_pending(sub, _depth + 1, _seen):
                return True
    owned_fn = getattr(obj, "_owned_components", None)
    if callable(owned_fn):
        try:
            owned = owned_fn()
        except Exception:  # noqa: BLE001
            owned = ()
        if isinstance(owned, list | tuple | set | frozenset):
            for sub in owned:
                if sub is not None and sub is not obj:
                    if _is_reference_audio_pending(sub, _depth + 1, _seen):
                        return True
    return False


def _safe_resident_vram_bytes(obj: Any) -> int:
    fn = getattr(obj, "resident_vram_bytes", None)
    if callable(fn):
        try:
            return max(0, int(fn()))
        except Exception:  # noqa: BLE001
            return 0
    return 0


def _inspect_unload_sig(fn: Any) -> tuple[str | None, bool, bool]:
    """Return ``(bytes_style, accepts_mode_kwarg, accepts_device_id_kwarg)`` for ``unload_vram``.

    ``bytes_style`` is ``"pos"`` (positional), ``"kw"`` (keyword ``bytes_requested=...``), or ``None``.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return ("pos", False, False)
    bytes_style: str | None = None
    accepts_mode = False
    accepts_device_id = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            bytes_style = "pos"
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            accepts_mode = True
            accepts_device_id = True
            if bytes_style is None:
                bytes_style = "kw"
        elif param.kind == inspect.Parameter.POSITIONAL_ONLY:
            if param.name not in ("mode", "device_id"):
                bytes_style = "pos"
        elif param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
            if param.name == "mode":
                accepts_mode = True
            elif param.name == "device_id":
                accepts_device_id = True
            elif bytes_style != "pos":
                bytes_style = "pos"
        elif param.kind == inspect.Parameter.KEYWORD_ONLY:
            if param.name == "mode":
                accepts_mode = True
            elif param.name == "device_id":
                accepts_device_id = True
            elif param.name == "bytes_requested" and bytes_style is None:
                bytes_style = "kw"
    return (bytes_style, accepts_mode, accepts_device_id)


def _invoke_unload_fn(
    unload_fn: Any,
    *,
    bytes_style: str | None,
    accepts_mode: bool,
    accepts_device_id: bool,
    eff_bytes: int,
    eff_mode: str,
    device_id: int | None,
) -> int:
    kwargs: dict[str, Any] = {}
    if accepts_mode:
        kwargs["mode"] = eff_mode
    if accepts_device_id and device_id is not None:
        kwargs["device_id"] = device_id
    if bytes_style == "pos":
        return max(0, int(unload_fn(eff_bytes, **kwargs) or 0))
    if bytes_style == "kw":
        kwargs["bytes_requested"] = eff_bytes
        return max(0, int(unload_fn(**kwargs) or 0))
    if not accepts_mode and eff_bytes == 0:
        return 0
    return max(0, int(unload_fn(**kwargs) or 0))


def _expand_targets(target: Any, *, device_id: int | None) -> list[Any]:
    out: list[Any] = []
    seen: set[int] = set()

    def _visit(obj: Any) -> None:
        if obj is None:
            return
        oid = id(obj)
        if oid in seen:
            return
        unload_fn = getattr(obj, "unload_vram", None)
        has_unload = callable(unload_fn)
        if isinstance(obj, Mapping) and not has_unload:
            seen.add(oid)
            for item in obj.values():
                _visit(item)
            return
        if isinstance(obj, list | tuple | set | frozenset):
            seen.add(oid)
            for item in obj:
                _visit(item)
            return
        raw_owned = getattr(obj, "_owned_components", None)
        if isinstance(raw_owned, list | tuple | set | frozenset):
            seen.add(oid)
            for child in raw_owned:
                if child is not None and child is not obj:
                    _visit(child)
            return
        if has_unload:
            if device_id is not None and _resolve_obj_device_id(obj) is None:
                _bs, _am, accepts_dev = _inspect_unload_sig(unload_fn)
                if not accepts_dev:
                    hi = getattr(obj, "high_noise_transformer", None)
                    lo = getattr(obj, "low_noise_transformer", None)
                    if hi is not None and lo is not None:
                        seen.add(oid)
                        _visit(hi)
                        _visit(lo)
                        return
                    ctx_attrs = getattr(obj, "_native_ctx_attrs", None)
                    probe_attrs = (
                        tuple(a for a in ctx_attrs if isinstance(a, str) and a)
                        if isinstance(ctx_attrs, tuple | list) and ctx_attrs
                        else ("_xfm_ctx", "_vae_ctx", "_upscaler_ctx")
                    )
                    ctx_children = [
                        getattr(obj, a, None)
                        for a in probe_attrs
                        if getattr(obj, a, None) is not None and getattr(obj, a, None) is not obj
                    ]
                    if ctx_children:
                        seen.add(oid)
                        for c_obj in ctx_children:
                            _visit(c_obj)
                        return
            seen.add(oid)
            out.append(obj)
            return

        seen.add(oid)
        children: list[Any] = []
        for attr in _iter_component_attrs(obj):
            child = getattr(obj, attr, None)
            if child is not None and child is not obj:
                children.append(child)
        comps = getattr(obj, "components", None)
        if isinstance(comps, Mapping):
            for child in comps.values():
                if child is not None and child is not obj:
                    children.append(child)
        if children:
            for child in children:
                _visit(child)
        elif callable(getattr(obj, "close", None)) or callable(getattr(obj, "destroy", None)):
            out.append(obj)

    if target is None:
        for h in iter_live_handles():
            if getattr(h, "_pool_managed", False):
                continue
            _visit(h)
    else:
        _visit(target)
    return out


def _close_open_session_before_unload(obj: Any) -> bool:
    """Close any open session before unloading; return False if closing an open session failed."""
    end_sess = getattr(obj, "end_session", None)
    if callable(end_sess):
        res = end_sess()
        if isinstance(res, tuple) and len(res) >= 2 and not bool(res[1]):
            logger.warning(
                "quantfunc.unload_vram: end_session() failed on %s; skipping unload_vram to avoid BUSY/unsafe unload.",
                type(obj).__name__,
            )
            return False
        return True
    end_if_open = getattr(obj, "end_session_if_open", None)
    if callable(end_if_open):
        res = end_if_open()
        if isinstance(res, tuple) and len(res) >= 2 and not bool(res[1]):
            logger.warning(
                "quantfunc.unload_vram: end_session_if_open() failed on %s; skipping unload_vram to avoid BUSY/unsafe unload.",
                type(obj).__name__,
            )
            return False
        return True
    return True


def _unload_single_target(
    obj: Any,
    *,
    req_bytes: int,
    mode: str,
    device_id: int | None = None,
) -> int:
    # 1. Check reference_audio_pending() FIRST before any end_session_if_open() can clear the flag.
    pending = _is_reference_audio_pending(obj)

    eff_mode = mode
    eff_bytes = req_bytes
    if eff_mode == "release_all" and pending:
        logger.warning(
            "quantfunc.unload_vram(mode='release_all'): skipping destroy/close on %s "
            "because reference audio is pending; downgrading to offload_to_ram.",
            type(obj).__name__,
        )
        eff_mode = "offload_to_ram"
        eff_bytes = QF_UINT64_MAX

    unload_fn = getattr(obj, "unload_vram", None)
    if eff_mode == "release_all":
        if callable(unload_fn):
            bytes_style, accepts_mode, accepts_dev = _inspect_unload_sig(unload_fn)
            if accepts_mode:
                return _invoke_unload_fn(
                    unload_fn,
                    bytes_style=bytes_style,
                    accepts_mode=True,
                    accepts_device_id=accepts_dev,
                    eff_bytes=eff_bytes,
                    eff_mode="release_all",
                    device_id=device_id,
                )
        before = _safe_resident_vram_bytes(obj)
        close_fn = getattr(obj, "close", None)
        destroy_fn = getattr(obj, "destroy", None)
        if callable(close_fn):
            close_fn()
            return before
        if callable(destroy_fn):
            destroy_fn()
            return before
        return 0

    # offload_to_ram path: ALWAYS close any open session before invoking unload_vram(...) to avoid QF_ERR_BUSY.
    if not _close_open_session_before_unload(obj):
        return 0
    if not callable(unload_fn):
        return 0
    bytes_style, accepts_mode, accepts_dev = _inspect_unload_sig(unload_fn)
    return _invoke_unload_fn(
        unload_fn,
        bytes_style=bytes_style,
        accepts_mode=accepts_mode,
        accepts_device_id=accepts_dev,
        eff_bytes=eff_bytes,
        eff_mode="offload_to_ram",
        device_id=device_id,
    )


def _unload_targets_no_finalize(
    target: Any,
    *,
    eff_bytes: int,
    eff_mode: str,
    eff_dev: int | None,
) -> int:
    targets = _expand_targets(target, device_id=eff_dev)
    total_freed = 0
    first_err: BaseException | None = None
    for obj in targets:
        if eff_dev is not None:
            obj_dev = _resolve_obj_device_id(obj)
            if obj_dev is not None and obj_dev != eff_dev:
                continue
        try:
            inner_fn = getattr(obj, "_unload_vram_inner", None)
            if callable(inner_fn):
                total_freed += max(
                    0,
                    int(inner_fn(eff_bytes=eff_bytes, eff_mode=eff_mode, eff_dev=eff_dev) or 0),
                )
            else:
                total_freed += _unload_single_target(
                    obj,
                    req_bytes=eff_bytes,
                    mode=eff_mode,
                    device_id=eff_dev,
                )
        except BaseException as exc:  # noqa: BLE001
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err
    return int(total_freed)


def unload_vram(
    target: Any = None,
    bytes_requested: int | None = None,
    *,
    mode: Any = _UNSET_UNLOAD_MODE,
    device_id: int | None = None,
    release_all: bool | None = None,
) -> int:
    """Offload or release GPU VRAM for a target component, pipeline, container, or all live handles.

    Args:
        target: Optional model, native handle, pipeline, container, or ``None`` (all live handles).
        bytes_requested: Maximum GPU bytes to offload (``None`` means full offload ``QF_UINT64_MAX``).
        mode: ``"offload_to_ram"`` (retain handles for fast reload) or ``"release_all"`` (destroy handles).
        device_id: Optional non-negative CUDA device index filter.
        release_all: Optional backward-compatible boolean alias for ``mode="release_all"`` (``True``)
            or ``mode="offload_to_ram"`` (``False``). Raises ``ValueError`` if conflicting with ``mode``.

    Returns:
        Total GPU bytes reported freed across all matched targets.
    """
    if release_all is not None and not isinstance(release_all, bool):
        raise ValueError(f"unload_vram release_all must be a bool or None, got {release_all!r}")
    if mode is _UNSET_UNLOAD_MODE:
        eff_mode = "release_all" if release_all is True else "offload_to_ram"
    else:
        eff_mode = validate_unload_mode(mode)
        if release_all is not None:
            expected_mode = "release_all" if release_all else "offload_to_ram"
            if eff_mode != expected_mode:
                raise ValueError(
                    f"Conflicting unload_vram arguments: mode={eff_mode!r} vs release_all={release_all!r}"
                )
    eff_bytes = validate_unload_bytes(bytes_requested)
    eff_dev = _validate_device_id(device_id)
    freed = 0
    cleaner_freed = 0
    try:
        freed = _unload_targets_no_finalize(
            target,
            eff_bytes=eff_bytes,
            eff_mode=eff_mode,
            eff_dev=eff_dev,
        )
    finally:
        if target is None:
            cleaner_bytes = (
                max(0, eff_bytes - freed)
                if (eff_mode == "offload_to_ram" and eff_bytes < QF_UINT64_MAX)
                else eff_bytes
            )
            if not (eff_mode == "offload_to_ram" and eff_bytes < QF_UINT64_MAX and cleaner_bytes <= 0):
                cleaner_freed = _run_global_vram_cache_cleaners(
                    mode=eff_mode,
                    device_id=eff_dev,
                    bytes_requested=cleaner_bytes,
                )
        _drain_deferred_raw_c_destroys(suppress_errors=True)
        _best_effort_empty_cuda_cache(eff_dev)
    return int(freed + cleaner_freed)


_VRAM_TELEMETRY_MAX_COMPONENTS: int = 256
_ARCH_NAME_MAX_LEN: int = 128


def _validate_telemetry_device_id(device_id: Any) -> int:
    if device_id is None:
        return -1
    if isinstance(device_id, bool) or not isinstance(device_id, int) or not (-1 <= device_id <= _INT32_MAX):
        raise ValueError(f"get_vram_telemetry device_id must be in [-1, {_INT32_MAX}], got {device_id!r}")
    return int(device_id)


def _classify_fallback_component_kind(handle: Any) -> str:
    name = type(handle).__name__.lower()
    if "clip" in name:
        return "fast_clip"
    if "audio" in name:
        return "audio_vae"
    if "upscal" in name:
        return "upscaler"
    if "vae" in name:
        return "video_vae"
    if "vsr" in name:
        return "vsr"
    arch = getattr(handle, "_model_arch", None) or getattr(handle, "model_arch", None)
    if isinstance(arch, str) and is_vsr_model_arch(arch):
        return "vsr"
    if bool(getattr(handle, "is_vsr_family", False)):
        return "vsr"
    return "dit"


_HOST_RAM_BASE_KEYS: tuple[str, ...] = (
    "total_bytes",
    "available_bytes",
    "commit_available_bytes",
    "has_commit_cap",
    "cgroup_capped",
)
_HOST_RAM_ALL_KEYS: tuple[str, ...] = (*_HOST_RAM_BASE_KEYS, "effective_available_bytes")


def _read_windows_memory_status_readonly() -> dict[str, Any] | None:
    """Query GlobalMemoryStatusEx read-only on Windows (supports unit test mocking via ctypes.windll)."""
    windll = getattr(ctypes, "windll", None)
    kernel32 = getattr(windll, "kernel32", None) if windll is not None else None
    gmse = getattr(kernel32, "GlobalMemoryStatusEx", None) if kernel32 is not None else None
    if not callable(gmse):
        return None

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not gmse(ctypes.byref(stat)):
        return None
    total_b = int(stat.ullTotalPhys)
    avail_b = int(stat.ullAvailPhys)
    commit_b = int(stat.ullAvailPageFile)
    return {
        "total_bytes": total_b,
        "available_bytes": avail_b,
        "commit_available_bytes": commit_b,
        "has_commit_cap": True,
        "effective_available_bytes": min(avail_b, commit_b),
        "cgroup_capped": False,
    }


def _read_cgroup_v2_pair_readonly(max_path: str, cur_path: str) -> int | None:
    try:
        with open(max_path, "r", encoding="ascii") as fh:
            raw_max = fh.read().strip()
        if not raw_max or raw_max == "max":
            return None
        cg_max = int(raw_max)
        if cg_max <= 0:
            return None
        with open(cur_path, "r", encoding="ascii") as fh:
            cg_cur = int(fh.read().strip())
        return max(0, cg_max - max(0, cg_cur))
    except (OSError, ValueError):
        return None


def _resolve_cgroup_v2_dir_readonly(
    proc_cgroup_path: str = "/proc/self/cgroup",
    proc_mountinfo_path: str = "/proc/self/mountinfo",
) -> tuple[str, str] | None:
    """Resolve (mount_root, leaf_dir) for Linux cgroup v2 with commonpath containment guard."""
    rel_path: str | None = None
    try:
        with open(proc_cgroup_path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split(":", 2)
                if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                    rel_path = parts[2]
                    break
    except OSError:
        return None
    if rel_path is None:
        return None
    mount_root = "/sys/fs/cgroup"
    try:
        with open(proc_mountinfo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                sep = line.find(" - ")
                if sep < 0:
                    continue
                pre = line[:sep].split()
                post = line[sep + 3 :].split()
                if len(pre) >= 5 and post and post[0] == "cgroup2":
                    mount_root = pre[4].replace("\\040", " ")
                    break
    except OSError:
        pass
    root_real = os.path.realpath(mount_root)
    rel_clean = rel_path.lstrip("/")
    candidate = os.path.realpath(os.path.join(root_real, rel_clean)) if rel_clean else root_real
    try:
        if os.path.commonpath([root_real, candidate]) != root_real:
            return None
    except ValueError:
        return None
    return root_real, candidate


def _read_cgroup_v2_ram_cap_readonly(
    mem_max_path: str | None = None,
    mem_cur_path: str | None = None,
    *,
    proc_cgroup_path: str = "/proc/self/cgroup",
    proc_mountinfo_path: str = "/proc/self/mountinfo",
) -> tuple[bool, int | None]:
    """Read Linux cgroup v2 memory cap hierarchically without side effects; returns (capped, avail_bytes)."""
    if mem_max_path is not None or mem_cur_path is not None:
        eff_max = mem_max_path or "/sys/fs/cgroup/memory.max"
        eff_cur = mem_cur_path or "/sys/fs/cgroup/memory.current"
        avail = _read_cgroup_v2_pair_readonly(eff_max, eff_cur)
        return (True, avail) if avail is not None else (False, None)

    resolved = _resolve_cgroup_v2_dir_readonly(
        proc_cgroup_path=proc_cgroup_path,
        proc_mountinfo_path=proc_mountinfo_path,
    )
    dirs: list[str] = []
    if resolved is not None:
        root_real, cur_dir = resolved
        while True:
            dirs.append(cur_dir)
            if cur_dir == root_real:
                break
            parent = os.path.dirname(cur_dir)
            if not parent or parent == cur_dir:
                break
            try:
                if os.path.commonpath([root_real, parent]) != root_real:
                    break
            except ValueError:
                break
            cur_dir = parent
    else:
        dirs.append("/sys/fs/cgroup")

    min_avail: int | None = None
    for d in dirs:
        avail = _read_cgroup_v2_pair_readonly(os.path.join(d, "memory.max"), os.path.join(d, "memory.current"))
        if avail is not None:
            min_avail = avail if min_avail is None else min(min_avail, avail)
    if min_avail is None:
        return False, None
    return True, min_avail


def _read_host_ram_with_cgroup_readonly() -> tuple[dict[str, Any], int | None]:
    if sys.platform == "win32":
        try:
            win_info = _read_windows_memory_status_readonly()
            if win_info is not None:
                return win_info, None
        except Exception:  # noqa: BLE001
            pass
        return {
            "total_bytes": None,
            "available_bytes": None,
            "commit_available_bytes": None,
            "has_commit_cap": False,
            "effective_available_bytes": None,
            "cgroup_capped": False,
        }, None

    total_b: int | None = None
    avail_b: int | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_b = int(parts[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_b = int(parts[1]) * 1024
    except (OSError, ValueError):
        pass
    cgroup_capped, cg_avail = _read_cgroup_v2_ram_cap_readonly()
    eff_avail = avail_b
    if cgroup_capped and cg_avail is not None:
        eff_avail = cg_avail if avail_b is None else min(avail_b, cg_avail)
    else:
        cgroup_capped = False
        cg_avail = None
    return {
        "total_bytes": total_b,
        "available_bytes": avail_b,
        "commit_available_bytes": None,
        "has_commit_cap": False,
        "effective_available_bytes": eff_avail,
        "cgroup_capped": cgroup_capped,
    }, cg_avail


def _read_host_ram_readonly() -> dict[str, Any]:
    info, _cg_avail = _read_host_ram_with_cgroup_readonly()
    return info


def _backfill_native_host_ram(payload: dict[str, Any]) -> dict[str, Any]:
    """Backfill missing `host_ram` keys on #97 native telemetry while preserving native 0/False and
    recomputing missing `effective_available_bytes` from the merged base fields."""
    hr = payload.get("host_ram")
    if not isinstance(hr, dict):
        payload["host_ram"] = _read_host_ram_readonly()
        return payload
    if all(k in hr for k in _HOST_RAM_ALL_KEYS):
        return payload

    merged = dict(hr)
    fb, cg_avail = _read_host_ram_with_cgroup_readonly()
    for key in _HOST_RAM_BASE_KEYS:
        if key not in merged:
            merged[key] = fb[key]
    if "effective_available_bytes" not in merged:
        avail = merged.get("available_bytes")
        commit = merged.get("commit_available_bytes")
        has_commit = bool(merged.get("has_commit_cap", False))
        cg_capped = bool(merged.get("cgroup_capped", False))
        eff = avail
        if has_commit and isinstance(commit, int) and not isinstance(commit, bool):
            eff = commit if eff is None else min(eff, commit)
        if cg_capped and isinstance(cg_avail, int) and not isinstance(cg_avail, bool):
            eff = cg_avail if eff is None else min(eff, cg_avail)
        merged["effective_available_bytes"] = eff
    payload["host_ram"] = merged
    return payload


def _collect_cuda_devices_if_initialized(
    device_id: int,
    *,
    live_device_ids: set[int] | frozenset[int] = frozenset(),
) -> tuple[bool, list[dict[str, Any]]]:
    torch_mod = sys.modules.get("torch")
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    is_init_fn = getattr(cuda_mod, "is_initialized", None) if cuda_mod is not None else None
    if not callable(is_init_fn):
        return False, []
    try:
        if not bool(is_init_fn()):
            return False, []
    except Exception:  # noqa: BLE001
        return False, []
    mem_info_fn = getattr(cuda_mod, "mem_get_info", None)
    dev_count_fn = getattr(cuda_mod, "device_count", None)
    if not callable(mem_info_fn):
        return True, []
    try:
        count = int(dev_count_fn()) if callable(dev_count_fn) else 1
    except Exception:  # noqa: BLE001
        return True, []
    if device_id >= 0:
        indices = [device_id] if device_id < count else []
    else:
        # On multi-GPU hosts, only probe current_device() and devices with live handles
        # so idle GPUs do not receive implicit CUDA primary-context creation.
        safe_indices: set[int] = {idx for idx in live_device_ids if 0 <= idx < count}
        cur_dev_fn = getattr(cuda_mod, "current_device", None)
        if callable(cur_dev_fn):
            try:
                cur_idx = cur_dev_fn()
                if isinstance(cur_idx, int) and not isinstance(cur_idx, bool) and 0 <= cur_idx < count:
                    safe_indices.add(cur_idx)
            except Exception:  # noqa: BLE001
                pass
        indices = sorted(safe_indices)
    devices: list[dict[str, Any]] = []
    for idx in indices:
        try:
            free_b, total_b = mem_info_fn(idx)
            free_i = int(free_b)
            total_i = int(total_b)
            devices.append({
                "device_id": idx,
                "total_vram_bytes": total_i,
                "free_vram_bytes": free_i,
                "used_vram_bytes": max(0, total_i - free_i),
                "memory_source": "cuda_runtime",
            })
        except Exception:  # noqa: BLE001
            continue
    return True, devices


def _build_python_fallback_telemetry(device_id: int) -> dict[str, Any]:
    """Read-only degraded telemetry fallback (`telemetry_source == "python_fallback"`).

    Reads cached local handle metadata only: never drains deferred raw C destroys,
    never loads native libraries, and avoids implicit CUDA context creation on
    uninitialized devices (when ``device_id == -1`` on multi-GPU hosts, only
    ``current_device()`` and devices bound to live handles are queried via
    ``torch.cuda.mem_get_info``).
    """
    components: list[dict[str, Any]] = []
    per_dev_sum: dict[int, int] = {}
    live_device_ids: set[int] = set()
    truncated = False
    for h in iter_live_handles_readonly():
        if getattr(h, "_destroying", False) or getattr(h, "_retire_when_idle", False) or getattr(h, "_closed", False):
            continue
        raw_dev = getattr(h, "device_id", None)
        if not isinstance(raw_dev, int) or isinstance(raw_dev, bool) or raw_dev < 0:
            raw_dev = getattr(h, "_device_id", 0)
        h_dev = int(raw_dev) if isinstance(raw_dev, int) and not isinstance(raw_dev, bool) and raw_dev >= 0 else 0
        if device_id >= 0 and h_dev != device_id:
            continue
        live_device_ids.add(h_dev)
        if len(components) >= _VRAM_TELEMETRY_MAX_COMPONENTS:
            truncated = True
            break
        arch_id = ""
        for attr in ("model_arch", "_model_arch", "vae_arch", "_vae_arch", "arch", "_arch"):
            val = getattr(h, attr, None)
            if isinstance(val, str) and val.strip():
                arch_id = val.strip()[:_ARCH_NAME_MAX_LEN]
                break
        res_b = 0
        for attr in ("_last_resident_vram_bytes", "_cached_resident_vram_bytes", "last_resident_vram_bytes"):
            val = getattr(h, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                res_b = int(val)
                break
        per_dev_sum[h_dev] = per_dev_sum.get(h_dev, 0) + res_b
        active_calls = getattr(h, "_active_native_calls", 0)
        in_flight = bool(isinstance(active_calls, int) and not isinstance(active_calls, bool) and active_calls > 0)
        components.append({
            "handle_id": f"py:{type(h).__name__}:{id(h):x}",
            "component_kind": _classify_fallback_component_kind(h),
            "arch_id": arch_id,
            "device_id": h_dev,
            "device_ids": [h_dev],
            "per_device_resident_vram_bytes": {str(h_dev): res_b},
            "resident_vram_bytes": res_b,
            "evictable_bytes": 0,
            "in_flight": in_flight,
            "snapshot_stale": True,
        })

    cuda_initialized, devices = _collect_cuda_devices_if_initialized(
        device_id,
        live_device_ids=live_device_ids,
    )
    for dev in devices:
        did = dev.get("device_id")
        if isinstance(did, int):
            dev["qf_component_resident_sum_bytes"] = per_dev_sum.get(did, 0)

    return {
        "schema_version": 1,
        "telemetry_source": "python_fallback",
        "device_id": device_id,
        "truncated": truncated,
        "cuda_initialized": cuda_initialized,
        "devices": devices,
        "components": components,
        "host_ram": _read_host_ram_readonly(),
        "timestamp_unix_ms": int(time.time() * 1000),
    }


def get_vram_telemetry(device_id: int | None = None, *, lib: Any = None) -> dict[str, Any]:
    """Query fresh per-component VRAM telemetry without loading libraries or draining deferred destroys.

    Uses Engine C-API #97 (``qf_get_vram_telemetry_json``) when available on *lib* (or an
    already-loaded native library); otherwise falls back to a zero-side-effect read-only
    snapshot (``telemetry_source == "python_fallback"``).
    """
    eff_dev = _validate_telemetry_device_id(device_id)
    if lib is not None:
        target_lib = lib
    else:
        from quantfunc.native import loader as _loader

        target_lib = _loader._LIB
    if target_lib is not None:
        res = call_vram_telemetry_json(target_lib, eff_dev)
        if res is not None:
            return _backfill_native_host_ram(res)
    return _build_python_fallback_telemetry(eff_dev)


__all__ = [
    "PUBLIC_PIPELINE_COMPONENT_ATTRS",
    "VALID_UNLOAD_MODES",
    "cleanup_on_oom",
    "get_vram_telemetry",
    "register_vram_cache_cleaner",
    "unload_vram",
    "validate_unload_bytes",
    "validate_unload_mode",
]
