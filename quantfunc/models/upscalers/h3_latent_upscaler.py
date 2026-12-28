"""Pure-PyTorch 2D/3D neural latent upscaler for MiniMax-H3 two-stage workflows.

Supports both 2D (``VideoLatentResizer``) and 3D (``LatentResizer3D``)
checkpoints auto-detected from safetensors headers, always running in FP32 by
default to protect GroupNorm stability across GPU and CPU devices.
Zero top-level optional-dependency imports (``huggingface_hub`` and
``safetensors`` are imported lazily only when resolving/loading checkpoints).
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import inspect
import json
import logging
import math
import os
import re
import stat
import struct
import sys
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from quantfunc.core import checkpoint as _ckpt
from quantfunc.core import co_residency as _co_res
from quantfunc.core import memory as _memory
from quantfunc.core.config import (
    AuthConfig,
    ParallelConfig,
    default_cache_dir,
    normalize_parallel_config,
    resolve_vram_budget_mb,
    sync_native_auth_config,
)
from quantfunc.native.capi import QF_UINT64_MAX

_log = logging.getLogger(__name__)

DEFAULT_H3_UPSCALER_REPO: str = "LBH-123-AI/Minimax_h3_latent_Upscaler"
DEFAULT_H3_3D_UPSCALER_SUBFOLDER: str = "minimax_h3_latent_upscaler_3d_conv_v1"
DEFAULT_H3_3D_UPSCALER_FILENAME: str = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
DEFAULT_H3_UPSCALER_SUBFOLDER: str = DEFAULT_H3_3D_UPSCALER_SUBFOLDER
DEFAULT_H3_UPSCALER_FILENAME: str = DEFAULT_H3_3D_UPSCALER_FILENAME
VALID_UPSCALER_BACKENDS: tuple[str, ...] = ("auto", "python", "native")
_CUDA_STREAM_LEGACY: int = 1
_GN_GROUP_MAX: int = 32

# 24-channel MiniMax-H3 video VAE latent normalization statistics
H3_LATENTS_MEAN: tuple[float, ...] = (
    0.858090341091156,
    -0.9606591463088989,
    1.0661640167236328,
    -0.5090325474739075,
    -0.2727581858634949,
    -1.3675414323806763,
    -0.2553254961967468,
    -0.26907554268836975,
    -0.5376840829849243,
    -0.0464097298681736,
    0.6657370328903198,
    0.19690127670764923,
    -0.5460608005523682,
    -0.4035342037677765,
    -0.23683024942874908,
    0.25928452610969543,
    -0.30133944749832153,
    0.211341992020607,
    -1.1206848621368408,
    0.3581933379173279,
    -0.04225143790245056,
    0.2604829967021942,
    0.22864092886447906,
    0.7056031823158264,
)

H3_LATENTS_STD: tuple[float, ...] = (
    1.2223774194717407,
    1.2767263650894165,
    1.68317747116088865,
    1.7549455165863037,
    1.5636216402053833,
    2.194143533706665,
    0.96531379222869875,
    1.05698859691619875,
    0.841948926448822,
    0.7729952931404114,
    1.8955937623977661,
    0.946841835975647,
    0.7996809482574463,
    0.44988900423049925,
    0.7197399735450745,
    0.69362932443618775,
    2.961095094680786,
    2.7694199085235595,
    3.0496184825897215,
    2.1088054180145265,
    3.276226282119751,
    3.1627357006073,
    2.28168129920959475,
    2.6127843856811525,
)

SHARPNESS_MIN: int = 1
SHARPNESS_MAX: int = 6
SHARPNESS_DEFAULT: int = 1
DEFAULT_CHUNK_FRAMES: int = 32
_DEFAULT_3D_CHUNK_FRAMES: int = 24
_MIN_ADAPTIVE_CHUNK_FRAMES: int = 4
_CANVAS_MULTIPLE: int = 32
_DEFAULT_SPATIAL_COMPRESSION: int = 16
_MAX_MODEL_CACHE_ENTRIES: int = 1
_MAX_SAFETENSORS_HEADER_BYTES: int = 64 << 20

# Anti-DoS structural upper bounds (permit official 512ch 3D and 640ch 2D weights)
_MAX_IN_CHANNELS: int = 256
_MAX_CHANNELS: int = 1024
_MAX_EMBED_DIM: int = 1024
_MAX_BLOCKS: int = 32
_ALLOWED_TEMPORAL_KERNELS: frozenset[int] = frozenset({1, 3, 5, 7})
_CUDA_HEADROOM_BYTES: int = 512 << 20

_ALLOWED_SAFETENSORS_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32", "F8_E4M3", "F8_E5M2"})
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_IN_BLOCK_RE = re.compile(r"^resizer\.in_blocks\.(\d+)\.")
_OUT_BLOCK_RE = re.compile(r"^resizer\.out_blocks\.(\d+)\.")
_IN_BLOCK_3D_RE = re.compile(r"^in_blocks\.(\d+)\.")
_OUT_BLOCK_3D_RE = re.compile(r"^out_blocks\.(\d+)\.")
_NN_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "FourierScaleEmbedding2D",
        "ResBlockEmb",
        "TemporalConv",
        "LatentResizer",
        "VideoLatentResizer",
        "ResBlockEmb3D",
        "TemporalConv3D",
        "LatentResizer3D",
    }
)

_NN_CLASSES: dict[str, type[Any]] | None = None
_NN_LOCK = threading.Lock()
_MODEL_CACHE: OrderedDict[tuple[str, int, int, str], Any] = OrderedDict()
_MODEL_CACHE_LOCK = threading.Lock()

_MAX_NATIVE_UPSCALER_CACHE_ENTRIES: int = 2
_UPSCALER_MIB_SHIFT: int = 20
_UPSCALER_DEFAULT_WEIGHT_BYTES: int = 700 << 20        # ~700 MiB fallback
_UPSCALER_FALSY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})

_BG_UPSCALER_PRELOAD_LOCK = threading.Lock()
_BG_UPSCALER_UNLOAD_EPOCH: int = 0
_BG_UPSCALER_DEVICE_UNLOAD_EPOCHS: dict[int, int] = {}
_BG_UPSCALER_FLIGHTS: dict[tuple[Any, ...], dict[str, Any]] = {}


@dataclass
class _NativeUpscalerPoolEntry:
    handle: Any
    device_id: int
    lock: threading.Lock
    retired: bool = False
    poisoned: bool = False
    borrow_count: int = 0


_NATIVE_UPSCALER_CACHE: OrderedDict[tuple[Any, ...], _NativeUpscalerPoolEntry] = OrderedDict()
_NATIVE_UPSCALER_CACHE_LOCK = threading.Lock()


def _auth_fingerprint_sha256(eff_auth: Any, device_id: int) -> str:
    if isinstance(eff_auth, AuthConfig):
        key_hash = hashlib.sha256((eff_auth.api_key or "").encode("utf-8")).hexdigest()
        payload = {
            "url": (eff_auth.server_url or "").strip(),
            "key_sha256": key_hash,
            "cache_dir": (eff_auth.cache_dir or "").strip(),
            "promo": (eff_auth.plugin_promo_code or "").strip(),
            "fallbacks": list(eff_auth.fallback_endpoints or ()),
            "device_id": int(device_id),
        }
    else:
        payload = {"default": True, "device_id": int(device_id)}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _safe_upscaler_resident_bytes(handle: Any) -> int:
    fn = getattr(handle, "resident_vram_bytes", None)
    if callable(fn):
        try:
            val = int(fn() or 0)
            if val >= 0:
                return val
        except Exception:  # noqa: BLE001
            pass
    return _UPSCALER_DEFAULT_WEIGHT_BYTES


def _effective_upscaler_vram_budget_mb(node_budget_mb: int) -> int:
    from quantfunc.models.vsr import effective_vram_budget_mb  # noqa: PLC0415

    return effective_vram_budget_mb(node_budget_mb)


def _should_keep_native_upscaler_resident(
    run_dev: torch.device,
    *,
    vram_budget_mb: int,
    upscaler_bytes: int,
    next_stage_vram_need_bytes: int | None,
    known_active_reserve_bytes: int = 0,
    pending_inflight_reserve_bytes: int = 0,
    candidate_already_resident: bool = True,
    dxgi_dedicated_avail_bytes: int | None = None,
    lib: Any = None,
) -> bool:
    raw_keep = (os.environ.get("QF_UPSCALER_KEEP_RESIDENT") or "").strip().lower()
    if raw_keep in _UPSCALER_FALSY_ENV_VALUES:
        return False
    if run_dev.type != "cuda":
        return False
    cuda_mod = getattr(torch, "cuda", None)
    if cuda_mod is None or not callable(getattr(cuda_mod, "mem_get_info", None)):
        return False
    try:
        idx = int(run_dev.index) if run_dev.index is not None else int(cuda_mod.current_device())
    except Exception:  # noqa: BLE001
        return False
    eff_budget_mb = _effective_upscaler_vram_budget_mb(vram_budget_mb)
    cand_b = max(int(upscaler_bytes or 0), _UPSCALER_DEFAULT_WEIGHT_BYTES)
    return _co_res.can_admit_co_residency(
        idx,
        candidate_bytes=cand_b,
        known_active_reserve_bytes=max(0, int(known_active_reserve_bytes or 0)),
        pending_inflight_reserve_bytes=max(0, int(pending_inflight_reserve_bytes or 0)),
        next_stage_need_bytes=next_stage_vram_need_bytes,
        unknown_next_stage=(next_stage_vram_need_bytes is None),
        candidate_already_resident=bool(candidate_already_resident),
        vram_budget_mb=eff_budget_mb,
        torch_mod=torch,
        dxgi_dedicated_avail_bytes=dxgi_dedicated_avail_bytes,
        lib=lib,
        require_cuda_available=False,
    )


def cancel_bg_upscaler_preload(*, device_id: int | None = None, wait: bool = True, timeout_s: float = 5.0) -> bool:
    """Bump unload epoch (global or per-device), cancel active SDK background upscaler preloads, and join up to `timeout_s`."""
    global _BG_UPSCALER_UNLOAD_EPOCH
    targets: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    with _BG_UPSCALER_PRELOAD_LOCK:
        if device_id is None:
            _BG_UPSCALER_UNLOAD_EPOCH += 1
        else:
            dev_key = int(device_id)
            _BG_UPSCALER_DEVICE_UNLOAD_EPOCHS[dev_key] = _BG_UPSCALER_DEVICE_UNLOAD_EPOCHS.get(dev_key, 0) + 1
        for fkey, fl in list(_BG_UPSCALER_FLIGHTS.items()):
            if device_id is not None and fl.get("dev_id") != int(device_id):
                continue
            fl["cancel_ev"].set()
            targets.append((fkey, fl))
    all_stopped = True
    cur_t = threading.current_thread()
    eff_to = max(0.0, float(timeout_s))
    for fkey, fl in targets:
        th = fl.get("thread")
        if wait and th is not None and th is not cur_t:
            th.join(timeout=eff_to)
        alive = bool(th is not None and th.is_alive())
        if alive:
            all_stopped = False
        with _BG_UPSCALER_PRELOAD_LOCK:
            if not alive and _BG_UPSCALER_FLIGHTS.get(fkey) is fl:
                _BG_UPSCALER_FLIGHTS.pop(fkey, None)
    return all_stopped


def wait_bg_upscaler_preload(*, device_id: int | None = None, timeout_s: float = 5.0) -> bool:
    """Wait for active SDK background upscaler preload flights on `device_id`."""
    with _BG_UPSCALER_PRELOAD_LOCK:
        flights = [
            fl
            for fl in _BG_UPSCALER_FLIGHTS.values()
            if device_id is None or fl.get("dev_id") == int(device_id)
        ]
    all_done = True
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    for fl in flights:
        rem = max(0.0, deadline - time.monotonic())
        if not fl["done_ev"].wait(timeout=rem):
            all_done = False
    return all_done


def _mark_handle_retire_when_idle(handle: Any) -> None:
    lock = getattr(handle, "_destroy_lock", None)
    try:
        if lock is not None:
            with lock:
                handle._retire_when_idle = True
        else:
            handle._retire_when_idle = True
    except Exception:  # noqa: BLE001
        pass


def _destroy_upscaler_handle_best_effort(handle: Any) -> int:
    res_before = 0
    rfn = getattr(handle, "resident_vram_bytes", None)
    if callable(rfn):
        try:
            res_before = max(0, int(rfn() or 0))
        except Exception:  # noqa: BLE001
            res_before = 0
    dfn = getattr(handle, "destroy", None)
    if callable(dfn):
        try:
            dfn()
        except Exception as exc:  # noqa: BLE001
            _log.debug("NativeUpscalerHandle destroy during pool eviction failed: %s", exc)
    return res_before


def _clean_native_upscaler_cache(
    mode: str,
    device_id: int | None,
    bytes_requested: int = QF_UINT64_MAX,
) -> int:
    cancel_bg_upscaler_preload(device_id=device_id, wait=True)
    total_freed = 0
    if mode == "release_all":
        destroy_now: list[_NativeUpscalerPoolEntry] = []
        with _NATIVE_UPSCALER_CACHE_LOCK:
            keys = [
                k
                for k, e in _NATIVE_UPSCALER_CACHE.items()
                if device_id is None or e.device_id == device_id
            ]
            for k in keys:
                entry = _NATIVE_UPSCALER_CACHE.pop(k)
                entry.retired = True
                if entry.borrow_count == 0:
                    destroy_now.append(entry)
                # Active borrower (borrow_count > 0) owns the handle until its finally: block
                # decrements borrow_count to 0 and destroys entry.handle cleanly without aborting
                # the in-flight execution.
        for entry in destroy_now:
            total_freed += _destroy_upscaler_handle_best_effort(entry.handle)
        return int(total_freed)

    if mode == "offload_to_ram":
        req_bytes = int(bytes_requested)
        if req_bytes <= 0:
            return 0
        remaining = req_bytes
        candidates: list[tuple[tuple[Any, ...], _NativeUpscalerPoolEntry]] = []
        with _NATIVE_UPSCALER_CACHE_LOCK:
            for k, entry in list(_NATIVE_UPSCALER_CACHE.items()):
                if device_id is not None and entry.device_id != device_id:
                    continue
                if entry.retired or entry.poisoned or entry.borrow_count > 0:
                    continue
                acq = getattr(entry.handle, "acquire_borrow", None)
                if callable(acq) and not acq():
                    continue
                entry.borrow_count += 1
                candidates.append((k, entry))
        for k, entry in candidates:
            destroy_after = False
            got_lock = entry.lock.acquire(blocking=False)
            try:
                if got_lock and not entry.retired and not entry.poisoned and (req_bytes == QF_UINT64_MAX or remaining > 0):
                    ul_fn = getattr(entry.handle, "unload_vram", None)
                    if callable(ul_fn):
                        # C-API fromCapiReloadableBytes: 0 = fullEvict (keeps CPU RAM backup),
                        # (0, QF_UINT64_MAX) = EvictUpToBytes(remaining), QF_UINT64_MAX = releaseAll.
                        call_req = 0 if req_bytes == QF_UINT64_MAX else remaining
                        try:
                            freed = int(ul_fn(call_req) or 0)
                            if freed > 0:
                                total_freed += freed
                                if req_bytes < QF_UINT64_MAX:
                                    remaining = max(0, remaining - freed)
                        except Exception as exc:  # noqa: BLE001
                            _log.debug("NativeUpscalerHandle offload_to_ram unload_vram(%d) failed: %s", call_req, exc)
                            with _NATIVE_UPSCALER_CACHE_LOCK:
                                entry.poisoned = True
                                entry.retired = True
                                if _NATIVE_UPSCALER_CACHE.get(k) is entry:
                                    _NATIVE_UPSCALER_CACHE.pop(k, None)
            finally:
                if got_lock:
                    entry.lock.release()
                with _NATIVE_UPSCALER_CACHE_LOCK:
                    entry.borrow_count = max(0, entry.borrow_count - 1)
                    if entry.borrow_count == 0 and (entry.retired or entry.poisoned):
                        destroy_after = True
                rel = getattr(entry.handle, "release_borrow", None)
                if callable(rel):
                    try:
                        rel()
                    except Exception:  # noqa: BLE001
                        pass
                if destroy_after:
                    _destroy_upscaler_handle_best_effort(entry.handle)
        return int(total_freed)

    return 0


def _create_fn_accepts_pool_managed(create_fn: Any) -> bool:
    try:
        sig = inspect.signature(create_fn)
        for p in sig.parameters.values():
            if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "_pool_managed":
                return True
    except (TypeError, ValueError):
        pass
    return False


def _validate_sharpness(sharpness: Any) -> int:
    if isinstance(sharpness, bool) or not isinstance(sharpness, int):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: sharpness must be an int in "
            f"[{SHARPNESS_MIN}, {SHARPNESS_MAX}], got {sharpness!r}."
        )
    if sharpness < SHARPNESS_MIN or sharpness > SHARPNESS_MAX:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: sharpness={sharpness} must be in "
            f"[{SHARPNESS_MIN}, {SHARPNESS_MAX}]."
        )
    return int(sharpness)


def _validate_hf_path_part(
    value: Any,
    label: str,
    *,
    allow_empty: bool = False,
    require_safetensors: bool = False,
) -> str:
    if value is None and allow_empty:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"MiniMax-H3 neural upscaler: {label} must be a string, got {type(value).__name__}.")
    if "\x00" in value:
        raise ValueError(f"MiniMax-H3 neural upscaler: {label} must not contain NUL bytes.")
    if value == "":
        if allow_empty:
            return ""
        raise ValueError(f"MiniMax-H3 neural upscaler: {label} must not be empty.")
    if value != value.strip():
        raise ValueError(
            f"MiniMax-H3 neural upscaler: {label} must not have leading/trailing whitespace: {value!r}."
        )
    if _DRIVE_PREFIX_RE.match(value) or value.startswith(("/", "\\")) or "\\" in value:
        raise ValueError(f"MiniMax-H3 neural upscaler: invalid {label}: {value!r}.")
    parts = value.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            raise ValueError(f"MiniMax-H3 neural upscaler: invalid path segment in {label}: {value!r}.")
    if require_safetensors:
        base = parts[-1]
        if not base.lower().endswith(".safetensors"):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: {label} must end with '.safetensors', got {value!r}."
            )
        stem = base[: -len(".safetensors")]
        if not stem or not stem.strip():
            raise ValueError(
                f"MiniMax-H3 neural upscaler: {label} must have a non-empty stem, got {value!r}."
            )
    return value


def _assert_regular_file(path: str, label_path: str | None = None) -> os.stat_result:
    display = label_path if label_path is not None else path
    if os.path.islink(path) and not os.path.exists(path):
        raise ValueError(f"MiniMax-H3 neural upscaler: checkpoint path is a broken symlink: {display!r}.")
    real_path = os.path.realpath(path)
    if not os.path.exists(real_path):
        raise FileNotFoundError(f"MiniMax-H3 neural upscaler: checkpoint not found: {display!r}.")
    try:
        st = os.stat(real_path)
    except OSError as exc:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: cannot stat checkpoint {display!r}: {exc}."
        ) from exc
    if not stat.S_ISREG(st.st_mode) or not os.path.isfile(real_path):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: checkpoint path is not a regular file: {display!r}."
        )
    return st


def _validate_local_safetensors_file(candidate: str) -> Path:
    if "\x00" in candidate:
        raise ValueError("MiniMax-H3 neural upscaler: model_path must not contain NUL bytes.")
    if os.path.islink(candidate) and not os.path.exists(candidate):
        raise ValueError(f"MiniMax-H3 neural upscaler: broken symlink {candidate!r}.")
    if os.path.isdir(candidate):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: path resolves to a directory, expected a .safetensors file: {candidate!r}."
        )
    if not candidate.lower().endswith(".safetensors"):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: checkpoint must end with '.safetensors', got {candidate!r}."
        )
    base = os.path.basename(candidate)
    stem = base[: -len(".safetensors")]
    if not stem or not stem.strip():
        raise ValueError(
            f"MiniMax-H3 neural upscaler: checkpoint must have a non-empty filename stem, got {candidate!r}."
        )
    _assert_regular_file(candidate, label_path=candidate)
    return Path(candidate)


def _looks_like_hf_repo_id(raw_path: str, was_pathlike: bool) -> bool:
    if was_pathlike:
        return False
    if raw_path.startswith(("/", "\\", ".", "~")) or _DRIVE_PREFIX_RE.match(raw_path):
        return False
    if "\\" in raw_path or raw_path.lower().endswith(".safetensors"):
        return False
    parts = raw_path.split("/")
    if len(parts) != 2:
        return False
    return all(seg not in ("", ".", "..") for seg in parts)


def resolve_h3_upscaler_path(
    model_path: str | os.PathLike[str] | None = None,
    *,
    repo_id: str = DEFAULT_H3_UPSCALER_REPO,
    subfolder: str = DEFAULT_H3_UPSCALER_SUBFOLDER,
    filename: str = DEFAULT_H3_UPSCALER_FILENAME,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve a local ``.safetensors`` file/directory or download default 3D v1 weights from HF Hub."""
    eff_repo_id = _validate_hf_path_part(repo_id, "repo_id")
    eff_subfolder = _validate_hf_path_part(subfolder, "subfolder", allow_empty=True)
    eff_filename = _validate_hf_path_part(filename, "filename", require_safetensors=True)

    if model_path is not None:
        was_pathlike = isinstance(model_path, os.PathLike)
        if not isinstance(model_path, str | os.PathLike):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: model_path must be a str or PathLike, got {type(model_path).__name__}."
            )
        raw_path = os.fspath(model_path)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("MiniMax-H3 neural upscaler: model_path must be a non-empty path.")
        if "\x00" in raw_path:
            raise ValueError("MiniMax-H3 neural upscaler: model_path must not contain NUL bytes.")

        expanded = os.path.expanduser(raw_path)
        if os.path.lexists(expanded):
            if os.path.islink(expanded) and not os.path.exists(expanded):
                raise ValueError(f"MiniMax-H3 neural upscaler: broken symlink {raw_path!r}.")
            if os.path.isdir(expanded):
                candidates = [os.path.join(expanded, eff_filename)]
                if eff_subfolder:
                    candidates.append(os.path.join(expanded, eff_subfolder, eff_filename))
                for cand in candidates:
                    if os.path.lexists(cand):
                        return _validate_local_safetensors_file(cand)
                entries = sorted(
                    os.path.join(expanded, name)
                    for name in os.listdir(expanded)
                    if name.lower().endswith(".safetensors")
                )
                if len(entries) == 1:
                    return _validate_local_safetensors_file(entries[0])
                if len(entries) > 1:
                    raise ValueError(
                        f"MiniMax-H3 neural upscaler: multiple .safetensors files in directory {raw_path!r}; "
                        f"specify the exact file path or filename."
                    )
                raise FileNotFoundError(
                    f"MiniMax-H3 neural upscaler: no .safetensors checkpoint found in directory {raw_path!r}."
                )
            return _validate_local_safetensors_file(expanded)

        if _looks_like_hf_repo_id(raw_path, was_pathlike=was_pathlike):
            eff_repo_id = _validate_hf_path_part(raw_path, "repo_id")
        else:
            if not raw_path.lower().endswith(".safetensors") and "." in os.path.basename(raw_path):
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: checkpoint must end with '.safetensors', got {raw_path!r}."
                )
            raise FileNotFoundError(
                f"MiniMax-H3 neural upscaler: local checkpoint not found: {raw_path!r}."
            )

    if cache_dir is not None:
        raw_cache = os.fspath(cache_dir)
        if "\x00" in raw_cache:
            raise ValueError("MiniMax-H3 neural upscaler: cache_dir must not contain NUL bytes.")
        eff_cache_dir = Path(os.path.expanduser(raw_cache))
    else:
        eff_cache_dir = Path(default_cache_dir()) / "upscalers"

    env_offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    eff_local_only = bool(local_files_only or env_offline)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download MiniMax-H3 neural latent upscaler weights. "
            "Install with `pip install quantfunc[hf]` or pass a local `model_path`."
        ) from exc

    dl_kwargs: dict[str, Any] = {
        "repo_id": eff_repo_id,
        "filename": eff_filename,
        "cache_dir": str(eff_cache_dir),
        "local_files_only": eff_local_only,
    }
    if eff_subfolder:
        dl_kwargs["subfolder"] = eff_subfolder

    downloaded = hf_hub_download(**dl_kwargs)
    return _validate_local_safetensors_file(str(downloaded))


def _read_safetensors_header(path: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Read and validate safetensors JSON header after verifying regular file status."""
    real_path = os.path.realpath(path)
    st_pre = _assert_regular_file(real_path, label_path=path)
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    cache_hit = False
    cache_key: tuple[str, int, int, int, int] | None = None
    fst_pre: os.stat_result | None = None
    fst_post: os.stat_result | None = None
    header_len = 0
    st_size = 0
    header: Any = None
    try:
        fd = os.open(real_path, flags)
        try:
            fst_pre = os.fstat(fd)
            if not stat.S_ISREG(fst_pre.st_mode):
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: checkpoint is not a regular file: {path!r}."
                )
            fh = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            st_size = int(fst_pre.st_size)
            pre_s4 = _ckpt._stat4(st_pre)
            fst_pre_s4 = _ckpt._stat4(fst_pre)
            cache_key = _ckpt._make_st_header_cache_key(real_path, fst_pre)
            cached = (
                _ckpt._get_cached_st_header(cache_key)
                if cache_key is not None and pre_s4 == fst_pre_s4
                else None
            )
            if cached is not None:
                header, _data_base, _data_size, _ov, header_len = cached
                if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    raise ValueError(
                        f"MiniMax-H3 neural upscaler: invalid safetensors header size {header_len} bytes "
                        f"(allowed 1..{_MAX_SAFETENSORS_HEADER_BYTES})."
                    )
                if 8 + header_len > st_size:
                    raise ValueError(
                        "MiniMax-H3 neural upscaler: safetensors header exceeds file size."
                    )
                cache_hit = True
            else:
                raw_len = fh.read(8)
                if len(raw_len) < 8:
                    raise ValueError(
                        "MiniMax-H3 neural upscaler: truncated safetensors header (< 8 bytes)."
                    )
                try:
                    header_len = struct.unpack("<Q", raw_len)[0]
                except struct.error as exc:
                    raise ValueError(
                        f"MiniMax-H3 neural upscaler: malformed safetensors header length: {exc}."
                    ) from exc
                if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    raise ValueError(
                        f"MiniMax-H3 neural upscaler: invalid safetensors header size {header_len} bytes "
                        f"(allowed 1..{_MAX_SAFETENSORS_HEADER_BYTES})."
                    )
                if 8 + header_len > st_size:
                    raise ValueError(
                        "MiniMax-H3 neural upscaler: safetensors header exceeds file size."
                    )
                raw_hdr = fh.read(header_len)
                if len(raw_hdr) != header_len:
                    raise ValueError(
                        "MiniMax-H3 neural upscaler: incomplete safetensors header read."
                    )
                fst_post = os.fstat(fh.fileno())
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: failed to read safetensors file: {exc}."
        ) from exc

    if not cache_hit:
        try:
            header = json.loads(raw_hdr.decode("utf-8"), parse_constant=_ckpt._reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: corrupt safetensors JSON header: {exc}."
            ) from exc

    if not isinstance(header, dict):
        raise ValueError("MiniMax-H3 neural upscaler: safetensors header must be a JSON object.")

    meta: dict[str, tuple[str, tuple[int, ...]]] = {}
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: malformed safetensors tensor entry {key!r}."
            )
        dtype = entry.get("dtype")
        if not isinstance(dtype, str) or dtype not in _ALLOWED_SAFETENSORS_DTYPES:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: unsupported tensor dtype {dtype!r} for {key!r} "
                f"(expected one of {sorted(_ALLOWED_SAFETENSORS_DTYPES)})."
            )
        shape = entry.get("shape")
        if not isinstance(shape, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
        ):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: malformed tensor shape {shape!r} for {key!r}."
            )
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or 8 + header_len + offsets[1] > st_size
        ):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: invalid data_offsets {offsets!r} for {key!r}."
            )
        meta[key] = (dtype, tuple(shape))

    if not meta:
        raise ValueError("MiniMax-H3 neural upscaler: safetensors file contains no tensors.")

    if (
        not cache_hit
        and cache_key is not None
        and fst_pre is not None
        and fst_post is not None
        and _ckpt._stat4(st_pre) == _ckpt._stat4(fst_pre) == _ckpt._stat4(fst_post)
    ):
        _ckpt._put_cached_st_header(
            cache_key,
            header,
            8 + header_len,
            st_size - (8 + header_len),
            offsets_validated=False,
            raw_hdr_len=header_len,
        )
    return meta


def _validate_arch_limits(cfg: dict[str, Any]) -> None:
    """Enforce anti-DoS structural upper bounds before loading checkpoint tensors."""
    in_ch = int(cfg["in_channels"])
    ch = int(cfg["channels"])
    emb_dim = int(cfg["embed_dim"])
    in_blocks = int(cfg["in_blocks"])
    out_blocks = int(cfg["out_blocks"])
    temporal_every = int(cfg["temporal_every"])
    temporal_kernel = int(cfg["temporal_kernel"])

    if not (1 <= in_ch <= _MAX_IN_CHANNELS):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: in_channels={in_ch} exceeds allowed range [1, {_MAX_IN_CHANNELS}]."
        )
    if not (1 <= ch <= _MAX_CHANNELS):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: channels={ch} exceeds allowed range [1, {_MAX_CHANNELS}]."
        )
    if not (1 <= emb_dim <= _MAX_EMBED_DIM):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: embed_dim={emb_dim} exceeds allowed range [1, {_MAX_EMBED_DIM}]."
        )
    if not (1 <= in_blocks <= _MAX_BLOCKS):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: in_blocks={in_blocks} exceeds allowed range [1, {_MAX_BLOCKS}]."
        )
    if not (1 <= out_blocks <= _MAX_BLOCKS):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: out_blocks={out_blocks} exceeds allowed range [1, {_MAX_BLOCKS}]."
        )
    if temporal_every > 0 and temporal_kernel not in _ALLOWED_TEMPORAL_KERNELS:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: temporal_kernel={temporal_kernel} must be one of "
            f"{sorted(_ALLOWED_TEMPORAL_KERNELS)}."
        )


def _build_expected_shapes(cfg: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Build exact expected key -> shape map for the validated 2D architecture."""
    in_ch = cfg["in_channels"]
    ch = cfg["channels"]
    emb_dim = cfg["embed_dim"]
    emb_in = 4 * cfg["num_frequencies"] + cfg["tier_dim"]
    expected: dict[str, tuple[int, ...]] = {
        "resizer.embed.linear.0.weight": (emb_dim, emb_in),
        "resizer.embed.linear.0.bias": (emb_dim,),
        "resizer.embed.linear.2.weight": (emb_dim, emb_dim),
        "resizer.embed.linear.2.bias": (emb_dim,),
        "resizer.conv_in.weight": (ch, in_ch, 3, 3),
        "resizer.conv_in.bias": (ch,),
        "resizer.norm_out.weight": (ch,),
        "resizer.norm_out.bias": (ch,),
        "resizer.conv_out.weight": (in_ch, ch, 3, 3),
        "resizer.conv_out.bias": (in_ch,),
    }
    for prefix, count in (
        ("resizer.in_blocks", cfg["in_blocks"]),
        ("resizer.out_blocks", cfg["out_blocks"]),
    ):
        for i in range(count):
            expected[f"{prefix}.{i}.in_layers.0.weight"] = (ch,)
            expected[f"{prefix}.{i}.in_layers.0.bias"] = (ch,)
            expected[f"{prefix}.{i}.in_layers.2.weight"] = (ch, ch, 3, 3)
            expected[f"{prefix}.{i}.in_layers.2.bias"] = (ch,)
            expected[f"{prefix}.{i}.emb_layers.1.weight"] = (2 * ch, emb_dim)
            expected[f"{prefix}.{i}.emb_layers.1.bias"] = (2 * ch,)
            expected[f"{prefix}.{i}.out_norm.weight"] = (ch,)
            expected[f"{prefix}.{i}.out_norm.bias"] = (ch,)
            expected[f"{prefix}.{i}.out_layers.2.weight"] = (ch, ch, 3, 3)
            expected[f"{prefix}.{i}.out_layers.2.bias"] = (ch,)
    if cfg["temporal_every"] > 0:
        tk = cfg["temporal_kernel"]
        for j in (0, 1):
            expected[f"temporal_blocks.{j}.norm.weight"] = (ch,)
            expected[f"temporal_blocks.{j}.norm.bias"] = (ch,)
            expected[f"temporal_blocks.{j}.dwconv.weight"] = (ch, 1, tk, 1, 1)
            expected[f"temporal_blocks.{j}.dwconv.bias"] = (ch,)
            expected[f"temporal_blocks.{j}.pwconv.weight"] = (ch, ch, 1, 1, 1)
            expected[f"temporal_blocks.{j}.pwconv.bias"] = (ch,)
    return expected


def _build_expected_shapes_3d(cfg: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Build exact expected key -> shape map for the validated 3D LatentResizer3D architecture."""
    in_ch = cfg["in_channels"]
    ch = cfg["channels"]
    emb_dim = cfg["embed_dim"]
    temporal_every = cfg["temporal_every"]
    tk = cfg["temporal_kernel"]
    expected: dict[str, tuple[int, ...]] = {
        "embed.0.weight": (emb_dim, 1),
        "embed.0.bias": (emb_dim,),
        "embed.2.weight": (emb_dim, emb_dim),
        "embed.2.bias": (emb_dim,),
        "conv_in.weight": (ch, in_ch, 3, 3, 3),
        "conv_in.bias": (ch,),
        "norm_out.weight": (ch,),
        "norm_out.bias": (ch,),
        "conv_out.weight": (in_ch, ch, 3, 3, 3),
        "conv_out.bias": (in_ch,),
    }
    for prefix, count in (
        ("in_blocks", cfg["in_blocks"]),
        ("out_blocks", cfg["out_blocks"]),
    ):
        idx = 0
        for b in range(count):
            expected[f"{prefix}.{idx}.in_layers.0.weight"] = (ch,)
            expected[f"{prefix}.{idx}.in_layers.0.bias"] = (ch,)
            expected[f"{prefix}.{idx}.in_layers.2.weight"] = (ch, ch, 3, 3, 3)
            expected[f"{prefix}.{idx}.in_layers.2.bias"] = (ch,)
            expected[f"{prefix}.{idx}.emb_layers.1.weight"] = (2 * ch, emb_dim)
            expected[f"{prefix}.{idx}.emb_layers.1.bias"] = (2 * ch,)
            expected[f"{prefix}.{idx}.out_norm.weight"] = (ch,)
            expected[f"{prefix}.{idx}.out_norm.bias"] = (ch,)
            expected[f"{prefix}.{idx}.out_layers.2.weight"] = (ch, ch, 3, 3, 3)
            expected[f"{prefix}.{idx}.out_layers.2.bias"] = (ch,)
            idx += 1
            if temporal_every > 0 and b % temporal_every == 0:
                expected[f"{prefix}.{idx}.norm.weight"] = (ch,)
                expected[f"{prefix}.{idx}.norm.bias"] = (ch,)
                expected[f"{prefix}.{idx}.dwconv.weight"] = (ch, 1, tk, 1, 1)
                expected[f"{prefix}.{idx}.dwconv.bias"] = (ch,)
                expected[f"{prefix}.{idx}.pwconv.weight"] = (ch, ch, 1, 1, 1)
                expected[f"{prefix}.{idx}.pwconv.bias"] = (ch,)
                idx += 1
    return expected


def _parse_3d_block_sequence(
    shapes: dict[str, tuple[int, ...]],
    prefix: str,
    block_re: re.Pattern[str],
    channels: int,
) -> tuple[int, list[int], set[int]]:
    """Inspect interleaved ResBlockEmb3D + TemporalConv3D indices under ``prefix``."""
    ids: set[int] = set()
    for k in shapes:
        m = block_re.match(k)
        if m:
            ids.add(int(m.group(1)))
    if not ids or ids != set(range(len(ids))):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: non-contiguous or empty 3D {prefix} indices {sorted(ids)}."
        )

    res_count = 0
    temporal_after_b: list[int] = []
    temporal_kernels: set[int] = set()
    prev_was_res = False
    for idx in range(len(ids)):
        has_res = f"{prefix}.{idx}.in_layers.0.weight" in shapes
        has_tmp = f"{prefix}.{idx}.dwconv.weight" in shapes
        if has_res == has_tmp:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: malformed 3D block {prefix}.{idx} "
                f"(has_res={has_res}, has_temporal={has_tmp})."
            )
        if has_res:
            res_count += 1
            prev_was_res = True
        else:
            if not prev_was_res:
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: 3D temporal block {prefix}.{idx} must follow a ResBlockEmb3D."
                )
            dw_shape = shapes[f"{prefix}.{idx}.dwconv.weight"]
            if len(dw_shape) != 5 or dw_shape[0] != channels or dw_shape[1] != 1 or dw_shape[3:] != (1, 1):
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: invalid 3D temporal dwconv shape {dw_shape} at {prefix}.{idx}."
                )
            temporal_kernels.add(int(dw_shape[2]))
            temporal_after_b.append(res_count - 1)
            prev_was_res = False

    if res_count < 1:
        raise ValueError(f"MiniMax-H3 neural upscaler: 3D {prefix} has zero ResBlockEmb3D entries.")
    return res_count, temporal_after_b, temporal_kernels


def _detect_arch_3d(
    shapes: dict[str, tuple[int, ...]],
    expected_in_channels: int | None,
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]]]:
    required_core = (
        "conv_in.weight",
        "conv_in.bias",
        "conv_out.weight",
        "conv_out.bias",
        "norm_out.weight",
        "norm_out.bias",
        "embed.0.weight",
        "embed.0.bias",
        "embed.2.weight",
        "embed.2.bias",
    )
    missing_core = [k for k in required_core if k not in shapes]
    if missing_core:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: incompatible 3D checkpoint (missing required keys: {missing_core[:5]})."
        )

    cin_shape = shapes["conv_in.weight"]
    cout_shape = shapes["conv_out.weight"]
    if len(cin_shape) != 5 or len(cout_shape) != 5:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: expected 5D conv_in/conv_out weights for 3D upscaler, "
            f"got {cin_shape} and {cout_shape}."
        )
    channels, in_channels, kt_in, kh_in, kw_in = cin_shape
    if (
        channels <= 0
        or in_channels <= 0
        or (kt_in, kh_in, kw_in) != (3, 3, 3)
        or cout_shape != (in_channels, channels, 3, 3, 3)
    ):
        raise ValueError(
            f"MiniMax-H3 neural upscaler: incompatible 3D conv_in/conv_out shapes {cin_shape} vs {cout_shape}."
        )
    if expected_in_channels is not None and in_channels != expected_in_channels:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: checkpoint expects {in_channels} latent channels, "
            f"got {expected_in_channels}."
        )

    emb_shape = shapes["embed.0.weight"]
    if len(emb_shape) != 2 or emb_shape[0] <= 0 or emb_shape[1] != 1:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: invalid 3D embed.0.weight shape {emb_shape} (expected (embed_dim, 1))."
        )
    embed_dim = int(emb_shape[0])

    in_blocks, in_t_after, in_tks = _parse_3d_block_sequence(shapes, "in_blocks", _IN_BLOCK_3D_RE, channels)
    out_blocks, out_t_after, out_tks = _parse_3d_block_sequence(shapes, "out_blocks", _OUT_BLOCK_3D_RE, channels)

    all_tks = in_tks | out_tks
    if not in_t_after and not out_t_after:
        temporal_every = 0
        temporal_kernel = 1
    else:
        if len(all_tks) != 1:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: inconsistent 3D temporal kernel sizes {sorted(all_tks)}."
            )
        temporal_kernel = next(iter(all_tks))
        if len(in_t_after) >= 2:
            temporal_every = in_t_after[1] - in_t_after[0]
        elif len(out_t_after) >= 2:
            temporal_every = out_t_after[1] - out_t_after[0]
        else:
            temporal_every = max(in_blocks, out_blocks, 2)
        if temporal_every < 1:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: invalid 3D temporal_every={temporal_every}."
            )
        want_in_t = [b for b in range(in_blocks) if b % temporal_every == 0]
        want_out_t = [b for b in range(out_blocks) if b % temporal_every == 0]
        if in_t_after != want_in_t or out_t_after != want_out_t:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: irregular 3D temporal block placement "
                f"(in={in_t_after} expected {want_in_t}, out={out_t_after} expected {want_out_t})."
            )

    cfg: dict[str, Any] = {
        "arch": "3d",
        "in_channels": in_channels,
        "channels": channels,
        "in_blocks": in_blocks,
        "out_blocks": out_blocks,
        "embed_dim": embed_dim,
        "temporal_every": temporal_every,
        "temporal_kernel": temporal_kernel,
    }
    _validate_arch_limits(cfg)
    expected = _build_expected_shapes_3d(cfg)
    return cfg, expected


def _detect_arch_from_header(
    header_meta: dict[str, tuple[str, tuple[int, ...]]],
    expected_in_channels: int | None = None,
) -> tuple[dict[str, Any], str, dict[str, tuple[int, ...]]]:
    """Validate 2D (VideoLatentResizer) or 3D (LatentResizer3D) architecture purely from safetensors header."""
    if not isinstance(header_meta, dict) or not header_meta:
        raise ValueError("MiniMax-H3 neural upscaler: empty safetensors header metadata.")

    prefixed = [k for k in header_meta if k.startswith("upscaler.")]
    if prefixed and len(prefixed) != len(header_meta):
        raise ValueError(
            "MiniMax-H3 neural upscaler: checkpoint mixes 'upscaler.'-prefixed and unprefixed keys."
        )
    strip_prefix = "upscaler." if prefixed else ""

    shapes: dict[str, tuple[int, ...]] = {}
    for raw_k, entry in header_meta.items():
        dtype, shape = entry
        if dtype not in _ALLOWED_SAFETENSORS_DTYPES:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: unsupported tensor dtype {dtype!r} for {raw_k!r}."
            )
        shapes[raw_k[len(strip_prefix) :]] = tuple(shape)

    has_2d = "resizer.conv_in.weight" in shapes
    has_3d = "conv_in.weight" in shapes
    if has_2d and has_3d:
        raise ValueError(
            "MiniMax-H3 neural upscaler: checkpoint mixes 2D ('resizer.conv_in.weight') and "
            "3D ('conv_in.weight') keys."
        )
    if has_3d:
        cfg, expected = _detect_arch_3d(shapes, expected_in_channels=expected_in_channels)
    else:
        required_core = (
            "resizer.conv_in.weight",
            "resizer.conv_in.bias",
            "resizer.conv_out.weight",
            "resizer.conv_out.bias",
            "resizer.norm_out.weight",
            "resizer.norm_out.bias",
            "resizer.embed.linear.0.weight",
            "resizer.embed.linear.0.bias",
            "resizer.embed.linear.2.weight",
            "resizer.embed.linear.2.bias",
        )
        missing_core = [k for k in required_core if k not in shapes]
        if missing_core:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: incompatible checkpoint (missing required keys: "
                f"{missing_core[:5]}); expected 3D ({DEFAULT_H3_3D_UPSCALER_FILENAME}) or 2D VideoLatentResizer."
            )

        cin_shape = shapes["resizer.conv_in.weight"]
        cout_shape = shapes["resizer.conv_out.weight"]
        if len(cin_shape) != 4 or len(cout_shape) != 4:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: expected 4D conv_in/conv_out weights, "
                f"got {cin_shape} and {cout_shape}."
            )
        channels, in_channels, kh_in, kw_in = cin_shape
        if (
            channels <= 0
            or in_channels <= 0
            or (kh_in, kw_in) != (3, 3)
            or cout_shape != (in_channels, channels, 3, 3)
        ):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: incompatible conv_in/conv_out shapes "
                f"{cin_shape} vs {cout_shape}."
            )
        if expected_in_channels is not None and in_channels != expected_in_channels:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: checkpoint expects {in_channels} latent channels, "
                f"got {expected_in_channels}."
            )

        emb_shape = shapes["resizer.embed.linear.0.weight"]
        if len(emb_shape) != 2 or emb_shape[0] <= 0 or emb_shape[1] <= 0:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: invalid embed.linear.0.weight shape {emb_shape}."
            )
        embed_dim, embed_in_dim = emb_shape
        if embed_in_dim == 96:
            num_frequencies, tier_dim = 16, 32
        elif embed_in_dim % 6 == 0 and embed_in_dim % 4 != 0:
            num_frequencies = embed_in_dim // 6
            tier_dim = 2 * num_frequencies
        elif embed_in_dim % 4 == 0:
            num_frequencies = embed_in_dim // 4
            tier_dim = 0
        else:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: unsupported embed input width {embed_in_dim}."
            )

        in_ids: set[int] = set()
        out_ids: set[int] = set()
        for k in shapes:
            m = _IN_BLOCK_RE.match(k)
            if m:
                in_ids.add(int(m.group(1)))
            m = _OUT_BLOCK_RE.match(k)
            if m:
                out_ids.add(int(m.group(1)))
        if not in_ids or in_ids != set(range(len(in_ids))):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: non-contiguous or empty resizer.in_blocks indices {sorted(in_ids)}."
            )
        if not out_ids or out_ids != set(range(len(out_ids))):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: non-contiguous or empty resizer.out_blocks indices {sorted(out_ids)}."
            )

        has_temporal = any(k.startswith("temporal_blocks.") for k in shapes)
        if has_temporal:
            dw0 = shapes.get("temporal_blocks.0.dwconv.weight")
            dw1 = shapes.get("temporal_blocks.1.dwconv.weight")
            if dw0 is None or dw1 is None or len(dw0) != 5 or dw0 != dw1:
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: invalid temporal_blocks dwconv weights ({dw0}, {dw1})."
                )
            temporal_kernel = dw0[2]
            if (
                temporal_kernel not in _ALLOWED_TEMPORAL_KERNELS
                or dw0 != (channels, 1, temporal_kernel, 1, 1)
            ):
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: invalid temporal kernel shape {dw0} "
                    f"(kernel must be one of {sorted(_ALLOWED_TEMPORAL_KERNELS)})."
                )
            temporal_every = 2
        else:
            temporal_every = 0
            temporal_kernel = 1

        cfg = {
            "arch": "2d",
            "in_channels": in_channels,
            "channels": channels,
            "in_blocks": len(in_ids),
            "out_blocks": len(out_ids),
            "embed_dim": embed_dim,
            "num_frequencies": num_frequencies,
            "tier_dim": tier_dim,
            "temporal_every": temporal_every,
            "temporal_kernel": temporal_kernel,
        }
        _validate_arch_limits(cfg)
        expected = _build_expected_shapes(cfg)

    missing = sorted(set(expected) - set(shapes))
    unexpected = sorted(set(shapes) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: checkpoint key mismatch "
            f"(missing={len(missing)} {missing[:4]}, unexpected={len(unexpected)} {unexpected[:4]})."
        )
    bad_shapes = [(k, shapes[k], expected[k]) for k in expected if shapes[k] != expected[k]]
    if bad_shapes:
        k, got, want = bad_shapes[0]
        raise ValueError(
            f"MiniMax-H3 neural upscaler: tensor shape mismatch for {k!r}: got {got}, expected {want}."
        )
    return cfg, strip_prefix, expected


def _ensure_nn_classes() -> dict[str, type[Any]]:
    """Lazily define PyTorch nn.Module classes for the LBH 2D v1 latent upscaler."""
    global _NN_CLASSES
    if _NN_CLASSES is not None:
        return _NN_CLASSES
    with _NN_LOCK:
        if _NN_CLASSES is not None:
            return _NN_CLASSES
        import torch.nn as nn
        import torch.nn.functional as F

        class _FP32GroupNorm(nn.GroupNorm):
            """GroupNorm that always accumulates statistics in FP32 to prevent variance collapse."""

            def forward(self, input: torch.Tensor) -> torch.Tensor:
                orig_dtype = input.dtype
                if orig_dtype == torch.float32:
                    return super().forward(input)
                w = self.weight.float() if self.weight is not None else None
                b = self.bias.float() if self.bias is not None else None
                return F.group_norm(input.float(), self.num_groups, w, b, self.eps).to(dtype=orig_dtype)

        def _group_norm(ch: int) -> nn.GroupNorm:
            groups = 32 if (ch >= 32 and ch % _GN_GROUP_MAX == 0) else ch
            return _FP32GroupNorm(groups, ch)

        def _zero_module(module: nn.Module) -> nn.Module:
            with torch.no_grad():
                for p in module.parameters():
                    if not p.is_meta:
                        p.zero_()
            return module

        class FourierScaleEmbedding2D(nn.Module):
            """Dual-axis scale_h/scale_w Fourier embedding with optional 1-based sharpness tier."""

            def __init__(self, embed_dim: int, num_frequencies: int = 16, tier_dim: int = 0) -> None:
                super().__init__()
                self.num_frequencies = int(num_frequencies)
                self.tier_dim = int(tier_dim)
                in_dim = 4 * self.num_frequencies + self.tier_dim
                self.linear = nn.Sequential(
                    nn.Linear(in_dim, embed_dim),
                    nn.SiLU(),
                    nn.Linear(embed_dim, embed_dim),
                )
                if self.tier_dim > 0 and not self.linear[0].weight.is_meta:
                    with torch.no_grad():
                        self.linear[0].weight[:, 4 * self.num_frequencies :].zero_()

            def forward(
                self,
                scale_h: float | int | torch.Tensor,
                scale_w: float | int | torch.Tensor,
                tier: float | int | torch.Tensor | None = None,
            ) -> torch.Tensor:
                dev = self.linear[0].weight.device
                if isinstance(scale_h, float | int):
                    scale_h_t = torch.tensor([float(scale_h)], device=dev, dtype=torch.float32)
                else:
                    scale_h_t = scale_h.to(device=dev, dtype=torch.float32)
                if isinstance(scale_w, float | int):
                    scale_w_t = torch.tensor([float(scale_w)], device=dev, dtype=torch.float32)
                else:
                    scale_w_t = scale_w.to(device=dev, dtype=torch.float32)
                if scale_h_t.dim() == 0:
                    scale_h_t = scale_h_t.unsqueeze(0)
                if scale_w_t.dim() == 0:
                    scale_w_t = scale_w_t.unsqueeze(0)

                freqs = 2.0 ** torch.arange(self.num_frequencies, device=dev, dtype=torch.float32)
                phase_h = scale_h_t.unsqueeze(1) * freqs.unsqueeze(0)
                phase_w = scale_w_t.unsqueeze(1) * freqs.unsqueeze(0)
                emb_h = torch.cat([torch.sin(phase_h), torch.cos(phase_h)], dim=1)
                emb_w = torch.cat([torch.sin(phase_w), torch.cos(phase_w)], dim=1)
                emb = torch.cat([emb_h, emb_w], dim=1)

                if self.tier_dim > 0:
                    if tier is None:
                        t = torch.ones(scale_h_t.shape[0], device=dev, dtype=torch.float32)
                    elif isinstance(tier, float | int):
                        t = torch.full((scale_h_t.shape[0],), float(tier), device=dev, dtype=torch.float32)
                    else:
                        t = tier.to(device=dev, dtype=torch.float32)
                        if t.dim() == 0:
                            t = t.unsqueeze(0)
                    t = t - 1.0
                    tier_freqs = 2.0 ** torch.arange(self.tier_dim // 2, device=dev, dtype=torch.float32)
                    phase_t = t.unsqueeze(1) * tier_freqs.unsqueeze(0)
                    emb = torch.cat([emb, torch.sin(phase_t), torch.cos(phase_t)], dim=1)

                return self.linear(emb.to(self.linear[0].weight.dtype))

        class ResBlockEmb(nn.Module):
            """2D residual block conditioned on scale+sharpness AdaGN embedding."""

            def __init__(self, channels: int, emb_channels: int, out_channels: int | None = None) -> None:
                super().__init__()
                self.out_channels = out_channels or channels
                self.in_layers = nn.Sequential(
                    _group_norm(channels),
                    nn.SiLU(),
                    nn.Conv2d(channels, self.out_channels, 3, padding=1),
                )
                self.emb_layers = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(emb_channels, 2 * self.out_channels),
                )
                self.out_norm = _group_norm(self.out_channels)
                self.out_layers = nn.Sequential(
                    nn.SiLU(),
                    nn.Identity(),
                    _zero_module(nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)),
                )
                self.skip: nn.Module = (
                    nn.Conv2d(channels, self.out_channels, 1)
                    if self.out_channels != channels
                    else nn.Identity()
                )

            def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
                h = self.in_layers(x)
                emb_out = self.emb_layers(emb).to(h.dtype)
                while emb_out.ndim < h.ndim:
                    emb_out = emb_out[..., None]
                scale, shift = torch.chunk(emb_out, 2, dim=1)
                h = self.out_norm(h) * (1 + scale) + shift
                h = self.out_layers(h)
                return self.skip(x) + h

        class TemporalConv(nn.Module):
            """Depthwise+pointwise temporal 1D convolution over 5D ``[B, C, T, H, W]`` features."""

            def __init__(self, ch: int, ks: int = 5) -> None:
                super().__init__()
                self.norm = _group_norm(ch)
                self.dwconv = nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch)
                self.pwconv = _zero_module(nn.Conv3d(ch, ch, 1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b, c, t, h_dim, w_dim = x.shape
                h = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h_dim, w_dim)
                h = self.norm(h)
                h = h.reshape(b, t, c, h_dim, w_dim).permute(0, 2, 1, 3, 4)
                return x + self.pwconv(self.dwconv(F.silu(h)))

        class LatentResizer(nn.Module):
            """2D LBH v1 latent upscaler backbone."""

            def __init__(
                self,
                in_channels: int = 24,
                in_blocks: int = 12,
                out_blocks: int = 12,
                channels: int = 640,
                embed_dim: int = 128,
                num_frequencies: int = 16,
                tier_dim: int = 32,
            ) -> None:
                super().__init__()
                self.tier_dim = int(tier_dim)
                self.embed = FourierScaleEmbedding2D(embed_dim, num_frequencies, tier_dim=self.tier_dim)
                self.conv_in = nn.Conv2d(in_channels, channels, 3, padding=1)
                self.in_blocks = nn.ModuleList(
                    [ResBlockEmb(channels, embed_dim) for _ in range(in_blocks)]
                )
                self.out_blocks = nn.ModuleList(
                    [ResBlockEmb(channels, embed_dim) for _ in range(out_blocks)]
                )
                self.norm_out = _group_norm(channels)
                self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)

            def forward(
                self,
                x: torch.Tensor,
                scale_h: float | None = None,
                scale_w: float | None = None,
                target_hw: tuple[int, int] | None = None,
                tier: float | int | torch.Tensor | None = None,
            ) -> torch.Tensor:
                if target_hw is not None:
                    size = (int(target_hw[0]), int(target_hw[1]))
                elif scale_h is not None and scale_w is not None:
                    size = (int(round(x.shape[-2] * scale_h)), int(round(x.shape[-1] * scale_w)))
                else:
                    return x
                if size == (x.shape[-2], x.shape[-1]):
                    return x
                eff_scale_h = (size[0] / x.shape[-2]) if scale_h is None else scale_h
                eff_scale_w = (size[1] / x.shape[-1]) if scale_w is None else scale_w

                emb = self.embed(eff_scale_h, eff_scale_w, tier=tier)
                emb_exp = emb.expand(x.shape[0], -1)
                h = self.conv_in(x)
                for block in self.in_blocks:
                    h = block(h, emb_exp)
                h = F.interpolate(h, size=size, mode="bilinear", align_corners=False)
                for block in self.out_blocks:
                    h = block(h, emb_exp)
                return self.conv_out(F.silu(self.norm_out(h)))

        class VideoLatentResizer(nn.Module):
            """5D video latent upscaler with shared TemporalConv blocks and exact-RF chunking."""

            def __init__(
                self,
                in_channels: int = 24,
                in_blocks: int = 12,
                out_blocks: int = 12,
                channels: int = 640,
                embed_dim: int = 128,
                num_frequencies: int = 16,
                tier_dim: int = 32,
                temporal_every: int = 2,
                temporal_kernel: int = 5,
            ) -> None:
                super().__init__()
                self.resizer = LatentResizer(
                    in_channels=in_channels,
                    in_blocks=in_blocks,
                    out_blocks=out_blocks,
                    channels=channels,
                    embed_dim=embed_dim,
                    num_frequencies=num_frequencies,
                    tier_dim=tier_dim,
                )
                self.temporal_every = int(temporal_every)
                self.temporal_blocks = nn.ModuleList()
                if self.temporal_every > 0:
                    self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))
                    self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))

            def temporal_overlap(self) -> int:
                """Exact total temporal receptive-field half-width in latent frames."""
                if len(self.temporal_blocks) == 0 or self.temporal_every <= 0:
                    return 0
                tk = int(self.temporal_blocks[0].dwconv.weight.shape[2])
                radius = tk // 2
                n_temporal = sum(
                    1 for i in range(len(self.resizer.in_blocks)) if i % self.temporal_every == 0
                )
                if len(self.temporal_blocks) > 1:
                    n_temporal += sum(
                        1 for i in range(len(self.resizer.out_blocks)) if i % self.temporal_every == 0
                    )
                return radius * n_temporal

            def forward(
                self,
                x: torch.Tensor,
                scale: float | None = None,
                target_hw: tuple[int, int] | None = None,
                enable_chunking: bool = True,
                chunk_frames: int | None = None,
                tier: float | int | torch.Tensor | None = None,
            ) -> torch.Tensor:
                b, c, t, h_in, w_in = x.shape
                if target_hw is not None:
                    size = (int(target_hw[0]), int(target_hw[1]))
                elif scale is not None:
                    size = (int(round(h_in * scale)), int(round(w_in * scale)))
                else:
                    size = (h_in, w_in)

                overlap = self.temporal_overlap()
                chunk = max(1, int(chunk_frames)) if chunk_frames else DEFAULT_CHUNK_FRAMES

                if not enable_chunking or len(self.temporal_blocks) == 0 or t <= chunk + overlap:
                    return self._forward_full(x, size, tier=tier)

                out_full = torch.empty((b, c, t, size[0], size[1]), device=x.device, dtype=x.dtype)
                start = 0
                while start < t:
                    seg_start = start
                    seg_end = min(t, start + chunk)
                    lo = max(0, seg_start - overlap)
                    hi = min(t, seg_end + overlap)
                    seg = x[:, :, lo:hi].contiguous()
                    seg_out = self._forward_full(seg, size, tier=tier)
                    s0 = seg_start - lo
                    out_full[:, :, seg_start:seg_end] = seg_out[:, :, s0 : s0 + (seg_end - seg_start)]
                    start += chunk
                    del seg, seg_out
                return out_full

            def _forward_full(
                self,
                x: torch.Tensor,
                size: tuple[int, int],
                tier: float | int | torch.Tensor | None = None,
            ) -> torch.Tensor:
                b, c, t, h_in, w_in = x.shape
                x_flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h_in, w_in)
                scale_h = size[0] / h_in
                scale_w = size[1] / w_in

                if len(self.temporal_blocks) == 0:
                    out = self.resizer(
                        x_flat, scale_h=scale_h, scale_w=scale_w, target_hw=size, tier=tier
                    )
                    return out.reshape(b, t, c, size[0], size[1]).permute(0, 2, 1, 3, 4)

                emb = self.resizer.embed(scale_h, scale_w, tier=tier)
                emb_bt = emb.expand(b * t, -1)
                out = self.resizer.conv_in(x_flat)

                for i, block in enumerate(self.resizer.in_blocks):
                    out = block(out, emb_bt)
                    if i % self.temporal_every == 0:
                        _, ch, cur_h, cur_w = out.shape
                        out_3d = out.reshape(b, t, ch, cur_h, cur_w).permute(0, 2, 1, 3, 4)
                        out_3d = self.temporal_blocks[0](out_3d)
                        out = out_3d.permute(0, 2, 1, 3, 4).reshape(b * t, ch, cur_h, cur_w)

                out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)

                for i, block in enumerate(self.resizer.out_blocks):
                    out = block(out, emb_bt)
                    if i % self.temporal_every == 0 and len(self.temporal_blocks) > 1:
                        _, ch, cur_h, cur_w = out.shape
                        out_3d = out.reshape(b, t, ch, cur_h, cur_w).permute(0, 2, 1, 3, 4)
                        out_3d = self.temporal_blocks[1](out_3d)
                        out = out_3d.permute(0, 2, 1, 3, 4).reshape(b * t, ch, cur_h, cur_w)

                out = self.resizer.conv_out(F.silu(self.resizer.norm_out(out)))
                return out.reshape(b, t, c, size[0], size[1]).permute(0, 2, 1, 3, 4)

        class ResBlockEmb3D(nn.Module):
            """3D residual block conditioned on scale AdaGN embedding."""

            def __init__(self, channels: int, emb_channels: int, out_channels: int | None = None) -> None:
                super().__init__()
                self.out_channels = out_channels or channels
                self.in_layers = nn.Sequential(
                    _group_norm(channels),
                    nn.SiLU(),
                    nn.Conv3d(channels, self.out_channels, 3, padding=1),
                )
                self.emb_layers = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(emb_channels, 2 * self.out_channels),
                )
                self.out_norm = _group_norm(self.out_channels)
                self.out_layers = nn.Sequential(
                    nn.SiLU(),
                    nn.Identity(),
                    _zero_module(nn.Conv3d(self.out_channels, self.out_channels, 3, padding=1)),
                )
                self.skip: nn.Module = (
                    nn.Conv3d(channels, self.out_channels, 1)
                    if self.out_channels != channels
                    else nn.Identity()
                )

            def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
                h = self.in_layers(x)
                emb_out = self.emb_layers(emb).to(h.dtype)
                while emb_out.ndim < h.ndim:
                    emb_out = emb_out[..., None]
                scale, shift = torch.chunk(emb_out, 2, dim=1)
                h = self.out_norm(h) * (1 + scale) + shift
                h = self.out_layers(h)
                return self.skip(x) + h

        class TemporalConv3D(nn.Module):
            """3D depthwise+pointwise temporal block over 5D ``[B, C, T, H, W]`` tensors."""

            def __init__(self, ch: int, ks: int = 5) -> None:
                super().__init__()
                self.norm = _group_norm(ch)
                self.dwconv = nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch)
                self.pwconv = _zero_module(nn.Conv3d(ch, ch, 1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.pwconv(self.dwconv(F.silu(self.norm(x))))

        class LatentResizer3D(nn.Module):
            """3D spatio-temporal latent upscaler with trilinear resize and overlapping linear-blend chunking."""

            def __init__(
                self,
                in_channels: int = 24,
                in_blocks: int = 12,
                out_blocks: int = 12,
                channels: int = 512,
                embed_dim: int = 64,
                temporal_every: int = 2,
                temporal_kernel: int = 5,
            ) -> None:
                super().__init__()
                self.in_channels = int(in_channels)
                self.tier_dim = 0
                self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
                self.embed = nn.Sequential(
                    nn.Linear(1, embed_dim),
                    nn.SiLU(),
                    nn.Linear(embed_dim, embed_dim),
                )
                self.in_blocks = nn.ModuleList()
                for b in range(in_blocks):
                    self.in_blocks.append(ResBlockEmb3D(channels, embed_dim))
                    if temporal_every > 0 and b % temporal_every == 0:
                        self.in_blocks.append(TemporalConv3D(channels, temporal_kernel))
                self.out_blocks = nn.ModuleList()
                for b in range(out_blocks):
                    self.out_blocks.append(ResBlockEmb3D(channels, embed_dim))
                    if temporal_every > 0 and b % temporal_every == 0:
                        self.out_blocks.append(TemporalConv3D(channels, temporal_kernel))
                self.norm_out = _group_norm(channels)
                self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

            def _temporal_kernel(self) -> int:
                for block in (*self.in_blocks, *self.out_blocks):
                    if isinstance(block, TemporalConv3D):
                        return int(block.dwconv.weight.shape[2])
                return 0

            def forward(
                self,
                x: torch.Tensor,
                scale: float | None = None,
                target_hw: tuple[int, int] | None = None,
                enable_chunking: bool = True,
                chunk_frames: int | None = None,
                tier: float | int | torch.Tensor | None = None,
            ) -> torch.Tensor:
                del tier
                b, c, t, h_in, w_in = x.shape
                if target_hw is not None:
                    dst_h, dst_w = int(target_hw[0]), int(target_hw[1])
                elif scale is not None:
                    dst_h = int(round(h_in * scale))
                    dst_w = int(round(w_in * scale))
                else:
                    return x
                if (dst_h, dst_w) == (h_in, w_in):
                    return x
                eff_scale = max(dst_h / float(h_in), dst_w / float(w_in)) if scale is None else float(scale)

                chunk = max(1, int(chunk_frames)) if chunk_frames else _DEFAULT_3D_CHUNK_FRAMES
                if not enable_chunking or t <= chunk:
                    return self._forward_seg(x, eff_scale, (t, dst_h, dst_w))

                overlap = self._temporal_kernel()
                if overlap <= 0:
                    out_plain = torch.empty((b, c, t, dst_h, dst_w), device=x.device, dtype=x.dtype)
                    start = 0
                    while start < t:
                        end = min(t, start + chunk)
                        seg = x[:, :, start:end].contiguous()
                        out_plain[:, :, start:end] = self._forward_seg(seg, eff_scale, (end - start, dst_h, dst_w))
                        start = end
                    return out_plain

                x_padded = F.pad(x, (0, 0, 0, 0, overlap, overlap), mode="replicate")
                out_full = torch.zeros((b, c, t, dst_h, dst_w), device=x.device, dtype=x.dtype)
                weight_full = torch.zeros((1, 1, t, 1, 1), device=x.device, dtype=x.dtype)

                start = 0
                while start < t:
                    seg_start = start
                    seg_end = min(t, start + chunk)
                    out_start = max(0, seg_start - overlap)
                    out_end = min(t, seg_end + overlap)
                    n_valid = out_end - out_start
                    lo = out_start
                    hi = out_end + 2 * overlap
                    seg = x_padded[:, :, lo:hi].contiguous()
                    seg_out = self._forward_seg(seg, eff_scale, (hi - lo, dst_h, dst_w))
                    valid_out = seg_out[:, :, overlap : overlap + n_valid]

                    weight = torch.ones(n_valid, device=x.device, dtype=x.dtype)
                    if seg_start > out_start:
                        blend_len = seg_start - out_start
                        weight[:blend_len] = (
                            torch.arange(1, blend_len + 1, device=x.device, dtype=x.dtype)
                            / float(blend_len + 1)
                        )
                    if out_end > seg_end:
                        blend_len = out_end - seg_end
                        weight[-blend_len:] = (
                            torch.arange(blend_len, 0, -1, device=x.device, dtype=x.dtype)
                            / float(blend_len + 1)
                        )
                    w = weight.view(1, 1, n_valid, 1, 1)
                    out_full[:, :, out_start:out_end] += valid_out * w
                    weight_full[:, :, out_start:out_end] += w
                    start += chunk
                    del seg, seg_out, valid_out

                return out_full / weight_full.clamp(min=1e-8)

            def _forward_seg(
                self,
                x: torch.Tensor,
                scale: float,
                target_size: tuple[int, int, int],
            ) -> torch.Tensor:
                scale_emb = torch.tensor([[float(scale) - 1.0]], dtype=x.dtype, device=x.device)
                emb = self.embed(scale_emb)
                emb_b = emb.expand(x.shape[0], -1)
                h = self.conv_in(x)
                for block in self.in_blocks:
                    if isinstance(block, ResBlockEmb3D):
                        h = block(h, emb_b)
                    else:
                        h = block(h)
                h = F.interpolate(h, size=target_size, mode="trilinear", align_corners=False)
                for block in self.out_blocks:
                    if isinstance(block, ResBlockEmb3D):
                        h = block(h, emb_b)
                    else:
                        h = block(h)
                return self.conv_out(F.silu(self.norm_out(h)))

        _NN_CLASSES = {
            "FourierScaleEmbedding2D": FourierScaleEmbedding2D,
            "ResBlockEmb": ResBlockEmb,
            "TemporalConv": TemporalConv,
            "LatentResizer": LatentResizer,
            "VideoLatentResizer": VideoLatentResizer,
            "ResBlockEmb3D": ResBlockEmb3D,
            "TemporalConv3D": TemporalConv3D,
            "LatentResizer3D": LatentResizer3D,
        }
        return _NN_CLASSES


def __getattr__(name: str) -> Any:
    if name in _NN_CLASS_NAMES:
        return _ensure_nn_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _clear_cpu_model_cache() -> None:
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


def clear_h3_upscaler_cache() -> None:
    """Evict all cached CPU and pooled native neural upscaler instances."""
    _clear_cpu_model_cache()
    _clean_native_upscaler_cache("release_all", None)


if __name__ == "quantfunc.models.upscalers.h3_latent_upscaler":
    _memory.register_vram_cache_cleaner(
        "h3_latent_upscaler",
        lambda mode, dev_id: _clear_cpu_model_cache() if (mode == "release_all" and dev_id is None) else None,
    )
    _memory.register_vram_cache_cleaner(
        "h3_latent_upscaler.native_cache",
        _clean_native_upscaler_cache,
    )
    atexit.register(clear_h3_upscaler_cache)


def _model_in_channels(model: Any) -> int:
    resizer = getattr(model, "resizer", None)
    if resizer is not None and hasattr(resizer, "conv_in"):
        return int(resizer.conv_in.in_channels)
    if hasattr(model, "conv_in"):
        return int(model.conv_in.in_channels)
    return int(getattr(model, "in_channels", 0))


def _load_cached_upscaler(
    path: str | os.PathLike[str],
    expected_in_channels: int | None,
    compute_dtype: torch.dtype,
) -> Any:
    """Header-first validated, single-slot CPU-cached loader keyed by ``(realpath, mtime, size, dtype)``."""
    raw_path = os.fspath(path)
    real_path = os.path.realpath(raw_path)
    st = _assert_regular_file(real_path, label_path=raw_path)

    cache_key = (real_path, int(st.st_mtime_ns), int(st.st_size), str(compute_dtype))
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            model_in_ch = _model_in_channels(cached)
            if expected_in_channels is not None and model_in_ch != expected_in_channels:
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: cached model expects {model_in_ch} channels, "
                    f"got {expected_in_channels}."
                )
            _MODEL_CACHE.move_to_end(cache_key)
            return cached

        header_meta = _read_safetensors_header(real_path)
        cfg, strip_prefix, expected_shapes = _detect_arch_from_header(
            header_meta, expected_in_channels=expected_in_channels
        )

        try:
            import safetensors
        except ImportError as exc:
            raise ImportError(
                "safetensors is required to load MiniMax-H3 neural upscaler weights. "
                "Install with `pip install safetensors`."
            ) from exc

        st_exc_types = tuple(
            t for t in (getattr(safetensors, "SafetensorError", None), OSError, RuntimeError) if t is not None
        )
        fp8_dtypes = tuple(
            dt
            for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
            if dt is not None
        )

        sd: dict[str, torch.Tensor] = {}
        try:
            with safetensors.safe_open(real_path, framework="pt", device="cpu") as sf:
                for raw_k in header_meta:
                    t = sf.get_tensor(raw_k)
                    if fp8_dtypes and t.dtype in fp8_dtypes:
                        t = t.to(torch.float16)
                    if not t.is_floating_point():
                        raise ValueError(
                            f"MiniMax-H3 neural upscaler: non-floating weight tensor {raw_k!r} ({t.dtype})."
                        )
                    if not bool(torch.isfinite(t).all()):
                        raise ValueError(
                            f"MiniMax-H3 neural upscaler: non-finite values in weight tensor {raw_k!r}."
                        )
                    out_k = raw_k[len(strip_prefix) :] if strip_prefix else raw_k
                    if tuple(t.shape) != expected_shapes[out_k]:
                        raise ValueError(
                            f"MiniMax-H3 neural upscaler: loaded shape mismatch for {out_k!r}: "
                            f"{tuple(t.shape)} != {expected_shapes[out_k]}."
                        )
                    sd[out_k] = t.to(dtype=compute_dtype)
        except ValueError:
            raise
        except st_exc_types as exc:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: failed to load safetensors weights: {exc}."
            ) from exc

        nn_classes = _ensure_nn_classes()
        try:
            with torch.device("meta"):
                if cfg["arch"] == "3d":
                    model = nn_classes["LatentResizer3D"](
                        in_channels=cfg["in_channels"],
                        in_blocks=cfg["in_blocks"],
                        out_blocks=cfg["out_blocks"],
                        channels=cfg["channels"],
                        embed_dim=cfg["embed_dim"],
                        temporal_every=cfg["temporal_every"],
                        temporal_kernel=cfg["temporal_kernel"],
                    )
                else:
                    model = nn_classes["VideoLatentResizer"](
                        in_channels=cfg["in_channels"],
                        in_blocks=cfg["in_blocks"],
                        out_blocks=cfg["out_blocks"],
                        channels=cfg["channels"],
                        embed_dim=cfg["embed_dim"],
                        num_frequencies=cfg["num_frequencies"],
                        tier_dim=cfg["tier_dim"],
                        temporal_every=cfg["temporal_every"],
                        temporal_kernel=cfg["temporal_kernel"],
                    )
            model.load_state_dict(sd, strict=True, assign=True)
            model.eval().requires_grad_(False)
            model._qf_upscaler_arch = cfg["arch"]
        except RuntimeError as exc:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: strict weight binding failed: {exc}."
            ) from exc

        while len(_MODEL_CACHE) >= _MAX_MODEL_CACHE_ENTRIES:
            _MODEL_CACHE.popitem(last=False)
        _MODEL_CACHE[cache_key] = model
        return model


def _validate_stat_vec(
    vec: Any,
    expected_channels: int,
    label: str,
    *,
    require_positive: bool,
) -> torch.Tensor:
    if isinstance(vec, torch.Tensor):
        if vec.ndim != 1:
            raise ValueError(f"MiniMax-H3 neural upscaler: {label} must be 1D, got {vec.ndim}D.")
        items = vec.detach().cpu().tolist()
    elif isinstance(vec, list | tuple):
        items = list(vec)
    else:
        raise ValueError(f"MiniMax-H3 neural upscaler: {label} is missing or invalid ({type(vec).__name__}).")

    if len(items) != expected_channels:
        raise ValueError(
            f"MiniMax-H3 neural upscaler: {label} length {len(items)} != {expected_channels}."
        )
    vals: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: {label} contains non-numeric entry {item!r}."
            )
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: {label} contains non-finite value {item!r}."
            )
        if require_positive and fval <= 0.0:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: {label} must be strictly > 0, got {fval!r}."
            )
        vals.append(fval)
    return torch.tensor(vals, device="cpu", dtype=torch.float32).view(1, expected_channels, 1, 1, 1)


def _try_empty_cuda_cache() -> None:
    cuda_mod = getattr(torch, "cuda", None)
    empty_fn = getattr(cuda_mod, "empty_cache", None) if cuda_mod is not None else None
    if callable(empty_fn):
        try:
            empty_fn()
        except Exception:
            pass


def _query_free_cuda_bytes(run_dev: torch.device) -> int | None:
    if run_dev.type != "cuda":
        return None
    cuda_mod = getattr(torch, "cuda", None)
    mem_fn = getattr(cuda_mod, "mem_get_info", None) if cuda_mod is not None else None
    if not callable(mem_fn):
        return None
    try:
        idx = run_dev.index if run_dev.index is not None else 0
        free_b, _ = mem_fn(idx)
        return max(0, int(free_b))
    except Exception:
        return None


def _resolve_adaptive_chunk_frames(
    requested_chunk: int,
    *,
    run_dev: torch.device,
    is_3d: bool,
    target_hw: tuple[int, int],
    channels: int = 512,
) -> int:
    """Adaptively shrink ``chunk_frames`` (down to 4) when CUDA free memory is tight."""
    req = max(1, int(requested_chunk))
    free_bytes = _query_free_cuda_bytes(run_dev)
    if free_bytes is None:
        return req
    lat_h, lat_w = max(1, int(target_hw[0])), max(1, int(target_hw[1]))
    ch_est = max(64, int(channels))
    mult = 12 if is_3d else 8
    per_frame_bytes = max(1, lat_h * lat_w * ch_est * 4 * mult)
    avail = max(0, free_bytes - _CUDA_HEADROOM_BYTES)
    max_fit = max(_MIN_ADAPTIVE_CHUNK_FRAMES, int(avail // per_frame_bytes))
    return min(req, max_fit)


class QuantFuncH3LatentUpscalerModel:
    """Pure-PyTorch 2D/3D neural latent upscaler implementing L3 ``LatentUpscaler``.

    Normalizes 24-channel video latents with MiniMax-H3 VAE statistics, defaults
    to ``torch.bfloat16`` on SM80+ CUDA GPUs and ``torch.float32`` on SM75/CPU
    (native calls coerce unsupported dtypes to ``torch.float32``), auto-detects
    2D (``VideoLatentResizer``) vs 3D (``LatentResizer3D``) checkpoints from
    safetensors headers, and preserves ``bundle.audio`` by exact reference.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        *,
        sharpness: int = SHARPNESS_DEFAULT,
        chunk_frames: int = DEFAULT_CHUNK_FRAMES,
        enable_chunking: bool = True,
        compute_dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        vae: Any | None = None,
        latents_mean: Sequence[float] | torch.Tensor | None = None,
        latents_std: Sequence[float] | torch.Tensor | None = None,
        repo_id: str = DEFAULT_H3_UPSCALER_REPO,
        subfolder: str = DEFAULT_H3_UPSCALER_SUBFOLDER,
        filename: str = DEFAULT_H3_UPSCALER_FILENAME,
        cache_dir: str | os.PathLike[str] | None = None,
        local_files_only: bool = False,
        spatial_compression: int = _DEFAULT_SPATIAL_COMPRESSION,
        backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel: ParallelConfig | dict[str, Any] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        _lib: Any = None,
    ) -> None:
        self.model_path = model_path
        self.sharpness = _validate_sharpness(sharpness)
        if not isinstance(backend, str) or backend not in VALID_UPSCALER_BACKENDS:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: backend must be one of {VALID_UPSCALER_BACKENDS}, got {backend!r}."
            )
        self.backend = backend
        self.offload_mode = str(offload_mode)
        self.vram_budget_mb = int(vram_budget_mb)
        self.parallel_config = normalize_parallel_config(parallel, devices=devices, gpu_devices=gpu_devices)
        self._lib = _lib
        if isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int) or chunk_frames < 1:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: chunk_frames must be an int >= 1, got {chunk_frames!r}."
            )
        self.chunk_frames = int(chunk_frames)
        self.enable_chunking = bool(enable_chunking)
        if compute_dtype is not None:
            if not isinstance(compute_dtype, torch.dtype) or not compute_dtype.is_floating_point:
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: compute_dtype must be a floating torch.dtype, got {compute_dtype!r}."
                )
        self.compute_dtype = compute_dtype
        self.device = torch.device(device) if device is not None else None
        self.vae = vae
        self.latents_mean = latents_mean
        self.latents_std = latents_std
        self.repo_id = repo_id
        self.subfolder = subfolder
        self.filename = filename
        self.cache_dir = cache_dir
        self.local_files_only = bool(local_files_only)
        if (
            isinstance(spatial_compression, bool)
            or not isinstance(spatial_compression, int)
            or spatial_compression < 1
        ):
            raise ValueError(
                f"MiniMax-H3 neural upscaler: spatial_compression must be an int >= 1, got {spatial_compression!r}."
            )
        self.spatial_compression = int(spatial_compression)
        self._last_compute_dtype: torch.dtype | None = None
        self._last_effective_chunk_frames: int | None = None
        self._last_arch: str | None = None

    def _resolve_norm_stats_cpu(self, expected_channels: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw_mean = self.latents_mean
        raw_std = self.latents_std
        if raw_mean is None and self.vae is not None:
            raw_mean = getattr(self.vae, "latents_mean", None)
            if raw_mean is None:
                raw_mean = getattr(getattr(self.vae, "config", None), "latents_mean", None)
        if raw_std is None and self.vae is not None:
            raw_std = getattr(self.vae, "latents_std", None)
            if raw_std is None:
                raw_std = getattr(getattr(self.vae, "config", None), "latents_std", None)

        if raw_mean is None:
            if expected_channels != len(H3_LATENTS_MEAN):
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: expects {len(H3_LATENTS_MEAN)} latent channels "
                    f"for default H3_LATENTS_MEAN, got {expected_channels}; pass explicit latents_mean/latents_std."
                )
            raw_mean = H3_LATENTS_MEAN
        if raw_std is None:
            if expected_channels != len(H3_LATENTS_STD):
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: expects {len(H3_LATENTS_STD)} latent channels "
                    f"for default H3_LATENTS_STD, got {expected_channels}; pass explicit latents_mean/latents_std."
                )
            raw_std = H3_LATENTS_STD

        mean_t = _validate_stat_vec(raw_mean, expected_channels, "latents_mean", require_positive=False)
        std_t = _validate_stat_vec(raw_std, expected_channels, "latents_std", require_positive=True)
        return mean_t, std_t

    def _resolve_target_run_device(self, video_device: torch.device) -> torch.device:
        if self.device is not None:
            base_dev = self.device
        elif (
            self.parallel_config is not None
            and self.parallel_config.devices
            and torch.cuda.is_available()
        ):
            return torch.device("cuda", int(self.parallel_config.primary_device))
        else:
            base_dev = video_device
        if base_dev.type == "cuda" and base_dev.index is None:
            if self.parallel_config is not None and self.parallel_config.devices:
                return torch.device("cuda", int(self.parallel_config.primary_device))
            if torch.cuda.is_available():
                return torch.device("cuda", int(torch.cuda.current_device()))
        return base_dev

    def _resolve_compute_dtype(self, run_dev: torch.device) -> torch.dtype:
        if self.compute_dtype is not None:
            return self.compute_dtype
        if run_dev.type == "cuda" and torch.cuda.is_available():
            try:
                if run_dev.index is not None:
                    cap_dev = run_dev
                elif self.parallel_config is not None and self.parallel_config.devices:
                    cap_dev = torch.device("cuda", int(self.parallel_config.primary_device))
                else:
                    cap_dev = torch.device("cuda", int(torch.cuda.current_device()))
                cap = torch.cuda.get_device_capability(cap_dev)
                if cap and int(cap[0]) >= 8:
                    return torch.bfloat16
            except Exception:  # noqa: BLE001
                pass
        return torch.float32

    def _resolve_ckpt_path(self) -> Path:
        return resolve_h3_upscaler_path(
            self.model_path,
            repo_id=self.repo_id,
            subfolder=self.subfolder,
            filename=self.filename,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        )

    def upscale_tensor(
        self,
        video: torch.Tensor,
        *,
        target_height: int | None = None,
        target_width: int | None = None,
        _next_stage_vram_need_bytes: int | None = None,
    ) -> torch.Tensor:
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise ValueError(
                "MiniMax-H3 neural upscaler: video latent must be a 5D torch.Tensor [B, C, F, H, W]."
            )
        if not video.is_floating_point():
            raise ValueError(
                f"MiniMax-H3 neural upscaler: video latent must be floating-point, got {video.dtype}."
            )
        b, c, t, in_h, in_w = video.shape
        if b <= 0 or c <= 0 or t <= 0 or in_h <= 0 or in_w <= 0:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: video latent dimensions must be positive, got {tuple(video.shape)}."
            )
        if target_height is None or target_width is None:
            raise ValueError(
                "MiniMax-H3 neural upscaler: both target_height and target_width must be provided."
            )
        for axis, val in (("target_height", target_height), ("target_width", target_width)):
            if isinstance(val, bool) or not isinstance(val, int) or val < _CANVAS_MULTIPLE:
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: {axis} must be an int >= {_CANVAS_MULTIPLE}, got {val!r}."
                )
            if val % _CANVAS_MULTIPLE != 0:
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: {axis}={val} must be divisible by {_CANVAS_MULTIPLE}."
                )
            if val % self.spatial_compression != 0:
                raise ValueError(
                    f"MiniMax-H3 neural upscaler: {axis}={val} must be divisible by "
                    f"spatial_compression={self.spatial_compression}."
                )

        lat_h = int(target_height) // self.spatial_compression
        lat_w = int(target_width) // self.spatial_compression
        if lat_h < in_h or lat_w < in_w:
            raise ValueError(
                f"MiniMax-H3 neural upscaler: target latent size {lat_h}x{lat_w} must be >= "
                f"input latent size {in_h}x{in_w} on both axes (downscaling is unsupported)."
            )
        if not bool(torch.isfinite(video).all()):
            raise ValueError("MiniMax-H3 neural upscaler: input video latent contains NaN or Inf values.")

        run_dev = self._resolve_target_run_device(video.device)
        eff_compute_dtype = self._resolve_compute_dtype(run_dev)
        self._last_compute_dtype = eff_compute_dtype

        ckpt_path = self._resolve_ckpt_path()

        if lat_h == in_h and lat_w == in_w:
            return video.clone()

        native_out = self._try_run_native(
            video,
            ckpt_path=ckpt_path,
            run_dev=run_dev,
            target_hw=(lat_h, lat_w),
            norm_stats=self._resolve_norm_stats_cpu(int(c)),
            compute_dtype=eff_compute_dtype,
            next_stage_vram_need_bytes=_next_stage_vram_need_bytes,
        )
        if native_out is not None:
            return native_out

        model = _load_cached_upscaler(ckpt_path, expected_in_channels=int(c), compute_dtype=eff_compute_dtype)
        mean_cpu, std_cpu = self._resolve_norm_stats_cpu(int(c))

        resizer_attr = getattr(model, "resizer", None)
        is_3d = getattr(model, "_qf_upscaler_arch", None) == "3d" or (
            resizer_attr is None and hasattr(model, "conv_in")
        )
        self._last_arch = "3d" if is_3d else "2d"
        tier_dim = int(
            getattr(resizer_attr, "tier_dim", 0)
            if resizer_attr is not None
            else getattr(model, "tier_dim", 0)
        )
        if tier_dim > 0:
            # Pass 1-based sharpness directly: FourierScaleEmbedding2D subtracts 1.0 internally.
            tier_val: float | None = float(self.sharpness)
        else:
            tier_val = None
            if self.sharpness != 1:
                _log.warning(
                    "MiniMax-H3 neural upscaler checkpoint has no sharpness tier conditioning "
                    "(tier_dim=0); ignoring sharpness=%d.",
                    self.sharpness,
                )

        model_ch = int(
            getattr(
                getattr(resizer_attr, "conv_in", None) if resizer_attr is not None else getattr(model, "conv_in", None),
                "out_channels",
                512 if is_3d else 640,
            )
        )

        orig_device, orig_dtype = video.device, video.dtype
        is_non_cpu = run_dev.type != "cpu"
        try:
            if is_non_cpu:
                model.to(device=run_dev)
            eff_chunk = _resolve_adaptive_chunk_frames(
                self.chunk_frames,
                run_dev=run_dev,
                is_3d=is_3d,
                target_hw=(lat_h, lat_w),
                channels=model_ch,
            )
            self._last_effective_chunk_frames = eff_chunk
            with torch.no_grad():
                norm_mean = mean_cpu.to(device=run_dev, dtype=eff_compute_dtype)
                norm_std = std_cpu.to(device=run_dev, dtype=eff_compute_dtype)
                x = video.to(device=run_dev, dtype=eff_compute_dtype, copy=True)
                x_norm = (x - norm_mean) / norm_std
                del x
                y_norm = model(
                    x_norm,
                    target_hw=(lat_h, lat_w),
                    enable_chunking=self.enable_chunking,
                    chunk_frames=eff_chunk,
                    tier=tier_val,
                )
                del x_norm
                y = y_norm * norm_std + norm_mean
                del y_norm
                if not bool(torch.isfinite(y).all()):
                    raise RuntimeError(
                        "MiniMax-H3 neural upscaler produced non-finite values."
                    )
                out = y.to(device=orig_device, dtype=orig_dtype)
        finally:
            if is_non_cpu:
                model.to(device="cpu")
                if run_dev.type == "cuda":
                    _try_empty_cuda_cache()

        return out

    def start_bg_preload(
        self,
        *,
        run_dev: torch.device | None = None,
        known_active_reserve_bytes: int = 0,
        next_stage_vram_need_bytes: int | None = None,
        _create_fn: Any = None,
    ) -> bool:
        """Start Stage-1 background native 3D Upscaler preload when proportional co-residency admits it."""
        if sys is None or sys.is_finalizing():
            return False
        if self.backend == "python":
            return False
        if _co_res.bg_preload_env_disabled(component="upscaler"):
            return False
        eff_dev_obj = run_dev
        if eff_dev_obj is None:
            if self.device is not None:
                eff_dev_obj = torch.device(self.device)
                if eff_dev_obj.type == "cuda" and eff_dev_obj.index is None:
                    if self.parallel_config is not None and self.parallel_config.devices:
                        eff_dev_obj = torch.device("cuda", int(self.parallel_config.primary_device))
                    else:
                        eff_dev_obj = torch.device(
                            "cuda", int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
                        )
            elif self.parallel_config is not None and self.parallel_config.devices:
                eff_dev_obj = torch.device("cuda", int(self.parallel_config.primary_device))
            else:
                eff_dev_obj = torch.device("cuda", 0)
        if eff_dev_obj.type != "cuda":
            return False
        dev_id = int(eff_dev_obj.index) if eff_dev_obj.index is not None else 0
        eff_dev_obj = torch.device("cuda", dev_id)
        if not _should_keep_native_upscaler_resident(
            eff_dev_obj,
            vram_budget_mb=self.vram_budget_mb,
            upscaler_bytes=_UPSCALER_DEFAULT_WEIGHT_BYTES,
            next_stage_vram_need_bytes=next_stage_vram_need_bytes,
            known_active_reserve_bytes=known_active_reserve_bytes,
            candidate_already_resident=False,
            lib=self._lib,
        ):
            return False

        try:
            ckpt_path = self._resolve_ckpt_path()
        except Exception:  # noqa: BLE001
            return False
        fkey = (os.fspath(ckpt_path), dev_id)
        cancel_ev = threading.Event()
        done_ev = threading.Event()
        with _BG_UPSCALER_PRELOAD_LOCK:
            existing = _BG_UPSCALER_FLIGHTS.get(fkey)
            if existing is not None and not existing["done_ev"].is_set() and not existing["cancel_ev"].is_set():
                return True
            start_epoch = _BG_UPSCALER_UNLOAD_EPOCH
            start_dev_epoch = _BG_UPSCALER_DEVICE_UNLOAD_EPOCHS.get(dev_id, 0)
            flight: dict[str, Any] = {
                "fkey": fkey,
                "dev_id": dev_id,
                "cancel_ev": cancel_ev,
                "done_ev": done_ev,
                "thread": None,
                "start_epoch": start_epoch,
                "start_dev_epoch": start_dev_epoch,
                "discarded": False,
                "completed": False,
            }
            _BG_UPSCALER_FLIGHTS[fkey] = flight

        def _is_aborted() -> bool:
            with _BG_UPSCALER_PRELOAD_LOCK:
                return bool(
                    cancel_ev.is_set()
                    or _BG_UPSCALER_UNLOAD_EPOCH != start_epoch
                    or _BG_UPSCALER_DEVICE_UNLOAD_EPOCHS.get(dev_id, 0) != start_dev_epoch
                    or sys is None
                    or sys.is_finalizing()
                )

        def _worker() -> None:
            new_handle: Any = None
            try:
                if _is_aborted():
                    return
                with torch.inference_mode(False), torch.no_grad():
                    if callable(_create_fn):
                        new_handle = _create_fn()
                        if _is_aborted():
                            flight["discarded"] = True
                            if new_handle is not None:
                                _destroy_upscaler_handle_best_effort(new_handle)
                            return
                        flight["completed"] = True
                        return
                    from quantfunc.native.handle import (  # noqa: PLC0415
                        MIN_ENGINE_VERSION_FOR_MULTIGPU,
                        NativeUpscalerHandle,
                    )
                    from quantfunc.native.installer import has_ready_so  # noqa: PLC0415
                    from quantfunc.native.loader import (  # noqa: PLC0415
                        has_native_upscaler_api,
                        load_lib,
                        resolve_effective_engine_version,
                    )

                    lib = self._lib
                    if lib is None:
                        if not has_ready_so(device_id=dev_id):
                            return
                        lib = load_lib(device_id=dev_id, auto_install=False, check_updates=False)
                    if not has_native_upscaler_api(lib):
                        return
                    eff_dt = self._resolve_compute_dtype(eff_dev_obj)
                    cfg_dt_str = (
                        "bf16"
                        if eff_dt == torch.bfloat16
                        else ("fp16" if eff_dt == torch.float16 else "fp32")
                    )
                    eff_ver = resolve_effective_engine_version(lib)
                    cfg: dict[str, Any] = {
                        "offload_mode": self.offload_mode,
                        "vram_budget_mb": self.vram_budget_mb,
                    }
                    if eff_ver is None or eff_ver >= (0, 0, 31):
                        cfg["compute_dtype"] = cfg_dt_str
                    if self.parallel_config is not None:
                        vae_wire = self.parallel_config.to_wire_dict(role="vae")
                        if vae_wire is not None:
                            if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_MULTIGPU:
                                return
                            cfg["parallel"] = vae_wire
                    eff_auth = sync_native_auth_config(lib, device_id=dev_id)
                    stat_key = _ckpt.stat_identity_key(ckpt_path, follow_symlinks=True)
                    if stat_key is None:
                        return
                    try:
                        lib_ref = weakref.ref(lib)
                    except TypeError:
                        return
                    auth_fp = _auth_fingerprint_sha256(eff_auth, dev_id)
                    cfg_json_str = json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    pool_key = (lib_ref, *stat_key, int(dev_id), auth_fp, cfg_json_str)
                    with _NATIVE_UPSCALER_CACHE_LOCK:
                        cand = _NATIVE_UPSCALER_CACHE.get(pool_key)
                        if cand is not None and not cand.retired and not cand.poisoned:
                            flight["completed"] = True
                            return
                    if _is_aborted():
                        return
                    accepts_pm = _create_fn_accepts_pool_managed(NativeUpscalerHandle.create)
                    create_kw: dict[str, Any] = {
                        "weights_path": ckpt_path,
                        "device_id": dev_id,
                        "config_json": cfg,
                    }
                    if accepts_pm:
                        create_kw["_pool_managed"] = True
                    new_handle = NativeUpscalerHandle.create(lib, **create_kw)
                    if _is_aborted():
                        flight["discarded"] = True
                        _destroy_upscaler_handle_best_effort(new_handle)
                        new_handle = None
                        return
                    new_entry = _NativeUpscalerPoolEntry(
                        handle=new_handle,
                        device_id=int(dev_id),
                        lock=threading.Lock(),
                        borrow_count=0,
                    )
                    evicted_to_destroy: list[_NativeUpscalerPoolEntry] = []
                    dup_found = False
                    with _NATIVE_UPSCALER_CACHE_LOCK:
                        if _is_aborted():
                            dup_found = True
                            flight["discarded"] = True
                        elif (
                            pool_key in _NATIVE_UPSCALER_CACHE
                            and not _NATIVE_UPSCALER_CACHE[pool_key].retired
                            and not _NATIVE_UPSCALER_CACHE[pool_key].poisoned
                        ):
                            dup_found = True
                        else:
                            _NATIVE_UPSCALER_CACHE[pool_key] = new_entry
                            while len(_NATIVE_UPSCALER_CACHE) > _MAX_NATIVE_UPSCALER_CACHE_ENTRIES:
                                ev_key = next((k_c for k_c in _NATIVE_UPSCALER_CACHE if k_c != pool_key), None)
                                if ev_key is None:
                                    break
                                ev_entry = _NATIVE_UPSCALER_CACHE.pop(ev_key)
                                ev_entry.retired = True
                                if ev_entry.borrow_count == 0:
                                    evicted_to_destroy.append(ev_entry)
                            flight["completed"] = True
                    for ev_entry in evicted_to_destroy:
                        _destroy_upscaler_handle_best_effort(ev_entry.handle)
                    if dup_found:
                        _destroy_upscaler_handle_best_effort(new_handle)
                    new_handle = None
            except Exception as exc:  # noqa: BLE001
                _log.debug("SDK Stage-1 background upscaler preload skipped: %s", exc)
                if new_handle is not None:
                    _destroy_upscaler_handle_best_effort(new_handle)
            finally:
                with _BG_UPSCALER_PRELOAD_LOCK:
                    if _BG_UPSCALER_FLIGHTS.get(fkey) is flight:
                        _BG_UPSCALER_FLIGHTS.pop(fkey, None)
                done_ev.set()

        th = threading.Thread(target=_worker, name=f"qf-sdk-bg-upscaler-preload-{dev_id}", daemon=True)
        flight["thread"] = th
        try:
            if _is_aborted():
                with _BG_UPSCALER_PRELOAD_LOCK:
                    if _BG_UPSCALER_FLIGHTS.get(fkey) is flight:
                        _BG_UPSCALER_FLIGHTS.pop(fkey, None)
                done_ev.set()
                return False
            th.start()
            return True
        except BaseException:
            with _BG_UPSCALER_PRELOAD_LOCK:
                if _BG_UPSCALER_FLIGHTS.get(fkey) is flight:
                    _BG_UPSCALER_FLIGHTS.pop(fkey, None)
            done_ev.set()
            return False

    def _try_run_native(
        self,
        video: torch.Tensor,
        *,
        ckpt_path: Path,
        run_dev: torch.device,
        target_hw: tuple[int, int],
        norm_stats: tuple[torch.Tensor, torch.Tensor],
        compute_dtype: torch.dtype | None = None,
        next_stage_vram_need_bytes: int | None = None,
    ) -> torch.Tensor | None:
        if self.backend == "python":
            return None
        require_native = self.backend == "native"
        if run_dev.type != "cuda":
            if require_native:
                raise RuntimeError(
                    f"MiniMax-H3 neural upscaler: backend='native' requires CUDA device, got {run_dev}."
                )
            return None

        from quantfunc.native.capi import (  # noqa: PLC0415
            QF_DTYPE_BF16,
            QF_DTYPE_FP16,
            QF_DTYPE_FP32,
            QF_UPSCALER_FLAG_INPUT_IS_HOST,
            QF_UPSCALER_FLAG_OUTPUT_IS_HOST,
        )
        from quantfunc.native.errors import UnsupportedError  # noqa: PLC0415
        from quantfunc.native.handle import (  # noqa: PLC0415
            MIN_ENGINE_VERSION_FOR_MULTIGPU,
            NativeUpscalerHandle,
        )
        from quantfunc.native.installer import has_ready_so  # noqa: PLC0415
        from quantfunc.native.loader import (  # noqa: PLC0415
            describe_engine_version,
            has_native_upscaler_api,
            load_lib,
            resolve_effective_engine_version,
        )

        dev_id = (
            int(run_dev.index)
            if run_dev.index is not None
            else (
                int(self.parallel_config.primary_device)
                if (self.parallel_config is not None and self.parallel_config.devices)
                else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
            )
        )
        if run_dev.type == "cuda" and run_dev.index is None:
            run_dev = torch.device("cuda", dev_id)
        lib = self._lib
        if lib is None:
            if not has_ready_so(device_id=dev_id):
                if require_native:
                    raise RuntimeError("MiniMax-H3 neural upscaler: backend='native' but QuantFunc engine is not installed.")
                return None
            lib = load_lib(device_id=dev_id, auto_install=False, check_updates=False)
        if not has_native_upscaler_api(lib):
            if require_native:
                raise UnsupportedError("Loaded QuantFunc engine lacks qf_upscaler_* C-API (#64..#71)")
            return None

        eff_dt = compute_dtype if compute_dtype is not None else self._resolve_compute_dtype(run_dev)
        dt_map = {torch.float32: QF_DTYPE_FP32, torch.float16: QF_DTYPE_FP16, torch.bfloat16: QF_DTYPE_BF16}
        native_dt = eff_dt if eff_dt in dt_map else torch.float32
        cfg_dt_str = "bf16" if native_dt == torch.bfloat16 else ("fp16" if native_dt == torch.float16 else "fp32")
        eff_ver = resolve_effective_engine_version(lib)
        cfg: dict[str, Any] = {
            "offload_mode": self.offload_mode,
            "vram_budget_mb": self.vram_budget_mb,
        }
        if eff_ver is None or eff_ver >= (0, 0, 31):
            cfg["compute_dtype"] = cfg_dt_str
        elif native_dt != torch.float32:
            native_dt = torch.float32
        if self.parallel_config is not None:
            vae_wire = self.parallel_config.to_wire_dict(role="vae")
            if vae_wire is not None:
                if eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_MULTIGPU:
                    raise UnsupportedError(
                        f"Multi-GPU upscaler requires QuantFunc Engine >= {MIN_ENGINE_VERSION_FOR_MULTIGPU}, "
                        f"found {describe_engine_version(lib, eff_ver)}"
                    )
                cfg["parallel"] = vae_wire

        orig_device, orig_dtype = video.device, video.dtype
        mean_cpu, std_cpu = norm_stats
        b, c, t, in_h, in_w = video.shape
        lat_h, lat_w = target_hw
        eff_auth = sync_native_auth_config(lib, device_id=dev_id)

        def _exec_handle(handle: Any) -> torch.Tensor:
            with torch.no_grad():
                norm_mean = mean_cpu.to(device=run_dev, dtype=torch.float32)
                norm_std = std_cpu.to(device=run_dev, dtype=torch.float32)
                x_norm = ((video.to(device=run_dev, dtype=torch.float32) - norm_mean) / norm_std).to(dtype=native_dt).contiguous()
                y_norm = torch.empty((b, c, t, lat_h, lat_w), device=run_dev, dtype=native_dt)
                qf_dt = dt_map[native_dt]
                if torch.cuda.is_available() and run_dev.type == "cuda":
                    raw_stream = int(torch.cuda.current_stream(run_dev).cuda_stream)
                    stream_ptr = raw_stream if raw_stream != 0 else _CUDA_STREAM_LEGACY
                else:
                    stream_ptr = 0
                run_params = handle.new_run_params()
                run_params.latent_in = int(x_norm.data_ptr())
                run_params.latent_in_bytes = int(x_norm.numel() * x_norm.element_size())
                run_params.latent_out = int(y_norm.data_ptr())
                run_params.latent_out_capacity = int(y_norm.numel() * y_norm.element_size())
                run_params.in_dims = (ctypes.c_int32 * 5)(int(b), int(c), int(t), int(in_h), int(in_w))
                run_params.target_latent_t = int(t)
                run_params.target_latent_h = int(lat_h)
                run_params.target_latent_w = int(lat_w)
                run_params.scale_override = 0.0
                run_params.in_dtype = int(qf_dt)
                run_params.out_dtype = int(qf_dt)
                run_params.sharpness = int(self.sharpness)
                run_params.tile_h = 0
                run_params.tile_w = 0
                run_params.tile_overlap = 0
                run_params.chunk_t = 0
                flags = 0
                if not x_norm.is_cuda:
                    flags |= QF_UPSCALER_FLAG_INPUT_IS_HOST
                if not y_norm.is_cuda:
                    flags |= QF_UPSCALER_FLAG_OUTPUT_IS_HOST
                run_params.flags = int(flags)
                run_params.producer_stream = int(stream_ptr)
                run_params.options_json = None
                handle.run(run_params)
                y = y_norm.float() * norm_std + norm_mean
                if not bool(torch.isfinite(y).all()):
                    raise RuntimeError("Native MiniMax-H3 upscaler produced non-finite values.")
                self._last_arch = "native"
                return y.to(device=orig_device, dtype=orig_dtype)

        pool_key: tuple[Any, ...] | None = None
        stat_key = _ckpt.stat_identity_key(ckpt_path, follow_symlinks=True)
        if stat_key is not None:
            try:
                lib_ref = weakref.ref(lib)
            except TypeError:
                lib_ref = None
            if lib_ref is not None:
                auth_fp = _auth_fingerprint_sha256(eff_auth, dev_id)
                cfg_json_str = json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
                pool_key = (lib_ref, *stat_key, int(dev_id), auth_fp, cfg_json_str)

        if pool_key is None:
            handle = NativeUpscalerHandle.create(
                lib,
                weights_path=ckpt_path,
                device_id=dev_id,
                config_json=cfg,
            )
            try:
                return _exec_handle(handle)
            finally:
                handle.destroy()

        accepts_pm = _create_fn_accepts_pool_managed(NativeUpscalerHandle.create)
        while True:
            entry: _NativeUpscalerPoolEntry | None = None
            with _NATIVE_UPSCALER_CACHE_LOCK:
                cand = _NATIVE_UPSCALER_CACHE.get(pool_key)
                if cand is not None and not cand.retired and not cand.poisoned:
                    acq = getattr(cand.handle, "acquire_borrow", None)
                    if callable(acq) and acq():
                        cand.borrow_count += 1
                        _NATIVE_UPSCALER_CACHE.move_to_end(pool_key)
                        entry = cand
                    else:
                        cand.retired = True
                        _NATIVE_UPSCALER_CACHE.pop(pool_key, None)

            if entry is None:
                create_kw: dict[str, Any] = {
                    "weights_path": ckpt_path,
                    "device_id": dev_id,
                    "config_json": cfg,
                }
                if accepts_pm:
                    create_kw["_pool_managed"] = True
                new_handle = NativeUpscalerHandle.create(lib, **create_kw)
                supports_pool_proto = (
                    callable(getattr(new_handle, "acquire_borrow", None))
                    and callable(getattr(new_handle, "release_borrow", None))
                    and callable(getattr(new_handle, "unload_vram", None))
                )
                if not supports_pool_proto:
                    try:
                        return _exec_handle(new_handle)
                    finally:
                        new_handle.destroy()
                if not new_handle.acquire_borrow():
                    new_handle.destroy()
                    continue
                new_entry = _NativeUpscalerPoolEntry(
                    handle=new_handle,
                    device_id=int(dev_id),
                    lock=threading.Lock(),
                    borrow_count=1,
                )
                evicted_to_destroy: list[_NativeUpscalerPoolEntry] = []
                dup_new_handle = False
                with _NATIVE_UPSCALER_CACHE_LOCK:
                    existing = _NATIVE_UPSCALER_CACHE.get(pool_key)
                    if existing is not None and not existing.retired and not existing.poisoned:
                        dup_new_handle = True
                    else:
                        if existing is not None:
                            _NATIVE_UPSCALER_CACHE.pop(pool_key, None)
                        _NATIVE_UPSCALER_CACHE[pool_key] = new_entry
                        while len(_NATIVE_UPSCALER_CACHE) > _MAX_NATIVE_UPSCALER_CACHE_ENTRIES:
                            ev_key = None
                            for k_cand, e_cand in _NATIVE_UPSCALER_CACHE.items():
                                if k_cand != pool_key:
                                    ev_key = k_cand
                                    break
                            if ev_key is None:
                                break
                            ev_entry = _NATIVE_UPSCALER_CACHE.pop(ev_key)
                            ev_entry.retired = True
                            if ev_entry.borrow_count == 0:
                                evicted_to_destroy.append(ev_entry)
                            # Active borrower destroys retired ev_entry when borrow_count reaches 0.
                        entry = new_entry
                for ev_entry in evicted_to_destroy:
                    _destroy_upscaler_handle_best_effort(ev_entry.handle)
                if dup_new_handle:
                    new_handle.release_borrow()
                    new_handle.destroy()
                    continue

            assert entry is not None
            retry_clean = False
            destroy_on_exit = False
            try:
                with entry.lock:
                    if entry.poisoned or entry.retired:
                        retry_clean = True
                    else:
                        try:
                            out = _exec_handle(entry.handle)
                        except BaseException:
                            with _NATIVE_UPSCALER_CACHE_LOCK:
                                entry.poisoned = True
                                entry.retired = True
                                if _NATIVE_UPSCALER_CACHE.get(pool_key) is entry:
                                    _NATIVE_UPSCALER_CACHE.pop(pool_key, None)
                            _mark_handle_retire_when_idle(entry.handle)
                            raise

                        upscaler_bytes = _safe_upscaler_resident_bytes(entry.handle)
                        keep_res = _should_keep_native_upscaler_resident(
                            run_dev,
                            vram_budget_mb=self.vram_budget_mb,
                            upscaler_bytes=upscaler_bytes,
                            next_stage_vram_need_bytes=next_stage_vram_need_bytes,
                            lib=lib,
                        )
                        if not keep_res:
                            has_ul_sym = callable(getattr(lib, "qf_upscaler_unload_vram", None))
                            ul_fn = getattr(entry.handle, "unload_vram", None)
                            ul_ok = False
                            if has_ul_sym and callable(ul_fn):
                                try:
                                    ul_fn(0)
                                    ul_ok = True
                                except Exception as exc:  # noqa: BLE001
                                    _log.debug(
                                        "NativeUpscalerHandle post-run unload_vram(0) failed; poisoning handle: %s",
                                        exc,
                                    )
                            if not ul_ok:
                                with _NATIVE_UPSCALER_CACHE_LOCK:
                                    entry.poisoned = True
                                    entry.retired = True
                                    if _NATIVE_UPSCALER_CACHE.get(pool_key) is entry:
                                        _NATIVE_UPSCALER_CACHE.pop(pool_key, None)
                                _mark_handle_retire_when_idle(entry.handle)
                        return out
            finally:
                with _NATIVE_UPSCALER_CACHE_LOCK:
                    entry.borrow_count = max(0, entry.borrow_count - 1)
                    if entry.borrow_count == 0 and (entry.retired or entry.poisoned):
                        destroy_on_exit = True
                rel = getattr(entry.handle, "release_borrow", None)
                if callable(rel):
                    rel()
                if destroy_on_exit:
                    _destroy_upscaler_handle_best_effort(entry.handle)
            if retry_clean:
                continue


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
    "QuantFuncH3LatentUpscalerModel",
    "cancel_bg_upscaler_preload",
    "clear_h3_upscaler_cache",
    "resolve_h3_upscaler_path",
    "wait_bg_upscaler_preload",
]
