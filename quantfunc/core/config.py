"""Model-agnostic engine configuration, attention backends, cache/quality dials, and secure auth management."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import math
import operator
import os
import re
import secrets
import stat
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._gpu_combos import (
    PARALLEL_MAX_WORLD,
    _INT32_MAX,
    _validate_raw_int_sequence,
    resolve_gpu_devices_spec,
)
from quantfunc.core.memory import register_vram_cache_cleaner as _register_vram_cache_cleaner
from quantfunc.native.handle import (
    _BUNDLED_DEFAULT_CONFIG_PATH,
    _ENV_FALLBACK_ENDPOINTS,
    CREATE_CONFIG_ALLOWLIST,
    DEFAULT_REFINE_ALGO,
    VALID_KEEP_HOST_BACKUP_POLICIES,
    VALID_REFINE_ALGOS,
    VALID_REFINE_STEP_ANCHORS,
    VALID_WEIGHT_BIT_MODES,
    _normalize_fallback_endpoints,
    _normalize_plugin_promo_code,
    _resolve_fallback_endpoints,
    clear_auth_sync_cache,
    configure_native_auth,
    get_lib_auth_state as _native_get_lib_auth_state,
    probe_multigpu_entitlement,
    record_lib_auth_state as _native_record_lib_auth_state,
    snapshot_auth_synced_libs,
)
from quantfunc.native.installer import (
    _canon_cache_path,
    _open_regular_ro_nonblock,
    _stat4,
    validate_https_url,
)

DEFAULT_TIMESTEP_SCALE: float = 1000.0
DEFAULT_MAX_CONTEXT_SEQ: int = 4096
DEFAULT_QUALITY_RATIO: float = 0.80
DEFAULT_SERVER_URL: str = "https://service.quantfunc.com"

WIRE_QUALITY_RATIO_KEY: str = "cat_keep_ratio"

ATTENTION_BACKENDS: tuple[str, ...] = ("auto", "int8", "i4xi8", "int4", "fp16")
_ATTENTION_BACKEND_ALIASES: dict[str, str] = {
    "int4_pv8": "i4xi8",
    "sage": "int8",
    "qfa": "int8",
    "fp16_native": "fp16",
    "native": "fp16",
    "flash": "fp16",
}

OFFLOAD_MODES: tuple[str, ...] = ("auto", "resident", "block_offload")
PRODUCER_STREAM_MODES: tuple[str, ...] = ("sync", "torch_current")
MAX_VRAM_BUDGET_MB: int = (1 << 44) - 1  # floor(UINT64_MAX / 1 MiB)
MAX_CACHE_THRESH: float = 100.0
MAX_REFINE_STEPS: int = 64
REFINE_STEP_ANCHORS: tuple[str, ...] = ("auto", "first", "last", "ends")

PARALLEL_MIN_TIMEOUT_MS: int = 1000
PARALLEL_MAX_TIMEOUT_MS: int = 86_400_000
PARALLEL_DEFAULT_TIMEOUT_MS: int = 120_000
PARALLEL_STRATEGIES: tuple[str, ...] = ("auto", "ulysses_sp", "stage_split", "cfg_parallel", "hybrid_cfg_sp")
_PARALLEL_STRATEGY_ALIASES: dict[str, str] = {"pipeline_split": "stage_split"}
PARALLEL_VAE_STRATEGIES: tuple[str, ...] = ("auto", "vae_spatial_tile", "vae_temporal", "vae_batch", "single")
PARALLEL_TRANSPORTS: tuple[str, ...] = ("auto", "p2p", "host_staging", "nccl")
PARALLEL_WIRE_DTYPES: tuple[str, ...] = ("auto", "native", "int8_g64")
PARALLEL_BALANCE_MODES: tuple[str, ...] = ("auto", "static", "dynamic_ema")
ENGINE_PARALLEL_WIRE_KEYS: frozenset[str] = frozenset(
    {
        "devices",
        "strategy",
        "transport",
        "wire_dtype",
        "balance_mode",
        "timeout_ms",
        "prefix_guard",
        "vram_weights",
    }
)
_ENV_LICENSE_PATH = "QF_LICENSE_PATH"

_API_KEY_RE = re.compile(r"qf_[0-9a-f]{64}")
_ENV_API_KEY = "QUANTFUNC_API_KEY"
_ENV_SERVER_URL = "QF_SERVER_URL"
_ENV_CONFIG_PATH = "QF_CONFIG_PATH"
_ENV_LEGACY_KEYFILE = "QF_NATIVE_KEYFILE"
_ENV_CACHE_DIR = "QF_CACHE_DIR"
_ENV_PLUGIN_CODE = "QUANTFUNC_PLUGIN_CODE"
_ENV_PLUGIN_CODE_ALT = "QF_PLUGIN_CODE"
_PLUGIN_CODE_LOCK = threading.Lock()
_EXPLICIT_PLUGIN_CODE: str | None = None


def set_plugin_code(code: str | None) -> str | None:
    """Set or clear the process-level plugin code; invalid/empty values silently clear and return ``None``."""
    global _EXPLICIT_PLUGIN_CODE
    normalized = _normalize_plugin_promo_code(code) or None
    with _PLUGIN_CODE_LOCK:
        _EXPLICIT_PLUGIN_CODE = normalized
    return normalized


def get_plugin_code() -> str | None:
    """Return effective normalized plugin code (``set_plugin_code`` > ``QUANTFUNC_PLUGIN_CODE`` > ``QF_PLUGIN_CODE``)."""
    with _PLUGIN_CODE_LOCK:
        explicit = _EXPLICIT_PLUGIN_CODE
    if explicit:
        return explicit
    for env_name in (_ENV_PLUGIN_CODE, _ENV_PLUGIN_CODE_ALT):
        norm = _normalize_plugin_promo_code(os.environ.get(env_name, ""))
        if norm:
            return norm
    return None


def default_config_path() -> str:
    """Return user config file path (``QF_CONFIG_PATH`` > ``QF_NATIVE_KEYFILE`` > ``~/.config/quantfunc/config.json``)."""
    for env_name in (_ENV_CONFIG_PATH, _ENV_LEGACY_KEYFILE):
        val = os.environ.get(env_name, "").strip()
        if val:
            return os.path.abspath(os.path.expanduser(val))
    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".config", "quantfunc", "config.json"))


def default_cache_dir() -> str:
    """Return user cache root directory (``QF_CACHE_DIR`` > Windows ``%LOCALAPPDATA%\\quantfunc`` / POSIX ``XDG_CACHE_HOME`` > ``~/.cache/quantfunc``)."""
    env_val = os.environ.get(_ENV_CACHE_DIR, "").strip()
    if env_val:
        return os.path.abspath(os.path.expanduser(env_val))
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return os.path.abspath(os.path.join(local_app_data, "quantfunc"))
        return os.path.abspath(os.path.join(os.path.expanduser("~"), ".cache", "quantfunc"))
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.abspath(os.path.join(base, "quantfunc"))


def normalize_attention_backend(value: str | None) -> str:
    """Normalize an attention backend identifier or supported compatibility alias."""
    if value is None:
        return "auto"
    if not isinstance(value, str):
        raise ValueError(f"attention_backend must be a string, got {type(value).__name__}")
    raw = value.strip().lower()
    if not raw:
        return "auto"
    mapped = _ATTENTION_BACKEND_ALIASES.get(raw, raw)
    if mapped not in ATTENTION_BACKENDS:
        raise ValueError(
            f"Unsupported attention_backend {value!r}; expected one of {ATTENTION_BACKENDS}"
        )
    return mapped


def _validate_finite_range(value: Any, name: str, lo: float, hi: float, *, strict_lo: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if (strict_lo and not (lo < out <= hi)) or (not strict_lo and not (lo <= out <= hi)):
        bracket = "(" if strict_lo else "["
        raise ValueError(f"{name} must be within {bracket}{lo}, {hi}], got {out!r}")
    return out


def _validate_vram_budget_mb(vram_budget_mb: Any) -> int:
    """Validate non-bool integer ``vram_budget_mb`` in ``[0, MAX_VRAM_BUDGET_MB]``."""
    if isinstance(vram_budget_mb, bool) or not isinstance(vram_budget_mb, int):
        raise ValueError(f"vram_budget_mb must be an integer, got {vram_budget_mb!r}")
    if not 0 <= vram_budget_mb <= MAX_VRAM_BUDGET_MB:
        raise ValueError(f"vram_budget_mb must be in [0, {MAX_VRAM_BUDGET_MB}], got {vram_budget_mb!r}")
    return int(vram_budget_mb)


def validate_runtime_memory_options(
    *,
    pinned_memory: bool = False,
    offload_mode: str = "auto",
    vram_budget_mb: int = 0,
) -> tuple[bool, str, int]:
    """Validate strict runtime memory/offload options shared across engine and model configs."""
    if not isinstance(offload_mode, str) or offload_mode not in OFFLOAD_MODES:
        raise ValueError(f"offload_mode must be one of {OFFLOAD_MODES}, got {offload_mode!r}")

    if not isinstance(pinned_memory, bool):
        raise ValueError(f"pinned_memory must be bool, got {pinned_memory!r}")

    vram_budget_mb = _validate_vram_budget_mb(vram_budget_mb)
    return pinned_memory, offload_mode, vram_budget_mb


def resolve_vram_budget_mb(vram_budget_bytes: int | None, vram_budget_mb: int) -> int:
    """Resolve optional ``vram_budget_bytes`` / ``vram_budget_mb`` pair into validated MiB."""
    vram_budget_mb = _validate_vram_budget_mb(vram_budget_mb)
    if vram_budget_bytes is not None:
        if isinstance(vram_budget_bytes, bool) or not isinstance(vram_budget_bytes, int) or vram_budget_bytes <= 0:
            raise ValueError(f"vram_budget_bytes must be a positive int, got {vram_budget_bytes!r}")
        if vram_budget_mb > 0:
            raise ValueError(
                "Cannot pass both 'vram_budget_bytes' and nonzero 'vram_budget_mb'"
            )
        eff_mb = max(1, int(vram_budget_bytes) >> 20)
        if eff_mb > MAX_VRAM_BUDGET_MB:
            raise ValueError(
                f"vram_budget_bytes ({vram_budget_bytes}) exceeds MAX_VRAM_BUDGET_MB ({MAX_VRAM_BUDGET_MB})"
            )
        return eff_mb
    return vram_budget_mb


@dataclass(frozen=True)
class CacheConfig:
    """Model-agnostic step-cache and block-cache threshold dials."""

    step_cache: float = 0.0
    block_cache: float = 0.0
    step_cache_diff_beta: float = 0.0

    def __post_init__(self) -> None:
        sc = _validate_finite_range(self.step_cache, "step_cache", 0.0, MAX_CACHE_THRESH)
        bc = _validate_finite_range(self.block_cache, "block_cache", 0.0, MAX_CACHE_THRESH)
        beta = _validate_finite_range(self.step_cache_diff_beta, "step_cache_diff_beta", 0.0, 1.0)
        object.__setattr__(self, "step_cache", sc)
        object.__setattr__(self, "block_cache", bc)
        object.__setattr__(self, "step_cache_diff_beta", beta)

    def to_session_options(self) -> dict[str, float]:
        opts: dict[str, float] = {}
        if self.step_cache > 0.0:
            opts["step_cache_thresh"] = float(self.step_cache)
            if self.step_cache_diff_beta > 0.0:
                opts["step_cache_diff_beta"] = float(self.step_cache_diff_beta)
        if self.block_cache > 0.0:
            opts["block_cache_thresh"] = float(self.block_cache)
        return opts


@dataclass(frozen=True)
class QualityConfig:
    """Quality enhancement mode controlling the native quality ratio wire parameter."""

    quality_enhance: bool = False
    default_ratio: float = DEFAULT_QUALITY_RATIO

    def __post_init__(self) -> None:
        if not isinstance(self.quality_enhance, bool):
            raise ValueError(f"quality_enhance must be bool, got {self.quality_enhance!r}")
        ratio = _validate_finite_range(self.default_ratio, "default_ratio", 0.0, 1.0, strict_lo=True)
        object.__setattr__(self, "default_ratio", ratio)

    def effective_ratio(self) -> float:
        return 1.0 if self.quality_enhance else float(self.default_ratio)


def refine_steps_to_pct(refine_steps: int, total_steps: int) -> float:
    """Convert an exact step count into the equivalent refinement percentage for ``total_steps``.

    Maps ``refine_steps <= 0`` or ``total_steps <= 0`` to ``0.0``,
    ``refine_steps >= total_steps`` to ``100.0``, and interior values
    ``1 <= refine_steps < total_steps`` to the interval midpoint
    ``(refine_steps - 0.5) * 100.0 / float(total_steps)`` so ceiling-based
    step quantization recovers ``refine_steps`` losslessly.
    """
    if isinstance(refine_steps, bool) or not isinstance(refine_steps, int):
        raise ValueError(f"refine_steps must be an int, got {refine_steps!r}")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int):
        raise ValueError(f"total_steps must be an int, got {total_steps!r}")
    if refine_steps <= 0 or total_steps <= 0:
        return 0.0
    if refine_steps >= total_steps:
        return 100.0
    return (float(refine_steps) - 0.5) * 100.0 / float(total_steps)


def validate_refine_options(
    *,
    refine_steps: Any = None,
    refine_step_pct: Any = None,
    refine_step_anchor: Any = None,
) -> dict[str, Any]:
    """Fail-closed validation for step-level activation refinement session parameters."""
    if refine_steps is not None and refine_step_pct is not None:
        raise ValueError("Pass at most one of 'refine_steps' or 'refine_step_pct', not both")
    opts: dict[str, Any] = {}
    if refine_steps is not None:
        if isinstance(refine_steps, bool) or not isinstance(refine_steps, int):
            raise ValueError(f"refine_steps must be an int, got {refine_steps!r}")
        if not (0 <= refine_steps <= MAX_REFINE_STEPS):
            raise ValueError(f"refine_steps must be in [0, {MAX_REFINE_STEPS}], got {refine_steps!r}")
        opts["refine_steps"] = int(refine_steps)
    if refine_step_pct is not None:
        opts["refine_step_pct"] = _validate_finite_range(refine_step_pct, "refine_step_pct", 0.0, 100.0)
    if refine_step_anchor is not None:
        if not isinstance(refine_step_anchor, str) or refine_step_anchor not in VALID_REFINE_STEP_ANCHORS:
            raise ValueError(
                f"refine_step_anchor must be one of {tuple(sorted(VALID_REFINE_STEP_ANCHORS))}, "
                f"got {refine_step_anchor!r}"
            )
        opts["refine_step_anchor"] = refine_step_anchor
    return opts


_normalize_parallel_devices = _validate_raw_int_sequence


def _normalize_parallel_strategy(value: Any, *, world_size: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"strategy must be a string, got {type(value).__name__}")
    norm = _PARALLEL_STRATEGY_ALIASES.get(value.strip().lower(), value.strip().lower())
    if norm not in PARALLEL_STRATEGIES:
        raise ValueError(f"strategy must be one of {PARALLEL_STRATEGIES}, got {value!r}")
    if world_size > 1:
        if norm == "cfg_parallel" and world_size != 2:
            raise ValueError(f"cfg_parallel requires 2 devices, got {world_size}")
        if norm == "hybrid_cfg_sp" and (world_size < 4 or world_size % 2 != 0):
            raise ValueError(f"hybrid_cfg_sp requires an even number >= 4 devices, got {world_size}")
    return norm


def _normalize_parallel_choice(value: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    norm = value.strip().lower()
    if norm not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return norm


def _normalize_vram_weights(raw: Sequence[float] | None, *, world_size: int) -> tuple[float, ...]:
    if not raw:
        return ()
    if isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence):
        raise ValueError(f"vram_weights must be a sequence of numbers, got {type(raw).__name__}")
    out: list[float] = []
    for w in raw:
        if isinstance(w, bool) or not isinstance(w, int | float):
            raise ValueError(f"vram_weights entries must be numbers (not bool), got {w!r}")
        wf = float(w)
        if not math.isfinite(wf) or wf <= 0.0:
            raise ValueError(f"vram_weights entries must be finite and > 0, got {w!r}")
        out.append(wf)
    try:
        total = math.fsum(out)
    except OverflowError as exc:
        raise ValueError("vram_weights sum overflows IEEE-754 double") from exc
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("vram_weights sum must be finite and > 0")
    if world_size > 0 and len(out) != world_size:
        raise ValueError(f"vram_weights length ({len(out)}) must match devices length ({world_size})")
    return tuple(out)


@dataclass(frozen=True)
class ParallelConfig:
    """Model-agnostic multi-GPU execution configuration matching native ``ParallelSpec``."""

    devices: tuple[int, ...] = ()
    strategy: str = "auto"
    vae_strategy: str = "auto"
    transport: str = "auto"
    wire_dtype: str = "auto"
    balance_mode: str = "auto"
    timeout_ms: int = PARALLEL_DEFAULT_TIMEOUT_MS
    prefix_guard: bool = True
    vram_weights: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        devs = _normalize_parallel_devices(self.devices)
        object.__setattr__(self, "devices", devs)
        object.__setattr__(self, "strategy", _normalize_parallel_strategy(self.strategy, world_size=len(devs)))
        object.__setattr__(
            self,
            "vae_strategy",
            _normalize_parallel_choice(self.vae_strategy, PARALLEL_VAE_STRATEGIES, "vae_strategy"),
        )
        object.__setattr__(
            self,
            "transport",
            _normalize_parallel_choice(self.transport, PARALLEL_TRANSPORTS, "transport"),
        )
        object.__setattr__(
            self,
            "wire_dtype",
            _normalize_parallel_choice(self.wire_dtype, PARALLEL_WIRE_DTYPES, "wire_dtype"),
        )
        object.__setattr__(
            self,
            "balance_mode",
            _normalize_parallel_choice(self.balance_mode, PARALLEL_BALANCE_MODES, "balance_mode"),
        )
        if isinstance(self.timeout_ms, bool) or not isinstance(self.timeout_ms, int):
            raise ValueError(f"timeout_ms must be an integer (not bool), got {self.timeout_ms!r}")
        if not (PARALLEL_MIN_TIMEOUT_MS <= self.timeout_ms <= PARALLEL_MAX_TIMEOUT_MS):
            raise ValueError(
                f"timeout_ms must be within [{PARALLEL_MIN_TIMEOUT_MS}, {PARALLEL_MAX_TIMEOUT_MS}], got {self.timeout_ms}"
            )
        if not isinstance(self.prefix_guard, bool):
            raise ValueError(f"prefix_guard must be bool, got {self.prefix_guard!r}")
        object.__setattr__(self, "vram_weights", _normalize_vram_weights(self.vram_weights, world_size=len(devs)))

    @classmethod
    def from_gpu_combo(
        cls,
        combo: int | Sequence[int] | str | None,
        *,
        gpu_probe: Callable[[], Sequence[Any]] | None = None,
        allow_fallback: bool = False,
        strategy: str = "auto",
        vae_strategy: str = "auto",
        transport: str = "auto",
        wire_dtype: str = "auto",
        balance_mode: str = "auto",
        timeout_ms: int = PARALLEL_DEFAULT_TIMEOUT_MS,
        prefix_guard: bool = True,
        vram_weights: Sequence[float] = (),
    ) -> ParallelConfig:
        """Build a validated ``ParallelConfig`` from a GPU combo label, index CSV, int, sequence, or auto.

        When ``gpu_probe`` is ``None`` and no GPUs are visible (e.g. CPU-only CI with
        ``CUDA_VISIBLE_DEVICES=""``), numeric index specs (``"0,1"``, ``1``, ``[0, 1]``)
        still parse syntactically while canonical combo labels fail closed unless
        ``allow_fallback=True``. Whenever a non-empty inventory exists (live or via
        ``gpu_probe``), bounds and homogeneity are strictly enforced.
        """
        devs = resolve_gpu_devices_spec(
            combo,
            gpu_probe=gpu_probe,
            allow_fallback=allow_fallback,
            validate_inventory=True,
        )
        return cls(
            devices=devs,
            strategy=strategy,
            vae_strategy=vae_strategy,
            transport=transport,
            wire_dtype=wire_dtype,
            balance_mode=balance_mode,
            timeout_ms=timeout_ms,
            prefix_guard=prefix_guard,
            vram_weights=tuple(vram_weights),
        )

    @property
    def is_distributed(self) -> bool:
        return len(self.devices) > 1

    @property
    def primary_device(self) -> int:
        return self.devices[0] if self.devices else 0

    def to_wire_dict(self, *, role: str = "transformer") -> dict[str, Any] | None:
        if role not in ("transformer", "vae"):
            raise ValueError(f"role must be 'transformer' or 'vae', got {role!r}")
        if not self.is_distributed:
            return None
        if role == "vae":
            if self.vae_strategy == "single":
                return None
            selected_strategy = self.vae_strategy
        else:
            selected_strategy = self.strategy
        return {
            "devices": list(self.devices),
            "strategy": selected_strategy,
            "transport": self.transport,
            "wire_dtype": self.wire_dtype,
            "balance_mode": self.balance_mode,
            "timeout_ms": self.timeout_ms,
            "prefix_guard": self.prefix_guard,
            "vram_weights": list(self.vram_weights),
        }


def normalize_parallel_config(
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    *,
    devices: int | Sequence[int] | str | None = None,
    parallel_config: ParallelConfig | Mapping[str, Any] | None = None,
    strategy: str | None = None,
    wire_dtype: str | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    gpu_probe: Callable[[], Sequence[Any]] | None = None,
) -> ParallelConfig | None:
    """Coerce ``ParallelConfig``, mapping, ``devices``, or ``gpu_devices`` into a validated ``ParallelConfig``."""
    src = parallel if parallel is not None else parallel_config
    if gpu_devices is not None and (devices is not None or parallel is not None or parallel_config is not None):
        raise ValueError("Pass at most one of 'gpu_devices' or 'devices'/'parallel', not both")
    if src is None and devices is None and gpu_devices is None and strategy is None and wire_dtype is None:
        return None
    eff_raw_devices: int | Sequence[int] | str | None = gpu_devices if gpu_devices is not None else devices
    validate_inv = True
    if isinstance(src, ParallelConfig):
        if eff_raw_devices is None and strategy is None and wire_dtype is None:
            return src
        resolved_devs = (
            resolve_gpu_devices_spec(
                eff_raw_devices,
                gpu_probe=gpu_probe,
                allow_fallback=False,
                validate_inventory=validate_inv,
            )
            if eff_raw_devices is not None
            else src.devices
        )
        return ParallelConfig(
            devices=resolved_devs,
            strategy=strategy if strategy is not None else src.strategy,
            vae_strategy=src.vae_strategy,
            transport=src.transport,
            wire_dtype=wire_dtype if wire_dtype is not None else src.wire_dtype,
            balance_mode=src.balance_mode,
            timeout_ms=src.timeout_ms,
            prefix_guard=src.prefix_guard,
            vram_weights=src.vram_weights,
        )
    if src is not None:
        if not isinstance(src, Mapping):
            raise TypeError(f"parallel must be ParallelConfig, mapping, or None, got {type(src).__name__}")
        kw = dict(src)
        if eff_raw_devices is not None:
            kw["devices"] = resolve_gpu_devices_spec(
                eff_raw_devices,
                gpu_probe=gpu_probe,
                allow_fallback=False,
                validate_inventory=validate_inv,
            )
        elif "devices" in kw and kw["devices"] is not None:
            raw_kw_devs = kw["devices"]
            kw["devices"] = resolve_gpu_devices_spec(
                raw_kw_devs,
                gpu_probe=gpu_probe,
                allow_fallback=False,
                validate_inventory=True,
            )
        if strategy is not None:
            kw["strategy"] = strategy
        if wire_dtype is not None:
            kw["wire_dtype"] = wire_dtype
        if (
            kw.get("devices") in (None, ())
            and set(kw.keys()) <= {"devices"}
            and strategy is None
            and wire_dtype is None
        ):
            return None
        return ParallelConfig(**kw)
    resolved_only = (
        resolve_gpu_devices_spec(
            eff_raw_devices,
            gpu_probe=gpu_probe,
            allow_fallback=False,
            validate_inventory=validate_inv,
        )
        if eff_raw_devices is not None
        else None
    )
    if resolved_only == () and strategy is None and wire_dtype is None:
        return None
    kw_only: dict[str, Any] = {}
    if resolved_only is not None:
        kw_only["devices"] = resolved_only
    if strategy is not None:
        kw_only["strategy"] = strategy
    if wire_dtype is not None:
        kw_only["wire_dtype"] = wire_dtype
    return ParallelConfig(**kw_only)


@dataclass
class EngineConfig:
    """Create-time engine configuration covering the strict 23-key C-API create allowlist."""

    model_arch: str = "auto"
    config_path: str | None = None
    connectors_path: str | None = None
    attention_backend: str = "auto"
    offload_mode: str = "auto"
    pinned_memory: bool = False
    vram_budget_mb: int = 0
    act_scale_g32: bool | None = None
    glu_fuse: bool | None = None
    server_url: str | None = None
    api_key: str | None = None
    cache_dir: str | None = None
    keep_host_backup: str | None = None
    device_id: int = 0
    producer_stream_mode: str = "torch_current"
    parallel: ParallelConfig | Mapping[str, Any] | None = None
    license_path: str | os.PathLike[str] | None = None
    weight_bit_mode: str = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.model_arch, str) or not self.model_arch.strip():
            raise ValueError(f"model_arch must be a non-empty string, got {self.model_arch!r}")
        self.model_arch = self.model_arch.strip()
        self.attention_backend = normalize_attention_backend(self.attention_backend)

        validate_runtime_memory_options(
            pinned_memory=self.pinned_memory,
            offload_mode=self.offload_mode,
            vram_budget_mb=self.vram_budget_mb,
        )

        if self.act_scale_g32 is not None and not isinstance(self.act_scale_g32, bool):
            raise ValueError(f"act_scale_g32 must be bool or None, got {self.act_scale_g32!r}")

        if self.glu_fuse is not None and not isinstance(self.glu_fuse, bool):
            raise ValueError(f"glu_fuse must be bool or None, got {self.glu_fuse!r}")

        if self.keep_host_backup is not None:
            if (
                not isinstance(self.keep_host_backup, str)
                or self.keep_host_backup not in VALID_KEEP_HOST_BACKUP_POLICIES
            ):
                raise ValueError(
                    f"keep_host_backup must be one of {sorted(VALID_KEEP_HOST_BACKUP_POLICIES)}, "
                    f"got {self.keep_host_backup!r}"
                )

        if isinstance(self.device_id, bool) or not isinstance(self.device_id, int) or not 0 <= self.device_id < (1 << 31):
            raise ValueError(f"device_id must be a nonnegative int32, got {self.device_id!r}")

        if not isinstance(self.producer_stream_mode, str) or self.producer_stream_mode not in PRODUCER_STREAM_MODES:
            raise ValueError(
                f"producer_stream_mode must be one of {PRODUCER_STREAM_MODES}, got {self.producer_stream_mode!r}"
            )

        if self.server_url is not None and self.server_url != "":
            validate_https_url(self.server_url)

        if self.api_key is not None and self.api_key != "":
            validate_api_key(self.api_key)

        if self.parallel is not None:
            self.parallel = normalize_parallel_config(self.parallel)
            if self.parallel is not None and self.device_id == 0 and self.parallel.devices:
                self.device_id = self.parallel.primary_device

        if self.license_path is not None:
            raw_lic = os.fspath(self.license_path)
            if not isinstance(raw_lic, str) or not raw_lic.strip() or "\x00" in raw_lic:
                raise ValueError(f"license_path must be a non-empty string without NUL bytes, got {self.license_path!r}")

        if not isinstance(self.weight_bit_mode, str):
            raise ValueError(
                f"weight_bit_mode must be one of {sorted(VALID_WEIGHT_BIT_MODES)}, got {self.weight_bit_mode!r}"
            )
        wbm_norm = self.weight_bit_mode.strip().lower()
        if wbm_norm not in VALID_WEIGHT_BIT_MODES:
            raise ValueError(
                f"weight_bit_mode must be one of {sorted(VALID_WEIGHT_BIT_MODES)}, got {self.weight_bit_mode!r}"
            )
        self.weight_bit_mode = wbm_norm

    def to_create_dict(self) -> dict[str, Any]:
        """Serialize strictly to the 23-key C-API create ``config_json`` dictionary."""
        raw: dict[str, Any] = {
            "model_arch": self.model_arch,
            "attention_backend": self.attention_backend,
            "offload_mode": self.offload_mode,
            "pinned_memory": self.pinned_memory,
            "vram_budget_mb": self.vram_budget_mb,
        }
        if self.config_path:
            raw["config_path"] = os.fspath(self.config_path)
        if self.connectors_path:
            raw["connectors_path"] = os.fspath(self.connectors_path)
        if self.act_scale_g32 is not None:
            raw["act_scale_g32"] = self.act_scale_g32
        if self.glu_fuse is not None:
            raw["glu_fuse"] = self.glu_fuse
        if self.server_url:
            raw["server_url"] = self.server_url
        if self.api_key:
            raw["api_key"] = self.api_key
        if self.cache_dir:
            raw["cache_dir"] = os.fspath(self.cache_dir)
        if self.keep_host_backup is not None:
            raw["keep_host_backup"] = self.keep_host_backup
        if isinstance(self.parallel, ParallelConfig):
            wire_parallel = self.parallel.to_wire_dict(role="transformer")
            if wire_parallel is not None:
                raw["parallel"] = wire_parallel
        if self.license_path:
            raw["license_path"] = os.fspath(self.license_path)
        if self.weight_bit_mode and self.weight_bit_mode != "auto":
            raw["weight_bit_mode"] = self.weight_bit_mode
        return {k: v for k, v in raw.items() if k in CREATE_CONFIG_ALLOWLIST}


# ── API key validation, redaction, resolution & cross-platform atomic save ───


def validate_api_key(key: str) -> str:
    """Validate API key syntax (``qf_`` + 64 lowercase hex chars). Never emits raw input on error."""
    if not isinstance(key, str):
        raise ValueError("Invalid QuantFunc API key: expected string")
    cleaned = key.strip()
    if not _API_KEY_RE.fullmatch(cleaned):
        raise ValueError("Invalid QuantFunc API key format (expected 'qf_' followed by 64 lowercase hex characters)")
    return cleaned


def redact_api_key(key: str | None) -> str:
    """Return a console-safe redacted display preview of an API key (never reveals the secret body)."""
    if not key or not isinstance(key, str):
        return ""
    cleaned = key.strip()
    if not cleaned:
        return ""
    head = "qf_" if cleaned.startswith("qf_") else ""
    body = cleaned[len(head) :]
    if len(body) > 8:
        return f"{head}{body[:4]}...{body[-4:]}"
    return f"{head}***"


@dataclass(frozen=True)
class AuthConfig:
    """Resolved authentication configuration with redacted ``__repr__``."""

    api_key: str = ""
    server_url: str = DEFAULT_SERVER_URL
    cache_dir: str = ""
    source: str = "none"
    plugin_promo_code: str = ""
    fallback_endpoints: tuple[str, ...] = ()
    _custom_keyfile: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _explicit_server_url: str | None = field(default=None, repr=False, compare=False, kw_only=True)
    _explicit_cache_dir: str | None = field(default=None, repr=False, compare=False, kw_only=True)
    _explicit_fallback_endpoints: tuple[str, ...] | None = field(default=None, repr=False, compare=False, kw_only=True)
    _explicit_plugin_promo_code: str | None = field(default=None, repr=False, compare=False, kw_only=True)
    _from_resolve_auth: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _resolved_fallback_endpoints: tuple[str, ...] | None = field(default=None, repr=False, compare=False, kw_only=True)

    def __new__(cls, *args: Any, **kwargs: Any) -> AuthConfig:
        obj = super().__new__(cls)
        fb_passed = (len(args) >= 6) or ("fallback_endpoints" in kwargs)
        if fb_passed and "_explicit_fallback_endpoints" not in kwargs:
            object.__setattr__(obj, "_fb_arg_passed", True)
        return obj

    def __post_init__(self) -> None:
        fb_passed = bool(getattr(self, "_fb_arg_passed", False))
        if hasattr(self, "_fb_arg_passed"):
            object.__delattr__(self, "_fb_arg_passed")
        norm_fb = tuple(self.fallback_endpoints)
        if self._from_resolve_auth:
            if (
                (self._resolved_fallback_endpoints is not None and norm_fb != self._resolved_fallback_endpoints)
                or (self._explicit_fallback_endpoints is not None and norm_fb != self._explicit_fallback_endpoints)
            ):
                object.__setattr__(self, "_explicit_fallback_endpoints", norm_fb)
                object.__setattr__(self, "_resolved_fallback_endpoints", norm_fb)
            return
        if self._explicit_server_url is None:
            cleaned_url = self.server_url.strip() if isinstance(self.server_url, str) else ""
            if cleaned_url and cleaned_url != DEFAULT_SERVER_URL:
                object.__setattr__(self, "_explicit_server_url", cleaned_url)
        if self._explicit_cache_dir is None and isinstance(self.cache_dir, str) and self.cache_dir.strip():
            object.__setattr__(self, "_explicit_cache_dir", self.cache_dir)
        if self._explicit_fallback_endpoints is not None:
            if norm_fb != self._explicit_fallback_endpoints:
                object.__setattr__(self, "_explicit_fallback_endpoints", norm_fb)
        elif self._resolved_fallback_endpoints is not None and norm_fb != self._resolved_fallback_endpoints:
            object.__setattr__(self, "_explicit_fallback_endpoints", norm_fb)
        elif norm_fb or fb_passed:
            object.__setattr__(self, "_explicit_fallback_endpoints", norm_fb)
        object.__setattr__(self, "_resolved_fallback_endpoints", norm_fb)
        if self._explicit_plugin_promo_code is None:
            norm_promo = _normalize_plugin_promo_code(self.plugin_promo_code)
            if norm_promo:
                object.__setattr__(self, "_explicit_plugin_promo_code", norm_promo)

    def __repr__(self) -> str:
        safe_promo = _normalize_plugin_promo_code(self.plugin_promo_code)
        return (
            f"AuthConfig(api_key={redact_api_key(self.api_key)!r}, "
            f"server_url={self.server_url!r}, cache_dir={self.cache_dir!r}, "
            f"source={self.source!r}, plugin_promo_code={safe_promo!r}, "
            f"fallback_endpoints={self.fallback_endpoints!r})"
        )


_CONFIG_JSON_CACHE_MAX_ENTRIES: int = 32
_MAX_CONFIG_JSON_CACHE_BYTES: int = 1024 * 1024
_CONFIG_JSON_CACHE: OrderedDict[tuple[str, int, int, int, int], dict[str, Any]] = OrderedDict()
_CONFIG_JSON_CACHE_LOCK = threading.Lock()


def clear_config_json_cache() -> None:
    """Clear the process-local stat-keyed config.json cache."""
    with _CONFIG_JSON_CACHE_LOCK:
        _CONFIG_JSON_CACHE.clear()


_auth_init_sig = inspect.signature(AuthConfig.__init__)
AuthConfig.__signature__ = _auth_init_sig.replace(  # type: ignore[attr-defined]
    parameters=list(_auth_init_sig.parameters.values())[1:]
)
del _auth_init_sig

_register_vram_cache_cleaner(
    "config_json",
    lambda mode, dev_id: clear_config_json_cache() if (mode == "release_all" and dev_id is None) else None,
)


def _read_config_json(path: str) -> dict[str, Any]:
    try:
        st_pre = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return {}
    pre_s4 = _stat4(st_pre)
    canon_path = _canon_cache_path(path)
    if (
        stat.S_ISREG(st_pre.st_mode)
        and st_pre.st_ino != 0
        and st_pre.st_size <= _MAX_CONFIG_JSON_CACHE_BYTES
    ):
        pre_key = (canon_path, *pre_s4)
        with _CONFIG_JSON_CACHE_LOCK:
            cached = _CONFIG_JSON_CACHE.get(pre_key)
            if cached is not None:
                _CONFIG_JSON_CACHE.move_to_end(pre_key)
                return copy.deepcopy(cached)
    fh, fst_pre = _open_regular_ro_nonblock(path, nofollow=False)
    with fh:
        raw = fh.read()
        fst_post = os.fstat(fh.fileno())
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path!r} must contain a JSON object")
    fst_pre_s4 = _stat4(fst_pre)
    if (
        fst_pre.st_ino != 0
        and fst_pre.st_size <= _MAX_CONFIG_JSON_CACHE_BYTES
        and pre_s4 == fst_pre_s4 == _stat4(fst_post)
        and len(raw) == fst_pre.st_size
    ):
        store_key = (canon_path, *fst_pre_s4)
        stored = copy.deepcopy(data)
        with _CONFIG_JSON_CACHE_LOCK:
            _CONFIG_JSON_CACHE[store_key] = stored
            _CONFIG_JSON_CACHE.move_to_end(store_key)
            while len(_CONFIG_JSON_CACHE) > _CONFIG_JSON_CACHE_MAX_ENTRIES:
                _CONFIG_JSON_CACHE.popitem(last=False)
    return data


def resolve_auth(
    *,
    api_key: str | None = None,
    server_url: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    keyfile: str | os.PathLike[str] | None = None,
    plugin_promo_code: str | None = None,
    fallback_endpoints: Sequence[str] | None = None,
    required: bool = False,
    require_key: bool = False,
) -> AuthConfig:
    """Resolve auth settings with priority: explicit arg > env var > config file > default."""
    cfg_path = os.path.abspath(os.path.expanduser(os.fspath(keyfile))) if keyfile else default_config_path()
    is_custom_keyfile = bool(keyfile) and (
        os.path.normcase(os.path.realpath(cfg_path))
        != os.path.normcase(os.path.realpath(default_config_path()))
    )
    file_cfg: dict[str, Any] = {}
    if os.path.isfile(cfg_path):
        file_cfg = _read_config_json(cfg_path)

    resolved_key = ""
    source = "none"
    if api_key is not None and str(api_key).strip():
        resolved_key = validate_api_key(str(api_key))
        source = "explicit"
    else:
        env_key = os.environ.get(_ENV_API_KEY, "").strip()
        if env_key:
            resolved_key = validate_api_key(env_key)
            source = "env"
        else:
            file_key = file_cfg.get("api_key", "")
            if isinstance(file_key, str) and file_key.strip():
                resolved_key = validate_api_key(file_key)
                source = "config_file"

    if (required or require_key) and not resolved_key:
        raise ValueError(
            "QuantFunc API key is not configured. Set QUANTFUNC_API_KEY or run `quantfunc auth set-key`."
        )

    explicit_url_arg = server_url is not None and bool(str(server_url).strip())
    env_url = os.environ.get(_ENV_SERVER_URL, "").strip()
    file_url = str(file_cfg.get("server_url") or "").strip()
    raw_url = str(server_url).strip() if explicit_url_arg else (env_url or file_url or DEFAULT_SERVER_URL)
    resolved_url = validate_https_url(raw_url)
    url_from_custom_keyfile = is_custom_keyfile and not explicit_url_arg and not env_url and bool(file_url)

    explicit_cache_arg = cache_dir is not None and bool(str(cache_dir).strip())
    file_cache = str(file_cfg.get("cache_dir") or "").strip()
    resolved_cache = (
        os.path.abspath(os.path.expanduser(os.fspath(cache_dir)))
        if explicit_cache_arg
        else file_cache or default_cache_dir()
    )
    cache_from_custom_keyfile = is_custom_keyfile and not explicit_cache_arg and bool(file_cache)

    explicit_plugin_promo_code = _normalize_plugin_promo_code(plugin_promo_code) or None
    resolved_promo = explicit_plugin_promo_code or (get_plugin_code() or "")

    bundled_cfg: dict[str, Any] = {}
    if (
        fallback_endpoints is None
        and _ENV_FALLBACK_ENDPOINTS not in os.environ
        and "fallback_endpoints" not in file_cfg
        and os.path.isfile(_BUNDLED_DEFAULT_CONFIG_PATH)
    ):
        bundled_cfg = _read_config_json(_BUNDLED_DEFAULT_CONFIG_PATH)
    resolved_fallbacks = _resolve_fallback_endpoints(
        fallback_endpoints,
        user_cfg=file_cfg,
        bundled_cfg=bundled_cfg,
    )
    fb_from_custom_keyfile = (
        is_custom_keyfile
        and fallback_endpoints is None
        and _ENV_FALLBACK_ENDPOINTS not in os.environ
        and "fallback_endpoints" in file_cfg
    )

    explicit_server_url = resolved_url if (explicit_url_arg or url_from_custom_keyfile) else None
    explicit_cache_dir = resolved_cache if (explicit_cache_arg or cache_from_custom_keyfile) else None
    explicit_fallback_endpoints = (
        resolved_fallbacks if (fallback_endpoints is not None or fb_from_custom_keyfile) else None
    )

    return AuthConfig(
        api_key=resolved_key,
        server_url=resolved_url,
        cache_dir=resolved_cache,
        source=source,
        plugin_promo_code=resolved_promo,
        fallback_endpoints=resolved_fallbacks,
        _custom_keyfile=(is_custom_keyfile and source in ("config_file", "none")),
        _explicit_server_url=explicit_server_url,
        _explicit_cache_dir=explicit_cache_dir,
        _explicit_fallback_endpoints=explicit_fallback_endpoints,
        _explicit_plugin_promo_code=explicit_plugin_promo_code,
        _from_resolve_auth=True,
        _resolved_fallback_endpoints=resolved_fallbacks,
    )


def _resolve_config_target(keyfile: str | os.PathLike[str] | None) -> str:
    if keyfile is None:
        return default_config_path()
    raw = os.fspath(keyfile)
    if not isinstance(raw, str):
        raise TypeError(f"keyfile must be a string or PathLike, got {type(raw).__name__}")
    if "\x00" in raw:
        raise ValueError("Config file path must not contain NUL bytes")
    if not raw:
        return default_config_path()
    return os.path.abspath(os.path.expanduser(raw))


def _atomic_write_config_json(target: str, data: Mapping[str, Any]) -> None:
    """Atomically persist config JSON with restrictive POSIX permissions (``0o700`` dir / ``0o600`` file)."""
    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)
    if os.name == "posix":
        os.chmod(parent, 0o700)

    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp_path = os.path.join(parent, f".{os.path.basename(target)}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
            if os.name == "posix" and hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), 0o600)
        os.replace(tmp_path, target)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


@dataclass
class _LibAuthSyncState:
    lib_ref: weakref.ReferenceType[Any]
    explicit_api_key: bool
    device_id: int
    explicit_server_url: str | None = None
    explicit_cache_dir: str | None = None
    explicit_fallback_endpoints: tuple[str, ...] | None = None
    explicit_plugin_promo_code: str | None = None


_LIB_AUTH_STATES_LOCK = threading.Lock()
_LIB_AUTH_STATES: dict[int, _LibAuthSyncState] = {}


def _sweep_dead_lib_auth_states_locked() -> None:
    dead = [k for k, st in _LIB_AUTH_STATES.items() if st.lib_ref() is None]
    for k in dead:
        _LIB_AUTH_STATES.pop(k, None)


def _is_explicit_api_key_auth(auth_cfg: AuthConfig | None) -> bool:
    if auth_cfg is None:
        return False
    if auth_cfg.source == "explicit":
        return True
    if getattr(auth_cfg, "_custom_keyfile", False) and auth_cfg.source in ("config_file", "none"):
        return True
    return auth_cfg.source == "none" and bool((auth_cfg.api_key or "").strip())


def _record_lib_auth_state(
    lib: Any,
    *,
    explicit_api_key: bool,
    device_id: int,
    explicit_server_url: str | None,
    explicit_cache_dir: str | None,
    explicit_fallback_endpoints: tuple[str, ...] | None,
    explicit_plugin_promo_code: str | None = None,
) -> None:
    if lib is None:
        return
    _native_record_lib_auth_state(
        lib,
        explicit_api_key=explicit_api_key,
        device_id=device_id,
        explicit_server_url=explicit_server_url,
        explicit_cache_dir=explicit_cache_dir,
        explicit_fallback_endpoints=explicit_fallback_endpoints,
        explicit_plugin_promo_code=explicit_plugin_promo_code,
    )
    lid = id(lib)
    with _LIB_AUTH_STATES_LOCK:
        _sweep_dead_lib_auth_states_locked()
        try:
            ref = weakref.ref(lib)
        except TypeError:
            return
        _LIB_AUTH_STATES[lid] = _LibAuthSyncState(
            lib_ref=ref,
            explicit_api_key=explicit_api_key,
            device_id=int(device_id),
            explicit_server_url=explicit_server_url,
            explicit_cache_dir=explicit_cache_dir,
            explicit_fallback_endpoints=explicit_fallback_endpoints,
            explicit_plugin_promo_code=explicit_plugin_promo_code,
        )


def _get_lib_auth_state(lib: Any) -> _LibAuthSyncState | None:
    if lib is None:
        return None
    native_st = _native_get_lib_auth_state(lib)
    if native_st is not None:
        try:
            ref = weakref.ref(lib)
        except TypeError:
            return None
        return _LibAuthSyncState(
            lib_ref=ref,
            explicit_api_key=bool(native_st["explicit_api_key"]),
            device_id=int(native_st["device_id"]),
            explicit_server_url=native_st["explicit_server_url"],
            explicit_cache_dir=native_st["explicit_cache_dir"],
            explicit_fallback_endpoints=native_st["explicit_fallback_endpoints"],
            explicit_plugin_promo_code=native_st.get("explicit_plugin_promo_code"),
        )
    lid = id(lib)
    with _LIB_AUTH_STATES_LOCK:
        _sweep_dead_lib_auth_states_locked()
        st = _LIB_AUTH_STATES.get(lid)
        if st is not None and st.lib_ref() is lib:
            return st
        return None


def _refresh_live_auth_after_key_change(target: str) -> None:
    """Invalidate config/auth sync caches and refresh live native libraries for default config updates."""
    if os.path.normcase(os.path.realpath(target)) != os.path.normcase(os.path.realpath(default_config_path())):
        return
    clear_config_json_cache()
    live_libs = snapshot_auth_synced_libs()
    try:
        from quantfunc.native import loader as _loader  # noqa: PLC0415

        default_lib = getattr(_loader, "_LIB", None)
        if default_lib is not None and all(id(existing) != id(default_lib) for existing in live_libs):
            live_libs.append(default_lib)
    except Exception:  # noqa: BLE001
        pass
    states: dict[int, _LibAuthSyncState] = {}
    explicit_ids: set[int] = set()
    for lib_obj in live_libs:
        st = _get_lib_auth_state(lib_obj)
        if st is not None:
            states[id(lib_obj)] = st
            if st.explicit_api_key:
                explicit_ids.add(id(lib_obj))
    refresh_libs = [lib_obj for lib_obj in live_libs if id(lib_obj) not in explicit_ids]
    if not explicit_ids:
        clear_auth_sync_cache()
    else:
        for lib_obj in refresh_libs:
            clear_auth_sync_cache(lib_obj)
    if not refresh_libs:
        return
    try:
        eff_auth = resolve_auth(required=False)
    except Exception:  # noqa: BLE001
        return
    for lib_obj in refresh_libs:
        st = states.get(id(lib_obj))
        if st is None:
            lib_auth = eff_auth
            eff_dev = 0
            eff_fb = None
        else:
            eff_dev = st.device_id
            eff_fb = st.explicit_fallback_endpoints
            lib_auth = dataclasses.replace(
                eff_auth,
                server_url=st.explicit_server_url if st.explicit_server_url is not None else eff_auth.server_url,
                cache_dir=st.explicit_cache_dir if st.explicit_cache_dir is not None else eff_auth.cache_dir,
                fallback_endpoints=eff_fb if eff_fb is not None else eff_auth.fallback_endpoints,
                plugin_promo_code=(
                    st.explicit_plugin_promo_code
                    if st.explicit_plugin_promo_code is not None
                    else eff_auth.plugin_promo_code
                ),
                _explicit_server_url=st.explicit_server_url,
                _explicit_cache_dir=st.explicit_cache_dir,
                _explicit_fallback_endpoints=eff_fb,
                _explicit_plugin_promo_code=st.explicit_plugin_promo_code,
                _from_resolve_auth=True,
            )
        try:
            sync_native_auth_config(lib_obj, lib_auth, device_id=eff_dev, fallback_endpoints=eff_fb)
        except Exception:  # noqa: BLE001
            continue


def save_api_key(
    key: str,
    keyfile: str | os.PathLike[str] | None = None,
    *,
    server_url: str | None = None,
) -> str:
    """Validate and atomically persist an API key to ``config.json`` (POSIX ``0o700`` dir / ``0o600`` file)."""
    validated_key = validate_api_key(key)
    validated_url = validate_https_url(server_url) if server_url is not None and server_url.strip() else None

    target = _resolve_config_target(keyfile)
    existing: dict[str, Any] = {}
    if os.path.exists(target):
        existing = _read_config_json(target)
    existing["api_key"] = validated_key
    if validated_url is not None:
        existing["server_url"] = validated_url
    elif "server_url" not in existing:
        existing["server_url"] = DEFAULT_SERVER_URL

    _atomic_write_config_json(target, existing)
    _refresh_live_auth_after_key_change(target)
    return target


def clear_api_key(
    keyfile: str | os.PathLike[str] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Atomically remove ``api_key`` from ``config.json`` while preserving ``server_url`` and extra fields."""
    if keyfile is not None and path is not None:
        raise TypeError("Pass at most one of 'keyfile' or 'path'")
    target = _resolve_config_target(path if keyfile is None else keyfile)
    if not os.path.exists(target):
        return False
    existing = _read_config_json(target)
    if "api_key" not in existing:
        return False
    cur_key = existing.get("api_key")
    if cur_key is None or (isinstance(cur_key, str) and not cur_key.strip()):
        return False
    updated = dict(existing)
    updated.pop("api_key", None)
    _atomic_write_config_json(target, updated)
    _refresh_live_auth_after_key_change(target)
    return True


def sync_native_auth_config(
    lib: Any,
    auth_cfg: AuthConfig | None = None,
    *,
    device_id: int = 0,
    fallback_endpoints: Sequence[str] | None = None,
) -> AuthConfig:
    """Resolve (when ``auth_cfg`` is None) and forward auth settings into the native library."""
    if auth_cfg is None:
        eff_auth = resolve_auth(required=False, fallback_endpoints=fallback_endpoints)
        eff_fallbacks = eff_auth.fallback_endpoints
    elif isinstance(auth_cfg, AuthConfig):
        eff_auth = auth_cfg
        eff_fallbacks = (
            _normalize_fallback_endpoints(fallback_endpoints, source="explicit")
            if fallback_endpoints is not None
            else _normalize_fallback_endpoints(eff_auth.fallback_endpoints, source="AuthConfig.fallback_endpoints")
        )
    else:
        raise TypeError(f"auth_cfg must be AuthConfig or None, got {type(auth_cfg).__name__}")

    eff_url = (eff_auth.server_url or DEFAULT_SERVER_URL).strip()
    validate_https_url(eff_url)
    eff_cache = (eff_auth.cache_dir or "").strip() or default_cache_dir()
    eff_promo = _normalize_plugin_promo_code(eff_auth.plugin_promo_code) or (get_plugin_code() or "")
    configure_native_auth(
        lib,
        server_url=eff_url,
        api_key=eff_auth.api_key or "",
        cache_dir=eff_cache,
        device_id=device_id,
        plugin_promo_code=eff_promo,
        fallback_endpoints=eff_fallbacks,
        _record_explicit=False,
    )
    explicit_fb = (
        _normalize_fallback_endpoints(fallback_endpoints, source="explicit")
        if fallback_endpoints is not None
        else (eff_fallbacks if eff_auth._explicit_fallback_endpoints is not None else None)
    )
    explicit_url = eff_auth._explicit_server_url if auth_cfg is not None else None
    explicit_cache = eff_auth._explicit_cache_dir if auth_cfg is not None else None
    explicit_promo = (
        _normalize_plugin_promo_code(eff_auth._explicit_plugin_promo_code) or None
        if auth_cfg is not None and eff_auth._explicit_plugin_promo_code is not None
        else None
    )
    _record_lib_auth_state(
        lib,
        explicit_api_key=_is_explicit_api_key_auth(auth_cfg),
        device_id=device_id,
        explicit_server_url=explicit_url,
        explicit_cache_dir=explicit_cache,
        explicit_fallback_endpoints=explicit_fb,
        explicit_plugin_promo_code=explicit_promo,
    )
    return eff_auth


def enforce_multigpu_entitlement(
    lib: Any,
    world_size: int,
    *,
    auth_cfg: AuthConfig | None = None,
    device_id: int = 0,
) -> None:
    """Sync auth config and enforce native multi-GPU entitlement when ``world_size > 1``."""
    if isinstance(world_size, bool):
        raise ValueError("world_size must be an integer, not bool")
    ws = operator.index(world_size)
    if ws <= 1:
        return
    sync_native_auth_config(lib, auth_cfg, device_id=device_id)
    probe_multigpu_entitlement(lib, ws, device_id=device_id)


__all__ = [
    "DEFAULT_TIMESTEP_SCALE",
    "DEFAULT_MAX_CONTEXT_SEQ",
    "DEFAULT_QUALITY_RATIO",
    "DEFAULT_SERVER_URL",
    "WIRE_QUALITY_RATIO_KEY",
    "ATTENTION_BACKENDS",
    "OFFLOAD_MODES",
    "PRODUCER_STREAM_MODES",
    "MAX_VRAM_BUDGET_MB",
    "MAX_REFINE_STEPS",
    "DEFAULT_REFINE_ALGO",
    "VALID_REFINE_ALGOS",
    "REFINE_STEP_ANCHORS",
    "PARALLEL_MAX_WORLD",
    "PARALLEL_MIN_TIMEOUT_MS",
    "PARALLEL_MAX_TIMEOUT_MS",
    "PARALLEL_DEFAULT_TIMEOUT_MS",
    "PARALLEL_STRATEGIES",
    "PARALLEL_VAE_STRATEGIES",
    "PARALLEL_TRANSPORTS",
    "PARALLEL_WIRE_DTYPES",
    "PARALLEL_BALANCE_MODES",
    "ENGINE_PARALLEL_WIRE_KEYS",
    "default_config_path",
    "default_cache_dir",
    "normalize_attention_backend",
    "validate_runtime_memory_options",
    "resolve_vram_budget_mb",
    "refine_steps_to_pct",
    "validate_refine_options",
    "normalize_parallel_config",
    "CacheConfig",
    "QualityConfig",
    "ParallelConfig",
    "EngineConfig",
    "AuthConfig",
    "resolve_auth",
    "sync_native_auth_config",
    "enforce_multigpu_entitlement",
    "validate_api_key",
    "redact_api_key",
    "save_api_key",
    "clear_api_key",
    "set_plugin_code",
    "get_plugin_code",
]
