"""L1 model-agnostic GPU inventory probing, homogeneous grouping, and combo parsing.

Pure stdlib with lazy ``ctypes`` Driver API probing so importing this module never
loads heavy ML libraries, never creates a CUDA context, and never allocates VRAM.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)


PARALLEL_MAX_WORLD: int = 8
_INT32_MAX: int = (1 << 31) - 1


class _ParallelLimits(NamedTuple):
    max_world: int = PARALLEL_MAX_WORLD
    int32_max: int = _INT32_MAX
    cu_attr_cc_major: int = 75
    cu_attr_cc_minor: int = 76
    cu_name_buf_bytes: int = 256
    vram_cluster_rel_tol_pct: int = 10
    bytes_per_gib: int = 1 << 30
    bytes_per_mib: int = 1 << 20
    win_load_system32: int = 0x00000800
    max_combo_len: int = 256
    max_name_len: int = 126
    error_preview_len: int = 80
    percent_scale: int = 100
    sm_major_scale: int = 10


def _parallel_limits() -> _ParallelLimits:
    return _ParallelLimits()


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_NON_PRINTABLE_ASCII_RE = re.compile(r"[^\x20-\x7e]")
_MULTI_SPACE_RE = re.compile(r"\s+", re.ASCII)
_VENDOR_PREFIX_RE = re.compile(r"^(?:nvidia(?:\s+|$))?(?:geforce(?:\s+|$))?", re.IGNORECASE)

_GPU_COMBO_RE = re.compile(
    r"([1-9][0-9]{0,2})x "
    r"([\x21-\x27\x2a-\x7e](?:[\x20-\x27\x2a-\x7e]{0,124}[\x21-\x27\x2a-\x7e])?) "
    r"\(((?:0|[1-9][0-9]{0,9})(?:,(?:0|[1-9][0-9]{0,9}))*)\)",
    re.ASCII,
)
_SDK_INDEX_CSV_RE = re.compile(
    r"(?:0|[1-9][0-9]{0,9})(?:,(?:0|[1-9][0-9]{0,9}))*",
    re.ASCII,
)


def _safe_preview(raw: Any) -> str:
    lim = _parallel_limits()
    text = raw if isinstance(raw, str) else repr(raw)
    return ascii(text[: lim.error_preview_len])


@dataclass(frozen=True)
class GpuInfo:
    """Single GPU descriptor reported by zero-context driver or runtime probing."""

    index: int
    name: str
    sm: int = 0
    total_vram_bytes: int = 0

    def __post_init__(self) -> None:
        lim = _parallel_limits()
        if isinstance(self.index, bool) or not isinstance(self.index, int) or not (0 <= self.index <= lim.int32_max):
            raise ValueError(f"GPU index must be an int in [0, {lim.int32_max}], got {_safe_preview(self.index)}")
        if not isinstance(self.name, str):
            raise ValueError(f"GPU name must be a string, got {type(self.name).__name__}")
        if isinstance(self.sm, bool) or not isinstance(self.sm, int) or self.sm < 0:
            raise ValueError(f"GPU sm must be a non-negative int, got {_safe_preview(self.sm)}")
        if (
            isinstance(self.total_vram_bytes, bool)
            or not isinstance(self.total_vram_bytes, int)
            or self.total_vram_bytes < 0
        ):
            raise ValueError(
                f"GPU total_vram_bytes must be a non-negative int, got {_safe_preview(self.total_vram_bytes)}"
            )

    @property
    def display_name(self) -> str:
        return normalize_gpu_display_name(self.name, sm=self.sm)


@dataclass(frozen=True)
class GpuCombo:
    """Canonical homogeneous GPU selection entry."""

    label: str
    devices: tuple[int, ...]
    label_name: str
    sm: int = 0
    vram_bytes: int = 0


class _GpuGroup:
    __slots__ = ("base_name", "sm", "devices", "min_vram", "max_vram", "label_name")

    def __init__(self, first: GpuInfo) -> None:
        self.base_name: str = first.display_name
        self.sm: int = first.sm
        self.devices: list[int] = [first.index]
        self.min_vram: int = first.total_vram_bytes
        self.max_vram: int = first.total_vram_bytes
        self.label_name: str = first.display_name

    @property
    def ref_vram_bytes(self) -> int:
        return self.max_vram


def normalize_gpu_display_name(raw_name: Any, *, sm: int = 0) -> str:
    """Sanitize a GPU product string and strip optional leading vendor/brand tokens."""
    lim = _parallel_limits()
    if isinstance(raw_name, bytes | bytearray):
        text = bytes(raw_name).decode("utf-8", errors="replace")
    elif isinstance(raw_name, str):
        text = raw_name
    else:
        text = ""
    text = _ANSI_ESCAPE_RE.sub(" ", text)
    text = _CTRL_CHARS_RE.sub(" ", text)
    text = _NON_PRINTABLE_ASCII_RE.sub(" ", text)
    text = text.replace("(", " ").replace(")", " ")
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    text = _VENDOR_PREFIX_RE.sub("", text).strip()
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    if len(text) > lim.max_name_len:
        text = text[: lim.max_name_len].rstrip()
    if not text:
        sm_val = int(sm) if isinstance(sm, int) and not isinstance(sm, bool) else 0
        if sm_val > 0:
            return f"GPU SM{sm_val // lim.sm_major_scale}.{sm_val % lim.sm_major_scale}"
        return "GPU"
    return text


def _coerce_gpu_info(entry: Any) -> GpuInfo:
    if isinstance(entry, GpuInfo):
        return entry
    if isinstance(entry, Mapping):
        return GpuInfo(
            index=entry["index"],
            name=str(entry.get("name", "") or ""),
            sm=int(entry.get("sm", 0)),
            total_vram_bytes=int(entry.get("total_vram_bytes", 0)),
        )
    return GpuInfo(
        index=entry.index,
        name=str(getattr(entry, "name", "") or ""),
        sm=int(getattr(entry, "sm", 0)),
        total_vram_bytes=int(getattr(entry, "total_vram_bytes", 0)),
    )


def _validate_inventory(raw_inventory: Sequence[Any]) -> tuple[GpuInfo, ...]:
    out: list[GpuInfo] = []
    seen: set[int] = set()
    for entry in raw_inventory:
        info = _coerce_gpu_info(entry)
        if info.index in seen:
            raise ValueError(f"Duplicate GPU index {info.index} in inventory")
        seen.add(info.index)
        out.append(info)
    out.sort(key=lambda g: g.index)
    return tuple(out)


def _probe_via_loaded_torch(torch_mod: Any) -> tuple[GpuInfo, ...]:
    lim = _parallel_limits()
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return ()
    count = int(cuda.device_count())
    out: list[GpuInfo] = []
    for idx in range(max(0, count)):
        props = cuda.get_device_properties(idx)
        major = int(getattr(props, "major", 0) or 0)
        minor = int(getattr(props, "minor", 0) or 0)
        sm = major * lim.sm_major_scale + minor if (major > 0 or minor > 0) else 0
        raw_vram = getattr(props, "total_memory", 0)
        vram = int(raw_vram) if (not isinstance(raw_vram, bool) and raw_vram is not None and raw_vram >= 0) else 0
        raw_name = str(getattr(props, "name", "") or "")
        out.append(GpuInfo(index=idx, name=raw_name, sm=sm, total_vram_bytes=vram))
    return _validate_inventory(out)


def _load_cuda_driver(ctypes_mod: Any, win_load_system32: int) -> Any | None:
    if os.name == "nt":
        try:
            return ctypes_mod.WinDLL("nvcuda.dll", winmode=win_load_system32)
        except OSError:
            return None
    for lib_name in ("libcuda.so.1", "libcuda.so"):
        try:
            return ctypes_mod.CDLL(lib_name)
        except OSError:
            continue
    return None


def _probe_via_cuda_driver() -> tuple[GpuInfo, ...] | None:
    """Probe GPUs via CUDA Driver API without creating a CUDA context or allocating VRAM."""
    import ctypes  # noqa: PLC0415

    lim = _parallel_limits()
    lib = _load_cuda_driver(ctypes, lim.win_load_system32)
    if lib is None:
        return None

    cu_init = getattr(lib, "cuInit", None)
    cu_get_count = getattr(lib, "cuDeviceGetCount", None)
    cu_get = getattr(lib, "cuDeviceGet", None)
    cu_get_name = getattr(lib, "cuDeviceGetName", None)
    cu_get_attr = getattr(lib, "cuDeviceGetAttribute", None)
    cu_total_mem_v2 = getattr(lib, "cuDeviceTotalMem_v2", None)
    cu_total_mem_v1 = getattr(lib, "cuDeviceTotalMem", None)
    if any(fn is None for fn in (cu_init, cu_get_count, cu_get, cu_get_name, cu_get_attr)):
        return None
    if cu_total_mem_v2 is None and cu_total_mem_v1 is None:
        return None

    cu_init.argtypes = [ctypes.c_uint]
    cu_init.restype = ctypes.c_int
    cu_get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cu_get_count.restype = ctypes.c_int
    cu_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cu_get.restype = ctypes.c_int
    cu_get_name.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    cu_get_name.restype = ctypes.c_int
    cu_get_attr.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    cu_get_attr.restype = ctypes.c_int
    if cu_total_mem_v2 is not None:
        cu_total_mem_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        cu_total_mem_v2.restype = ctypes.c_int
    if cu_total_mem_v1 is not None:
        cu_total_mem_v1.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        cu_total_mem_v1.restype = ctypes.c_int
    cu_total_mem = cu_total_mem_v2 if cu_total_mem_v2 is not None else cu_total_mem_v1

    if int(cu_init(0)) != 0:
        return None

    count = ctypes.c_int(0)
    if int(cu_get_count(ctypes.byref(count))) != 0:
        return None
    n_dev = int(count.value)
    if n_dev <= 0:
        return ()

    out: list[GpuInfo] = []
    name_buf = ctypes.create_string_buffer(lim.cu_name_buf_bytes)
    for idx in range(n_dev):
        dev = ctypes.c_int(0)
        if int(cu_get(ctypes.byref(dev), idx)) != 0:
            continue
        dev_val = int(dev.value)
        name_buf.value = b""
        raw_name = ""
        if int(cu_get_name(name_buf, lim.cu_name_buf_bytes, dev_val)) == 0:
            raw_name = name_buf.value.decode("utf-8", errors="replace")
        cc_major = ctypes.c_int(0)
        cc_minor = ctypes.c_int(0)
        rc_maj = int(cu_get_attr(ctypes.byref(cc_major), lim.cu_attr_cc_major, dev_val))
        rc_min = int(cu_get_attr(ctypes.byref(cc_minor), lim.cu_attr_cc_minor, dev_val))
        sm = int(cc_major.value) * lim.sm_major_scale + int(cc_minor.value) if (rc_maj == 0 and rc_min == 0) else 0
        mem = ctypes.c_size_t(0)
        rc_mem = int(cu_total_mem(ctypes.byref(mem), dev_val))
        vram = int(mem.value) if rc_mem == 0 else 0
        out.append(GpuInfo(index=idx, name=raw_name, sm=sm, total_vram_bytes=vram))
    return _validate_inventory(out)


def probe_gpu_inventory(*, gpu_probe: Callable[[], Sequence[Any]] | None = None) -> tuple[GpuInfo, ...]:
    """Return sorted visible GPUs without initializing a CUDA context."""
    if gpu_probe is not None:
        return _validate_inventory(gpu_probe())

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() == "":
        return ()

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        is_init = getattr(cuda, "is_initialized", None)
        if callable(is_init) and is_init() is True:
            return _probe_via_loaded_torch(torch_mod)

    drv_inv = _probe_via_cuda_driver()
    if drv_inv is not None:
        return drv_inv

    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        is_avail = getattr(cuda, "is_available", None)
        if callable(is_avail) and is_avail() is True:
            return _probe_via_loaded_torch(torch_mod)
    return ()


def _vram_range_compatible(min_vram: int, max_vram: int, cand_vram: int, tol_pct: int) -> bool:
    if cand_vram == 0 or min_vram == 0 or max_vram == 0:
        return cand_vram == 0 and min_vram == 0 and max_vram == 0
    new_min = min(min_vram, cand_vram)
    new_max = max(max_vram, cand_vram)
    return (new_max - new_min) <= (new_max * tol_pct // _parallel_limits().percent_scale)


def _append_suffix_capped(base: str, suffix: str, max_len: int) -> str:
    keep = max(0, max_len - len(suffix))
    trimmed = base[:keep].strip()
    if not trimmed:
        return suffix.strip()[:max_len]
    return f"{trimmed}{suffix}"


def _conflict_buckets(labels: Sequence[str]) -> list[list[int]]:
    by_key: dict[str, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_key.setdefault(lbl.casefold(), []).append(idx)
    return [idxs for idxs in by_key.values() if len(idxs) > 1]


def _disambiguate_group_labels(groups: Sequence[_GpuGroup]) -> None:
    lim = _parallel_limits()
    labels = [g.base_name for g in groups]

    # Pass 1: append SM when colliding groups differ in SM architecture.
    for bucket in _conflict_buckets(labels):
        if len({groups[i].sm for i in bucket}) > 1:
            for i in bucket:
                sm = groups[i].sm
                suffix = f" SM{sm // lim.sm_major_scale}.{sm % lim.sm_major_scale}"
                labels[i] = _append_suffix_capped(labels[i], suffix, lim.max_name_len)

    # Pass 2: append rounded GB when colliding groups differ in VRAM.
    pass2_bases: dict[int, str] = {}
    for bucket in _conflict_buckets(labels):
        if len({groups[i].ref_vram_bytes for i in bucket}) > 1:
            for i in bucket:
                pass2_bases[i] = labels[i]
                gb = round(groups[i].ref_vram_bytes / lim.bytes_per_gib)
                labels[i] = _append_suffix_capped(labels[i], f" {gb}GB", lim.max_name_len)

    # Pass 3a/3b: refine colliding groups with 1-decimal GB, then MiB.
    for bucket in _conflict_buckets(labels):
        if len({groups[i].ref_vram_bytes for i in bucket}) > 1:
            for i in bucket:
                base = pass2_bases.get(i, labels[i])
                gb_f = groups[i].ref_vram_bytes / lim.bytes_per_gib
                labels[i] = _append_suffix_capped(base, f" {gb_f:.1f}GB", lim.max_name_len)
    for bucket in _conflict_buckets(labels):
        if len({groups[i].ref_vram_bytes for i in bucket}) > 1:
            for i in bucket:
                base = pass2_bases.get(i, labels[i])
                mib = groups[i].ref_vram_bytes // lim.bytes_per_mib
                labels[i] = _append_suffix_capped(base, f" {mib}MiB", lim.max_name_len)

    # Pass 4: guaranteed unique anchor using first GPU index.
    for bucket in _conflict_buckets(labels):
        for i in bucket:
            labels[i] = _append_suffix_capped(labels[i], f" #{groups[i].devices[0]}", lim.max_name_len)

    for grp, lbl in zip(groups, labels, strict=True):
        grp.label_name = lbl


def _cluster_homogeneous_gpus(inventory: Sequence[GpuInfo]) -> list[_GpuGroup]:
    lim = _parallel_limits()
    ordered = sorted(inventory, key=lambda g: (-g.total_vram_bytes, g.index))
    groups: list[_GpuGroup] = []
    for gpu in ordered:
        key_name = gpu.display_name.casefold()
        matched: _GpuGroup | None = None
        for grp in groups:
            if (
                grp.sm == gpu.sm
                and grp.base_name.casefold() == key_name
                and _vram_range_compatible(grp.min_vram, grp.max_vram, gpu.total_vram_bytes, lim.vram_cluster_rel_tol_pct)
            ):
                matched = grp
                break
        if matched is None:
            groups.append(_GpuGroup(gpu))
        else:
            matched.devices.append(gpu.index)
            matched.min_vram = min(matched.min_vram, gpu.total_vram_bytes)
            matched.max_vram = max(matched.max_vram, gpu.total_vram_bytes)

    for grp in groups:
        grp.devices.sort()
    groups.sort(key=lambda g: (-g.sm, -g.ref_vram_bytes, g.devices[0]))
    if groups:
        _disambiguate_group_labels(groups)
    return groups


def list_gpu_combinations(
    inventory: Sequence[Any] | None = None,
    *,
    gpu_probe: Callable[[], Sequence[Any]] | None = None,
) -> list[GpuCombo]:
    """Enumerate homogeneous multi-GPU prefix combinations followed by single-GPU entries."""
    lim = _parallel_limits()
    inv = probe_gpu_inventory(gpu_probe=gpu_probe) if inventory is None else _validate_inventory(inventory)
    if not inv:
        return []
    by_idx = {g.index: g for g in inv}
    groups = _cluster_homogeneous_gpus(inv)
    combos: list[GpuCombo] = []
    for grp in groups:
        max_n = min(len(grp.devices), lim.max_world)
        for n in range(max_n, 1, -1):
            devs = tuple(grp.devices[:n])
            label = f"{n}x {grp.label_name} ({','.join(str(d) for d in devs)})"
            combos.append(GpuCombo(label=label, devices=devs, label_name=grp.label_name, sm=grp.sm, vram_bytes=grp.ref_vram_bytes))
    for grp in groups:
        for d in grp.devices:
            label = f"1x {grp.label_name} ({d})"
            combos.append(
                GpuCombo(
                    label=label,
                    devices=(d,),
                    label_name=grp.label_name,
                    sm=grp.sm,
                    vram_bytes=by_idx[d].total_vram_bytes,
                )
            )
    return combos


def _parse_index_tokens(csv_text: str, *, max_count: int) -> tuple[int, ...]:
    lim = _parallel_limits()
    parts = csv_text.split(",")
    if not (1 <= len(parts) <= max_count):
        raise ValueError(f"GPU device count must be in [1, {max_count}], got {len(parts)}")
    out: list[int] = []
    seen: set[int] = set()
    for part in parts:
        idx = int(part)
        if idx < 0 or idx > lim.int32_max:
            raise ValueError(f"GPU device index out of int32 range: {idx}")
        if idx in seen:
            raise ValueError(f"Duplicate GPU device index: {idx}")
        seen.add(idx)
        out.append(idx)
    return tuple(out)


def parse_gpu_combo_syntax(raw: Any) -> tuple[int, str, tuple[int, ...]] | None:
    """Strictly validate a canonical GPU combo label in linear time.

    Returns ``None`` for ``"auto"``, ``(count, label_name, devices)`` for valid combo labels,
    and raises ``ValueError`` for every malformed or adversarial input.
    """
    lim = _parallel_limits()
    if not isinstance(raw, str):
        raise ValueError(f"gpu_devices must be a string, got {type(raw).__name__}")
    if raw == "auto":
        return None
    if not raw or len(raw) > lim.max_combo_len:
        raise ValueError(f"Invalid gpu_devices label: {_safe_preview(raw)}")
    match = _GPU_COMBO_RE.fullmatch(raw)
    if match is None:
        raise ValueError(f"Invalid gpu_devices label syntax: {_safe_preview(raw)}")
    count = int(match.group(1))
    label_name = match.group(2)
    indices = _parse_index_tokens(match.group(3), max_count=lim.max_world)
    if len(indices) != count:
        raise ValueError(
            f"gpu_devices count mismatch ({count} vs {len(indices)}) in {_safe_preview(raw)}"
        )
    return (count, label_name, indices)


def resolve_gpu_combo(
    raw: Any,
    *,
    inventory: Sequence[Any] | None = None,
    gpu_probe: Callable[[], Sequence[Any]] | None = None,
    allow_fallback: bool = False,
) -> GpuCombo | None:
    """Resolve a canonical combo label against live homogeneous GPU inventory."""
    parsed = parse_gpu_combo_syntax(raw)
    if parsed is None:
        return None
    inv = probe_gpu_inventory(gpu_probe=gpu_probe) if inventory is None else _validate_inventory(inventory)
    combos = list_gpu_combinations(inv)
    by_label = {c.label: c for c in combos}
    if raw in by_label:
        return by_label[raw]
    avail_preview = ", ".join(c.label for c in combos) if combos else "none"
    if allow_fallback:
        logger.warning(
            "[QuantFunc] gpu_devices=%s is not available on this host (available: %s); falling back to auto (single GPU).",
            _safe_preview(raw),
            avail_preview,
        )
        return None
    raise ValueError(
        f"Requested gpu_devices={_safe_preview(raw)} is not available on this host (available: {avail_preview})"
    )


def _validate_devices_against_inventory(
    devs: tuple[int, ...],
    inv: tuple[GpuInfo, ...],
    *,
    allow_fallback: bool,
    raw_preview: str,
) -> tuple[int, ...]:
    by_idx = {g.index: g for g in inv}
    missing = [d for d in devs if d not in by_idx]
    if missing:
        if allow_fallback:
            logger.warning(
                "[QuantFunc] gpu_devices=%s is not available on this host (missing: %s); falling back to auto (single GPU).",
                raw_preview,
                missing,
            )
            return ()
        raise ValueError(
            f"Requested gpu_devices={raw_preview} references unavailable device(s) {missing} "
            f"(available indices: {sorted(by_idx)})"
        )
    if len(devs) > 1:
        selected = [by_idx[d] for d in devs]
        groups = _cluster_homogeneous_gpus(selected)
        if len(groups) != 1:
            detail = [f"{g.index}:{g.display_name}(SM{g.sm})" for g in selected]
            raise ValueError(
                f"PAR_HETEROG_SM: heterogeneous GPUs requested in {raw_preview}: {detail}"
            )
    return devs


def _validate_raw_int_sequence(raw: Sequence[int] | None) -> tuple[int, ...]:
    """Single-source validator for raw integer GPU device sequences."""
    if raw is None:
        return ()
    lim = _parallel_limits()
    if isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence):
        raise ValueError(f"devices must be a sequence of integers, got {type(raw).__name__}")
    if len(raw) > lim.max_world:
        raise ValueError(f"devices length must be <= {lim.max_world}, got {len(raw)}")
    out: list[int] = []
    seen: set[int] = set()
    for dev in raw:
        if isinstance(dev, bool) or not isinstance(dev, int):
            raise ValueError(f"device index must be an int (not bool), got {_safe_preview(dev)}")
        if dev < 0 or dev > lim.int32_max:
            raise ValueError(f"device index out of int32 range: {dev}")
        if dev in seen:
            raise ValueError(f"duplicate device index {dev}")
        seen.add(dev)
        out.append(int(dev))
    return tuple(out)


def resolve_gpu_devices_spec(
    raw: int | Sequence[int] | str | None,
    *,
    inventory: Sequence[Any] | None = None,
    gpu_probe: Callable[[], Sequence[Any]] | None = None,
    allow_fallback: bool = False,
    validate_inventory: bool = False,
) -> tuple[int, ...]:
    """Normalize ``None``, ``int``, ``Sequence[int]``, ``"auto"``, ``"auto_homogeneous"``, CSV, or combo label."""
    lim = _parallel_limits()
    if raw is None:
        return ()
    if isinstance(raw, bool):
        raise ValueError(f"devices must not be bool, got {_safe_preview(raw)}")

    need_inv_explicit = inventory is not None or gpu_probe is not None
    already_validated_inv = False
    if isinstance(raw, int):
        if raw < 0 or raw > lim.int32_max:
            raise ValueError(f"device index out of int32 range: {raw}")
        devs: tuple[int, ...] = (int(raw),)
    elif isinstance(raw, str):
        if raw == "auto":
            return ()
        if raw == "auto_homogeneous":
            inv = probe_gpu_inventory(gpu_probe=gpu_probe) if inventory is None else _validate_inventory(inventory)
            groups = [g for g in _cluster_homogeneous_gpus(inv) if len(g.devices) > 1]
            if not groups:
                return ()
            groups.sort(key=lambda g: (-min(len(g.devices), lim.max_world), -g.sm, -g.ref_vram_bytes, g.devices[0]))
            return tuple(groups[0].devices[: lim.max_world])
        if not raw or len(raw) > lim.max_combo_len:
            raise ValueError(f"Invalid gpu_devices specification: {_safe_preview(raw)}")
        if _SDK_INDEX_CSV_RE.fullmatch(raw) is not None:
            devs = _parse_index_tokens(raw, max_count=lim.max_world)
        else:
            combo = resolve_gpu_combo(raw, inventory=inventory, gpu_probe=gpu_probe, allow_fallback=allow_fallback)
            devs = combo.devices if combo is not None else ()
            already_validated_inv = True
    else:
        if isinstance(raw, bytes | bytearray) or not isinstance(raw, Sequence):
            raise ValueError(f"devices must be int, sequence of ints, str, or None, got {type(raw).__name__}")
        devs = _validate_raw_int_sequence(raw)

    if devs and not already_validated_inv and (need_inv_explicit or validate_inventory):
        inv = probe_gpu_inventory(gpu_probe=gpu_probe) if inventory is None else _validate_inventory(inventory)
        if inv or need_inv_explicit:
            return _validate_devices_against_inventory(
                devs, inv, allow_fallback=allow_fallback, raw_preview=_safe_preview(raw)
            )
    return devs


__all__ = [
    "GpuInfo",
    "GpuCombo",
    "normalize_gpu_display_name",
    "probe_gpu_inventory",
    "list_gpu_combinations",
    "parse_gpu_combo_syntax",
    "resolve_gpu_combo",
    "resolve_gpu_devices_spec",
]
