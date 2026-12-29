"""Model-agnostic preset metadata loader, safetensors header sniffer, and checkpoint resolver.

100% model-agnostic: discovers bundled presets dynamically from ``quantfunc/presets/*/preset.json``
without hardcoding any architecture names.
"""

from __future__ import annotations

import contextlib
import copy
import errno
import fnmatch
import json
import math
import os
import pickle
import re
import stat
import struct
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from quantfunc.core.memory import register_vram_cache_cleaner as _register_vram_cache_cleaner
from quantfunc.native.handle import probe_checkpoint_capabilities
from quantfunc.native.installer import _canon_cache_path, _stat4

_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_VALID_SEALED_VERS: frozenset[str] = frozenset({"1", "2", "2.1", "2.2", "v1", "v2", "v2.1", "v2.2"})
_PACKED_LOWBIT_DTYPES: frozenset[str] = frozenset({"U8", "I8", "I32", "U32"})
_LORA_PREFIX_MARKERS: tuple[str, ...] = ("lora_unet_", "lora_te", "lora_transformer_", "diffusion_model.")

_MAX_ST_HEADER_BYTES = 512 * 1024 * 1024
_MAX_ST_TOTAL_TENSOR_BYTES = 64 * 1024 * 1024
_ST_HEADER_CACHE_MAX_ENTRIES: int = 64
_ST_HEADER_CACHE_MAX_TOTAL_BYTES: int = 64 * 1024 * 1024
_ST_HEADER_CACHE_MAX_ENTRY_BYTES: int = 8 * 1024 * 1024
_ST_HEADER_CACHE: OrderedDict[
    tuple[str, int, int, int, int],
    tuple[dict[str, Any], int, int, bool, int],
] = OrderedDict()
_ST_HEADER_CACHE_CUR_BYTES: int = 0
_ST_HEADER_CACHE_LOCK = threading.Lock()
_ST_HEADER_LEN_BYTES = struct.calcsize("<Q")
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_JSON_WS_BYTES = frozenset((0x20, 0x09, 0x0A, 0x0D))
_JSON_PRIM_STOP_BYTES = frozenset((0x2C, 0x7D, 0x5D, 0x20, 0x09, 0x0A, 0x0D))
_JSON_STRUCT_TOKEN_RE = re.compile(rb'["{}\[\]]')
_JSON_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


_FILE_ATTRIBUTE_REPARSE_POINT: int = 0x0400


def is_reparse_point(st_res: os.stat_result) -> bool:
    """Return True when ``st_res`` carries the Windows reparse-point attribute."""
    return bool(getattr(st_res, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _clone_json_value(val: Any) -> Any:
    t = type(val)
    if t is dict:
        return {k: _clone_json_value(v) for k, v in val.items()}
    if t is list:
        return [_clone_json_value(v) for v in val]
    if t is str or t is int or t is float or t is bool or val is None:
        return val
    return copy.deepcopy(val)


def _clone_safetensors_header(hdr: dict[str, Any]) -> dict[str, Any]:
    return _clone_json_value(hdr)


def clear_safetensors_header_cache() -> None:
    """Clear the process-local stat-keyed safetensors header cache and reset byte accounting."""
    global _ST_HEADER_CACHE_CUR_BYTES
    with _ST_HEADER_CACHE_LOCK:
        _ST_HEADER_CACHE.clear()
        _ST_HEADER_CACHE_CUR_BYTES = 0


def _make_st_header_cache_key(
    path: str | os.PathLike[str],
    st: os.stat_result,
) -> tuple[str, int, int, int, int] | None:
    if st.st_ino == 0:
        return None
    return (_canon_cache_path(path), *_stat4(st))


def stat_identity_key(
    path: str | os.PathLike[str],
    *,
    follow_symlinks: bool = True,
) -> tuple[str, int, int, int, int] | None:
    """Return ``(canon_path, st_dev, st_ino, st_size, st_mtime_ns)`` for regular files, or ``None``.

    Fail-closed: returns ``None`` for non-regular files, missing paths, OSError,
    or filesystems reporting ``st_ino == 0`` (never caches without a real inode).
    """
    try:
        p = os.fspath(path)
        if not p:
            return None
        st = os.stat(p) if follow_symlinks else os.lstat(p)
        if not follow_symlinks and (stat.S_ISLNK(st.st_mode) or is_reparse_point(st)):
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        return _make_st_header_cache_key(p, st)
    except OSError:
        return None


def estimate_object_bytes(obj: Any, *, max_depth: int = 8) -> int:
    """Estimate deep resident Python heap bytes via recursive ``sys.getsizeof`` with cycle guard."""
    seen: set[int] = set()

    def _walk(val: Any, depth: int) -> int:
        oid = id(val)
        if oid in seen:
            return 0
        seen.add(oid)
        total = sys.getsizeof(val)
        if depth <= 0 or val is None or isinstance(val, str | bytes | bytearray | int | float | bool):
            return total
        if isinstance(val, Mapping):
            for k, v in val.items():
                total += _walk(k, depth - 1)
                total += _walk(v, depth - 1)
            return total
        if isinstance(val, list | tuple | set | frozenset):
            for item in val:
                total += _walk(item, depth - 1)
            return total
        dct = getattr(val, "__dict__", None)
        if isinstance(dct, dict):
            total += _walk(dct, depth - 1)
        slots = getattr(type(val), "__slots__", None)
        if isinstance(slots, str):
            slots = (slots,)
        if isinstance(slots, tuple | list):
            for sname in slots:
                if isinstance(sname, str) and hasattr(val, sname):
                    total += _walk(getattr(val, sname), depth - 1)
        return total

    return int(_walk(obj, max_depth))


def _get_cached_st_header(
    key: tuple[str, int, int, int, int],
) -> tuple[dict[str, Any], int, int, bool, int] | None:
    with _ST_HEADER_CACHE_LOCK:
        entry = _ST_HEADER_CACHE.get(key)
        if entry is None:
            return None
        _ST_HEADER_CACHE.move_to_end(key)
        tpl, data_base, data_size, offsets_validated, raw_hdr_len = entry
    return (_clone_safetensors_header(tpl), data_base, data_size, offsets_validated, raw_hdr_len)


def _put_cached_st_header(
    key: tuple[str, int, int, int, int],
    parsed: dict[str, Any],
    data_base: int,
    data_size: int,
    *,
    offsets_validated: bool,
    raw_hdr_len: int,
) -> None:
    global _ST_HEADER_CACHE_CUR_BYTES
    if raw_hdr_len <= 0 or raw_hdr_len > _ST_HEADER_CACHE_MAX_ENTRY_BYTES:
        return
    tpl = _clone_safetensors_header(parsed)
    with _ST_HEADER_CACHE_LOCK:
        old = _ST_HEADER_CACHE.pop(key, None)
        if old is not None:
            _ST_HEADER_CACHE_CUR_BYTES -= old[4]
            if old[3] and not offsets_validated:
                offsets_validated = True
        while _ST_HEADER_CACHE and (
            len(_ST_HEADER_CACHE) >= _ST_HEADER_CACHE_MAX_ENTRIES
            or _ST_HEADER_CACHE_CUR_BYTES + raw_hdr_len > _ST_HEADER_CACHE_MAX_TOTAL_BYTES
        ):
            _, evicted = _ST_HEADER_CACHE.popitem(last=False)
            _ST_HEADER_CACHE_CUR_BYTES -= evicted[4]
        _ST_HEADER_CACHE[key] = (tpl, data_base, data_size, bool(offsets_validated), raw_hdr_len)
        _ST_HEADER_CACHE_CUR_BYTES += raw_hdr_len


def _upgrade_cached_st_header_offsets(key: tuple[str, int, int, int, int]) -> None:
    with _ST_HEADER_CACHE_LOCK:
        entry = _ST_HEADER_CACHE.get(key)
        if entry is not None and not entry[3]:
            _ST_HEADER_CACHE[key] = (entry[0], entry[1], entry[2], True, entry[4])


def clear_safetensors_header_cache() -> None:
    """Clear the process-local bounded safetensors header cache."""
    global _ST_HEADER_CACHE_CUR_BYTES
    with _ST_HEADER_CACHE_LOCK:
        _ST_HEADER_CACHE.clear()
        _ST_HEADER_CACHE_CUR_BYTES = 0


_register_vram_cache_cleaner(
    "checkpoint_st_header",
    lambda mode, dev_id: clear_safetensors_header_cache() if (mode == "release_all" and dev_id is None) else None,
)


def _stat_key_for_read(
    p: str,
    *,
    follow_symlinks: bool,
) -> tuple[str, int, int, int, int] | None:
    if not follow_symlinks:
        lst = os.lstat(p)
        if stat.S_ISLNK(lst.st_mode) or is_reparse_point(lst):
            try:
                os.stat(p)
            except FileNotFoundError:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), p) from None
            except OSError:
                pass
            raise ValueError(f"Safetensors path must not be a symlink: {p!r}")
        if not stat.S_ISREG(lst.st_mode):
            raise ValueError(f"Safetensors path is not a regular file: {p!r}")
        return _make_st_header_cache_key(p, lst)
    st = os.stat(p)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Safetensors path is not a regular file: {p!r}")
    return _make_st_header_cache_key(p, st)


@dataclass(frozen=True)
class PresetMetadata:
    """Data-driven model preset metadata loaded from ``presets/<arch>/preset.json``."""

    arch: str
    display_name: str = ""
    modality: str = "image"
    vae_scale_factors: tuple[int, ...] = (1, 8, 8)
    spatial_compression: int = 8
    temporal_compression: int = 1
    default_quality_ratio: float = 0.80
    audio_latent_channels: int = 0
    audio_mel_bins: int = 0
    audio_stereo_channels: int = 0
    default_video_sigma_shift: float | None = None
    default_audio_sigma_shift: float | None = None
    frame_grid: dict[str, int] | None = None
    default_fps: float | None = None
    pipeline_classes: tuple[str, ...] = ()
    transformer_classes: tuple[str, ...] = ()
    file_hints: tuple[str, ...] = ()
    tensor_hints: tuple[str, ...] = ()
    all_tensor_hints: tuple[tuple[str, ...], ...] = ()
    required_tensor_hints: tuple[str, ...] = ()
    exclude_tensor_hints: tuple[str, ...] = ()
    exclude_file_hints: tuple[str, ...] = ()
    detect_priority: int = 0
    require_header_check: bool = False
    ref_patch_size: int = 1
    min_engine_version: str | None = None
    strict_header_security: bool = False

    @classmethod
    def _from_mapping(cls, raw: Any, path: str | os.PathLike[str]) -> PresetMetadata:
        if not isinstance(raw, dict) or not raw.get("arch"):
            raise ValueError(f"Invalid preset.json at {path!r}: missing 'arch'")
        fg = raw.get("frame_grid")
        frame_grid = {str(k): int(v) for k, v in fg.items()} if isinstance(fg, dict) else None
        fps_raw = raw.get("default_fps")
        vshift_raw = raw.get("default_video_sigma_shift")
        ashift_raw = raw.get("default_audio_sigma_shift")
        dp_raw = raw.get("detect_priority")
        if isinstance(dp_raw, bool):
            raise ValueError(f"Invalid detect_priority in {path!r}: expected int, got bool")
        rhc_raw = raw.get("require_header_check", False)
        if not isinstance(rhc_raw, bool):
            raise ValueError(f"Invalid require_header_check in {path!r}: expected bool")
        shs_raw = raw.get("strict_header_security", False)
        if not isinstance(shs_raw, bool):
            raise ValueError(f"Invalid strict_header_security in {path!r}: expected bool")
        rps_raw = raw.get("ref_patch_size", 1)
        if isinstance(rps_raw, bool) or not isinstance(rps_raw, int) or rps_raw < 1:
            raise ValueError(f"Invalid ref_patch_size in {path!r}: expected positive int, got {rps_raw!r}")
        raw_ath = raw.get("all_tensor_hints") or ()
        if not isinstance(raw_ath, list | tuple):
            raise ValueError(f"Invalid all_tensor_hints in {path!r}: expected list of string groups")
        ath_groups: list[tuple[str, ...]] = []
        for grp in raw_ath:
            if isinstance(grp, str):
                ath_groups.append((grp,))
            elif isinstance(grp, list | tuple) and grp:
                ath_groups.append(tuple(str(x) for x in grp))
            else:
                raise ValueError(f"Invalid all_tensor_hints group in {path!r}: {grp!r}")
        min_ver_raw = raw.get("min_engine_version")
        min_engine_version = (
            str(min_ver_raw).strip()
            if isinstance(min_ver_raw, str) and min_ver_raw.strip()
            else None
        )
        return cls(
            arch=str(raw["arch"]),
            display_name=str(raw.get("display_name", raw["arch"])),
            modality=str(raw.get("modality", "image")),
            vae_scale_factors=tuple(int(x) for x in raw.get("vae_scale_factors", (1, 8, 8))),
            spatial_compression=int(raw.get("spatial_compression", 8)),
            temporal_compression=int(raw.get("temporal_compression", 1)),
            default_quality_ratio=float(raw.get("default_quality_ratio", 0.80)),
            audio_latent_channels=int(raw.get("audio_latent_channels", 0)),
            audio_mel_bins=int(raw.get("audio_mel_bins", 0)),
            audio_stereo_channels=int(raw.get("audio_stereo_channels", 0)),
            default_video_sigma_shift=float(vshift_raw) if vshift_raw is not None else None,
            default_audio_sigma_shift=float(ashift_raw) if ashift_raw is not None else None,
            frame_grid=frame_grid,
            default_fps=float(fps_raw) if fps_raw is not None else None,
            pipeline_classes=tuple(str(x) for x in (raw.get("pipeline_classes") or ())),
            transformer_classes=tuple(str(x) for x in (raw.get("transformer_classes") or ())),
            file_hints=tuple(str(x) for x in (raw.get("file_hints") or ())),
            tensor_hints=tuple(str(x) for x in (raw.get("tensor_hints") or ())),
            all_tensor_hints=tuple(ath_groups),
            required_tensor_hints=tuple(str(x) for x in (raw.get("required_tensor_hints") or ())),
            exclude_tensor_hints=tuple(str(x) for x in (raw.get("exclude_tensor_hints") or ())),
            exclude_file_hints=tuple(str(x) for x in (raw.get("exclude_file_hints") or ())),
            detect_priority=int(dp_raw) if dp_raw is not None else 0,
            require_header_check=rhc_raw,
            strict_header_security=shs_raw,
            ref_patch_size=int(rps_raw),
            min_engine_version=min_engine_version,
        )

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> PresetMetadata:
        with open(os.fspath(path), encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls._from_mapping(raw, path)

    @classmethod
    def from_arch(cls, arch: str) -> PresetMetadata:
        return cls.from_file(bundled_preset_dir(arch) / "preset.json")

    def frames_from_latent_t(self, latent_t: int) -> int:
        """Compute pixel frame count from latent temporal length using ``frame_grid`` or ``temporal_compression``."""
        lt = int(latent_t)
        if lt <= 0:
            raise ValueError(f"latent_t must be positive, got {latent_t!r}")
        if self.frame_grid:
            base_f = int(self.frame_grid["base_frames"])
            stride_f = int(self.frame_grid["frame_stride"])
            base_t = int(self.frame_grid["base_latent_t"])
            stride_t = int(self.frame_grid["latent_t_stride"])
            if lt < base_t or (lt - base_t) % stride_t != 0:
                raise ValueError(
                    f"latent_t={lt} does not lie on {self.arch} frame_grid "
                    f"(base_latent_t={base_t}, latent_t_stride={stride_t})"
                )
            return base_f + ((lt - base_t) // stride_t) * stride_f
        return (lt - 1) * int(self.temporal_compression) + 1

    def latent_t_from_frames(self, num_frames: int) -> int:
        """Compute latent temporal length from pixel frame count."""
        nf = int(num_frames)
        if nf <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames!r}")
        if self.frame_grid:
            base_f = int(self.frame_grid["base_frames"])
            stride_f = int(self.frame_grid["frame_stride"])
            base_t = int(self.frame_grid["base_latent_t"])
            stride_t = int(self.frame_grid["latent_t_stride"])
            if nf <= base_f:
                return base_t
            return base_t + ((nf - base_f) // stride_f) * stride_t
        tc = max(1, int(self.temporal_compression))
        return (nf - 1) // tc + 1

    def align_frame_count(self, num_frames: int) -> int:
        """Snap ``num_frames`` upward to the nearest valid frame-grid multiple."""
        nf = max(1, int(num_frames))
        if self.frame_grid:
            base_f = int(self.frame_grid["base_frames"])
            stride_f = int(self.frame_grid["frame_stride"])
            if nf <= base_f:
                return base_f
            rem = (nf - base_f) % stride_f
            return nf if rem == 0 else nf + (stride_f - rem)
        tc = max(1, int(self.temporal_compression))
        rem = (nf - 1) % tc
        return nf if rem == 0 else nf + (tc - rem)


def name_matches_hints(
    path: str | os.PathLike[str],
    patterns: Sequence[str],
    exclude_patterns: Sequence[str] = (),
) -> bool:
    """Case-insensitive fnmatch of ``basename(path)`` against ``patterns`` excluding ``exclude_patterns``."""
    base = os.path.basename(os.fspath(path)).lower()
    if not any(fnmatch.fnmatch(base, str(p).lower()) for p in patterns):
        return False
    if exclude_patterns and any(fnmatch.fnmatch(base, str(ep).lower()) for ep in exclude_patterns):
        return False
    return True


def _reject_json_constant(token: str) -> Any:
    """Reject non-standard RFC-8259 JSON constants such as NaN and Infinity."""
    raise ValueError(f"Non-standard JSON constant {token!r} in safetensors header")


def _open_regular_safetensors(p: str, *, follow_symlinks: bool = True) -> tuple[Any, int]:
    """Atomically open a regular ``.safetensors`` file without blocking on FIFOs.

    By default ``follow_symlinks=True`` so standard HuggingFace Hub cache layouts
    (``snapshots/<rev>/*.safetensors -> ../../blobs/<sha256>``) and user symlinked
    checkpoints resolve cleanly while ``fstat(fd)`` still enforces ``S_ISREG`` on the
    single opened descriptor. Pass ``follow_symlinks=False`` to enforce ``O_NOFOLLOW``.
    """
    o_nofollow = 0 if follow_symlinks else getattr(os, "O_NOFOLLOW", 0)
    lst: os.stat_result | None = None
    if not follow_symlinks and not o_nofollow:
        lst = os.lstat(p)
        if stat.S_ISLNK(lst.st_mode) or is_reparse_point(lst):
            try:
                os.stat(p)
            except FileNotFoundError:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), p) from None
            except OSError:
                pass
            raise ValueError(f"Safetensors path must not be a symlink: {p!r}")
        if not stat.S_ISREG(lst.st_mode):
            raise ValueError(f"Safetensors path is not a regular file: {p!r}")

    open_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0) | o_nofollow
    try:
        fd = os.open(p, open_flags)
    except IsADirectoryError as exc:
        raise ValueError(f"Safetensors path is not a regular file: {p!r}") from exc
    except OSError as exc:
        if o_nofollow and exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            try:
                os.stat(p)
            except FileNotFoundError:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), p) from exc
            except OSError:
                pass
            raise ValueError(f"Safetensors path must not be a symlink: {p!r}") from exc
        raise

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"Safetensors path is not a regular file: {p!r}")
        if lst is not None and (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
            raise ValueError(f"Anti-TOCTOU mismatch opening safetensors path: {p!r}")
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, "rb"), fst.st_size


def _read_header_from_fh(
    fh: Any,
    file_size: int,
    p: str,
    *,
    max_header_bytes: int,
) -> tuple[bytes, int, int]:
    """Read and length-validate raw JSON header from an already-open file handle."""
    raw_len = fh.read(_ST_HEADER_LEN_BYTES)
    if len(raw_len) < _ST_HEADER_LEN_BYTES:
        raise ValueError(f"Truncated safetensors file (missing header length): {p!r}")
    header_len = struct.unpack("<Q", raw_len)[0]
    if header_len == 0 or header_len > max_header_bytes:
        raise ValueError(f"Implausible safetensors header length {header_len} in {p!r}")
    data_base = _ST_HEADER_LEN_BYTES + header_len
    if data_base > file_size:
        raise ValueError(
            f"Truncated safetensors header payload in {p!r} "
            f"(declared {header_len} bytes, file size {file_size})"
        )
    raw_hdr = fh.read(header_len)
    if len(raw_hdr) < header_len:
        raise ValueError(f"Truncated safetensors header payload in {p!r}")
    data_size = file_size - data_base
    return raw_hdr, data_base, data_size


def _read_raw_safetensors_header_with_size(
    path: str | os.PathLike[str],
    *,
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
) -> tuple[bytes, int]:
    """Read and length-validate the raw JSON header bytes and payload byte size of a ``.safetensors`` file."""
    p = os.fspath(path)
    fh, file_size = _open_regular_safetensors(p)
    with fh:
        raw_hdr, _, data_size = _read_header_from_fh(
            fh, file_size, p, max_header_bytes=max_header_bytes
        )
    return raw_hdr, data_size


def _read_raw_safetensors_header(
    path: str | os.PathLike[str],
    *,
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
) -> bytes:
    """Read and length-validate the raw JSON header bytes of a ``.safetensors`` file."""
    raw_hdr, _ = _read_raw_safetensors_header_with_size(path, max_header_bytes=max_header_bytes)
    return raw_hdr


def _skip_json_ws(buf: bytes, i: int, n: int) -> int:
    while i < n and buf[i] in _JSON_WS_BYTES:
        i += 1
    return i


def _scan_json_string_end(buf: bytes, start_quote: int, n: int) -> int:
    """Locate the closing unescaped quote index for a JSON string starting at ``start_quote``."""
    pos = start_quote + 1
    while pos < n:
        q = buf.find(b'"', pos)
        if q == -1:
            break
        bs = q - 1
        while bs > start_quote and buf[bs] == 0x5C:  # '\\'
            bs -= 1
        if ((q - 1 - bs) & 1) == 0:
            return q
        pos = q + 1
    raise ValueError("Unterminated JSON string in safetensors header")


def _parse_hex4(h: str, err_msg: str) -> int:
    if len(h) != 4 or not all(ch in _HEX_DIGITS for ch in h):
        raise ValueError(err_msg)
    return int(h, 16)


def _unescape_json_string(raw: bytes) -> str:
    """Decode RFC-8259 JSON string escapes without invoking ``json.loads``."""
    text = raw.decode("utf-8")
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            raise ValueError("Unterminated escape sequence in safetensors header key")
        esc = text[i + 1]
        simple = _JSON_SIMPLE_ESCAPES.get(esc)
        if simple is not None:
            out.append(simple)
            i += 2
            continue
        if esc == "u":
            if i + 6 > n:
                raise ValueError("Truncated \\u escape in safetensors header key")
            code = _parse_hex4(
                text[i + 2 : i + 6],
                "Invalid \\u escape in safetensors header key",
            )
            i += 6
            if 0xD800 <= code <= 0xDBFF and i + 6 <= n and text[i : i + 2] == "\\u":
                low = _parse_hex4(
                    text[i + 2 : i + 6],
                    "Invalid surrogate \\u escape in safetensors header key",
                )
                if 0xDC00 <= low <= 0xDFFF:
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    i += 6
            out.append(chr(code))
            continue
        raise ValueError(f"Invalid escape \\{esc} in safetensors header key")
    return "".join(out)


def _decode_json_key(raw: bytes) -> str:
    if b"\\" not in raw:
        return raw.decode("utf-8")
    return _unescape_json_string(raw)


def _skip_json_value(buf: bytes, i: int, n: int) -> int:
    """Skip one complete JSON value starting at ``i`` and return the next byte index."""
    if i >= n:
        raise ValueError("Unexpected end of safetensors header JSON value")
    b = buf[i]
    if b == 0x22:  # '"'
        return _scan_json_string_end(buf, i, n) + 1
    if b in (0x7B, 0x5B):  # '{' or '['
        stack = [0x7D if b == 0x7B else 0x5D]
        pos = i + 1
        while stack:
            m = _JSON_STRUCT_TOKEN_RE.search(buf, pos)
            if m is None:
                raise ValueError("Unterminated JSON container in safetensors header")
            tok = buf[m.start()]
            if tok == 0x22:  # '"'
                pos = _scan_json_string_end(buf, m.start(), n) + 1
            elif tok == 0x7B:
                stack.append(0x7D)
                pos = m.end()
            elif tok == 0x5B:
                stack.append(0x5D)
                pos = m.end()
            else:  # '}' or ']'
                if tok != stack.pop():
                    raise ValueError("Mismatched JSON container delimiter in safetensors header")
                pos = m.end()
        return pos
    start = i
    while i < n and buf[i] not in _JSON_PRIM_STOP_BYTES:
        i += 1
    if i == start:
        raise ValueError("Malformed JSON primitive in safetensors header")
    return i


def safetensors_header_has_key_markers(
    path: str | os.PathLike[str],
    markers: Sequence[str],
    *,
    match: Literal["prefix", "substring"] = "substring",
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
) -> dict[str, bool]:
    """Scan depth-1 JSON tensor keys in a ``.safetensors`` header without ``json.loads``.

    Skips ``__metadata__`` and all nested value bodies (including escaped strings),
    matching only top-level tensor key names by ``prefix`` or ``substring``.
    """
    if match not in ("prefix", "substring"):
        raise ValueError(f"Unsupported match mode {match!r}; expected 'prefix' or 'substring'")
    raw_hdr = _read_raw_safetensors_header(path, max_header_bytes=max_header_bytes)
    results: dict[str, bool] = {str(m): False for m in markers}
    n = len(raw_hdr)
    p = os.fspath(path)

    i = _skip_json_ws(raw_hdr, 0, n)
    if i >= n or raw_hdr[i] != 0x7B:  # '{'
        raise ValueError(f"Safetensors header in {p!r} is not a JSON object")
    if not results:
        return results

    i = _skip_json_ws(raw_hdr, i + 1, n)
    if i < n and raw_hdr[i] == 0x7D:  # '{}'
        return results

    pending = set(results.keys())
    while i < n:
        if raw_hdr[i] != 0x22:  # '"'
            raise ValueError(f"Malformed safetensors header JSON key in {p!r}")
        end_q = _scan_json_string_end(raw_hdr, i, n)
        try:
            key = _decode_json_key(raw_hdr[i + 1 : end_q])
        except UnicodeDecodeError as exc:
            raise ValueError(f"Malformed UTF-8 in safetensors header key in {p!r}: {exc}") from exc

        i = _skip_json_ws(raw_hdr, end_q + 1, n)
        if i >= n or raw_hdr[i] != 0x3A:  # ':'
            raise ValueError(f"Malformed safetensors header JSON (missing ':') in {p!r}")
        i = _skip_json_ws(raw_hdr, i + 1, n)
        i = _skip_json_value(raw_hdr, i, n)

        if key != "__metadata__":
            matched_now = [
                m
                for m in pending
                if (key.startswith(m) if match == "prefix" else m in key)
            ]
            if matched_now:
                for m in matched_now:
                    results[m] = True
                    pending.discard(m)
                if not pending:
                    return results

        i = _skip_json_ws(raw_hdr, i, n)
        if i >= n:
            raise ValueError(f"Truncated safetensors header JSON in {p!r}")
        ch = raw_hdr[i]
        if ch == 0x2C:  # ','
            i = _skip_json_ws(raw_hdr, i + 1, n)
            continue
        if ch == 0x7D:  # '}'
            return results
        raise ValueError(f"Malformed safetensors header JSON (expected ',' or '}}') in {p!r}")
    raise ValueError(f"Truncated safetensors header JSON in {p!r}")


def _validate_safetensors_offsets(parsed: Mapping[str, Any], data_size: int, path: str) -> None:
    """Validate tensor metadata, byte spans, and monotonic non-overlapping ``data_offsets``."""
    spans: list[tuple[int, int, str]] = []
    for key, entry in parsed.items():
        if key == "__metadata__":
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid __metadata__ entry in safetensors header {path!r}: expected object")
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid tensor entry {key!r} in safetensors header {path!r}: expected object")
        dtype = entry.get("dtype")
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"Unsupported or invalid dtype {dtype!r} for tensor {key!r} in {path!r}")
        shape = entry.get("shape")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape for tensor {key!r} in safetensors header {path!r}")
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"Invalid data_offsets for tensor {key!r} in safetensors header {path!r}")
        start, end = offsets
        if type(start) is not int or type(end) is not int:
            raise ValueError(f"Non-integer data_offsets for tensor {key!r} in safetensors header {path!r}")
        if start < 0 or end < start or end > data_size:
            raise ValueError(
                f"Out-of-bounds data_offsets [{start}, {end}] for tensor {key!r} in {path!r} "
                f"(payload size {data_size})"
            )
        expected_bytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[dtype]
        if (end - start) != expected_bytes:
            raise ValueError(
                f"Byte span mismatch for tensor {key!r} in {path!r}: "
                f"offsets span {end - start} bytes, expected {expected_bytes} for {dtype} {shape}"
            )
        spans.append((start, end, key))

    spans.sort(key=lambda item: (item[0], item[1]))
    prev_end = 0
    for start, end, key in spans:
        if start < prev_end:
            raise ValueError(
                f"Overlapping data_offsets for tensor {key!r} in {path!r}: "
                f"start {start} precedes previous end {prev_end}"
            )
        prev_end = end


def _read_tensor_bytes_from_open_fh(
    fh: Any,
    parsed: Mapping[str, Any],
    data_base: int,
    data_size: int,
    p: str,
    tensor_keys: Sequence[str],
    *,
    max_tensor_bytes: int = 16 * 1024 * 1024,
    max_total_bytes: int = _MAX_ST_TOTAL_TENSOR_BYTES,
) -> dict[str, bytes]:
    keys_uniq: list[str] = []
    seen: set[str] = set()
    for key in tensor_keys:
        if key not in seen:
            seen.add(key)
            keys_uniq.append(key)
    if not keys_uniq:
        return {}
    out: dict[str, bytes] = {}
    total_bytes = 0
    for key in keys_uniq:
        if key == "__metadata__" or key not in parsed:
            raise ValueError(f"Missing requested tensor {key!r} in {p!r}")
        entry = parsed[key]
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid tensor entry {key!r} in {p!r}")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or type(offsets[0]) is not int
            or type(offsets[1]) is not int
        ):
            raise ValueError(f"Invalid data_offsets for tensor {key!r} in {p!r}")
        start, end = offsets
        length = end - start
        if start < 0 or end < start or end > data_size:
            raise ValueError(f"Out-of-bounds offsets [{start}, {end}] for tensor {key!r} in {p!r}")
        if length <= 0 or length > max_tensor_bytes:
            raise ValueError(
                f"Invalid tensor {key!r} byte size {length} in {p!r} (max {max_tensor_bytes})"
            )
        total_bytes += length
        if total_bytes > max_total_bytes:
            raise ValueError(
                f"Cumulative requested tensor payload ({total_bytes} bytes) exceeds limit "
                f"({max_total_bytes} bytes) in {p!r}"
            )
        fh.seek(data_base + start)
        buf = fh.read(length)
        if len(buf) != length:
            raise ValueError(f"Truncated payload for tensor {key!r} in {p!r}")
        out[key] = buf
    return out


@contextlib.contextmanager
def open_safetensors_header_with_slices(
    path: str | os.PathLike[str],
    slice_predicate: Callable[[str], bool] | None = None,
    *,
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
    max_slice_bytes: int = 64 * 1024,
    max_total_slice_bytes: int = _MAX_ST_TOTAL_TENSOR_BYTES,
    validate_offsets: bool = True,
    follow_symlinks: bool = True,
    _fd_identity_out: list[tuple[str, int, int, int, int] | None] | None = None,
) -> Iterator[tuple[dict[str, Any], dict[str, bytes], Callable[..., dict[str, bytes]]]]:
    """Open a regular safetensors file once (single FD, optional ``O_NOFOLLOW``) and yield ``(header, slices, read_tensors)``.

    The yielded ``read_tensors(tensor_keys, *, max_tensor_bytes=..., max_total_bytes=...)`` callable
    reads validated tensor byte payloads from the exact same open FD, eliminating double-open TOCTOU.
    """
    p = os.fspath(path)
    pre_key = _stat_key_for_read(p, follow_symlinks=follow_symlinks)
    fh, file_size = _open_regular_safetensors(p, follow_symlinks=follow_symlinks)
    with fh:
        fst_pre = os.fstat(fh.fileno())
        fst_pre_s4 = _stat4(fst_pre)
        fst_post_s4: tuple[int, int, int, int] | None = None
        cached = (
            _get_cached_st_header(pre_key)
            if pre_key is not None and pre_key[1:] == fst_pre_s4
            else None
        )
        if cached is not None:
            parsed, data_base, data_size, offsets_validated, raw_hdr_len = cached
            if raw_hdr_len == 0 or raw_hdr_len > max_header_bytes:
                raise ValueError(f"Implausible safetensors header length {raw_hdr_len} in {p!r}")
            if data_base > file_size:
                raise ValueError(
                    f"Truncated safetensors header payload in {p!r} "
                    f"(declared {raw_hdr_len} bytes, file size {file_size})"
                )
            if validate_offsets and not offsets_validated:
                _validate_safetensors_offsets(parsed, data_size, p)
                assert pre_key is not None
                _upgrade_cached_st_header_offsets(pre_key)
        else:
            raw_hdr, data_base, data_size = _read_header_from_fh(
                fh, file_size, p, max_header_bytes=max_header_bytes
            )
            fst_post = os.fstat(fh.fileno())
            fst_post_s4 = _stat4(fst_post)
            try:
                parsed = json.loads(raw_hdr.decode("utf-8"), parse_constant=_reject_json_constant)
            except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                raise ValueError(f"Malformed safetensors header JSON in {p!r}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Safetensors header in {p!r} is not a JSON object")
            if validate_offsets:
                _validate_safetensors_offsets(parsed, data_size, p)
            post_path_key = stat_identity_key(p, follow_symlinks=follow_symlinks)
            if (
                pre_key is not None
                and post_path_key is not None
                and fst_pre.st_ino != 0
                and pre_key[0] == post_path_key[0]
                and pre_key[1:] == fst_pre_s4
                and fst_pre_s4 == fst_post_s4
                and post_path_key[1:] == fst_post_s4
            ):
                _put_cached_st_header(
                    post_path_key,
                    parsed,
                    data_base,
                    data_size,
                    offsets_validated=validate_offsets,
                    raw_hdr_len=len(raw_hdr),
                )

        slices: dict[str, bytes] = {}
        total_slice_bytes = 0
        if slice_predicate is not None:
            for key, entry in parsed.items():
                if key == "__metadata__" or not slice_predicate(key):
                    continue
                if not isinstance(entry, dict):
                    raise ValueError(f"Invalid slice entry {key!r} in {p!r}")
                dtype = entry.get("dtype")
                shape = entry.get("shape")
                if dtype != "U8" or not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int:
                    raise ValueError(
                        f"Invalid U8 slice tensor {key!r} in {p!r}: expected 1D U8, "
                        f"got dtype={dtype!r}, shape={shape!r}"
                    )
                offsets = entry.get("data_offsets")
                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or type(offsets[0]) is not int
                    or type(offsets[1]) is not int
                ):
                    raise ValueError(f"Invalid data_offsets for slice {key!r} in {p!r}")
                start, end = offsets
                length = end - start
                if start < 0 or end < start or end > data_size:
                    raise ValueError(f"Out-of-bounds slice {key!r} offsets [{start}, {end}] in {p!r}")
                if shape[0] != length:
                    raise ValueError(
                        f"Slice {key!r} shape {shape!r} does not match byte span {length} in {p!r}"
                    )
                if length <= 0 or length > max_slice_bytes:
                    raise ValueError(
                        f"Invalid slice {key!r} byte size {length} in {p!r} (max {max_slice_bytes})"
                    )
                total_slice_bytes += length
                if total_slice_bytes > max_total_slice_bytes:
                    raise ValueError(
                        f"Cumulative slice payload ({total_slice_bytes} bytes) exceeds limit "
                        f"({max_total_slice_bytes} bytes) in {p!r}"
                    )
                fh.seek(data_base + start)
                buf = fh.read(length)
                if len(buf) != length:
                    raise ValueError(f"Truncated slice payload for {key!r} in {p!r}")
                slices[key] = buf

        def _read_tensors(
            tensor_keys: Sequence[str],
            *,
            max_tensor_bytes: int = 16 * 1024 * 1024,
            max_total_bytes: int = _MAX_ST_TOTAL_TENSOR_BYTES,
        ) -> dict[str, bytes]:
            return _read_tensor_bytes_from_open_fh(
                fh,
                parsed,
                data_base,
                data_size,
                p,
                tensor_keys,
                max_tensor_bytes=max_tensor_bytes,
                max_total_bytes=max_total_bytes,
            )

        yield parsed, slices, _read_tensors
        if _fd_identity_out is not None:
            try:
                fst_end = os.fstat(fh.fileno())
                fst_end_s4 = _stat4(fst_end)
                if (
                    fst_pre.st_ino != 0
                    and fst_end.st_ino != 0
                    and fst_pre_s4 == fst_end_s4
                    and (fst_post_s4 is None or fst_pre_s4 == fst_post_s4)
                ):
                    _fd_identity_out.append((_canon_cache_path(p), *fst_pre_s4))
                else:
                    _fd_identity_out.append(None)
            except OSError:
                _fd_identity_out.append(None)


def sniff_safetensors_header_with_slices(
    path: str | os.PathLike[str],
    slice_predicate: Callable[[str], bool] | None = None,
    *,
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
    max_slice_bytes: int = 64 * 1024,
    validate_offsets: bool = True,
    follow_symlinks: bool = True,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Read a ``.safetensors`` JSON header and selected small ``U8`` slices from one open FD."""
    with open_safetensors_header_with_slices(
        path,
        slice_predicate=slice_predicate,
        max_header_bytes=max_header_bytes,
        max_slice_bytes=max_slice_bytes,
        validate_offsets=validate_offsets,
        follow_symlinks=follow_symlinks,
    ) as (parsed, slices, _read_tensors):
        return parsed, slices


def read_safetensors_tensor_bytes(
    path: str | os.PathLike[str],
    tensor_keys: Sequence[str],
    *,
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
    max_tensor_bytes: int = 16 * 1024 * 1024,
    max_total_bytes: int = _MAX_ST_TOTAL_TENSOR_BYTES,
    validate_offsets: bool = True,
    follow_symlinks: bool = True,
) -> dict[str, bytes]:
    """Read selected raw tensor byte payloads from one open FD with offset & cumulative bounds checks."""
    if not tensor_keys:
        return {}
    with open_safetensors_header_with_slices(
        path,
        max_header_bytes=max_header_bytes,
        validate_offsets=validate_offsets,
        follow_symlinks=follow_symlinks,
    ) as (_parsed, _slices, read_tensors):
        return read_tensors(
            tensor_keys,
            max_tensor_bytes=max_tensor_bytes,
            max_total_bytes=max_total_bytes,
        )


def sniff_safetensors_header(
    path: str | os.PathLike[str],
    *,
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
    validate_offsets: bool = False,
    follow_symlinks: bool = True,
) -> dict[str, Any]:
    """Read only the JSON header of a ``.safetensors`` file without touching tensor bytes."""
    p = os.fspath(path)
    pre_key = _stat_key_for_read(p, follow_symlinks=follow_symlinks)
    if pre_key is not None:
        cached = _get_cached_st_header(pre_key)
        if cached is not None:
            parsed, data_base, data_size, offsets_validated, raw_hdr_len = cached
            if raw_hdr_len == 0 or raw_hdr_len > max_header_bytes:
                raise ValueError(f"Implausible safetensors header length {raw_hdr_len} in {p!r}")
            if data_base > pre_key[3]:
                raise ValueError(
                    f"Truncated safetensors header payload in {p!r} "
                    f"(declared {raw_hdr_len} bytes, file size {pre_key[3]})"
                )
            if validate_offsets and not offsets_validated:
                _validate_safetensors_offsets(parsed, data_size, p)
                _upgrade_cached_st_header_offsets(pre_key)
            return parsed
    parsed, _ = sniff_safetensors_header_with_slices(
        p,
        None,
        max_header_bytes=max_header_bytes,
        validate_offsets=validate_offsets,
        follow_symlinks=follow_symlinks,
    )
    return parsed


def bundled_presets_root() -> Path:
    """Return the package directory containing bundled model presets."""
    return Path(__file__).resolve().parent.parent / "presets"


def list_bundled_presets() -> tuple[str, ...]:
    """Discover all bundled preset directory names dynamically."""
    root = bundled_presets_root()
    if not root.is_dir():
        return ()
    return tuple(
        sorted(
            entry.name
            for entry in root.iterdir()
            if entry.is_dir() and (entry / "preset.json").is_file()
        )
    )


def bundled_preset_dir(arch: str) -> Path:
    """Return the bundled preset directory for ``arch`` (rejects path traversal)."""
    if not isinstance(arch, str) or not arch.strip() or "/" in arch or "\\" in arch or ".." in arch:
        raise ValueError(f"Invalid preset architecture name: {arch!r}")
    candidate = bundled_presets_root() / arch.strip()
    if not (candidate / "preset.json").is_file():
        raise FileNotFoundError(
            f"No bundled preset found for architecture {arch!r}; available: {list_bundled_presets()}"
        )
    return candidate


def _find_safetensors_in_dir(
    directory: Path,
    *,
    filename: str | None = None,
    subfolder: str | None = None,
    file_hints: Sequence[str] = (),
    exclude_file_hints: Sequence[str] = (),
) -> Path:
    search_root = directory / subfolder if subfolder else directory
    if filename:
        target = search_root / filename
        if target.is_file():
            return target.resolve()
        raise FileNotFoundError(f"Checkpoint file {filename!r} not found in {search_root}")

    candidates: list[Path] = []
    for sub in (search_root, search_root / "transformer"):
        if sub.is_dir():
            candidates.extend(sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors"))
    if not candidates:
        raise FileNotFoundError(f"No .safetensors files found under {search_root}")
    if file_hints:
        matched = [
            p
            for p in candidates
            if name_matches_hints(p, file_hints, exclude_patterns=exclude_file_hints)
        ]
        if matched:
            return matched[0].resolve()
    if exclude_file_hints:
        non_excluded = [p for p in candidates if not name_matches_hints(p, exclude_file_hints)]
        if len(non_excluded) == 1:
            return non_excluded[0].resolve()
    if len(candidates) == 1:
        return candidates[0].resolve()
    raise ValueError(
        f"Multiple .safetensors files found in {search_root} ({[p.name for p in candidates]}); "
        "specify filename= explicitly"
    )


def resolve_checkpoint(
    pretrained_model_name_or_path: str | os.PathLike[str],
    *,
    filename: str | None = None,
    source: str = "auto",
    revision: str | None = None,
    subfolder: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    token: str | None = None,
    file_hints: Sequence[str] = (),
    exclude_file_hints: Sequence[str] = (),
) -> Path:
    """Resolve a checkpoint from a local file/directory, HuggingFace Hub, or ModelScope."""
    raw = os.fspath(pretrained_model_name_or_path)
    expanded = Path(os.path.expanduser(raw))
    if expanded.is_file():
        return expanded.resolve()
    if expanded.is_dir():
        return _find_safetensors_in_dir(
            expanded,
            filename=filename,
            subfolder=subfolder,
            file_hints=file_hints,
            exclude_file_hints=exclude_file_hints,
        )

    src = source.strip().lower()
    if src in ("auto", "hf", "huggingface"):
        try:
            import huggingface_hub
        except ImportError as exc:
            raise ImportError(
                f"Checkpoint {raw!r} does not exist locally and huggingface_hub is not installed. "
                "Install `quantfunc[hf]` or pass a local .safetensors file path."
            ) from exc
        if filename:
            local = huggingface_hub.hf_hub_download(
                repo_id=raw,
                filename=filename,
                subfolder=subfolder,
                revision=revision,
                cache_dir=os.fspath(cache_dir) if cache_dir else None,
                token=token,
            )
            return Path(local).resolve()
        snap = Path(
            huggingface_hub.snapshot_download(
                repo_id=raw,
                revision=revision,
                cache_dir=os.fspath(cache_dir) if cache_dir else None,
                token=token,
                allow_patterns=["*.safetensors", "*.json"],
            )
        )
        return _find_safetensors_in_dir(
            snap,
            subfolder=subfolder,
            file_hints=file_hints,
            exclude_file_hints=exclude_file_hints,
        )

    if src == "modelscope":
        try:
            from modelscope.hub.file_download import model_file_download
            from modelscope.hub.snapshot_download import snapshot_download
        except ImportError as exc:
            raise ImportError(
                f"Checkpoint {raw!r} requested source='modelscope' but modelscope is not installed. "
                "Install `quantfunc[modelscope]` or pass a local .safetensors file path."
            ) from exc
        if filename:
            rel = f"{subfolder}/{filename}" if subfolder else filename
            local = model_file_download(
                model_id=raw,
                file_path=rel,
                revision=revision,
                cache_dir=os.fspath(cache_dir) if cache_dir else None,
            )
            return Path(local).resolve()
        snap = Path(
            snapshot_download(
                model_id=raw,
                revision=revision,
                cache_dir=os.fspath(cache_dir) if cache_dir else None,
            )
        )
        return _find_safetensors_in_dir(
            snap,
            subfolder=subfolder,
            file_hints=file_hints,
            exclude_file_hints=exclude_file_hints,
        )

    raise ValueError(f"Unsupported checkpoint source {source!r}; expected 'auto', 'hf', or 'modelscope'")


_TRANSFORMER_CONFIG_KEYS = frozenset(
    {
        "in_channels",
        "latents_dim",
        "latent_channels",
        "dim",
        "num_heads",
        "num_layers",
        "hidden_size",
        "attention_head_dim",
        "num_attention_heads",
        "cross_attention_dim",
    }
)


def _looks_like_transformer_config(data: Mapping[str, Any]) -> bool:
    """Return True when ``data`` carries recognizable transformer geometry keys."""
    return any(k in data for k in _TRANSFORMER_CONFIG_KEYS)


def resolve_transformer_config(
    arch: str | None = None,
    *,
    config_path: str | os.PathLike[str] | None = None,
    weights_path: str | os.PathLike[str] | None = None,
    default_config_path: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Resolve and load transformer ``config.json``, returning ``(config_dict, config_file_path)``."""
    bundled_cfg: dict[str, Any] | None = None
    bundled_path: Path | None = None
    if arch:
        try:
            cand_bundled = bundled_preset_dir(arch) / "transformer" / "config.json"
            if cand_bundled.is_file():
                with open(cand_bundled, encoding="utf-8") as fh:
                    raw_b = json.load(fh)
                if isinstance(raw_b, dict):
                    bundled_cfg = raw_b
                    bundled_path = cand_bundled
        except (FileNotFoundError, ValueError):
            pass

    if config_path is not None:
        cp = Path(os.path.expanduser(os.fspath(config_path)))
        explicit_cands = [cp / "transformer" / "config.json", cp / "config.json"] if cp.is_dir() else [cp]
        for cand in explicit_cands:
            if cand.is_file():
                with open(cand, encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, dict):
                    raise ValueError(f"Transformer config at {cand} must be a JSON object")
                return data, str(cand.resolve())

    if weights_path is not None:
        wp = Path(os.path.expanduser(os.fspath(weights_path)))
        base_dir = wp if wp.is_dir() else wp.parent
        for cand in (base_dir / "transformer" / "config.json", base_dir / "config.json"):
            if not cand.is_file():
                continue
            with open(cand, encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError(f"Transformer config at {cand} must be a JSON object")
            if not _looks_like_transformer_config(data):
                continue
            if bundled_cfg is not None:
                merged = dict(bundled_cfg)
                merged.update(data)
                # Prefer bundled file path when sibling is missing core keys the native engine expects.
                required_subset = set(bundled_cfg) & _TRANSFORMER_CONFIG_KEYS
                chosen_path = cand if required_subset.issubset(data) else (bundled_path or cand)
                return merged, str(chosen_path.resolve())
            return data, str(cand.resolve())

    if default_config_path is not None:
        cand = Path(os.path.expanduser(os.fspath(default_config_path)))
        if cand.is_file():
            with open(cand, encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError(f"Transformer config at {cand} must be a JSON object")
            return data, str(cand.resolve())

    if bundled_cfg is not None and bundled_path is not None:
        return dict(bundled_cfg), str(bundled_path.resolve())

    raise FileNotFoundError(
        f"Could not resolve transformer config.json (arch={arch!r}, config_path={config_path!r}, "
        f"weights_path={weights_path!r})"
    )


def is_sealed_quantfunc_stub(
    meta: Mapping[str, Any] | None,
    tensors: Mapping[str, Any],
) -> bool:
    """Anti-spoof detector for Layer-1 sealed checkpoints (2-key opaque slab or managed-KV packed integer).

    Rejects:
    - GPTQ/AWQ checkpoints carrying ``.qzeros`` / ``.g_idx`` tensors;
    - plaintext ``qf_key_schema`` in safetensors metadata;
    - malformed ``__qf_opaque_slab__`` descriptors;
    - unquantized dense floating-point checkpoints carrying a spoofed ``quantfunc_metadata_kv='1'``.
    """
    if not tensors:
        return False
    if any(isinstance(k, str) and k.endswith((".qzeros", ".g_idx")) for k in tensors):
        raise ValueError("unsupported GPTQ/AWQ checkpoint (.qzeros/.g_idx tensors are not supported)")
    if isinstance(meta, Mapping) and "qf_key_schema" in meta:
        raise ValueError("Invalid plaintext checkpoint metadata header")

    has_valid_meta_seal = False
    if isinstance(meta, Mapping):
        kv_flag = str(meta.get("quantfunc_metadata_kv", "")).strip()
        sealed_ver = str(meta.get("qf_sealed", "")).strip().lower()
        if kv_flag == "1":
            mid = str(meta.get("quantfunc_model_id", "")).strip()
            if not _SAFE_MODEL_ID_RE.fullmatch(mid):
                raise ValueError(f"sealed checkpoint has invalid or empty quantfunc_model_id={mid!r}")
            has_valid_meta_seal = True
        elif sealed_ver:
            if sealed_ver not in _VALID_SEALED_VERS:
                raise ValueError(f"unsupported qf_sealed version: {sealed_ver!r}")
            has_valid_meta_seal = True

    slab = tensors.get("__qf_opaque_slab__")
    if isinstance(slab, Mapping):
        slab_dt = str(slab.get("dtype", "")).upper()
        offs = slab.get("data_offsets")
        if (
            slab_dt not in ("U8", "I8")
            or not isinstance(offs, list | tuple)
            or len(offs) != 2
            or isinstance(offs[0], bool)
            or isinstance(offs[1], bool)
            or not isinstance(offs[0], int)
            or not isinstance(offs[1], int)
            or offs[0] < 0
            or offs[1] <= offs[0]
            or len(tensors) > 4
        ):
            raise ValueError("malformed __qf_opaque_slab__ stub tensor descriptor")
        return True

    if not has_valid_meta_seal:
        return False

    has_packed_lowbit = any(
        isinstance(desc, Mapping) and str(desc.get("dtype", "")).upper() in _PACKED_LOWBIT_DTYPES
        for desc in tensors.values()
    )
    if not has_packed_lowbit:
        raise ValueError(
            "unquantized/dense floating-point checkpoint with spoofed quantfunc_metadata_kv='1' rejected"
        )
    return True


def _canonical_family_token(name: str) -> str:
    """Purely syntactic model-agnostic family normalizer (strips non-alphanumeric separators)."""
    return re.sub(r"[^a-z0-9]", "", str(name or "").strip().lower())


def probe_or_verify_sealed_family_header(
    weights_path: str | os.PathLike[str],
    expected_family: str,
    *,
    lib: Any = None,
    expected_component_kind: str = "dit",
    accepted_family_aliases: Sequence[str] = (),
    validate_offsets: bool = False,
) -> dict[str, Any]:
    """Three-tier checkpoint header verification (Tier 1 #95 -> Tier 2 anti-spoof stub -> Tier 3 plaintext).

    Returns a dictionary containing:
    - ``tier``: ``1`` (#95), ``2`` (sealed stub fallback), or ``3`` (plaintext header).
    - ``is_sealed``: bool
    - ``capabilities``: parsed #95 JSON dict when Tier 1 succeeded, else ``None``.
    - ``metadata``: parsed ``__metadata__`` mapping.
    - ``tensors``: tensor descriptors mapping (excluding ``__metadata__``).
    """
    path_str = os.fspath(weights_path)
    st = os.stat(path_str)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Checkpoint path is not a regular file: {path_str!r}")
    with open(path_str, "rb") as fh:
        prefix8 = fh.read(8)
    if len(prefix8) < 8:
        raise ValueError(f"Safetensors checkpoint is truncated (<8 bytes): {path_str!r}")
    if prefix8[:4] == b"GGUF":
        raise ValueError(f"Unsupported GGUF checkpoint format: {path_str!r}")
    hdr_len = int(struct.unpack("<Q", prefix8)[0])
    data_base = 8 + hdr_len
    data_size = max(0, int(st.st_size) - data_base)

    hdr, _slices = sniff_safetensors_header_with_slices(path_str, validate_offsets=validate_offsets)
    meta = hdr.get("__metadata__")
    meta_map: Mapping[str, Any] = meta if isinstance(meta, Mapping) else {}
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    if not tensors:
        raise ValueError(f"Safetensors checkpoint contains no tensors: {path_str!r}")

    # Always run anti-spoof validation on safetensors header first
    sealed = is_sealed_quantfunc_stub(meta_map, tensors)

    # Track 3 v2.2 §4.1.1: for sealed stubs, strictly verify all tensor data_offsets fit inside
    # physical payload bounds [0, data_size] (and __qf_opaque_slab__ is non-empty) so truncated/OOB
    # stubs ALWAYS fail closed in both Tier 1 and Tier 2 without breaking legacy Tier-3 header-only tests.
    if sealed:
        for tname, tdesc in tensors.items():
            if not isinstance(tdesc, Mapping):
                raise ValueError(f"Sealed checkpoint {os.path.basename(path_str)!r} has malformed descriptor for {tname!r}")
            offs = tdesc.get("data_offsets")
            if (
                not isinstance(offs, list | tuple)
                or len(offs) != 2
                or isinstance(offs[0], bool)
                or isinstance(offs[1], bool)
                or not isinstance(offs[0], int)
                or not isinstance(offs[1], int)
            ):
                raise ValueError(
                    f"Sealed checkpoint {os.path.basename(path_str)!r} has invalid data_offsets for {tname!r}: {offs!r}"
                )
            start_off, end_off = int(offs[0]), int(offs[1])
            if start_off < 0 or end_off < start_off or end_off > data_size:
                raise ValueError(
                    f"Sealed checkpoint {os.path.basename(path_str)!r} tensor {tname!r} data_offsets "
                    f"[{start_off}, {end_off}] out of payload bounds [0, {data_size}]"
                )
            if tname == "__qf_opaque_slab__" and end_off <= start_off:
                raise ValueError(
                    f"Sealed checkpoint {os.path.basename(path_str)!r} has empty __qf_opaque_slab__"
                )

    # Reject plaintext LoRA adapter passed to a base transformer slot
    if not sealed and any(
        isinstance(k, str) and (".lora_A" in k or ".lora_B" in k or ".lora_up." in k or ".lora_down." in k)
        for k in tensors
    ):
        raise ValueError(f"LoRA adapter checkpoint cannot be loaded as a base model: {path_str!r}")

    allowed_fams = {_canonical_family_token(expected_family)} | {
        _canonical_family_token(a) for a in accepted_family_aliases if a
    }

    # Tier 1: live engine >= 0.0.30 exporting #95 qf_probe_checkpoint_capabilities_json
    if lib is not None:
        caps = probe_checkpoint_capabilities(lib, path_str, hint_arch=expected_family)
        if caps is not None:
            comp = str(caps.get("component_kind", "")).strip().lower()
            if expected_component_kind and comp != expected_component_kind:
                raise ValueError(
                    f"Checkpoint {os.path.basename(path_str)!r} has component_kind={comp!r}, "
                    f"expected {expected_component_kind!r}"
                )
            probed_fam = _canonical_family_token(str(caps.get("family", "")))
            if expected_family and (not probed_fam or probed_fam == "unknown" or probed_fam not in allowed_fams):
                raise ValueError(
                    f"Checkpoint {os.path.basename(path_str)!r} family={probed_fam!r} "
                    f"does not match expected {expected_family!r}"
                )
            return {
                "tier": 1,
                "is_sealed": bool(caps.get("is_sealed_envelope", sealed)),
                "capabilities": caps,
                "metadata": meta_map,
                "tensors": tensors,
                "data_base": data_base,
                "data_size": data_size,
            }

    # Tier 2: #95 unavailable (mock or < 0.0.30) and anti-spoof sealed stub proven
    if sealed:
        return {
            "tier": 2,
            "is_sealed": True,
            "capabilities": None,
            "metadata": meta_map,
            "tensors": tensors,
            "data_base": data_base,
            "data_size": data_size,
        }

    # Tier 3: plaintext checkpoint
    return {
        "tier": 3,
        "is_sealed": False,
        "capabilities": None,
        "metadata": meta_map,
        "tensors": tensors,
        "data_base": data_base,
        "data_size": data_size,
    }


def _load_legacy_nonzip_pth_restricted(
    f: Any,
    torch_mod: Any,
    *,
    max_unpacked_bytes: int,
) -> Any:
    """Strict zero-RCE weights-only loader for pre-1.6 non-ZIP PyTorch `.pth` files (PyTorch >= 2.16 compat).

    Enforces file-backed allocation bounds (CWE-770), requires every allocated root storage to be
    fully populated from the stream (CWE-908), and never invokes `weights_only=False`.
    """
    f.seek(0, os.SEEK_END)
    file_size = int(f.tell())
    f.seek(0)
    if file_size <= 0:
        raise ValueError("Legacy checkpoint rejected under weights_only policy: empty file")
    effective_budget = min(int(max_unpacked_bytes), file_size)

    class _ZeroGlobalUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            raise ValueError(
                f"Legacy checkpoint rejected under weights_only policy: disallowed header global {module}.{name}"
            )

    ser_mod = getattr(torch_mod, "serialization", None)
    expected_magic = getattr(ser_mod, "MAGIC_NUMBER", 0x1950A86A20F9469CFC6C)
    expected_proto = getattr(ser_mod, "PROTOCOL_VERSION", 1001)
    if expected_magic is None or expected_proto is None:
        raise ValueError("Legacy checkpoint rejected under weights_only policy: missing PyTorch serialization constants")

    magic_number = _ZeroGlobalUnpickler(f).load()
    if magic_number != expected_magic:
        raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid magic number")

    protocol_version = _ZeroGlobalUnpickler(f).load()
    if protocol_version != expected_proto:
        raise ValueError(
            f"Legacy checkpoint rejected under weights_only policy: unsupported protocol version {protocol_version!r}"
        )

    sys_info = _ZeroGlobalUnpickler(f).load()
    if not isinstance(sys_info, dict) or sys_info.get("little_endian") is not True:
        raise ValueError("Legacy checkpoint rejected under weights_only policy: unsupported sys_info endianness")

    storage_dtype_names = {
        "FloatStorage": "float32",
        "HalfStorage": "float16",
        "BFloat16Storage": "bfloat16",
        "DoubleStorage": "float64",
        "IntStorage": "int32",
        "LongStorage": "int64",
        "ShortStorage": "int16",
        "CharStorage": "int8",
        "ByteStorage": "uint8",
        "BoolStorage": "bool",
    }
    storage_dtypes: dict[str, Any] = {}
    for sname, dt_attr in storage_dtype_names.items():
        dt = getattr(torch_mod, dt_attr, None)
        if dt is not None:
            storage_dtypes[sname] = dt

    class _StorageTag:
        __slots__ = ("dtype",)

        def __init__(self, dtype: Any) -> None:
            self.dtype = dtype

        def __setstate__(self, _state: Any) -> None:
            raise ValueError("Legacy checkpoint rejected under weights_only policy: storage tag mutation forbidden")

    root_storages: dict[Any, Any] = {}
    view_storages: dict[Any, Any] = {}
    allocated_bytes = 0

    def _require_hashable_key(key: Any, label: str) -> Any:
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError(
                f"Legacy checkpoint rejected under weights_only policy: non-hashable {label}"
            ) from exc
        return key

    class _RestrictedLegacyUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "collections" and name == "OrderedDict":
                return OrderedDict
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                fn = getattr(getattr(torch_mod, "_utils", None), name, None)
                if callable(fn):
                    return fn
            if module == "torch" and name in storage_dtypes:
                return _StorageTag(storage_dtypes[name])
            raise ValueError(
                f"Legacy checkpoint rejected under weights_only policy: disallowed global {module}.{name}"
            )

        def persistent_load(self, saved_id: Any) -> Any:
            nonlocal allocated_bytes
            if not isinstance(saved_id, tuple) or len(saved_id) != 6:
                raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid persistent_load id")
            typename = saved_id[0]
            if isinstance(typename, bytes):
                typename = typename.decode("ascii", errors="strict")
            if typename != "storage":
                raise ValueError(
                    f"Legacy checkpoint rejected under weights_only policy: disallowed persistent_load type {typename!r}"
                )
            storage_tag, root_key, _location, numel, view_metadata = saved_id[1:]
            if not isinstance(storage_tag, _StorageTag) or type(numel) is not int or numel < 0:
                raise ValueError("Legacy checkpoint rejected under weights_only policy: malformed storage descriptor")
            root_key = _require_hashable_key(root_key, "root_key")
            if root_key in view_storages:
                raise ValueError("Legacy checkpoint rejected under weights_only policy: root/view key collision")
            dtype = storage_tag.dtype
            itemsize = int(dtype.itemsize)
            nbytes = numel * itemsize
            if root_key not in root_storages:
                if allocated_bytes + nbytes > effective_budget:
                    raise ValueError(
                        f"Legacy checkpoint unpacked storage ({allocated_bytes + nbytes} bytes) exceeds limit "
                        f"({effective_budget} bytes; max_unpacked_bytes={max_unpacked_bytes} bytes)"
                    )
                allocated_bytes += nbytes
                raw_st = torch_mod.UntypedStorage(nbytes)
                root_storages[root_key] = torch_mod.storage.TypedStorage(
                    wrap_storage=raw_st, dtype=dtype, _internal=True
                )
            typed_storage = root_storages[root_key]
            if typed_storage.dtype != dtype:
                raise ValueError("Legacy checkpoint rejected under weights_only policy: storage dtype mismatch")
            if view_metadata is not None:
                if not isinstance(view_metadata, tuple) or len(view_metadata) != 3:
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid view_metadata")
                view_key, off, view_size = view_metadata
                view_key = _require_hashable_key(view_key, "view_key")
                if view_key in root_storages:
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: view/root key collision")
                if type(off) is not int or type(view_size) is not int or off < 0 or view_size < 0:
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid storage view bounds")
                off_b = off * itemsize
                end_b = off_b + view_size * itemsize
                if end_b > int(typed_storage._untyped_storage.nbytes()):
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: storage view out of range")
                if view_key not in view_storages:
                    view_storages[view_key] = torch_mod.storage.TypedStorage(
                        wrap_storage=typed_storage._untyped_storage[off_b:end_b],
                        dtype=dtype,
                        _internal=True,
                    )
                return view_storages[view_key]
            return typed_storage

    result = _RestrictedLegacyUnpickler(f).load()
    storage_keys = _ZeroGlobalUnpickler(f).load()
    if not isinstance(storage_keys, list):
        raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid storage key table")
    seen_root_keys: set[Any] = set()
    hdr_size = struct.calcsize("<q")
    chunk_limit = 4 << 20
    for key in storage_keys:
        key = _require_hashable_key(key, "storage_key")
        if key in seen_root_keys:
            raise ValueError(f"Legacy checkpoint rejected under weights_only policy: duplicate storage key {key!r}")
        if key not in root_storages:
            raise ValueError(f"Legacy checkpoint rejected under weights_only policy: unknown storage key {key!r}")
        seen_root_keys.add(key)
        hdr = f.read(hdr_size)
        if len(hdr) != hdr_size:
            raise ValueError("Legacy checkpoint rejected under weights_only policy: truncated storage header")
        (n_elems,) = struct.unpack("<q", hdr)
        typed_storage = root_storages[key]
        itemsize = int(typed_storage.dtype.itemsize)
        expected_nbytes = int(typed_storage._untyped_storage.nbytes())
        if n_elems < 0 or n_elems * itemsize != expected_nbytes:
            raise ValueError("Legacy checkpoint rejected under weights_only policy: storage length mismatch")
        if expected_nbytes > 0:
            dst_untyped = typed_storage._untyped_storage
            buf = bytearray(min(expected_nbytes, chunk_limit))
            mv = memoryview(buf)
            pos = 0
            while pos < expected_nbytes:
                need = min(len(buf), expected_nbytes - pos)
                got = f.readinto(mv[:need])
                if not got:
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: truncated storage payload")
                src_chunk = torch_mod.frombuffer(buf, dtype=torch_mod.uint8, count=got).untyped_storage()
                dst_untyped[pos : pos + got].copy_(src_chunk)
                pos += got
    if seen_root_keys != set(root_storages.keys()):
        raise ValueError("Legacy checkpoint rejected under weights_only policy: unpopulated storage keys")
    return result


def load_torch_weights_only_compat(
    f: Any,
    torch_mod: Any,
    *,
    max_unpacked_bytes: int,
) -> Any:
    """Load a PyTorch checkpoint with `weights_only=True`, safely handling pre-1.6 non-ZIP `.pth` on PyTorch >= 2.16."""
    f.seek(0)
    try:
        return torch_mod.load(f, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if "not in the zipfile format" in str(exc).lower():
            return _load_legacy_nonzip_pth_restricted(
                f,
                torch_mod,
                max_unpacked_bytes=max_unpacked_bytes,
            )
        raise ValueError(f"Legacy checkpoint rejected under weights_only policy: {exc}") from exc


__all__ = [
    "PresetMetadata",
    "is_reparse_point",
    "is_sealed_quantfunc_stub",
    "probe_or_verify_sealed_family_header",
    "name_matches_hints",
    "safetensors_header_has_key_markers",
    "open_safetensors_header_with_slices",
    "read_safetensors_tensor_bytes",
    "sniff_safetensors_header",
    "sniff_safetensors_header_with_slices",
    "bundled_presets_root",
    "list_bundled_presets",
    "bundled_preset_dir",
    "resolve_checkpoint",
    "resolve_transformer_config",
    "load_torch_weights_only_compat",
]
