"""Model-agnostic preset metadata loader, safetensors header sniffer, and checkpoint resolver.

100% model-agnostic: discovers bundled presets dynamically from ``quantfunc/presets/*/preset.json``
without hardcoding any architecture names.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import stat
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

_MAX_ST_HEADER_BYTES = 512 * 1024 * 1024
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

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> PresetMetadata:
        with open(os.fspath(path), encoding="utf-8") as fh:
            raw = json.load(fh)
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
            ref_patch_size=int(rps_raw),
            min_engine_version=min_engine_version,
        )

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


def _open_regular_safetensors(p: str) -> tuple[Any, int]:
    """Safely open a regular ``.safetensors`` file without blocking on FIFOs and return ``(fh, size)``."""
    st = os.stat(p)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Safetensors path is not a regular file: {p!r}")

    open_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(p, open_flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"Safetensors path is not a regular file: {p!r}")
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


def sniff_safetensors_header_with_slices(
    path: str | os.PathLike[str],
    slice_predicate: Callable[[str], bool] | None = None,
    *,
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
    max_slice_bytes: int = 64 * 1024,
    validate_offsets: bool = True,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Read a ``.safetensors`` JSON header and selected small ``U8`` slices from one open FD."""
    p = os.fspath(path)
    fh, file_size = _open_regular_safetensors(p)
    with fh:
        raw_hdr, data_base, data_size = _read_header_from_fh(
            fh, file_size, p, max_header_bytes=max_header_bytes
        )
        try:
            parsed = json.loads(raw_hdr.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise ValueError(f"Malformed safetensors header JSON in {p!r}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Safetensors header in {p!r} is not a JSON object")
        if validate_offsets:
            _validate_safetensors_offsets(parsed, data_size, p)

        slices: dict[str, bytes] = {}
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
                fh.seek(data_base + start)
                buf = fh.read(length)
                if len(buf) != length:
                    raise ValueError(f"Truncated slice payload for {key!r} in {p!r}")
                slices[key] = buf
    return parsed, slices


def sniff_safetensors_header(
    path: str | os.PathLike[str],
    *,
    max_header_bytes: int = _MAX_ST_HEADER_BYTES,
    validate_offsets: bool = False,
) -> dict[str, Any]:
    """Read only the JSON header of a ``.safetensors`` file without touching tensor bytes."""
    parsed, _ = sniff_safetensors_header_with_slices(
        path,
        None,
        max_header_bytes=max_header_bytes,
        validate_offsets=validate_offsets,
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


__all__ = [
    "PresetMetadata",
    "is_reparse_point",
    "name_matches_hints",
    "safetensors_header_has_key_markers",
    "sniff_safetensors_header",
    "sniff_safetensors_header_with_slices",
    "bundled_presets_root",
    "list_bundled_presets",
    "bundled_preset_dir",
    "resolve_checkpoint",
    "resolve_transformer_config",
]
