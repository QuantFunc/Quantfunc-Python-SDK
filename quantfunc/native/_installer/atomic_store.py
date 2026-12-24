"""L0 atomic file I/O, SHA-256 cache, non-blocking install lock, and active.json release store."""

from __future__ import annotations

import base64
import contextlib
import contextvars
import ctypes
import errno
import hashlib
import hmac
import http.client
import ipaddress
import json
import mmap
import os
import platform
import re
import secrets
import shutil
import socket
import ssl
import stat
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..capi import QF_SDK_EXPECTED_ENGINE_VERSION
from ..errors import EngineNotInstallable, console_safe

from . import binary_inspect as _b
from . import manifest as _m


def _atomic_open_flags() -> int:
    return (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )


def _atomic_rw_open_flags() -> int:
    return (
        os.O_RDWR
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )


def _harden_posix_mode(path: str, mode: int = 0o755) -> None:
    """Set POSIX mode on a non-symlink file/dir without an islink->chmod TOCTOU window."""
    if os.name != "posix" or not hasattr(os, "fchmod"):
        return
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fchmod(fd, mode)
    except OSError:
        pass
    finally:
        os.close(fd)


def _refuse_symlink_dir(path: str, label: str) -> None:
    if os.path.islink(path):
        raise RuntimeError(f"quantfunc: refusing symlinked {label} directory: {path}")


def _assert_contained(parent_dir: str, target_path: str) -> None:
    if os.path.islink(target_path):
        raise RuntimeError(f"quantfunc: refusing symlinked engine target: {target_path}")
    real_parent = os.path.realpath(parent_dir)
    abs_target = os.path.abspath(target_path)
    real_target_dir = os.path.realpath(os.path.dirname(abs_target))
    real_target = os.path.join(real_target_dir, os.path.basename(abs_target))
    try:
        common = os.path.commonpath([real_parent, real_target])
    except ValueError as exc:
        raise RuntimeError(f"quantfunc: engine target escapes directory {parent_dir}: {target_path}") from exc
    if common != real_parent or real_target == real_parent:
        raise RuntimeError(f"quantfunc: engine target escapes directory {parent_dir}: {target_path}")


def _make_part_path(directory: str, name: str) -> str:
    sname = str(name)
    if not sname or "/" in sname or "\\" in sname or ".." in sname or "\x00" in sname:
        raise RuntimeError(f"quantfunc: refusing unsafe engine part name: {name!r}")
    part_path = os.path.join(directory, f".{sname}.part-{os.getpid()}-{secrets.token_hex(8)}")
    _assert_contained(directory, part_path)
    return part_path


def _engine_write_file(path: str, data: bytes, *, posix_mode: int = 0o644) -> None:
    """Cross-platform atomic write using O_CREAT|O_EXCL + random suffix + fsync + os.replace."""
    parent = os.path.dirname(os.path.abspath(path))
    tmp = _make_part_path(parent, os.path.basename(path))
    fd = os.open(tmp, _atomic_open_flags(), 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
            if os.name == "posix" and hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), posix_mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


_FILE_ATTRIBUTE_REPARSE_POINT: int = 0x0400


_SHA256_CACHE_MAX_ENTRIES: int = 64
_SHA256_CACHE_MIN_BYTES: int = 65536
_SHA256_CACHE_MIN_AGE_NS: int = 50_000_000  # 50 ms guard > Linux 4ms & Windows 15.6ms coarse FS ticks


_SHA256_CACHE: OrderedDict[tuple[str, int, int, int, int, int], str] = OrderedDict()


_SHA256_CACHE_LOCK = threading.Lock()


def _is_reparse_point(st_res: os.stat_result) -> bool:
    """Return True when ``st_res`` carries the Windows reparse-point attribute."""
    return bool(getattr(st_res, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _stat4(st: os.stat_result) -> tuple[int, int, int, int]:
    """Return ``(st_dev, st_ino, st_size, st_mtime_ns)`` cache identity tuple."""
    return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))


def _sha256_stat_key(st: os.stat_result) -> tuple[int, int, int, int, int]:
    """Return ``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`` for cryptographic SHA-256 caching."""
    return (*_stat4(st), int(st.st_ctime_ns))


def _canon_cache_path(path: str | os.PathLike[str]) -> str:
    """Normalize a cache lookup path with ``normcase(realpath)`` and ``abspath`` fallback."""
    raw = os.fspath(path)
    try:
        return os.path.normcase(os.path.realpath(raw))
    except OSError:
        return os.path.normcase(os.path.abspath(raw))


def _open_regular_ro_nonblock(
    path: str | os.PathLike[str],
    *,
    nofollow: bool = False,
) -> tuple[Any, os.stat_result]:
    """Open a regular file read-only without blocking on FIFOs."""
    raw = os.fspath(path)
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if nofollow:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(raw, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", raw)
        return os.fdopen(fd, "rb"), fst
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def clear_sha256_cache() -> None:
    """Clear the process-local stat-keyed engine binary SHA-256 cache."""
    with _SHA256_CACHE_LOCK:
        _SHA256_CACHE.clear()


def _sha256_of(path: str) -> str:
    st_pre = os.lstat(path)
    if stat.S_ISLNK(st_pre.st_mode) or _is_reparse_point(st_pre):
        raise OSError(errno.ELOOP, "symlink refused", path)
    if not stat.S_ISREG(st_pre.st_mode):
        raise OSError(errno.EINVAL, "not a regular file", path)
    canon_path = _canon_cache_path(path)
    pre_s5 = _sha256_stat_key(st_pre)
    now_ns = time.time_ns()
    cache_eligible_pre = (
        st_pre.st_ino != 0
        and st_pre.st_size >= _SHA256_CACHE_MIN_BYTES
        and (now_ns - max(int(st_pre.st_mtime_ns), int(st_pre.st_ctime_ns))) >= _SHA256_CACHE_MIN_AGE_NS
    )
    if cache_eligible_pre:
        pre_key = (canon_path, *pre_s5)
        with _SHA256_CACHE_LOCK:
            cached = _SHA256_CACHE.get(pre_key)
            if cached is not None:
                _SHA256_CACHE.move_to_end(pre_key)
                return cached
    fh, fst_pre = _open_regular_ro_nonblock(path, nofollow=True)
    with fh:
        h = hashlib.sha256()
        total_read = 0
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            total_read += len(chunk)
            h.update(chunk)
        fst_post = os.fstat(fh.fileno())
    digest = h.hexdigest()
    fst_pre_s5 = _sha256_stat_key(fst_pre)
    if (
        fst_pre.st_ino != 0
        and fst_pre.st_size >= _SHA256_CACHE_MIN_BYTES
        and (time.time_ns() - max(int(fst_pre.st_mtime_ns), int(fst_pre.st_ctime_ns))) >= _SHA256_CACHE_MIN_AGE_NS
        and pre_s5 == fst_pre_s5 == _sha256_stat_key(fst_post)
        and total_read == fst_pre.st_size
    ):
        store_key = (canon_path, *fst_pre_s5)
        with _SHA256_CACHE_LOCK:
            _SHA256_CACHE[store_key] = digest
            _SHA256_CACHE.move_to_end(store_key)
            while len(_SHA256_CACHE) > _SHA256_CACHE_MAX_ENTRIES:
                _SHA256_CACHE.popitem(last=False)
    return digest


ACTIVE_REL_DIR_RE = re.compile(
    r"^releases/[0-9]+\.[0-9]+\.[0-9]+(?:\+[A-Za-z0-9._-]+)?-[a-z][a-z0-9_]{0,31}-cu(?:12|13)-[0-9a-f]{12}$"
)
INSTALL_GC_GRACE_SEC = 600
_OS_REPLACE_RETRY_DELAYS_S: tuple[float, ...] = (0.01, 0.02, 0.04, 0.08, 0.16)
_ACTIVE_POINTER_FILENAME = "active.json"
_INSTALL_STORE_LOCKFILE = ".install.lock"


def _atomic_replace_with_retry(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    retry_delays: tuple[float, ...] = _OS_REPLACE_RETRY_DELAYS_S,
) -> None:
    """Atomically replace *dst* with *src*, retrying Windows PermissionError with 5-step backoff."""
    src_s = os.fspath(src)
    dst_s = os.fspath(dst)
    last_exc: PermissionError | None = None
    for attempt in range(len(retry_delays) + 1):
        try:
            os.replace(src_s, dst_s)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt >= len(retry_delays):
                break
            time.sleep(retry_delays[attempt])
    assert last_exc is not None
    raise last_exc


@contextlib.contextmanager
def _install_lock(path: str, *, nonblocking: bool = False):
    """Acquire inter-process install lock.

    When ``nonblocking=True`` (used by startup GC), performs a single non-blocking lock
    probe (``LOCK_EX | LOCK_NB`` on POSIX, single ``LK_NBLCK`` on Windows) and yields
    ``False`` immediately (< 1 ms) if contended.
    """
    with open(path, "a+b") as fh:
        if os.name == "nt" or _m._BIN_SUBDIR == "windows":
            import errno as _errno
            import msvcrt

            fh.seek(0)
            if nonblocking:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    yield False
                    return
                try:
                    yield True
                finally:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                return

            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != _errno.EACCES:
                        raise
                    time.sleep(0.2)
            try:
                yield True
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            if nonblocking:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (BlockingIOError, OSError):
                    yield False
                    return
                try:
                    yield True
                finally:
                    try:
                        fcntl.flock(fh, fcntl.LOCK_UN)
                    except OSError:
                        pass
                return

            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield True
            finally:
                try:
                    fcntl.flock(fh, fcntl.LOCK_UN)
                except OSError:
                    pass


def validate_active_pointer_doc(
    bin_dir: str | os.PathLike[str],
    doc: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Validate an ``active.json`` document with strict CWE-22 / CWE-427 containment."""
    if not isinstance(doc, Mapping):
        raise ValueError("active.json must contain a JSON object")
    rel_dir = doc.get("rel_dir")
    if not isinstance(rel_dir, str) or not ACTIVE_REL_DIR_RE.fullmatch(rel_dir):
        raise ValueError(f"active.json rel_dir rejected by containment policy: {rel_dir!r}")
    pair_id = doc.get("pair_id")
    if not isinstance(pair_id, str) or not _b._ENGINE_PAIR_ID_RE.fullmatch(pair_id):
        raise ValueError(f"active.json pair_id missing or invalid: {pair_id!r}")

    bin_path = Path(os.fspath(bin_dir))
    releases_root = bin_path / "releases"
    if releases_root.is_symlink():
        raise ValueError("active.json releases directory must not be a symlink")
    if not releases_root.is_dir():
        raise ValueError(f"active.json releases root missing: {releases_root}")
    releases_resolved = releases_root.resolve(strict=True)

    target_dir = bin_path / rel_dir
    if target_dir.is_symlink():
        raise ValueError(f"active.json target directory must not be a symlink: {rel_dir!r}")
    try:
        target_resolved = target_dir.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"active.json target directory missing: {rel_dir!r}") from exc
    if not target_resolved.is_dir():
        raise ValueError(f"active.json target is not a directory: {rel_dir!r}")
    if not target_resolved.is_relative_to(releases_resolved):
        raise ValueError(f"active.json target escapes releases root: {rel_dir!r}")
    return target_resolved, dict(doc)


def resolve_active_release_dir(
    bin_dir: str | os.PathLike[str],
    *,
    host_names: tuple[str, ...] | None = None,
) -> tuple[str, str] | None:
    """Resolve ``bin/<platform>/active.json`` if present, failing closed on any CWE-22 violation.

    Returns ``(resolved_host_binary_path, rel_dir)`` if ``active.json`` exists and passes all
    containment + ``pair_id`` checks, or ``None`` if ``active.json`` does not exist.
    """
    bin_path = Path(os.fspath(bin_dir))
    active_path = bin_path / _ACTIVE_POINTER_FILENAME
    try:
        st = os.lstat(active_path)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st):
        raise ValueError("active.json must not be a symlink or reparse point")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("active.json must be a regular file")
    try:
        doc = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid active.json: {exc}") from exc

    target_resolved, clean_doc = validate_active_pointer_doc(bin_path, doc)
    cand_names = host_names or ("quantfunc.dll", "quantfunc-12.dll", "libquantfunc.so", "libquantfunc-12.so")
    host_path: Path | None = None
    for name in cand_names:
        cand = target_resolved / name
        if cand.is_symlink():
            raise ValueError(f"active.json host binary must not be a symlink: {cand}")
        if cand.is_file():
            host_path = cand.resolve(strict=True)
            break
    if host_path is None:
        raise ValueError(f"active.json release directory missing host library: {target_resolved}")
    if not host_path.is_relative_to(target_resolved):
        raise ValueError(f"active.json host library escapes release directory: {host_path}")

    expected_pid = clean_doc["pair_id"]
    actual_pid = _b.pe_pair_id(host_path) if _b._is_pe(str(host_path)) else _b.elf_pair_id(host_path)
    if actual_pid != expected_pid:
        raise ValueError(
            f"active.json pair_id mismatch for {host_path.name}: "
            f"expected {expected_pid!r}, got {actual_pid!r}"
        )
    return str(host_path), str(clean_doc["rel_dir"])


def write_active_release_pointer(
    bin_dir: str | os.PathLike[str],
    *,
    rel_dir: str,
    version: str,
    gpu_set: str,
    cuda_major: int,
    pair_id: str,
) -> Path:
    """Atomically write ``bin/<platform>/active.json`` with 5-attempt Windows backoff."""
    doc = {
        "rel_dir": str(rel_dir),
        "version": str(version),
        "gpu_set": str(gpu_set),
        "cuda_major": int(cuda_major),
        "pair_id": str(pair_id),
    }
    validate_active_pointer_doc(bin_dir, doc)
    bin_path = Path(os.fspath(bin_dir))
    active_path = bin_path / _ACTIVE_POINTER_FILENAME
    tmp_path = bin_path / f".active.json.tmp-{os.getpid()}-{secrets.token_hex(6)}"
    payload = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        fd = os.open(str(tmp_path), _atomic_open_flags(), 0o600)
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        _harden_posix_mode(str(tmp_path), 0o644)
        _atomic_replace_with_retry(tmp_path, active_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return active_path


def commit_staging_release(
    bin_dir: str | os.PathLike[str],
    staging_dir: str | os.PathLike[str],
    *,
    version: str,
    gpu_set: str,
    cuda_major: int,
    pair_id: str,
) -> tuple[Path, str]:
    """Atomically promote a ``.staging-<pid>-<nonce>`` directory to ``releases/<ver>-<gpu_set>-cu<maj>-<pid[:12]>``."""
    if not _b._ENGINE_PAIR_ID_RE.fullmatch(pair_id):
        raise ValueError(f"invalid pair_id: {pair_id!r}")
    rel_dir = f"releases/{version}-{gpu_set}-cu{int(cuda_major)}-{pair_id[:12]}"
    if not ACTIVE_REL_DIR_RE.fullmatch(rel_dir):
        raise ValueError(f"computed rel_dir invalid: {rel_dir!r}")
    bin_path = Path(os.fspath(bin_dir))
    releases_root = bin_path / "releases"
    releases_root.mkdir(parents=True, exist_ok=True)
    target_dir = bin_path / rel_dir
    if not target_dir.exists():
        _atomic_replace_with_retry(staging_dir, target_dir)
    else:
        shutil.rmtree(staging_dir, ignore_errors=True)
    write_active_release_pointer(
        bin_path,
        rel_dir=rel_dir,
        version=version,
        gpu_set=gpu_set,
        cuda_major=cuda_major,
        pair_id=pair_id,
    )
    return target_dir, rel_dir


def gc_stale_releases(
    bin_dir: str | os.PathLike[str],
    *,
    grace_sec: float = INSTALL_GC_GRACE_SEC,
    now: float | None = None,
) -> list[str]:
    """Non-blocking startup GC for unreferenced release directories older than *grace_sec* (default 10 min)."""
    bin_path = Path(os.fspath(bin_dir))
    releases_root = bin_path / "releases"
    if not releases_root.is_dir() or releases_root.is_symlink():
        return []
    lock_path = str(bin_path / _INSTALL_STORE_LOCKFILE)
    removed: list[str] = []
    with _install_lock(lock_path, nonblocking=True) as acquired:
        if not acquired:
            return []
        active_rel: str | None = None
        active_file = bin_path / _ACTIVE_POINTER_FILENAME
        if active_file.is_file() and not active_file.is_symlink():
            try:
                doc = json.loads(active_file.read_text(encoding="utf-8"))
                if isinstance(doc, Mapping) and isinstance(doc.get("rel_dir"), str):
                    active_rel = doc["rel_dir"]
            except (OSError, ValueError):
                return []
        ts_now = time.time() if now is None else float(now)
        for entry in sorted(releases_root.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            rel = f"releases/{entry.name}"
            if rel == active_rel:
                continue
            try:
                age = ts_now - entry.stat().st_mtime
            except OSError:
                continue
            if age < float(grace_sec):
                continue
            shutil.rmtree(entry, ignore_errors=True)
            if not entry.exists():
                removed.append(rel)
    return removed

