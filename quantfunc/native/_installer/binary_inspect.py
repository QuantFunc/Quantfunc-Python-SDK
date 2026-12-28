"""L0 ELF/PE binary inspection, seek-based pe_pair_id, kernel discovery, and Authenticode."""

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

from . import manifest as _m


_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800


_ENGINE_KERNEL_RE = re.compile(r"libquantfunc_kernels(?:-12)?\.so")


_WIN_KERNEL_DLL_RE = re.compile(
    r"^(?:lib)?quantfunc_kernels(?:_cuda_sm\d+)?(?:-12)?\.dll$",
    re.IGNORECASE,
)
_ENGINE_KERNEL_WIN_RE = _WIN_KERNEL_DLL_RE
_SM_SUBDIR_RE = re.compile(r"^sm\d+$", re.IGNORECASE)


_ENGINE_PAIR_ID_RE = re.compile(r"[0-9a-f]{32}")


_SHT_DYNAMIC = 6


_DT_NULL = 0


_DT_NEEDED = 1


_HOST_FORBIDDEN_CUDA_RE = re.compile(r"lib(?:cudart|cublas|cublasLt)\.so\.\d+")


_HOST_FORBIDDEN_CUDA_PE_RE = re.compile(r"(?:cudart|cublas(?:lt)?)64_\d+\.dll", re.IGNORECASE)
_CUDA_TOOLKIT_REDIST_WIN_RE = re.compile(
    r"^(?:cudart|cublas|cublaslt)64_(\d+)\.dll$",
    re.IGNORECASE,
)
_CUDA_LIB_REDIST_WIN_RE = re.compile(
    r"^(?:(?:cudnn(?:_(?:adv|cnn|engines_precompiled|engines_runtime_compiled|graph|heuristic|ops)(?:_infer|_train)?)?|"
    r"cusolver|cusparse|curand|cufft)64_\d+|(?:nvrtc(?:_builtins)?64|nvjitlink)_\d+_\d+)\.dll$",
    re.IGNORECASE,
)


def _cstr(data: bytes | mmap.mmap, off: int) -> str:
    z = data.find(b"\x00", off)
    if z < 0:
        raise ValueError("unterminated string table entry")
    return data[off:z].decode("latin-1")


def _mmap_read(path: str, read_fn):
    try:
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return read_fn(data)
    except Exception:  # noqa: BLE001
        return None


def _elf_sections(data: bytes | mmap.mmap):
    if data[:4] != b"\x7fELF":
        return []
    is64 = data[4] == 2
    end = "<" if data[5] == 1 else ">"
    if is64:
        shoff = struct.unpack_from(end + "Q", data, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x3A)
    else:
        shoff = struct.unpack_from(end + "I", data, 0x20)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x2E)
    raw = []
    for i in range(shnum):
        b = shoff + i * shentsize
        if is64:
            raw.append(
                struct.unpack_from(end + "II", data, b)
                + struct.unpack_from(end + "QQ", data, b + 0x18)
                + struct.unpack_from(end + "I", data, b + 0x28)
            )
        else:
            raw.append(
                struct.unpack_from(end + "II", data, b)
                + struct.unpack_from(end + "III", data, b + 0x10)
            )
    names = raw[shstrndx][2] if shstrndx < len(raw) else None
    return [("" if names is None else _cstr(data, names + n), t, o, s, lnk) for (n, t, o, s, lnk) in raw]


def elf_needed(path: str | os.PathLike[str]) -> list[str]:
    """Return ``DT_NEEDED`` sonames of an ELF binary (pure stdlib; ``[]`` on parse error)."""

    def read(data):
        secs = _elf_sections(data)
        dyn = next(((o, s, lnk) for (_, t, o, s, lnk) in secs if t == _SHT_DYNAMIC), None)
        if not dyn or dyn[2] >= len(secs):
            return []
        dyn_off, dyn_sz, dyn_link = dyn
        dynstr_off = secs[dyn_link][2]
        is64 = data[4] == 2
        end = "<" if data[5] == 1 else ">"
        needed = []
        for off in range(dyn_off, dyn_off + dyn_sz, 16 if is64 else 8):
            tag, val = struct.unpack_from(end + ("qQ" if is64 else "iI"), data, off)
            if tag == _DT_NULL:
                break
            if tag == _DT_NEEDED:
                needed.append(_cstr(data, dynstr_off + val))
        return needed

    return _mmap_read(os.fspath(path), read) or []


def elf_pair_id(path: str | os.PathLike[str]) -> str | None:
    """Read the build pairing tag from an ELF binary, or ``None``."""

    def read(data):
        sec = next(((o, s) for (n, _, o, s, _) in _elf_sections(data) if n == ".qf_pair_id"), None)
        pid = data[sec[0] : sec[0] + sec[1]].split(b"\x00")[0].decode("ascii") if sec else ""
        return pid if _ENGINE_PAIR_ID_RE.fullmatch(pid) else None

    return _mmap_read(os.fspath(path), read)


def pe_pair_id(path: str | os.PathLike[str]) -> str | None:
    """Read the build pairing tag from a Windows PE ``.qfpid`` section via bounded seek() I/O (< 65 KiB)."""
    try:
        with open(os.fspath(path), "rb") as fh:
            hdr = fh.read(65024)
            if len(hdr) < 64 or hdr[:2] != b"MZ":
                return None
            pe_off = struct.unpack_from("<I", hdr, 0x3C)[0]
            if pe_off + 24 > len(hdr) or hdr[pe_off : pe_off + 4] != b"PE\0\0":
                return None
            nsec = struct.unpack_from("<H", hdr, pe_off + 6)[0]
            opt_size = struct.unpack_from("<H", hdr, pe_off + 20)[0]
            sec_table = pe_off + 24 + opt_size
            if sec_table + 40 * nsec > len(hdr):
                return None
            for i in range(nsec):
                sh = sec_table + 40 * i
                raw_name = hdr[sh : sh + 8].rstrip(b"\x00")
                if raw_name != b".qfpid":
                    continue
                vsize, _va, raw_sz, raw_ptr = struct.unpack_from("<IIII", hdr, sh + 8)
                span = min(vsize, raw_sz) if (vsize and raw_sz) else (raw_sz or vsize)
                if raw_ptr <= 0 or span <= 0 or span > 256:
                    return None
                fh.seek(raw_ptr)
                payload = fh.read(min(span, 64))
                pid = payload.split(b"\x00", 1)[0].decode("ascii", errors="strict")
                return pid if _ENGINE_PAIR_ID_RE.fullmatch(pid) else None
            return None
    except (OSError, struct.error, UnicodeDecodeError):
        return None


def _read_cstr_from_fh(fh, file_off: int, max_bytes: int = 260) -> str:
    fh.seek(file_off)
    buf = fh.read(max_bytes)
    z = buf.find(b"\x00")
    if z < 0:
        raise ValueError("unterminated string table entry")
    return buf[:z].decode("latin-1")


def pe_imports(path: str | os.PathLike[str]) -> list[str]:
    """Return lowercased DLL names imported by a Windows PE image via bounded seek() I/O."""
    try:
        with open(os.fspath(path), "rb") as fh:
            hdr = fh.read(65536)
            if len(hdr) < 64 or hdr[:2] != b"MZ":
                return []
            pe = struct.unpack_from("<I", hdr, 0x3C)[0]
            if pe + 24 > len(hdr) or hdr[pe : pe + 4] != b"PE\0\0":
                return []
            nsec = struct.unpack_from("<H", hdr, pe + 6)[0]
            opt_size = struct.unpack_from("<H", hdr, pe + 20)[0]
            opt = pe + 24
            if opt + opt_size + 40 * nsec > len(hdr):
                return []
            magic = struct.unpack_from("<H", hdr, opt)[0]
            dirs = opt + (112 if magic == 0x20B else 96)
            if dirs + 8 * 14 > len(hdr):
                return []
            secs = [struct.unpack_from("<IIII", hdr, opt + opt_size + 40 * i + 8) for i in range(nsec)]

            def at(rva: int) -> int:
                for vsize, va, raw, ptr in secs:
                    if va <= rva < va + max(vsize, raw):
                        return ptr + rva - va
                raise ValueError(f"RVA 0x{rva:x} not mapped in PE sections")

            names: list[str] = []
            for index, size, name_at in ((1, 20, 12), (13, 32, 4)):
                rva = struct.unpack_from("<I", hdr, dirs + 8 * index)[0]
                if not rva:
                    continue
                off = at(rva)
                for _ in range(4096):
                    fh.seek(off)
                    desc = fh.read(size)
                    if len(desc) < size:
                        break
                    name_rva = struct.unpack_from("<I", desc, name_at)[0]
                    if not name_rva:
                        break
                    names.append(_read_cstr_from_fh(fh, at(name_rva)).lower())
                    off += size
            return names
    except (OSError, struct.error, ValueError, UnicodeDecodeError):
        return []


_FILE_ATTRIBUTE_REPARSE_POINT: int = 0x0400


def _is_link_or_reparse(path: str | os.PathLike[str]) -> bool:
    """Return True if *path* is a POSIX/Windows symlink or Windows NTFS reparse point / junction."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return bool(
        stat.S_ISLNK(st.st_mode)
        or (getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)
    )


def _discover_windows_kernel_dlls(
    search_root: str | os.PathLike[str],
    *,
    host_dll: str | os.PathLike[str] | None = None,
    expected_cuda_major: int | None = None,
) -> list[str]:
    """Discover sibling Windows kernel plugin DLLs (root + ``sm*/``) matching ``_WIN_KERNEL_DLL_RE``.

    Verifies symmetric ``pe_pair_id`` equality against *host_dll* (when *host_dll* is given)
    and CUDA major match (when *expected_cuda_major* is given), rejecting symlinks and
    Windows NTFS reparse points / directory junctions.
    """
    root_str = os.fspath(search_root)
    if not os.path.isdir(root_str):
        return []
    candidates: list[str] = []
    try:
        top_entries = sorted(os.listdir(root_str))
    except OSError:
        return []
    for name in top_entries:
        full = os.path.join(root_str, name)
        if _WIN_KERNEL_DLL_RE.fullmatch(name) and os.path.isfile(full) and not _is_link_or_reparse(full):
            candidates.append(full)
        elif _SM_SUBDIR_RE.fullmatch(name) and os.path.isdir(full) and not _is_link_or_reparse(full):
            try:
                sub_entries = sorted(os.listdir(full))
            except OSError:
                continue
            for sub_name in sub_entries:
                sub_full = os.path.join(full, sub_name)
                if _WIN_KERNEL_DLL_RE.fullmatch(sub_name) and os.path.isfile(sub_full) and not _is_link_or_reparse(sub_full):
                    candidates.append(sub_full)

    host_pid = pe_pair_id(host_dll) if host_dll is not None else None
    verified: list[str] = []
    for kdll in candidates:
        if host_dll is not None:
            kpid = pe_pair_id(kdll)
            if (host_pid is not None or kpid is not None) and kpid != host_pid:
                raise RuntimeError(
                    f"Windows kernel plugin {os.path.basename(kdll)} pair_id={kpid!r} "
                    f"does not match host pair_id={host_pid!r}"
                )
        if expected_cuda_major is not None:
            kmaj = _so_cuda_major(kdll)
            if kmaj is not None and kmaj != int(expected_cuda_major):
                raise RuntimeError(
                    f"Windows kernel plugin {os.path.basename(kdll)} CUDA major {kmaj} "
                    f"does not match expected CUDA {expected_cuda_major}"
                )
        verified.append(kdll)
    return verified


def _is_elf(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"\x7fELF"
    except OSError:
        return False


def _is_pe(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(2) == b"MZ"
    except OSError:
        return False


def _host_forbidden_cuda(so_path: str) -> list[str]:
    return [n for n in elf_needed(so_path) if _HOST_FORBIDDEN_CUDA_RE.fullmatch(n)]


def _host_forbidden_cuda_pe(dll_path: str) -> list[str]:
    return [n for n in pe_imports(dll_path) if _HOST_FORBIDDEN_CUDA_PE_RE.fullmatch(n)]


def _kernel_regex(is_pe: bool | None = None):
    use_win = (_m._BIN_SUBDIR == "windows") if is_pe is None else bool(is_pe)
    return _ENGINE_KERNEL_WIN_RE if use_win else _ENGINE_KERNEL_RE


def _kernel_filename(major: int = 13, is_pe: bool | None = None) -> str:
    use_win = (_m._BIN_SUBDIR == "windows") if is_pe is None else bool(is_pe)
    suffix = "-12" if major == 12 else ""
    ext = "dll" if use_win else "so"
    return f"libquantfunc_kernels{suffix}.{ext}"


def _host_cuda_major(so_path: str, is_pe: bool | None = None) -> int:
    use_win = _is_pe(so_path) if is_pe is None else bool(is_pe)
    stem = os.path.splitext(os.path.basename(so_path))[0]
    return 12 if (stem.lower() if use_win else stem).endswith("-12") else 13


def _so_cuda_major(bin_path: str) -> int | None:
    """Return CUDA major dynamically linked by an ELF kernel plugin or Windows PE DLL, or None."""
    elf_libs = elf_needed(bin_path)
    if elf_libs:
        pat = re.compile(r"lib(?:cudart|cublas|cublasLt)\.so\.(\d+)")
        majors = {int(m.group(1)) for m in (pat.fullmatch(n) for n in elf_libs) if m}
        if majors:
            return majors.pop() if len(majors) == 1 else None
    imports = pe_imports(bin_path)
    if imports:
        pat = re.compile(r"(?:cudart|cublas(?:lt)?)64_(\d+)\.dll")
        majors = {int(m.group(1)) for m in (pat.fullmatch(n) for n in imports) if m}
        if majors:
            return majors.pop() if len(majors) == 1 else None
    return None


def _check_posix_safe_entry(path: str, *, expect_dir: bool, label: str) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise RuntimeError(f"quantfunc: cannot stat {label} ({path}): {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"quantfunc: refusing symlinked {label}: {path}")
    if expect_dir and not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"quantfunc: {label} is not a directory: {path}")
    if not expect_dir and not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"quantfunc: {label} is not a regular file: {path}")
    if (st.st_mode & 0o022) != 0:
        raise RuntimeError(
            f"quantfunc: refusing group/world-writable {label} ({path}, mode={oct(stat.S_IMODE(st.st_mode))})"
        )
    allowed_uids = {0}
    if hasattr(os, "geteuid"):
        allowed_uids.add(os.geteuid())
    if st.st_uid not in allowed_uids:
        raise RuntimeError(
            f"quantfunc: refusing {label} ({path}) owned by untrusted uid={st.st_uid}"
        )


def validate_plugin_dir(path: str | os.PathLike[str]) -> str:
    """Cross-platform safety check for ``QF_KERNEL_PLUGIN_DIR`` before loading the native library.

    - POSIX: verifies directory and every ``.so`` file via ``os.lstat`` (no symlinks,
      no group/world write bits ``0o022``, owner is ``euid`` or ``root``).
    - Windows: refuses symlinked directory and ``.dll`` files, rejects non-kernel host DLLs
      importing CUDA, and verifies kernel plugin DLLs are valid PE images with safe CUDA imports.
    """
    dir_path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    if os.name == "posix":
        _check_posix_safe_entry(dir_path, expect_dir=True, label="QF_KERNEL_PLUGIN_DIR")
        for entry in sorted(os.listdir(dir_path)):
            if entry.endswith(".so") or ".so." in entry:
                _check_posix_safe_entry(
                    os.path.join(dir_path, entry),
                    expect_dir=False,
                    label=f"kernel plugin file {entry}",
                )
        return dir_path

    # Windows / non-POSIX validation
    if _is_link_or_reparse(dir_path):
        raise RuntimeError(f"quantfunc: refusing symlinked or reparse-point QF_KERNEL_PLUGIN_DIR: {dir_path}")
    if not os.path.isdir(dir_path):
        raise RuntimeError(f"quantfunc: QF_KERNEL_PLUGIN_DIR is not a directory: {dir_path}")
    torch_major = _m._torch_cuda_major()
    allow_unverified = _m._allow_unverified_toolchain()
    for entry in sorted(os.listdir(dir_path)):
        entry_path = os.path.join(dir_path, entry)
        if _SM_SUBDIR_RE.fullmatch(entry) and _is_link_or_reparse(entry_path):
            raise RuntimeError(f"quantfunc: refusing symlinked or reparse-point plugin subdir: {entry_path}")
        if not entry.lower().endswith(".dll"):
            continue
        if _is_link_or_reparse(entry_path):
            raise RuntimeError(f"quantfunc: refusing symlinked or reparse-point plugin DLL: {entry_path}")
        if not os.path.isfile(entry_path):
            continue
        if _ENGINE_KERNEL_WIN_RE.fullmatch(entry):
            if not _is_pe(entry_path):
                raise RuntimeError(f"quantfunc: kernel plugin DLL is not a valid PE binary: {entry_path}")
            if not allow_unverified:
                dll_major = _so_cuda_major(entry_path)
                if dll_major is None:
                    raise RuntimeError(
                        f"quantfunc: kernel plugin DLL ({entry_path}) has missing or conflicting CUDA PE imports"
                    )
                if torch_major is not None and dll_major != torch_major:
                    raise RuntimeError(
                        f"quantfunc: kernel plugin DLL ({entry_path}) links CUDA {dll_major}, "
                        f"mismatched with torch CUDA {torch_major}"
                    )
        elif (
            (m_tk := _CUDA_TOOLKIT_REDIST_WIN_RE.fullmatch(entry)) is not None
            or _CUDA_LIB_REDIST_WIN_RE.fullmatch(entry) is not None
        ):
            if not _is_pe(entry_path):
                raise RuntimeError(f"quantfunc: CUDA runtime DLL is not a valid PE binary: {entry_path}")
            if not allow_unverified and torch_major is not None:
                if m_tk is not None and int(m_tk.group(1)) != torch_major:
                    raise RuntimeError(
                        f"quantfunc: CUDA runtime DLL ({entry_path}) is CUDA {m_tk.group(1)}, "
                        f"mismatched with torch CUDA {torch_major}"
                    )
                for imp in _host_forbidden_cuda_pe(entry_path):
                    m_imp = _CUDA_TOOLKIT_REDIST_WIN_RE.fullmatch(imp)
                    if m_imp is None or int(m_imp.group(1)) != torch_major:
                        raise RuntimeError(
                            f"quantfunc: CUDA runtime DLL ({entry_path}) imports incompatible "
                            f"CUDA PE ({imp}) for torch CUDA {torch_major}"
                        )
        elif _is_pe(entry_path):
            leaked = _host_forbidden_cuda_pe(entry_path)
            if leaked:
                raise RuntimeError(
                    f"quantfunc: non-kernel DLL ({entry_path}) in QF_KERNEL_PLUGIN_DIR has forbidden "
                    f"CUDA PE imports ({', '.join(leaked)})"
                )
    return dir_path


_WTD_UI_NONE = 2


_WTD_REVOKE_WHOLECHAIN = 1


_WTD_CHOICE_FILE = 1


_WTD_STATEACTION_VERIFY = 1


_WTD_STATEACTION_CLOSE = 2


_WTD_REVOCATION_CHECK_CHAIN = 0x40


_CERT_QUERY_OBJECT_FILE = 1


_CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED = 1 << 10


_CERT_QUERY_FORMAT_FLAG_BINARY = 1 << 1


_CMSG_SIGNER_INFO_PARAM = 6


_X509_ASN_ENCODING = 0x00000001


_PKCS_7_ASN_ENCODING = 0x00010000


_CERT_FIND_SUBJECT_CERT = 11 << 16


_CERT_NAME_ATTR_TYPE = 3


_OID_ORG_NAME = b"2.5.4.10"


_OID_COMMON_NAME = b"2.5.4.3"


_TIMESTAMP_OIDS = (b"1.2.840.113549.1.9.6", b"1.3.6.1.4.1.311.3.3.1")


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _WINTRUST_FILE_INFO(ctypes.Structure):
    _fields_ = [
        ("cbStruct", ctypes.c_uint32),
        ("pcwszFilePath", ctypes.c_wchar_p),
        ("hFile", ctypes.c_void_p),
        ("pgKnownSubject", ctypes.c_void_p),
    ]


class _WINTRUST_DATA(ctypes.Structure):
    _fields_ = [
        ("cbStruct", ctypes.c_uint32),
        ("pPolicyCallbackData", ctypes.c_void_p),
        ("pSIPClientData", ctypes.c_void_p),
        ("dwUIChoice", ctypes.c_uint32),
        ("fdwRevocationChecks", ctypes.c_uint32),
        ("dwUnionChoice", ctypes.c_uint32),
        ("pFile", ctypes.POINTER(_WINTRUST_FILE_INFO)),
        ("dwStateAction", ctypes.c_uint32),
        ("hWVTStateData", ctypes.c_void_p),
        ("pwszURLReference", ctypes.c_wchar_p),
        ("dwProvFlags", ctypes.c_uint32),
        ("dwUIContext", ctypes.c_uint32),
    ]


class _CRYPTOAPI_BLOB(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.c_void_p)]


class _CRYPT_ALGORITHM_IDENTIFIER(ctypes.Structure):
    _fields_ = [("pszObjId", ctypes.c_char_p), ("Parameters", _CRYPTOAPI_BLOB)]


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _CRYPT_BIT_BLOB(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.c_void_p), ("cUnusedBits", ctypes.c_uint32)]


class _CERT_PUBLIC_KEY_INFO(ctypes.Structure):
    _fields_ = [("Algorithm", _CRYPT_ALGORITHM_IDENTIFIER), ("PublicKey", _CRYPT_BIT_BLOB)]


class _CERT_INFO(ctypes.Structure):
    _fields_ = [
        ("dwVersion", ctypes.c_uint32),
        ("SerialNumber", _CRYPTOAPI_BLOB),
        ("SignatureAlgorithm", _CRYPT_ALGORITHM_IDENTIFIER),
        ("Issuer", _CRYPTOAPI_BLOB),
        ("NotBefore", _FILETIME),
        ("NotAfter", _FILETIME),
        ("Subject", _CRYPTOAPI_BLOB),
        ("SubjectPublicKeyInfo", _CERT_PUBLIC_KEY_INFO),
        ("IssuerUniqueId", _CRYPT_BIT_BLOB),
        ("SubjectUniqueId", _CRYPT_BIT_BLOB),
        ("cExtension", ctypes.c_uint32),
        ("rgExtension", ctypes.c_void_p),
    ]


class _CRYPT_ATTRIBUTE(ctypes.Structure):
    _fields_ = [("pszObjId", ctypes.c_char_p), ("cValue", ctypes.c_uint32), ("rgValue", ctypes.c_void_p)]


class _CRYPT_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("cAttr", ctypes.c_uint32), ("rgAttr", ctypes.POINTER(_CRYPT_ATTRIBUTE))]


class _CMSG_SIGNER_INFO(ctypes.Structure):
    _fields_ = [
        ("dwVersion", ctypes.c_uint32),
        ("Issuer", _CRYPTOAPI_BLOB),
        ("SerialNumber", _CRYPTOAPI_BLOB),
        ("HashAlgorithm", _CRYPT_ALGORITHM_IDENTIFIER),
        ("HashEncryptionAlgorithm", _CRYPT_ALGORITHM_IDENTIFIER),
        ("EncryptedHash", _CRYPTOAPI_BLOB),
        ("AuthAttrs", _CRYPT_ATTRIBUTES),
        ("UnauthAttrs", _CRYPT_ATTRIBUTES),
    ]


def _query_cert_name(crypt32: Any, cert_ctx: Any, oid: bytes) -> str:
    buf = ctypes.create_unicode_buffer(512)
    nchars = crypt32.CertGetNameStringW(
        cert_ctx, _CERT_NAME_ATTR_TYPE, 0, ctypes.c_char_p(oid), buf, len(buf)
    )
    if not nchars or nchars <= 1:
        return ""
    return buf.value.strip()


def _signer_has_timestamp(signer_info: _CMSG_SIGNER_INFO) -> bool:
    count = int(signer_info.UnauthAttrs.cAttr)
    if count <= 0 or not signer_info.UnauthAttrs.rgAttr:
        return False
    for idx in range(count):
        if signer_info.UnauthAttrs.rgAttr[idx].pszObjId in _TIMESTAMP_OIDS:
            return True
    return False


def _configure_win32_auth_ctypes(wintrust: Any, crypt32: Any) -> None:
    """Explicitly configure Win64 ctypes .restype and .argtypes so 64-bit handles/pointers never truncate."""
    win32_sigs = (
        (
            wintrust,
            "WinVerifyTrust",
            ctypes.c_long,
            [ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(_WINTRUST_DATA)],
        ),
        (
            crypt32,
            "CryptQueryObject",
            ctypes.c_int,
            [
                ctypes.c_uint32,
                ctypes.c_wchar_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ],
        ),
        (
            crypt32,
            "CryptMsgGetParam",
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)],
        ),
        (
            crypt32,
            "CertFindCertificateInStore",
            ctypes.c_void_p,
            [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ],
        ),
        (
            crypt32,
            "CertGetNameStringW",
            ctypes.c_uint32,
            [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ],
        ),
        (crypt32, "CertFreeCertificateContext", ctypes.c_int, [ctypes.c_void_p]),
        (crypt32, "CertCloseStore", ctypes.c_int, [ctypes.c_void_p, ctypes.c_uint32]),
        (crypt32, "CryptMsgClose", ctypes.c_int, [ctypes.c_void_p]),
    )
    for mod, fn_name, restype, argtypes in win32_sigs:
        fn = getattr(mod, fn_name, None)
        if fn is None:
            continue
        fn.restype = restype
        fn.argtypes = argtypes


def verify_windows_authenticode(
    path: str | os.PathLike[str],
    *,
    expected_org: str = _m._EXPECTED_WINDOWS_ORG,
    windll: Any | None = None,
    is_windows: bool | None = None,
) -> tuple[bool | None, str]:
    """Verify Windows PE Authenticode signature, chain, timestamp, and signer org via native Win32 ctypes."""
    win_host = _m._IS_WINDOWS if is_windows is None else bool(is_windows)
    if not win_host:
        return None, "UNVERIFIED: Windows Authenticode check requires Windows host"
    dll_root = windll if windll is not None else getattr(ctypes, "windll", None)
    if dll_root is None:
        return False, "Windows ctypes.windll unavailable"

    wintrust = dll_root.wintrust
    crypt32 = dll_root.crypt32
    _configure_win32_auth_ctypes(wintrust, crypt32)
    file_path = os.fspath(path)
    action_guid = _GUID(
        0x00AAC56B,
        0xCD44,
        0x11D0,
        (ctypes.c_ubyte * 8)(0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE),
    )
    file_info = _WINTRUST_FILE_INFO(
        cbStruct=ctypes.sizeof(_WINTRUST_FILE_INFO),
        pcwszFilePath=file_path,
        hFile=None,
        pgKnownSubject=None,
    )
    wt_data = _WINTRUST_DATA(
        cbStruct=ctypes.sizeof(_WINTRUST_DATA),
        pPolicyCallbackData=None,
        pSIPClientData=None,
        dwUIChoice=_WTD_UI_NONE,
        fdwRevocationChecks=_WTD_REVOKE_WHOLECHAIN,
        dwUnionChoice=_WTD_CHOICE_FILE,
        pFile=ctypes.pointer(file_info),
        dwStateAction=_WTD_STATEACTION_VERIFY,
        hWVTStateData=None,
        pwszURLReference=None,
        dwProvFlags=_WTD_REVOCATION_CHECK_CHAIN,
        dwUIContext=0,
    )
    try:
        trust_rc = int(wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data)))
    finally:
        if wt_data.hWVTStateData:
            wt_data.dwStateAction = _WTD_STATEACTION_CLOSE
            wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data))
    if trust_rc != 0:
        return False, f"WinVerifyTrust failed with HRESULT 0x{trust_rc & 0xFFFFFFFF:08x}"

    encoding = ctypes.c_uint32(0)
    content_type = ctypes.c_uint32(0)
    format_type = ctypes.c_uint32(0)
    h_store = ctypes.c_void_p()
    h_msg = ctypes.c_void_p()
    if not crypt32.CryptQueryObject(
        _CERT_QUERY_OBJECT_FILE,
        ctypes.c_wchar_p(file_path),
        _CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED,
        _CERT_QUERY_FORMAT_FLAG_BINARY,
        0,
        ctypes.byref(encoding),
        ctypes.byref(content_type),
        ctypes.byref(format_type),
        ctypes.byref(h_store),
        ctypes.byref(h_msg),
        None,
    ):
        return False, "CryptQueryObject failed to extract embedded Authenticode PKCS#7 signature"

    cert_ctx = None
    try:
        cb_signer = ctypes.c_uint32(0)
        if not crypt32.CryptMsgGetParam(h_msg, _CMSG_SIGNER_INFO_PARAM, 0, None, ctypes.byref(cb_signer)):
            return False, "CryptMsgGetParam size query failed"
        if cb_signer.value < ctypes.sizeof(_CMSG_SIGNER_INFO):
            return False, f"signer info buffer too small ({cb_signer.value} bytes)"
        signer_buf = ctypes.create_string_buffer(cb_signer.value)
        if not crypt32.CryptMsgGetParam(h_msg, _CMSG_SIGNER_INFO_PARAM, 0, signer_buf, ctypes.byref(cb_signer)):
            return False, "CryptMsgGetParam read failed"
        signer_info = ctypes.cast(signer_buf, ctypes.POINTER(_CMSG_SIGNER_INFO)).contents
        if not _signer_has_timestamp(signer_info):
            return False, "Authenticode signature is missing an RFC 3161 or PKCS#9 timestamp"

        cert_query = _CERT_INFO()
        cert_query.Issuer = signer_info.Issuer
        cert_query.SerialNumber = signer_info.SerialNumber
        cert_ctx = crypt32.CertFindCertificateInStore(
            h_store,
            _X509_ASN_ENCODING | _PKCS_7_ASN_ENCODING,
            0,
            _CERT_FIND_SUBJECT_CERT,
            ctypes.byref(cert_query),
            None,
        )
        if not cert_ctx:
            return False, "signer certificate not found in PKCS#7 store"
        org_name = _query_cert_name(crypt32, cert_ctx, _OID_ORG_NAME)
        common_name = _query_cert_name(crypt32, cert_ctx, _OID_COMMON_NAME)
        if org_name:
            if org_name != expected_org:
                return False, f"unexpected Authenticode organization {org_name!r}, expected {expected_org!r}"
        elif common_name != expected_org:
            return False, f"unexpected Authenticode CN {common_name!r}, expected {expected_org!r}"
        return True, f"Windows Authenticode verified ({expected_org}, timestamped)"
    finally:
        if cert_ctx:
            crypt32.CertFreeCertificateContext(cert_ctx)
        if h_store:
            crypt32.CertCloseStore(h_store, 0)
        if h_msg:
            crypt32.CryptMsgClose(h_msg)

