"""L0 installer constants, manifest Ed25519 verification, and mirror/GPU resolution."""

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


def _download():
    from . import download as _mod
    return _mod


ENGINE_COMPAT_VERSION = "0.0.08"


_IS_WINDOWS = platform.system() == "Windows"


_IS_DARWIN = platform.system() == "Darwin"


_BIN_SUBDIR = "windows" if _IS_WINDOWS else ("darwin" if _IS_DARWIN else "linux")


_LIB_BASENAME = (
    "quantfunc.dll" if _IS_WINDOWS else ("libquantfunc.dylib" if _IS_DARWIN else "libquantfunc.so")
)


_ENV_ENGINE_DIR = "QF_ENGINE_DIR"


_ENV_SO_OVERRIDE = "QF_NATIVE_SO_PATH"


_ENV_KERNEL_PLUGIN_DIR = "QF_KERNEL_PLUGIN_DIR"


_ENV_ENGINE_BASE_URL = "QF_ENGINE_BASE_URL"


_ENV_ENGINE_MIRROR = "QF_ENGINE_MIRROR"


_ENV_OFFLINE_MANIFEST = "QF_ENGINE_OFFLINE_MANIFEST"


_ENV_ALLOW_PRIVATE_MIRROR = "QF_ALLOW_PRIVATE_MIRROR"


_ENV_ENGINE_COMPAT_VERSION = "QF_ENGINE_COMPAT_VERSION"


_ENV_ALLOW_UNVERIFIED_TOOLCHAIN = "QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN"


_ENV_AUTO_UPDATE = "QF_AUTO_UPDATE"


_ENGINE_R2_BASE = "https://releases.quantfunc.com/engine"


_ENGINE_SOURCES: dict[str, str] = {
    "r2": _ENGINE_R2_BASE,
}


_DEFAULT_ENGINE_BASE_URL = _ENGINE_SOURCES["r2"]


_VALID_ENGINE_SOURCES: tuple[str, ...] = ("auto", "r2", "cn")


_RETIRED_ENGINE_SOURCES: frozenset[str] = frozenset({"github", "modelscope"})


_VALID_ENGINE_MIRRORS: tuple[str, ...] = ("auto", "global", "cn")


_ENGINE_MIRRORS: frozenset[str] = frozenset(_VALID_ENGINE_MIRRORS)


_MANIFEST_SIGNING_DOMAIN = b"QF-ENGINE-MANIFEST-V2\n"


_MANIFEST_SIGNING_DOMAIN_STR = "QF-ENGINE-MANIFEST-V2"


_ENGINE_LATEST_MANIFEST_NAME = "latest_manifest.json"


_ENGINE_VERSIONED_MANIFEST_NAME = "signed_manifest.json"


_MANIFEST_VERIFY_PUBKEYS: dict[str, str] = {
    "qf-manifest-ed25519-2026-v1": "2fe961c957bfbedb431f111b20c706d1156db7d95a0606e7b9cebafc4f7ea42b",
}


_MANIFEST_KEY_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$", re.ASCII)


_MANIFEST_SIGNED_AT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", re.ASCII)


_MANIFEST_SIG_HEX_RE = re.compile(r"^[0-9a-f]{128}$", re.ASCII)


_ENVELOPE_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "alg",
        "domain",
        "key_id",
        "signed_at_utc",
        "manifest_sha256",
        "sig_hex",
        "manifest_b64",
    }
)


_REMOTE_MANIFEST_MAX_BYTES = 262144


_REMOTE_MANIFEST_ENVELOPE_MAX_BYTES = 393216


_ENGINE_DOWNLOAD_MAX_ATTEMPTS = 4


_CONTENT_RANGE_206_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$", re.ASCII)


_CONTENT_RANGE_416_RE = re.compile(r"^bytes \*/(\d+)$", re.ASCII)


_MANIFEST_RELEASE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", re.ASCII)


_MANIFEST_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", re.ASCII)


_MANIFEST_REL_PATH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,255}$", re.ASCII)


_EXPECTED_WINDOWS_ORG = "MYNDEER LLC"


_ENGINE_MANIFEST_PATH = str(Path(__file__).resolve().parents[1] / "engine_manifest.json")


_ALLOW_PRIVATE_MIRROR_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_qf_allow_private_mirror", default=False
)


_FORBIDDEN_GH_REST_HOST = "api." + "github.com"


_CLOUD_METADATA_HOSTS: frozenset[str] = frozenset({"metadata.google.internal", "metadata.goog"})


_CLOUD_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("100.100.100.200"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)


_NUMERIC_IPV4_HOST_RE = re.compile(
    r"^(?:0[xX][0-9a-fA-F]+|0[0-7]+|\d+)(?:\.(?:0[xX][0-9a-fA-F]+|0[0-7]+|\d+)){0,3}$",
    re.ASCII,
)


_ENGINE_PLATFORMS: dict[str, dict[str, Any]] = {
    "linux": {
        "key": "linux",
        "arches": ("x86_64",),
        "kernel": True,
        "hosts": {13: "libquantfunc.so", 12: "libquantfunc-12.so"},
    },
    "windows": {
        "key": "win32",
        "arches": ("AMD64",),
        "kernel": True,
        "hosts": {13: "quantfunc.dll", 12: "quantfunc-12.dll"},
    },
}


_CONSUMER_SMS = (75, 86, 89, 120)


_ENGINE_VERSION_RE = re.compile(r"\d+\.\d+\.\d+")


_ENGINE_SET_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")


_ENGINE_SHA256_RE = re.compile(r"[0-9a-f]{64}")


_ENGINE_MARKER_RE = re.compile(r"\.engine-([a-z][a-z0-9_]{0,31})-cu(\d+)\.json")


_ENGINE_PAIR_RE = re.compile(r"(\d+\.\d+\.\d+)-([a-z][a-z0-9_]{0,31})-cu(\d+)")


_ENGINE_STALE_RE = re.compile(r"\..+\.stale-\d+-[0-9a-f]+")


_ENGINE_LOCAL_BUILD_LOCK = ".dev_lib_lock"


_ENGINE_INSTALL_LOCKFILE = ".engine-install.lock"


_ENGINE_HTTP_TIMEOUT_S = 120


_RETIRED_LEGACY_ENDPOINT_MSG = (
    "legacy unauthenticated manifest endpoint is retired in v0.0.31; "
    "host signed latest_manifest.json or update plugin/SDK"
)


_ENGINE_STATUS: dict[str, str] = {"state": "idle", "detail": ""}


_ENGINE_STATUS_LOCK = threading.Lock()


_ENGINE_DEVICE = 0


@dataclass(frozen=True)
class UpdateInfo:
    """Read-only engine update availability report."""

    installed_version: str | None
    latest_version: str | None
    update_available: bool
    gpu_set: str | None = None
    cuda_major: int | None = None
    detail: str = ""
    status: str = ""
    release_notes_url: str | None = None
    required_sdk_version: str | None = None
    manifest_source: str | None = None


def _engine_status(state: str, detail: str = "") -> None:
    with _ENGINE_STATUS_LOCK:
        _ENGINE_STATUS.update(state=state, detail=detail)


def engine_install_status() -> tuple[str, str]:
    """Return ``(state, detail)``: idle | checking | downloading | installed | offline | unavailable | failed | local."""
    with _ENGINE_STATUS_LOCK:
        return _ENGINE_STATUS["state"], _ENGINE_STATUS["detail"]


def default_engine_dir(engine_dir: str | os.PathLike[str] | None = None) -> str:
    """Resolve user-writable engine cache root (never inside ``site-packages``)."""
    if engine_dir is not None and str(engine_dir).strip():
        return os.path.abspath(os.path.expanduser(os.fspath(engine_dir)))
    env_dir = os.environ.get(_ENV_ENGINE_DIR, "").strip()
    if env_dir:
        return os.path.abspath(os.path.expanduser(env_dir))
    if os.name == "nt" or _IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA", "").strip() or os.path.expanduser("~")
        return os.path.abspath(os.path.join(base, "quantfunc", "engine"))
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.abspath(os.path.join(base, "quantfunc", "engine"))


def _engine_bin_dir(engine_dir: str | os.PathLike[str] | None = None) -> str:
    return os.path.join(default_engine_dir(engine_dir), _BIN_SUBDIR)


def _engine_platform() -> dict[str, Any] | None:
    return _ENGINE_PLATFORMS.get(_BIN_SUBDIR)


def _version_key(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


def _engine_compat_version() -> str:
    val = os.environ.get(_ENV_ENGINE_COMPAT_VERSION, "").strip() or ENGINE_COMPAT_VERSION
    if not _ENGINE_VERSION_RE.fullmatch(val):
        raise ValueError(f"Malformed engine compatibility version: {val!r}")
    return val


def _allow_unverified_toolchain() -> bool:
    return os.environ.get(_ENV_ALLOW_UNVERIFIED_TOOLCHAIN, "").strip().lower() in ("1", "true", "yes")


def _auto_update_enabled() -> bool:
    """Deprecated compatibility stub: automatic background engine updates are permanently disabled."""
    return False


def _allow_private_mirror_env() -> bool:
    return os.environ.get(_ENV_ALLOW_PRIVATE_MIRROR, "").strip().lower() in ("1", "true", "yes")


def _offline_manifest_enabled() -> bool:
    return os.environ.get(_ENV_OFFLINE_MANIFEST, "").strip().lower() in ("1", "true", "yes")


@contextlib.contextmanager
def _private_mirror_scope(enabled: bool):
    token = _ALLOW_PRIVATE_MIRROR_CTX.set(bool(enabled))
    try:
        yield
    finally:
        _ALLOW_PRIVATE_MIRROR_CTX.reset(token)


def _has_local_build_lock(engine_dir: str | os.PathLike[str] | None = None) -> bool:
    root_dir = default_engine_dir(engine_dir)
    bin_dir = _engine_bin_dir(engine_dir)
    return os.path.exists(os.path.join(bin_dir, _ENGINE_LOCAL_BUILD_LOCK)) or os.path.exists(
        os.path.join(root_dir, _ENGINE_LOCAL_BUILD_LOCK)
    )


def _engine_local_choice(engine_dir: str | os.PathLike[str] | None = None) -> str | None:
    if os.environ.get(_ENV_SO_OVERRIDE, "").strip():
        return f"{_ENV_SO_OVERRIDE} names the engine library"
    if _has_local_build_lock(engine_dir):
        return f"{_ENGINE_LOCAL_BUILD_LOCK} keeps the local build"
    return None


def _torch_cuda_major() -> int | None:
    try:
        import torch

        return int(str(torch.version.cuda).split(".")[0]) if torch.version.cuda else None
    except Exception:  # noqa: BLE001
        return None


def _driver_cuda_major() -> int | None:
    try:
        if _BIN_SUBDIR == "windows":
            # LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800
            cuda = ctypes.CDLL("nvcuda.dll", winmode=0x00000800)
        else:
            cuda = ctypes.CDLL("libcuda.so.1")
        v = ctypes.c_int(0)
        if cuda.cuDriverGetVersion(ctypes.byref(v)) != 0:
            return None
        return v.value // 1000
    except Exception:  # noqa: BLE001
        return None


def _gpu_sm(device_idx: int = 0) -> int | None:
    try:
        import torch

        major, minor = torch.cuda.get_device_capability(int(device_idx))
        return major * 10 + minor
    except Exception:  # noqa: BLE001
        return None


def _validate_device_idx(device_idx: int | None) -> int:
    if device_idx is None:
        return _ENGINE_DEVICE
    if isinstance(device_idx, bool) or not isinstance(device_idx, int) or device_idx < 0:
        raise ValueError(f"device_idx must be a non-negative integer, got {device_idx!r}")
    return int(device_idx)


def _normalize_cuda_major(value: int | str) -> int:
    """Normalize CUDA version specifications (e.g. 12, 13, 'cu128', '12.9', 'cu130') to major int."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid CUDA version: {value!r}")
    if isinstance(value, int):
        major = value if value < 100 else value // 10
    elif isinstance(value, str):
        raw = value.strip().lower()
        if raw.startswith("cu"):
            raw = raw[2:]
        if not raw:
            raise ValueError(f"Invalid CUDA version: {value!r}")
        if "." in raw:
            head, tail = raw.split(".", 1)
            if not head.isdigit() or not tail or not tail.isdigit():
                raise ValueError(f"Invalid CUDA version: {value!r}")
            major = int(head)
        elif raw.isdigit():
            num = int(raw)
            major = num if num < 100 else num // 10
        else:
            raise ValueError(f"Invalid CUDA version: {value!r}")
    else:
        raise ValueError(f"Invalid CUDA version: {value!r}")
    plat = _engine_platform()
    hosts = plat["hosts"] if plat is not None else {12: "", 13: ""}
    if major not in hosts:
        raise EngineNotInstallable(
            f"No QuantFunc engine is published for CUDA {major}; published: CUDA {sorted(hosts)}"
        )
    return int(major)


def _normalize_sm(value: int | str) -> int:
    """Normalize SM architecture specs (e.g. 89, 'sm89', 'sm_120a', '8.9', '12.0') to integer code."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid SM architecture: {value!r}")
    if isinstance(value, int):
        sm = value
    elif isinstance(value, str):
        raw = value.strip().lower()
        if raw.startswith("sm_"):
            raw = raw[3:]
        elif raw.startswith("sm"):
            raw = raw[2:]
        if raw.endswith("a") and raw[:-1].isdigit():
            raw = raw[:-1]
        if "." in raw:
            parts = raw.split(".", 1)
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit() or len(parts[1]) != 1:
                raise ValueError(f"Invalid SM architecture: {value!r}")
            sm = int(parts[0]) * 10 + int(parts[1])
        elif raw.isdigit():
            sm = int(raw)
        else:
            raise ValueError(f"Invalid SM architecture: {value!r}")
    else:
        raise ValueError(f"Invalid SM architecture: {value!r}")
    if sm not in _CONSUMER_SMS:
        supported = ", ".join(f"{s // 10}.{s % 10}" for s in _CONSUMER_SMS)
        raise EngineNotInstallable(
            f"No QuantFunc PC Engine is published for GPU architecture SM {sm // 10}.{sm % 10}; "
            f"supported consumer GPUs: SM {supported}"
        )
    return int(sm)


def _validate_explicit_version(version: str | None) -> str | None:
    if version is None:
        return None
    if not isinstance(version, str) or not _ENGINE_VERSION_RE.fullmatch(version.strip()):
        raise ValueError(f"Malformed engine version {version!r}; expected X.Y.Z")
    return version.strip()


def _validate_manifest_https_url(url: str, *, allow_private_mirror: bool = False) -> str:
    cleaned = _download().validate_https_url(url, allow_private_mirror=allow_private_mirror)
    host = (urllib.parse.urlsplit(cleaned).hostname or "").rstrip(".").lower()
    if host == _FORBIDDEN_GH_REST_HOST or _FORBIDDEN_GH_REST_HOST in cleaned.lower():
        raise ValueError("Manifest URL must never reference GitHub REST API")
    if host == "r2.dev" or host.endswith(".r2.dev"):
        raise ValueError(f"Refusing non-canonical r2.dev host in manifest URL: {url!r}")
    return cleaned


def _normalize_mirror(mirror: str | None = None) -> str:
    if mirror is not None and not isinstance(mirror, str):
        raise ValueError(
            f"Unsupported engine mirror {mirror!r}; expected one of {_VALID_ENGINE_MIRRORS}"
        )
    arg = "" if mirror is None else mirror.strip().lower()
    if arg and arg not in _VALID_ENGINE_MIRRORS:
        raise ValueError(
            f"Unsupported engine mirror {mirror!r}; expected one of {_VALID_ENGINE_MIRRORS}"
        )
    if arg in ("global", "cn"):
        return arg
    env_val = os.environ.get(_ENV_ENGINE_MIRROR, "").strip().lower()
    if not env_val or env_val == "auto":
        return "global"
    if env_val in ("global", "cn"):
        return env_val
    raise ValueError(
        f"Unsupported {_ENV_ENGINE_MIRROR} {env_val!r}; expected one of {_VALID_ENGINE_MIRRORS}"
    )


def _validate_engine_source(source: str) -> str:
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"Invalid engine source: {source!r}")
    src = source.strip().lower()
    if src in _RETIRED_ENGINE_SOURCES:
        raise ValueError(
            f"Engine source {source!r} was retired in Engine 0.0.28; official engine binaries are now "
            f"hosted on Cloudflare R2 ({_ENGINE_R2_BASE}). Use '--source auto' (default) or "
            "'--source r2', or pass '--base-url <https://...>' for a custom mirror."
        )
    if src not in _VALID_ENGINE_SOURCES:
        raise ValueError(
            f"Unsupported engine source {source!r}; expected one of {_VALID_ENGINE_SOURCES}"
        )
    return src


def _resolve_engine_sources(
    *,
    source: str = "auto",
    base_url: str | None = None,
    allow_private_mirror: bool = False,
    mirror: str | None = None,
) -> list[tuple[str, str, bool]]:
    """Resolve ordered ``[(source_name, base_url, eff_allow_private), ...]`` with strict validation."""
    _normalize_mirror(mirror)
    src = _validate_engine_source(source)

    raw_base = (base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "")).strip()
    if raw_base:
        eff_private = bool(allow_private_mirror or _allow_private_mirror_env())
        cleaned = _download().validate_https_url(raw_base, allow_private_mirror=eff_private).rstrip("/")
        return [("custom", cleaned, eff_private)]

    # Bootstrap source for 'auto', 'r2', and deferred 'cn' (never return a None URL).
    # For 'cn', caller enforces cn_base != None once a valid manifest is decoded and fails closed otherwise.
    if src in _VALID_ENGINE_SOURCES:
        return [("r2", _DEFAULT_ENGINE_BASE_URL, False)]
    raise ValueError(f"Unsupported engine source {source!r}; expected one of {_VALID_ENGINE_SOURCES}")


def _resolve_dry_run_sources(
    *,
    source: str = "auto",
    base_url: str | None = None,
    allow_private_mirror: bool = False,
    mirror: str | None = None,
) -> list[tuple[str, str, bool]]:
    """Resolve dry-run sources offline, failing closed when --source cn has no enabled cn_base."""
    sources = _resolve_engine_sources(
        source=source,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
        mirror=mirror,
    )
    src = _validate_engine_source(source)
    raw_base = (base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "")).strip()
    if src == "cn" and not raw_base:
        cn_base: str | None = None
        if os.path.isfile(_ENGINE_MANIFEST_PATH):
            try:
                doc = load_engine_manifest(_ENGINE_MANIFEST_PATH)
                if str(doc.get("status") or "").strip().upper() in ("RELEASED", "ACTIVE"):
                    raw_cn = (doc.get("sources") or {}).get("cn_base")
                    if raw_cn is not None:
                        cn_base = _validate_manifest_https_url(str(raw_cn)).rstrip("/")
            except Exception:  # noqa: BLE001
                cn_base = None
        if cn_base is None:
            raise ValueError(
                "Engine source 'cn' is not currently enabled in the active engine manifest (cn_base is null); "
                "use '--source auto' or '--source r2', or pass '--base-url <https://...>'."
            )
        return [("cn", cn_base, False)]
    return sources


def _ed25519_decode_point(raw: bytes) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, bytes | bytearray) or len(raw) != 32:
        return None
    p = (1 << 255) - 19
    d = (-121665 * pow(121666, -1, p)) % p
    sqrt_m1 = pow(2, (p - 1) // 4, p)
    y_int = int.from_bytes(raw, "little")
    sign = (y_int >> 255) & 1
    y = y_int & ((1 << 255) - 1)
    if y >= p:
        return None
    y2 = (y * y) % p
    u = (y2 - 1) % p
    v = (d * y2 + 1) % p
    v3 = (v * v * v) % p
    v7 = (v3 * v3 * v) % p
    x = (u * v3 * pow((u * v7) % p, (p - 5) // 8, p)) % p
    if (v * x * x) % p != u:
        x = (x * sqrt_m1) % p
        if (v * x * x) % p != u:
            return None
    if x == 0 and sign == 1:
        return None
    if (x & 1) != sign:
        x = p - x
    return (x, y, 1, (x * y) % p)


def _ed25519_verify(pubkey: bytes, msg: bytes, sig: bytes) -> bool:
    if (
        not isinstance(pubkey, bytes | bytearray)
        or not isinstance(msg, bytes | bytearray)
        or not isinstance(sig, bytes | bytearray)
    ):
        return False
    if len(pubkey) != 32 or len(sig) != 64:
        return False
    p = (1 << 255) - 19
    order_l = (1 << 252) + 27742317777372353535851937790883648493
    d = (-121665 * pow(121666, -1, p)) % p
    s_val = int.from_bytes(sig[32:], "little")
    if not (0 <= s_val < order_l):
        return False

    pt_a = _ed25519_decode_point(bytes(pubkey))
    pt_r = _ed25519_decode_point(bytes(sig[:32]))
    if pt_a is None or pt_r is None:
        return False

    identity = (0, 1, 1, 0)

    def _pt_add(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x1, y1, z1, t1 = p1
        x2, y2, z2, t2 = p2
        aa = ((y1 - x1) * (y2 - x2)) % p
        bb = ((y1 + x1) * (y2 + x2)) % p
        cc = (2 * d * t1 * t2) % p
        dd = (2 * z1 * z2) % p
        ee = (bb - aa) % p
        ff = (dd - cc) % p
        gg = (dd + cc) % p
        hh = (bb + aa) % p
        return ((ee * ff) % p, (gg * hh) % p, (ff * gg) % p, (ee * hh) % p)

    def _pt_mul(pt: tuple[int, int, int, int], scalar: int) -> tuple[int, int, int, int]:
        res = identity
        addend = pt
        k = scalar
        while k > 0:
            if k & 1:
                res = _pt_add(res, addend)
            addend = _pt_add(addend, addend)
            k >>= 1
        return res

    def _pt_eq(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
        return (p1[0] * p2[2] - p2[0] * p1[2]) % p == 0 and (p1[1] * p2[2] - p2[1] * p1[2]) % p == 0

    if _pt_eq(_pt_mul(pt_a, 8), identity) or _pt_eq(_pt_mul(pt_r, 8), identity):
        return False

    by = (4 * pow(5, -1, p)) % p
    base_pt = _ed25519_decode_point(by.to_bytes(32, "little"))
    if base_pt is None:  # pragma: no cover
        return False

    k_hash = (
        int.from_bytes(
            hashlib.sha512(bytes(sig[:32]) + bytes(pubkey) + bytes(msg)).digest(),
            "little",
        )
        % order_l
    )
    return _pt_eq(_pt_mul(base_pt, s_val), _pt_add(pt_r, _pt_mul(pt_a, k_hash)))


def _active_manifest_verify_pubkeys(pubkeys: Mapping[str, str] | None = None) -> dict[str, bytes]:
    raw_map = pubkeys if pubkeys is not None else _MANIFEST_VERIFY_PUBKEYS
    out: dict[str, bytes] = {}
    for key_id, raw_hex in raw_map.items():
        if not isinstance(key_id, str) or not _MANIFEST_KEY_ID_RE.fullmatch(key_id):
            continue
        cleaned = str(raw_hex or "").strip().lower()
        if not cleaned:
            continue
        if not _ENGINE_SHA256_RE.fullmatch(cleaned):
            raise RuntimeError(f"Malformed manifest verification public key for key_id {key_id!r}")
        out[key_id] = bytes.fromhex(cleaned)
    return out


def _validate_manifest_asset_entry(entry: Any, *, require_hashes: bool) -> None:
    if not isinstance(entry, Mapping):
        raise ValueError("Invalid asset entry in engine_manifest.json")
    fname = str(entry.get("filename") or "")
    asset_name = str(entry.get("asset_name") or "")
    rel_path = str(entry.get("rel_path") or "")
    if not fname or "/" in fname or "\\" in fname or ".." in fname:
        raise ValueError(f"Unsafe filename in engine_manifest.json: {fname!r}")
    if not _MANIFEST_ASSET_NAME_RE.fullmatch(asset_name) or ".." in asset_name:
        raise ValueError(f"Unsafe asset_name in engine_manifest.json: {asset_name!r}")
    if (
        not _MANIFEST_REL_PATH_RE.fullmatch(rel_path)
        or rel_path.startswith("/")
        or "\\" in rel_path
        or ".." in rel_path.split("/")
    ):
        raise ValueError(f"Unsafe rel_path in engine_manifest.json: {rel_path!r}")
    if require_hashes:
        sha = str(entry.get("sha256") or "")
        size_bytes = entry.get("size_bytes")
        if not _ENGINE_SHA256_RE.fullmatch(sha) or type(size_bytes) is not int or size_bytes <= 0:
            raise ValueError(f"Finalized manifest asset {fname!r} missing valid sha256 or size_bytes")


def _is_valid_windows_subject_org(org: Any) -> bool:
    return (
        isinstance(org, str)
        and 1 <= len(org) <= 128
        and org == org.strip()
        and org.isascii()
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in org)
    )


def _resolve_windows_authenticode_policy(policy: Any) -> tuple[bool, str]:
    """Resolve signed-manifest ``windows_authenticode`` policy fail-closed (default: required=True)."""
    if not isinstance(policy, Mapping):
        return True, _EXPECTED_WINDOWS_ORG
    org = policy.get("subject_org")
    eff_org = org if _is_valid_windows_subject_org(org) else _EXPECTED_WINDOWS_ORG
    if policy.get("required") is False:
        return False, eff_org
    return True, eff_org


def validate_engine_manifest(doc: Any, *, require_hashes: bool = False) -> dict[str, Any]:
    """Validate Schema v2 R2 ``engine_manifest.json`` structure, URLs, and optional digest completeness."""
    if not isinstance(doc, dict):
        raise ValueError("Invalid engine_manifest.json schema: root must be a JSON object")
    if type(doc.get("schema")) is not int or doc["schema"] != 2:
        raise ValueError(f"Unsupported engine_manifest.json schema: {doc.get('schema')!r}")
    eng_ver = str(doc.get("engine_version") or "").strip()
    if not _ENGINE_VERSION_RE.fullmatch(eng_ver):
        raise ValueError(f"Invalid engine_version in engine_manifest.json: {eng_ver!r}")
    tag = str(doc.get("release_tag") or "")
    if not _MANIFEST_RELEASE_TAG_RE.fullmatch(tag) or ".." in tag:
        raise ValueError(f"Unsafe release_tag in engine_manifest.json: {tag!r}")
    status = str(doc.get("status") or "").strip().upper()
    if status not in ("RELEASED", "ACTIVE", "PENDING_STAGE1_RELEASE"):
        raise ValueError(f"Unsupported status in engine_manifest.json: {status!r}")
    if require_hashes and status == "PENDING_STAGE1_RELEASE":
        raise ValueError("Remote signed manifest must not have status PENDING_STAGE1_RELEASE")

    for ver_field in ("min_sdk_version", "min_comfy_version"):
        raw_v = doc.get(ver_field)
        if raw_v is not None and not (isinstance(raw_v, str) and _ENGINE_VERSION_RE.fullmatch(raw_v.strip())):
            raise ValueError(f"Invalid {ver_field} in engine_manifest.json: {raw_v!r}")

    rn_url = doc.get("release_notes_url")
    if rn_url is not None:
        if not isinstance(rn_url, str) or not rn_url.strip():
            raise ValueError(f"Invalid release_notes_url in engine_manifest.json: {rn_url!r}")
        _validate_manifest_https_url(rn_url.strip())
    elif require_hashes:
        raise ValueError("Signed manifest missing required release_notes_url")

    sources = doc.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("Invalid sources in engine_manifest.json")
    raw_r2 = sources.get("r2_base")
    if not isinstance(raw_r2, str) or not raw_r2.strip():
        raise ValueError("engine_manifest.json missing required sources.r2_base")
    _validate_manifest_https_url(raw_r2.strip())
    raw_cn = sources.get("cn_base")
    if raw_cn is not None:
        if not isinstance(raw_cn, str) or not raw_cn.strip():
            raise ValueError(f"Invalid sources.cn_base in engine_manifest.json: {raw_cn!r}")
        _validate_manifest_https_url(raw_cn.strip())
    mirror_order = sources.get("mirror_order")
    if mirror_order is not None:
        if not isinstance(mirror_order, dict):
            raise ValueError("Invalid sources.mirror_order in engine_manifest.json")
        for m_key in ("global", "cn"):
            seq = mirror_order.get(m_key)
            if not (isinstance(seq, list) and seq and all(isinstance(s, str) and s in ("r2", "cn") for s in seq)):
                raise ValueError(f"Invalid sources.mirror_order[{m_key!r}] in engine_manifest.json")

    win_auth = doc.get("windows_authenticode")
    if win_auth is not None:
        if not isinstance(win_auth, dict):
            raise ValueError("Invalid windows_authenticode in engine_manifest.json: must be a JSON object")
        raw_req = win_auth.get("required")
        if "required" in win_auth and not isinstance(raw_req, bool):
            raise ValueError(
                f"Invalid windows_authenticode.required in engine_manifest.json: expected bool, got {raw_req!r}"
            )
        for bool_field in ("require_chain", "require_timestamp"):
            if bool_field in win_auth and not isinstance(win_auth[bool_field], bool):
                raise ValueError(
                    f"Invalid windows_authenticode.{bool_field} in engine_manifest.json: "
                    f"expected bool, got {win_auth[bool_field]!r}"
                )
        eff_required = "required" not in win_auth or raw_req is True
        if eff_required:
            if win_auth.get("require_chain") is False:
                raise ValueError(
                    "Invalid windows_authenticode in engine_manifest.json: "
                    "require_chain cannot be false when required is true"
                )
            if win_auth.get("require_timestamp") is False:
                raise ValueError(
                    "Invalid windows_authenticode in engine_manifest.json: "
                    "require_timestamp cannot be false when required is true"
                )
        if "subject_org" in win_auth and not _is_valid_windows_subject_org(win_auth["subject_org"]):
            raise ValueError(
                f"Invalid windows_authenticode.subject_org in engine_manifest.json: {win_auth['subject_org']!r}"
            )

    sets_map = doc.get("sets")
    if not isinstance(sets_map, dict) or not sets_map:
        raise ValueError("Invalid sets map in engine_manifest.json")
    for gpu_set, sms in sets_map.items():
        if not (
            isinstance(gpu_set, str)
            and _ENGINE_SET_RE.fullmatch(gpu_set)
            and isinstance(sms, list)
            and sms
            and all(type(s) is int for s in sms)
        ):
            raise ValueError(f"Invalid GPU set {gpu_set!r} in engine_manifest.json")

    platforms = doc.get("platforms")
    if not isinstance(platforms, dict) or not platforms:
        raise ValueError("Invalid platforms map in engine_manifest.json")
    for plat_name, plat_doc in platforms.items():
        if not isinstance(plat_doc, dict) or not isinstance(plat_doc.get("cuda_majors"), dict):
            raise ValueError(f"Invalid platform {plat_name!r} in engine_manifest.json")
        for maj_key, maj_doc in plat_doc["cuda_majors"].items():
            if not isinstance(maj_doc, dict):
                raise ValueError(f"Invalid CUDA major {maj_key!r} for {plat_name!r}")
            _validate_manifest_asset_entry(maj_doc.get("host"), require_hashes=require_hashes)
            kernels = maj_doc.get("kernels")
            if not isinstance(kernels, dict) or not kernels:
                raise ValueError(f"Invalid kernels map for {plat_name!r}/CUDA {maj_key!r}")
            for k_entry in kernels.values():
                _validate_manifest_asset_entry(k_entry, require_hashes=require_hashes)
    return doc


def verify_signed_manifest_envelope(
    raw_envelope_bytes: bytes,
    *,
    pubkeys: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed 7-gate cryptographic verifier for self-contained signed engine manifest envelopes."""
    # Gate 1: Envelope byte-size bound
    if not isinstance(raw_envelope_bytes, bytes | bytearray) or not (
        0 < len(raw_envelope_bytes) <= _REMOTE_MANIFEST_ENVELOPE_MAX_BYTES
    ):
        raise RuntimeError(
            f"Signed manifest envelope size invalid (max {_REMOTE_MANIFEST_ENVELOPE_MAX_BYTES} bytes)"
        )

    # Gate 2: Outer envelope field allowlist
    try:
        env = json.loads(bytes(raw_envelope_bytes).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"Malformed JSON in signed manifest envelope: {exc}") from exc
    if not isinstance(env, dict) or set(env.keys()) != _ENVELOPE_REQUIRED_KEYS:
        raise RuntimeError("Signed manifest envelope missing required fields or contains unexpected keys")
    if type(env.get("schema")) is not int or env["schema"] != 1:
        raise RuntimeError(f"Unsupported signed manifest envelope schema: {env.get('schema')!r}")
    if env.get("alg") != "ed25519":
        raise RuntimeError(f"Unsupported signed manifest envelope alg: {env.get('alg')!r}")
    if env.get("domain") != _MANIFEST_SIGNING_DOMAIN_STR:
        raise RuntimeError(f"Unexpected signed manifest envelope domain: {env.get('domain')!r}")
    if not isinstance(env.get("signed_at_utc"), str) or not _MANIFEST_SIGNED_AT_RE.fullmatch(env["signed_at_utc"]):
        raise RuntimeError(f"Malformed signed_at_utc in envelope: {env.get('signed_at_utc')!r}")
    key_id = env.get("key_id")
    if not isinstance(key_id, str) or not _MANIFEST_KEY_ID_RE.fullmatch(key_id):
        raise RuntimeError(f"Malformed key_id in envelope: {key_id!r}")
    manifest_sha = env.get("manifest_sha256")
    if not isinstance(manifest_sha, str) or not _ENGINE_SHA256_RE.fullmatch(manifest_sha):
        raise RuntimeError("Malformed manifest_sha256 in envelope")
    sig_hex = env.get("sig_hex")
    if not isinstance(sig_hex, str) or not _MANIFEST_SIG_HEX_RE.fullmatch(sig_hex):
        raise RuntimeError("Malformed sig_hex in envelope")
    manifest_b64 = env.get("manifest_b64")
    if not isinstance(manifest_b64, str) or not manifest_b64:
        raise RuntimeError("Empty manifest_b64 in envelope")

    # Gate 3: Pinned public key lookup
    active_keys = _active_manifest_verify_pubkeys(pubkeys)
    if not active_keys:
        raise RuntimeError("No active manifest verification public keys configured")
    pubkey_bytes = active_keys.get(key_id)
    if pubkey_bytes is None:
        raise RuntimeError(f"Unknown manifest signing key_id: {key_id!r}")

    # Gate 4: Strict ASCII Base64 decode & inner size bound
    try:
        raw_manifest_bytes = base64.b64decode(manifest_b64.encode("ascii"), validate=True)
    except (UnicodeEncodeError, ValueError) as exc:
        raise RuntimeError(f"Invalid base64 manifest payload in envelope: {exc}") from exc
    if not (0 < len(raw_manifest_bytes) <= _REMOTE_MANIFEST_MAX_BYTES):
        raise RuntimeError(
            f"Decoded manifest size {len(raw_manifest_bytes)} exceeds limit {_REMOTE_MANIFEST_MAX_BYTES}"
        )

    # Gate 5: Constant-time raw manifest SHA-256 binding
    got_sha = hashlib.sha256(raw_manifest_bytes).hexdigest()
    if not hmac.compare_digest(got_sha, manifest_sha):
        raise RuntimeError("Signed manifest envelope manifest_sha256 mismatch")

    # Gate 6: Cryptographic signature verification over domain || raw_manifest_bytes
    sig_bytes = bytes.fromhex(sig_hex)
    if not _ed25519_verify(pubkey_bytes, _MANIFEST_SIGNING_DOMAIN + raw_manifest_bytes, sig_bytes):
        raise RuntimeError("Signed manifest envelope cryptographic signature verification failed")

    # Gate 7: Schema v2 strict validation (only AFTER signature verification succeeds)
    try:
        raw_manifest_text = raw_manifest_bytes.decode("utf-8")
        if _FORBIDDEN_GH_REST_HOST in raw_manifest_text.lower():
            raise ValueError("Signed manifest must never reference GitHub REST API")
        doc = json.loads(raw_manifest_text)
        validate_engine_manifest(doc, require_hashes=True)
    except Exception as exc:
        raise RuntimeError(f"Signed manifest schema validation failed: {exc}") from exc
    return doc


def load_engine_manifest(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load and validate static bundled ``engine_manifest.json`` (zero GitHub API calls)."""
    target = os.fspath(path) if path is not None else _ENGINE_MANIFEST_PATH
    with open(target, encoding="utf-8") as fh:
        raw_text = fh.read()
    if _FORBIDDEN_GH_REST_HOST in raw_text.lower():
        raise ValueError("engine_manifest.json must never reference GitHub REST API")
    doc = json.loads(raw_text)
    return validate_engine_manifest(doc, require_hashes=False)


def build_manifest_direct_urls(
    manifest: dict[str, Any],
    asset_entry: dict[str, Any],
    *,
    mirror: str = "global",
    source: str = "auto",
    custom_base_url: str | None = None,
    allow_private_mirror: bool = False,
) -> list[tuple[str, str]]:
    """Build ordered direct HTTPS download URLs from R2 Schema v2 ``engine_manifest.json``."""
    if not isinstance(mirror, str) or mirror.strip().lower() not in ("global", "cn"):
        raise ValueError(f"Unsupported mirror {mirror!r}; expected 'global' or 'cn'")
    eff_mirror = mirror.strip().lower()
    eff_source = _validate_engine_source(source)

    tag = str(manifest.get("release_tag") or "")
    if not _MANIFEST_RELEASE_TAG_RE.fullmatch(tag) or ".." in tag:
        raise ValueError(f"Unsafe release_tag in manifest: {tag!r}")
    asset_name = str(asset_entry.get("asset_name") or "")
    rel_path = str(asset_entry.get("rel_path") or "")
    if not _MANIFEST_ASSET_NAME_RE.fullmatch(asset_name) or ".." in asset_name:
        raise ValueError(f"Unsafe asset_name in manifest: {asset_name!r}")
    if (
        not _MANIFEST_REL_PATH_RE.fullmatch(rel_path)
        or rel_path.startswith("/")
        or "\\" in rel_path
        or ".." in rel_path.split("/")
    ):
        raise ValueError(f"Unsafe rel_path in manifest: {rel_path!r}")

    if custom_base_url is not None and str(custom_base_url).strip():
        cleaned_custom = _download().validate_https_url(
            str(custom_base_url).strip(),
            allow_private_mirror=allow_private_mirror,
        ).rstrip("/")
        return [("custom", f"{cleaned_custom}/{rel_path}")]

    sources = manifest.get("sources") or {}
    if not isinstance(sources, Mapping) or not sources.get("r2_base"):
        raise ValueError("Manifest sources missing required r2_base")
    r2_base = _validate_manifest_https_url(str(sources["r2_base"])).rstrip("/")
    raw_cn = sources.get("cn_base")
    cn_base = _validate_manifest_https_url(str(raw_cn)).rstrip("/") if raw_cn is not None else None

    by_name: dict[str, str] = {"r2": f"{r2_base}/{rel_path}"}
    if cn_base is not None:
        by_name["cn"] = f"{cn_base}/{rel_path}"

    if eff_source == "r2":
        return [("r2", by_name["r2"])]
    if eff_source == "cn":
        if "cn" not in by_name:
            raise ValueError(
                "Engine source 'cn' is not currently enabled in the active engine manifest (cn_base is null); "
                "use '--source auto' or '--source r2'."
            )
        return [("cn", by_name["cn"])]

    raw_order_map = sources.get("mirror_order")
    default_order = ("r2",) if eff_mirror == "global" else ("cn", "r2")
    if isinstance(raw_order_map, Mapping) and isinstance(raw_order_map.get(eff_mirror), list):
        order = tuple(str(x) for x in raw_order_map[eff_mirror])
    else:
        order = default_order
    resolved = [(name, by_name[name]) for name in order if name in by_name]
    if not resolved:
        resolved = [("r2", by_name["r2"])]
    return resolved


def _resolve_manifest_gpu_set(sets_map: Mapping[str, Any], sm: int) -> tuple[str, list[int]] | None:
    if not isinstance(sets_map, Mapping):
        return None
    for gpu_set, sms in sets_map.items():
        if (
            isinstance(gpu_set, str)
            and _ENGINE_SET_RE.fullmatch(gpu_set)
            and isinstance(sms, list)
            and sms
            and all(type(s) is int for s in sms)
            and sm in sms
        ):
            return gpu_set, list(sms)
    return None


def _current_sdk_version() -> str:
    try:
        init_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "__init__.py",
        )
        with open(init_path, encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r'^__version__\s*=\s*["\']([^"\']+)["\']', line.strip())
                if m:
                    return m.group(1)
    except OSError:
        pass
    return "0.1.13"


def _extract_manifest_plan(
    doc: Mapping[str, Any],
    *,
    plat_key: str,
    major: int,
    sm: int,
    mirror: str | None = None,
    source: str = "auto",
    target_version: str | None = None,
    custom_base_url: str | None = None,
    allow_private_mirror: bool = False,
    manifest_source: str = "bundled",
) -> dict[str, Any] | None:
    """Single authoritative Schema v2 manifest plan extractor shared by resolve & state machine."""
    validated = validate_engine_manifest(dict(doc), require_hashes=False)
    if str(validated.get("status") or "").strip().upper() == "PENDING_STAGE1_RELEASE":
        return None
    eng_ver = str(validated.get("engine_version") or "").strip()
    if not _ENGINE_VERSION_RE.fullmatch(eng_ver):
        return None
    if target_version is not None and target_version != eng_ver:
        return None

    eff_mirror = _normalize_mirror(mirror)
    eff_source = _validate_engine_source(source)
    has_custom_base = bool(custom_base_url is not None and str(custom_base_url).strip())
    if not has_custom_base and eff_source == "cn":
        raw_cn = (validated.get("sources") or {}).get("cn_base")
        if not isinstance(raw_cn, str) or not raw_cn.strip():
            raise ValueError(
                "Engine source 'cn' is not currently enabled in this release manifest (sources.cn_base is null); "
                "use '--source auto' or '--source r2'."
            )

    gpu_match = _resolve_manifest_gpu_set(validated.get("sets") or {}, int(sm))
    gpu_set_opt = gpu_match[0] if gpu_match is not None else None
    notes_url = validated.get("release_notes_url")

    min_sdk = str(validated.get("min_sdk_version") or "").strip()
    if min_sdk and _ENGINE_VERSION_RE.fullmatch(min_sdk) and _version_key(min_sdk) > _version_key(_current_sdk_version()):
        return {
            "version": eng_ver,
            "gpu_set": gpu_set_opt,
            "cuda_major": int(major),
            "sdk_update_required": True,
            "required_sdk_version": min_sdk,
            "release_notes_url": notes_url,
            "manifest_source": manifest_source,
        }

    if gpu_match is None:
        return None
    gpu_set, sms = gpu_match

    plat_doc = (validated.get("platforms") or {}).get(plat_key)
    major_doc = ((plat_doc or {}).get("cuda_majors") or {}).get(str(int(major)))
    if not isinstance(major_doc, Mapping):
        return None
    host_entry = major_doc.get("host")
    kernel_entry = (major_doc.get("kernels") or {}).get(gpu_set)
    if not isinstance(host_entry, Mapping) or not isinstance(kernel_entry, Mapping):
        return None

    resolved_assets: dict[str, dict[str, Any]] = {}
    for role, raw_entry in (("host", host_entry), ("kernel", kernel_entry)):
        sha = str(raw_entry.get("sha256") or "")
        size_bytes = raw_entry.get("size_bytes")
        fname = str(raw_entry.get("filename") or "")
        if not fname or not _ENGINE_SHA256_RE.fullmatch(sha) or type(size_bytes) is not int or size_bytes <= 0:
            return None
        urls = build_manifest_direct_urls(
            validated,
            dict(raw_entry),
            mirror=eff_mirror,
            source=eff_source,
            custom_base_url=custom_base_url,
            allow_private_mirror=allow_private_mirror,
        )
        if not urls:
            return None
        resolved_assets[role] = {
            "filename": fname,
            "sha256": sha,
            "size_bytes": int(size_bytes),
            "urls": urls,
        }

    return {
        "version": eng_ver,
        "gpu_set": gpu_set,
        "sms": sms,
        "cuda_major": int(major),
        "host": resolved_assets["host"],
        "kernel": resolved_assets["kernel"],
        "windows_authenticode": dict(validated.get("windows_authenticode") or {}),
        "sdk_update_required": False,
        "required_sdk_version": min_sdk or None,
        "release_notes_url": notes_url,
        "manifest_source": manifest_source,
        "allow_private_mirror": bool(allow_private_mirror),
    }


def resolve_manifest_release(
    manifest: Mapping[str, Any] | None = None,
    *,
    plat_key: str,
    major: int,
    sm: int,
    mirror: str | None = None,
    source: str = "auto",
    target_version: str | None = None,
    custom_base_url: str | None = None,
    allow_private_mirror: bool = False,
) -> dict[str, Any] | None:
    """Resolve a verified release plan from static ``engine_manifest.json``, or ``None`` if pending/unmatched."""
    doc = dict(manifest) if manifest is not None else load_engine_manifest()
    plan = _extract_manifest_plan(
        doc,
        plat_key=plat_key,
        major=major,
        sm=sm,
        mirror=mirror,
        source=source,
        target_version=target_version,
        custom_base_url=custom_base_url,
        allow_private_mirror=allow_private_mirror,
        manifest_source="explicit" if manifest is not None else "bundled",
    )
    if plan is None or plan.get("sdk_update_required"):
        return None
    return plan


def _enforce_remote_version_guards(
    remote_doc: Mapping[str, Any],
    *,
    target_version: str | None,
    bundled_ver: str | None,
    installed_ver: str | None,
) -> None:
    """Enforce anti-substitution (--version exact match) and strict dual-floor anti-downgrade (--force never waives)."""
    remote_ver = str(remote_doc.get("engine_version") or "").strip()
    if not _ENGINE_VERSION_RE.fullmatch(remote_ver):
        raise RuntimeError(f"Remote signed manifest has invalid engine_version: {remote_ver!r}")
    if target_version is not None:
        if remote_ver != target_version:
            raise RuntimeError(
                f"Signed manifest version substitution detected: requested --version {target_version!r}, "
                f"but signed manifest contains engine_version {remote_ver!r}"
            )
        return
    if bundled_ver and _ENGINE_VERSION_RE.fullmatch(bundled_ver):
        if _version_key(remote_ver) < _version_key(bundled_ver):
            raise RuntimeError(
                f"Refusing remote engine manifest downgrade: remote {remote_ver} < bundled {bundled_ver} "
                "(pass explicit --version X.Y.Z to pin an older signed release)"
            )
    if installed_ver and _ENGINE_VERSION_RE.fullmatch(installed_ver):
        if _version_key(remote_ver) < _version_key(installed_ver):
            raise RuntimeError(
                f"Refusing remote engine manifest downgrade: remote {remote_ver} < installed {installed_ver} "
                "(--force does not waive downgrade protection; pass explicit --version X.Y.Z to pin an older signed release)"
            )


def _assert_no_bundled_downgrade(
    bundled_ver: str | None,
    intact_installed_ver: str | None,
    requested_version: str | None,
) -> None:
    """Fail-closed anti-downgrade guard for bundled/offline/fallback paths (never waived by --force)."""
    if requested_version is not None:
        return
    if (
        bundled_ver
        and intact_installed_ver
        and _ENGINE_VERSION_RE.fullmatch(bundled_ver)
        and _ENGINE_VERSION_RE.fullmatch(intact_installed_ver)
        and _version_key(bundled_ver) < _version_key(intact_installed_ver)
    ):
        raise RuntimeError(
            f"Refusing engine downgrade: bundled manifest {bundled_ver} < installed {intact_installed_ver}; "
            f"pass '--version {bundled_ver}' explicitly to roll back"
        )


def _fetch_verified_remote_manifest(
    envelope_url: str,
    *,
    allow_private_mirror: bool = False,
    pubkeys: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch and cryptographically verify a remote signed manifest envelope.

    Returns ``(doc, None)`` on success, ``(None, 'http_404')`` on 404, or ``(None, 'network_error')``
    on transient connectivity loss. Any security/tamper/oversize/schema error raises ``RuntimeError`` fail-closed.
    """
    try:
        with _private_mirror_scope(allow_private_mirror):
            raw_bytes = _download()._engine_http_get_limited(envelope_url, max_bytes=_REMOTE_MANIFEST_ENVELOPE_MAX_BYTES)
    except urllib.error.HTTPError as exc:
        code = getattr(exc, "code", None)
        try:
            exc.close()
        except Exception:  # noqa: BLE001
            pass
        if code == 404:
            return None, "http_404"
        return None, "network_error"
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        if isinstance(exc, PermissionError):
            raise
        return None, "network_error"
    doc = verify_signed_manifest_envelope(raw_bytes, pubkeys=pubkeys)
    return doc, None


def _resolve_effective_manifest(
    *,
    plat_key: str,
    major: int,
    sm: int,
    mirror: str | None,
    source: str,
    base_url: str | None,
    allow_private_mirror: bool,
    target_version: str | None,
    installed_ver: str | None,
) -> tuple[dict[str, Any] | None, str]:
    """Single authoritative deterministic resolver for bundled, remote signed R2, custom mirror, and offline air-gap modes."""
    eff_mirror = _normalize_mirror(mirror)
    eff_source = _validate_engine_source(source)
    raw_custom_base = (base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "")).strip()
    eff_private = bool(allow_private_mirror or _allow_private_mirror_env()) if raw_custom_base else False
    custom_base = _download().validate_https_url(raw_custom_base, allow_private_mirror=eff_private).rstrip("/") if raw_custom_base else None

    bundled_doc: dict[str, Any] | None = None
    bundled_status = "ABSENT"
    bundled_ver: str | None = None
    if os.path.isfile(_ENGINE_MANIFEST_PATH):
        bundled_doc = load_engine_manifest(_ENGINE_MANIFEST_PATH)
        bundled_status = str(bundled_doc.get("status") or "").strip().upper() or "UNKNOWN"
        raw_bver = str(bundled_doc.get("engine_version") or "").strip()
        bundled_ver = raw_bver if _ENGINE_VERSION_RE.fullmatch(raw_bver) else None
    bundled_finalized = bundled_doc is not None and bundled_status in ("RELEASED", "ACTIVE")

    # State A: Strict air-gap offline mode (QF_ENGINE_OFFLINE_MANIFEST=1) — ZERO remote HTTP.
    if _offline_manifest_enabled():
        if not bundled_finalized or bundled_doc is None:
            raise RuntimeError(
                f"Offline manifest mode ({_ENV_OFFLINE_MANIFEST}=1) requires a finalized bundled "
                f"engine_manifest.json, but status is {bundled_status!r} (refusing network fallback)"
            )
        if target_version is not None and bundled_ver != target_version:
            raise RuntimeError(
                f"Offline manifest mode ({_ENV_OFFLINE_MANIFEST}=1): requested version {target_version!r} "
                f"does not match bundled manifest version {bundled_ver!r} (refusing network fallback)"
            )
        plan = _extract_manifest_plan(
            bundled_doc,
            plat_key=plat_key,
            major=major,
            sm=sm,
            mirror=eff_mirror,
            source=eff_source,
            target_version=target_version,
            custom_base_url=custom_base,
            allow_private_mirror=eff_private,
            manifest_source="bundled",
        )
        if plan is None:
            raise RuntimeError(
                f"Offline manifest mode ({_ENV_OFFLINE_MANIFEST}=1): bundled engine_manifest.json has no "
                f"complete artifact entry for {plat_key}/CUDA {major}/SM {sm} (refusing network fallback)"
            )
        _assert_no_bundled_downgrade(bundled_ver, installed_ver, target_version)
        return plan, bundled_status

    active_pubkeys = _active_manifest_verify_pubkeys()

    # Explicit --version matching finalized bundled manifest (zero remote envelope fetch on official source)
    if target_version is not None and bundled_finalized and bundled_doc is not None and bundled_ver == target_version and custom_base is None:
        plan = _extract_manifest_plan(
            bundled_doc,
            plat_key=plat_key,
            major=major,
            sm=sm,
            mirror=eff_mirror,
            source=eff_source,
            target_version=target_version,
            manifest_source="bundled",
        )
        if plan is not None:
            _assert_no_bundled_downgrade(bundled_ver, installed_ver, target_version)
            return plan, bundled_status

    # State B / C2: Enterprise custom --base-url / QF_ENGINE_BASE_URL mirror path
    if custom_base is not None:
        if not active_pubkeys:
            raise RuntimeError(_RETIRED_LEGACY_ENDPOINT_MSG)
        env_name = (
            f"{target_version}/{_ENGINE_VERSIONED_MANIFEST_NAME}"
            if target_version is not None
            else _ENGINE_LATEST_MANIFEST_NAME
        )
        env_url = f"{custom_base}/{env_name}"
        remote_doc, fetch_err = _fetch_verified_remote_manifest(
            env_url,
            allow_private_mirror=eff_private,
        )
        if remote_doc is not None:
            _enforce_remote_version_guards(
                remote_doc,
                target_version=target_version,
                bundled_ver=bundled_ver,
                installed_ver=installed_ver,
            )
            plan = _extract_manifest_plan(
                remote_doc,
                plat_key=plat_key,
                major=major,
                sm=sm,
                mirror=eff_mirror,
                source=eff_source,
                target_version=target_version,
                custom_base_url=custom_base,
                allow_private_mirror=eff_private,
                manifest_source="remote:custom",
            )
            if plan is None:
                raise EngineNotInstallable(
                    f"Signed manifest on custom mirror {custom_base} has no entry for "
                    f"{plat_key}/CUDA {major}/SM {sm}"
                )
            return plan, "REMOTE"
        if fetch_err == "http_404":
            bundled_fb = _try_bundled_custom_fallback(
                plat_key=plat_key,
                major=major,
                sm=sm,
                mirror=eff_mirror,
                source=eff_source,
                custom_base=custom_base,
                allow_private_mirror=eff_private,
                target_version=target_version,
                installed_ver=installed_ver,
            )
            if bundled_fb is not None:
                return bundled_fb, bundled_status
            if target_version is not None and bundled_finalized and bundled_ver != target_version:
                raise EngineNotInstallable(
                    f"Requested engine version {target_version} was not found at {env_url} (HTTP 404); "
                    f"{_RETIRED_LEGACY_ENDPOINT_MSG}"
                )
            raise RuntimeError(_RETIRED_LEGACY_ENDPOINT_MSG)
        raise RuntimeError(
            f"Failed to fetch signed engine manifest from custom mirror {env_url} ({fetch_err or 'remote_error'})"
        )

    # Test global base URL override hook (_DEFAULT_ENGINE_BASE_URL != _ENGINE_SOURCES["r2"])
    if _DEFAULT_ENGINE_BASE_URL != _ENGINE_SOURCES["r2"]:
        if eff_source == "cn":
            raise ValueError(
                "Engine source 'cn' is not currently enabled (cn_base is null); "
                "use '--source auto' or '--source r2'."
            )
        if bundled_finalized and bundled_doc is not None and (target_version is None or bundled_ver == target_version):
            plan = _extract_manifest_plan(
                bundled_doc,
                plat_key=plat_key,
                major=major,
                sm=sm,
                mirror=eff_mirror,
                source=eff_source,
                target_version=target_version,
                manifest_source="bundled",
            )
            if plan is not None:
                _assert_no_bundled_downgrade(bundled_ver, installed_ver, target_version)
                return plan, bundled_status
        raise RuntimeError(_RETIRED_LEGACY_ENDPOINT_MSG)

    # State B / C1: Official R2 remote signed manifest path
    env_url: str | None = None
    fetch_err: str | None = None
    if active_pubkeys:
        env_name = (
            f"{target_version}/{_ENGINE_VERSIONED_MANIFEST_NAME}"
            if target_version is not None
            else _ENGINE_LATEST_MANIFEST_NAME
        )
        env_url = f"{_ENGINE_SOURCES['r2']}/{env_name}"
        remote_doc, fetch_err = _fetch_verified_remote_manifest(env_url, allow_private_mirror=False)
        if remote_doc is not None:
            _enforce_remote_version_guards(
                remote_doc,
                target_version=target_version,
                bundled_ver=bundled_ver,
                installed_ver=installed_ver,
            )
            raw_cn = (remote_doc.get("sources") or {}).get("cn_base")
            has_cn = isinstance(raw_cn, str) and bool(raw_cn.strip())
            msrc = "remote:cn" if (has_cn and (eff_source == "cn" or eff_mirror == "cn")) else "remote:r2"
            plan = _extract_manifest_plan(
                remote_doc,
                plat_key=plat_key,
                major=major,
                sm=sm,
                mirror=eff_mirror,
                source=eff_source,
                target_version=target_version,
                manifest_source=msrc,
            )
            if plan is None:
                raise EngineNotInstallable(
                    f"Remote signed engine manifest {remote_doc.get('engine_version')} has no artifact for "
                    f"{plat_key}/CUDA {major}/SM {sm}"
                )
            return plan, "REMOTE"
        if target_version is not None and fetch_err == "http_404":
            if eff_source == "cn" and not bundled_finalized:
                raise ValueError(
                    "Engine source 'cn' is not currently enabled (no active manifest with cn_base is available); "
                    "use '--source auto' or '--source r2', or pass '--base-url <https://...>'."
                )
            raise EngineNotInstallable(
                f"Requested engine version {target_version} was not found at {env_url} (HTTP 404)"
            )

    # State C1: Preserve finalized bundled fallback for official latest (guarded by anti-downgrade floor).
    if bundled_finalized and bundled_doc is not None and (target_version is None or bundled_ver == target_version):
        plan = _extract_manifest_plan(
            bundled_doc,
            plat_key=plat_key,
            major=major,
            sm=sm,
            mirror=eff_mirror,
            source=eff_source,
            target_version=target_version,
            manifest_source="bundled",
        )
        if plan is not None:
            _assert_no_bundled_downgrade(bundled_ver, installed_ver, target_version)
            return plan, bundled_status

    if eff_source == "cn":
        raise ValueError(
            "Engine source 'cn' is not currently enabled (no active manifest with cn_base is available); "
            "use '--source auto' or '--source r2', or pass '--base-url <https://...>'."
        )
    if target_version is not None and fetch_err is not None:
        raise RuntimeError(
            f"Failed to fetch signed engine manifest for requested version {target_version} "
            f"from {env_url} ({fetch_err})"
        )
    raise RuntimeError(_RETIRED_LEGACY_ENDPOINT_MSG)


def _try_bundled_custom_fallback(
    *,
    plat_key: str,
    major: int,
    sm: int,
    mirror: str | None,
    source: str,
    custom_base: str,
    allow_private_mirror: bool,
    target_version: str | None,
    installed_ver: str | None = None,
) -> dict[str, Any] | None:
    """Fallback for custom mirrors whose signed manifest endpoint returns HTTP 404."""
    if not os.path.isfile(_ENGINE_MANIFEST_PATH):
        return None
    bundled_doc = load_engine_manifest(_ENGINE_MANIFEST_PATH)
    if str(bundled_doc.get("status") or "").strip().upper() not in ("RELEASED", "ACTIVE"):
        return None
    raw_bver = str(bundled_doc.get("engine_version") or "").strip()
    bundled_ver = raw_bver if _ENGINE_VERSION_RE.fullmatch(raw_bver) else None
    if target_version is not None and bundled_ver != target_version:
        return None
    plan = _extract_manifest_plan(
        bundled_doc,
        plat_key=plat_key,
        major=major,
        sm=sm,
        mirror=mirror,
        source=source,
        target_version=target_version,
        custom_base_url=custom_base,
        allow_private_mirror=allow_private_mirror,
        manifest_source="bundled",
    )
    if plan is not None:
        _assert_no_bundled_downgrade(bundled_ver, installed_ver, target_version)
    return plan


def engine_choice(
    device_idx: int = 0,
    *,
    cuda_major: int | str | None = None,
    sm: int | str | None = None,
) -> tuple[int, int]:
    """Return ``(cuda_major, sm)`` for this machine or explicit overrides, or raise ``EngineNotInstallable``."""
    eff_dev = _validate_device_idx(device_idx)
    plat = _engine_platform()
    if plat is None:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only (current platform: {platform.system()})"
        )
    if platform.machine() not in plat["arches"]:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for {'/'.join(plat['arches'])} only, "
            f"and this machine is {platform.machine() or 'unknown'}"
        )
    hosts = plat["hosts"]
    if cuda_major is not None:
        eff_major = _normalize_cuda_major(cuda_major)
    else:
        torch_major, driver_major = _torch_cuda_major(), _driver_cuda_major()
        if torch_major is None:
            raise EngineNotInstallable(
                "PyTorch reports no CUDA version (CPU-only PyTorch?); the QuantFunc engine requires a CUDA build of PyTorch"
            )
        if torch_major not in hosts:
            raise EngineNotInstallable(
                f"No QuantFunc engine is published for CUDA {torch_major} "
                f"(torch CUDA {torch_major}, driver CUDA {driver_major}); published: CUDA {sorted(hosts)}"
            )
        if driver_major is not None and driver_major < torch_major:
            raise EngineNotInstallable(
                f"NVIDIA driver supports up to CUDA {driver_major}, but torch uses CUDA {torch_major}: update the driver"
            )
        eff_major = torch_major

    if sm is not None:
        eff_sm = _normalize_sm(sm)
    else:
        det_sm = _gpu_sm(eff_dev)
        if det_sm is None:
            raise EngineNotInstallable("No CUDA GPU is visible to PyTorch; no engine was installed")
        if det_sm not in _CONSUMER_SMS:
            supported = ", ".join(f"{s // 10}.{s % 10}" for s in _CONSUMER_SMS)
            raise EngineNotInstallable(
                f"No QuantFunc PC Engine is published for GPU architecture SM {det_sm // 10}.{det_sm % 10}; "
                f"supported consumer GPUs: SM {supported}"
            )
        eff_sm = det_sm
    return eff_major, eff_sm

