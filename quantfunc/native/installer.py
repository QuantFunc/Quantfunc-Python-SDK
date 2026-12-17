"""Secure manual engine binary installer, cache resolver, and binary toolchain validator.

Pure stdlib at import time; lazy ``torch`` import occurs strictly inside CUDA probe helpers.
Engine binaries are installed exclusively into a user-writable cache directory
(``~/.cache/quantfunc/engine`` or ``QF_ENGINE_DIR``) via explicit CLI/API calls and never
automatically downloaded on import or library load.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import ctypes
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
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .capi import QF_SDK_EXPECTED_ENGINE_VERSION
from .errors import EngineNotInstallable, console_safe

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
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800
_ENGINE_MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_manifest.json")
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

_ENGINE_KERNEL_RE = re.compile(r"libquantfunc_kernels(?:-12)?\.so")
_ENGINE_KERNEL_WIN_RE = re.compile(r"libquantfunc_kernels(?:-12)?\.dll", re.IGNORECASE)
_ENGINE_ADDON_RE = re.compile(r"[A-Za-z0-9][-A-Za-z0-9_.]{0,63}\.(?:so|dll|dylib)")
_ENGINE_VERSION_RE = re.compile(r"\d+\.\d+\.\d+")
_ENGINE_SET_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
_ENGINE_SETS_SCHEMA = 2
_ENGINE_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_ENGINE_PAIR_ID_RE = re.compile(r"[0-9a-f]{32}")
_ENGINE_MARKER_RE = re.compile(r"\.engine-([a-z][a-z0-9_]{0,31})-cu(\d+)\.json")
_ENGINE_PAIR_RE = re.compile(r"(\d+\.\d+\.\d+)-([a-z][a-z0-9_]{0,31})-cu(\d+)")
_ENGINE_STALE_RE = re.compile(r"\..+\.stale-\d+-[0-9a-f]+")
_ENGINE_LOCAL_BUILD_LOCK = ".dev_lib_lock"
_ENGINE_INSTALL_LOCKFILE = ".engine-install.lock"
_ENGINE_VERIFY_SCHEMA_MAX = 1
_ENGINE_HTTP_TIMEOUT_S = 120

# System V ELF constants for pure-stdlib DT_NEEDED parsing.
_SHT_DYNAMIC = 6
_DT_NULL = 0
_DT_NEEDED = 1

_HOST_FORBIDDEN_CUDA_RE = re.compile(r"lib(?:cudart|cublas|cublasLt)\.so\.\d+")
_HOST_FORBIDDEN_CUDA_PE_RE = re.compile(r"(?:cudart|cublas(?:lt)?)64_\d+\.dll", re.IGNORECASE)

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


# ── Strict HTTPS URL, Anti-SSRF, dual-stack & proxy-tunnel validation ────────


def _expand_ip_candidates(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    out: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            out.append(ip_obj.ipv4_mapped)
        if ip_obj.sixtofour is not None:
            out.append(ip_obj.sixtofour)
        if ip_obj.teredo is not None:
            out.extend(ip_obj.teredo)
    return out


_TUN_FAKE_IP_V4 = ipaddress.IPv4Network("198.18.0.0/15")


def _assert_allowed_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_private_mirror: bool = False,
    allow_tun_fake_ip: bool = False,
) -> None:
    """Enforce Anti-SSRF IP policy, always blocking cloud metadata/link-local addresses."""
    if allow_tun_fake_ip and isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _TUN_FAKE_IP_V4:
        return
    for eff in _expand_ip_candidates(ip_obj):
        if eff in _CLOUD_METADATA_IPS or eff.is_link_local or eff.is_multicast or eff.is_unspecified:
            raise ValueError(f"Refusing forbidden cloud metadata or non-routable IP address: {ip_obj}")
        if not allow_private_mirror:
            if (
                not eff.is_global
                or eff.is_private
                or eff.is_loopback
                or eff.is_reserved
            ):
                raise ValueError(f"Refusing non-public IP address: {ip_obj}")
        else:
            if not (eff.is_global or eff.is_private or eff.is_loopback):
                raise ValueError(f"Refusing reserved/non-routable IP address: {ip_obj}")


def _validate_host_string(host: str, *, allow_private_mirror: bool = False) -> None:
    if not isinstance(host, str) or not host or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in host):
        raise ValueError(f"Invalid hostname: {host!r}")
    cleaned = host.rstrip(".").lower()
    if not cleaned:
        raise ValueError(f"Invalid hostname: {host!r}")
    if cleaned in _CLOUD_METADATA_HOSTS or cleaned.endswith(".metadata.google.internal"):
        raise ValueError(f"Refusing cloud metadata hostname: {host!r}")
    host_no_zone = cleaned.split("%", 1)[0]
    try:
        ip_obj = ipaddress.ip_address(host_no_zone)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        _assert_allowed_ip(ip_obj, allow_private_mirror=allow_private_mirror)
        return
    if not allow_private_mirror:
        if (
            cleaned == "localhost"
            or cleaned.endswith(".localhost")
            or cleaned.endswith(".local")
            or cleaned.endswith(".internal")
        ):
            raise ValueError(f"Refusing local/internal hostname: {host!r}")
        if _NUMERIC_IPV4_HOST_RE.fullmatch(cleaned):
            raise ValueError(f"Refusing obfuscated numeric IPv4 hostname: {host!r}")


def validate_https_url(url: str, *, allow_private_mirror: bool = False) -> str:
    """Validate an HTTPS URL strictly: require ``https://`` and safe hostname; reject userinfo, query, fragment."""
    if (
        not isinstance(url, str)
        or not url
        or url != url.strip()
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
    ):
        raise ValueError(f"Invalid HTTPS URL: {url!r}")
    if "?" in url or "#" in url:
        raise ValueError(f"Refusing URL with query or fragment: {url!r}")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS URL: {url!r}")
    if not parts.hostname:
        raise ValueError(f"HTTPS URL missing hostname: {url!r}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError(f"Refusing HTTPS URL containing userinfo: {url!r}")
    if parts.query or parts.fragment:
        raise ValueError(f"Refusing HTTPS URL with query or fragment: {url!r}")
    try:
        _ = parts.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in HTTPS URL: {url!r}") from exc
    _validate_host_string(parts.hostname, allow_private_mirror=allow_private_mirror)
    return url


def _validate_redirect_url(url: str, *, allow_private_mirror: bool = False) -> str:
    """Validate an HTTPS redirect hop (allows signed CDN query strings, refuses downgrade/userinfo/fragment/SSRF)."""
    if not isinstance(url, str) or not url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        raise RuntimeError(f"Refusing malformed redirect URL: {url!r}")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() != "https" or not parts.hostname:
        raise RuntimeError(f"Refusing redirect to non-HTTPS engine URL: {url}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise RuntimeError(f"Refusing redirect URL with userinfo: {url}")
    if parts.fragment or "#" in url:
        raise RuntimeError(f"Refusing redirect URL with fragment: {url}")
    try:
        _ = parts.port
        _validate_host_string(parts.hostname, allow_private_mirror=allow_private_mirror)
    except ValueError as exc:
        raise RuntimeError(f"Refusing redirect to unsafe engine URL ({exc}): {url}") from exc
    return url


def _resolve_and_validate_host_ips(
    host: str,
    port: int,
    *,
    allow_private_mirror: bool = False,
) -> list[tuple[Any, Any, Any, str, Any]]:
    """Resolve ``host`` via DNS and validate EVERY returned IP before allowing any socket connect."""
    try:
        _validate_host_string(host, allow_private_mirror=allow_private_mirror)
    except ValueError as exc:
        raise RuntimeError(f"Refusing unsafe target host {host!r}: {exc}") from exc
    try:
        ipaddress.ip_address(host.rstrip(".").split("%", 1)[0])
        host_is_ip = True
    except ValueError:
        host_is_ip = False
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not infos:
        raise RuntimeError(f"DNS lookup returned no addresses for {host!r}")
    for _af, _st, _pr, _cn, sockaddr in infos:
        addr_str = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(addr_str)
            _assert_allowed_ip(
                ip_obj,
                allow_private_mirror=allow_private_mirror,
                allow_tun_fake_ip=(not host_is_ip),
            )
        except ValueError as exc:
            raise RuntimeError(f"Refusing resolved IP {addr_str!r} for host {host!r}: {exc}") from exc
    return infos


class _SafeHTTPSConnection(http.client.HTTPSConnection):
    """Anti-SSRF HTTPSConnection with dual-stack fallback and HTTPS_PROXY tunnel target validation."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        allow_private_mirror: bool = False,
        context: ssl.SSLContext | None = None,
        **kwargs: Any,
    ) -> None:
        eff_ctx = context if context is not None else ssl.create_default_context()
        super().__init__(host, port=port, context=eff_ctx, **kwargs)
        self._allow_private_mirror = bool(allow_private_mirror)

    def connect(self) -> None:
        if self._tunnel_host:
            tunnel_host = str(self._tunnel_host)
            tunnel_port = int(self._tunnel_port or http.client.HTTPS_PORT)
            try:
                _validate_host_string(tunnel_host, allow_private_mirror=self._allow_private_mirror)
            except ValueError as exc:
                raise RuntimeError(f"Refusing unsafe HTTPS_PROXY tunnel target {tunnel_host!r}: {exc}") from exc
            try:
                _resolve_and_validate_host_ips(
                    tunnel_host,
                    tunnel_port,
                    allow_private_mirror=self._allow_private_mirror,
                )
            except socket.gaierror:
                # Enterprise proxies may isolate local DNS while resolving public destinations upstream.
                pass
            http.client.HTTPConnection.connect(self)
            self.sock = self._context.wrap_socket(self.sock, server_hostname=tunnel_host)
            return

        infos = _resolve_and_validate_host_ips(
            self.host,
            int(self.port),
            allow_private_mirror=self._allow_private_mirror,
        )
        last_exc: OSError | None = None
        sock: socket.socket | None = None
        for af, socktype, proto, _canon, sa in infos:
            cand: socket.socket | None = None
            try:
                cand = socket.socket(af, socktype, proto)
                if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    cand.settimeout(self.timeout)
                if self.source_address:
                    cand.bind(self.source_address)
                cand.connect(sa)
                sock = cand
                break
            except OSError as exc:
                last_exc = exc
                if cand is not None:
                    try:
                        cand.close()
                    except OSError:
                        pass
        if sock is None:
            if last_exc is not None:
                raise last_exc
            raise OSError(f"Failed to connect to {self.host}:{self.port}")
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            try:
                sock.close()
            except OSError:
                pass
            raise


class _SafeHTTPSHandler(urllib.request.HTTPSHandler):
    """urllib HTTPSHandler backed by ``_SafeHTTPSConnection``."""

    def __init__(
        self,
        *,
        allow_private_mirror: bool = False,
        context: ssl.SSLContext | None = None,
    ) -> None:
        eff_ctx = context if context is not None else ssl.create_default_context()
        super().__init__(context=eff_ctx)
        self._allow_private_mirror = bool(allow_private_mirror)

    def https_open(self, req: urllib.request.Request):
        allow_priv = self._allow_private_mirror

        def _factory(host: str, **kw: Any) -> _SafeHTTPSConnection:
            return _SafeHTTPSConnection(host, allow_private_mirror=allow_priv, **kw)

        return self.do_open(_factory, req, context=self._context)


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse any redirect hop that downgrades from HTTPS, carries credentials, or hits unsafe targets."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_redirect_url(resolved, allow_private_mirror=_ALLOW_PRIVATE_MIRROR_CTX.get())
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _header_get(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    val = headers.get(name)
    if val is not None:
        return str(val)
    low = name.lower()
    items = headers.items() if hasattr(headers, "items") else ()
    for k, v in items:
        if str(k).lower() == low:
            return str(v)
    return None


def _parse_content_length(raw: Any) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or not s.isascii() or not s.isdigit():
        return None
    return int(s)


def _is_strong_etag(etag: Any) -> bool:
    if not isinstance(etag, str):
        return False
    cleaned = etag.strip()
    if not cleaned:
        return False
    return not cleaned.lower().startswith("w/")


_ENGINE_HTTP_USER_AGENT = f"QuantFunc-SDK/{QF_SDK_EXPECTED_ENGINE_VERSION}"


def _engine_http_open(url: str, headers: Mapping[str, str] | None = None):
    allow_private = _ALLOW_PRIVATE_MIRROR_CTX.get()
    validate_https_url(url, allow_private_mirror=allow_private)
    handlers: list[Any] = []
    if allow_private:
        handlers.append(urllib.request.ProxyHandler({}))
    handlers.append(_SafeHTTPSHandler(allow_private_mirror=allow_private))
    handlers.append(_HttpsOnlyRedirectHandler)
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", _ENGINE_HTTP_USER_AGENT)]
    req_target: Any = urllib.request.Request(url, headers=dict(headers)) if headers else url
    resp = opener.open(req_target, timeout=_ENGINE_HTTP_TIMEOUT_S)
    final_url = resp.geturl()
    try:
        _validate_redirect_url(final_url, allow_private_mirror=allow_private)
    except BaseException:
        resp.close()
        raise
    return resp


def _engine_http_get_limited(url: str, *, max_bytes: int) -> bytes:
    with _engine_http_open(url) as resp:
        cl_val = _parse_content_length(_header_get(getattr(resp, "headers", None), "Content-Length"))
        if cl_val is not None and cl_val > max_bytes:
            raise RuntimeError(f"Remote response Content-Length {cl_val} exceeds limit {max_bytes} bytes")
        buf = bytearray()
        while True:
            chunk = resp.read(min(65536, max_bytes - len(buf) + 1))
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise RuntimeError(f"Remote response exceeded maximum allowed size of {max_bytes} bytes")
        return bytes(buf)


def _engine_http_get(url: str) -> bytes:
    with _engine_http_open(url) as resp:
        return resp.read()


# ── Cross-platform atomic file operations & permission guards ────────────────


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


def _engine_fetch_to(
    url: str,
    dest: str,
    label: str,
    *,
    expected_size: int | None = None,
    _sleep: Any = time.sleep,
) -> str:
    """Stream an HTTPS artifact into a newly created exclusive temp file with HTTP Range resume (206 Partial Content) & backoff."""
    if expected_size is not None and (
        isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0
    ):
        raise ValueError(f"Invalid expected_size: {expected_size!r}")
    backoff_schedule = (1.0, 2.0, 4.0)
    retryable_http_codes = frozenset({408, 429, 500, 502, 503, 504})
    fd = os.open(dest, _atomic_rw_open_flags(), 0o600)
    try:
        with os.fdopen(fd, "w+b") as fh:
            fd = -1
            completed = False
            offset = 0
            pinned_etag: str | None = None
            expected_total: int | None = None

            for attempt in range(1, _ENGINE_DOWNLOAD_MAX_ATTEMPTS + 1):
                can_resume = offset > 0 and _is_strong_etag(pinned_etag)
                if offset > 0 and not can_resume:
                    fh.seek(0)
                    fh.truncate(0)
                    offset = 0
                    pinned_etag = None
                    expected_total = None
                req_headers = {"Range": f"bytes={offset}-"} if can_resume else None

                try:
                    resp = _engine_http_open(url, headers=req_headers) if req_headers else _engine_http_open(url)
                except urllib.error.HTTPError as exc:
                    code = getattr(exc, "code", None)
                    exc_headers = getattr(exc, "headers", None)
                    try:
                        exc.close()
                    except Exception:  # noqa: BLE001
                        pass
                    if code == 416:
                        cr_hdr = _header_get(exc_headers, "Content-Range")
                        m_416 = _CONTENT_RANGE_416_RE.fullmatch(cr_hdr.strip()) if cr_hdr else None
                        if m_416 is not None:
                            total_416 = int(m_416.group(1))
                            if (
                                offset > 0
                                and total_416 == offset
                                and (expected_total is None or total_416 == expected_total)
                                and (expected_size is None or total_416 == expected_size)
                            ):
                                completed = True
                                break
                        fh.seek(0)
                        fh.truncate(0)
                        offset = 0
                        pinned_etag = None
                        expected_total = None
                        if attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                            _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                            continue
                        break
                    if code in retryable_http_codes and attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                        _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                        continue
                    raise
                except (TimeoutError, http.client.HTTPException, urllib.error.URLError, OSError) as exc:
                    if isinstance(exc, PermissionError):
                        raise
                    if attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                        _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                        continue
                    raise

                try:
                    with resp:
                        raw_status = getattr(resp, "status", None)
                        if raw_status is None:
                            raw_status = getattr(resp, "code", 200)
                        status_code = 200 if raw_status is None else int(raw_status)
                        resp_headers = getattr(resp, "headers", None)
                        resp_etag_raw = _header_get(resp_headers, "ETag")
                        resp_etag = resp_etag_raw.strip() if isinstance(resp_etag_raw, str) else None
                        cl_val = _parse_content_length(_header_get(resp_headers, "Content-Length"))

                        if status_code == 206 and can_resume:
                            cr_hdr = _header_get(resp_headers, "Content-Range")
                            m_206 = _CONTENT_RANGE_206_RE.fullmatch(cr_hdr.strip()) if cr_hdr else None
                            valid_206 = False
                            if m_206 is not None and _is_strong_etag(resp_etag) and resp_etag == pinned_etag:
                                start_b = int(m_206.group(1))
                                end_b = int(m_206.group(2))
                                total_b = int(m_206.group(3))
                                if (
                                    start_b == offset
                                    and end_b >= start_b
                                    and total_b > end_b
                                    and (expected_total is None or total_b == expected_total)
                                    and (expected_size is None or total_b == expected_size)
                                ):
                                    expected_total = total_b
                                    valid_206 = True
                            if not valid_206:
                                fh.seek(0)
                                fh.truncate(0)
                                offset = 0
                                pinned_etag = None
                                expected_total = None
                                if attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                                    _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                                    continue
                                break
                            fh.seek(offset)
                        elif status_code == 200:
                            if expected_size is not None and cl_val is not None and cl_val > expected_size:
                                raise RuntimeError(
                                    f"download Content-Length {cl_val} exceeded expected size {expected_size}"
                                )
                            fh.seek(0)
                            fh.truncate(0)
                            offset = 0
                            pinned_etag = resp_etag if _is_strong_etag(resp_etag) else None
                            expected_total = cl_val
                        else:
                            fh.seek(0)
                            fh.truncate(0)
                            offset = 0
                            pinned_etag = None
                            expected_total = None
                            if attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                                _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                                continue
                            break

                        hard_limit = expected_size if expected_size is not None else expected_total
                        total_display = expected_size if expected_size is not None else (expected_total or 0)
                        for chunk in iter(lambda r=resp: r.read(1 << 20), b""):
                            if hard_limit is not None and offset + len(chunk) > hard_limit:
                                raise RuntimeError(
                                    f"download exceeded expected size ({offset + len(chunk)} > {hard_limit})"
                                )
                            fh.write(chunk)
                            offset += len(chunk)
                            _engine_status(
                                "downloading",
                                f"{label}: {offset >> 20} of {total_display >> 20 if total_display else '?'} MB",
                            )
                except (TimeoutError, http.client.HTTPException, urllib.error.URLError, OSError) as exc:
                    if isinstance(exc, PermissionError):
                        raise
                    if attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                        _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                        continue
                    raise

                want_len = expected_size if expected_size is not None else expected_total
                if want_len is not None and offset > want_len:
                    raise RuntimeError(f"download exceeded expected size ({offset} > {want_len})")
                if want_len is None or offset == want_len:
                    completed = True
                    break
                if attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                    if not _is_strong_etag(pinned_etag):
                        fh.seek(0)
                        fh.truncate(0)
                        offset = 0
                        pinned_etag = None
                        expected_total = None
                    _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                    continue
                break

            if not completed:
                want_len = expected_size if expected_size is not None else expected_total
                raise http.client.IncompleteRead(b"", max(0, (want_len or 0) - offset))

            fh.flush()
            os.fsync(fh.fileno())
            if os.name == "posix" and hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), 0o755)
            fh.seek(0)
            h = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
            return h.hexdigest()
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(dest)
        except OSError:
            pass
        raise


def _sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Lazy CUDA / GPU probes (torch imported ONLY inside these helpers) ────────


def _torch_cuda_major() -> int | None:
    try:
        import torch

        return int(str(torch.version.cuda).split(".")[0]) if torch.version.cuda else None
    except Exception:  # noqa: BLE001
        return None


def _driver_cuda_major() -> int | None:
    try:
        if _BIN_SUBDIR == "windows":
            cuda = ctypes.CDLL("nvcuda.dll", winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32)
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
    cleaned = validate_https_url(url, allow_private_mirror=allow_private_mirror)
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
        cleaned = validate_https_url(raw_base, allow_private_mirror=eff_private).rstrip("/")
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


# ── Pure-stdlib RFC 8032 Ed25519 verifier & signed manifest envelope gates ──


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
        cleaned_custom = validate_https_url(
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
        init_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "__init__.py")
        with open(init_path, encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r'^__version__\s*=\s*["\']([^"\']+)["\']', line.strip())
                if m:
                    return m.group(1)
    except OSError:
        pass
    return "0.1.10"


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
            raw_bytes = _engine_http_get_limited(envelope_url, max_bytes=_REMOTE_MANIFEST_ENVELOPE_MAX_BYTES)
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
    """Single authoritative 4-state resolver for bundled, remote signed R2, custom mirror, and offline air-gap modes."""
    eff_mirror = _normalize_mirror(mirror)
    eff_source = _validate_engine_source(source)
    raw_custom_base = (base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "")).strip()
    eff_private = bool(allow_private_mirror or _allow_private_mirror_env()) if raw_custom_base else False
    custom_base = validate_https_url(raw_custom_base, allow_private_mirror=eff_private).rstrip("/") if raw_custom_base else None

    bundled_doc: dict[str, Any] | None = None
    bundled_status = "ABSENT"
    bundled_ver: str | None = None
    if os.path.isfile(_ENGINE_MANIFEST_PATH):
        bundled_doc = load_engine_manifest(_ENGINE_MANIFEST_PATH)
        bundled_status = str(bundled_doc.get("status") or "").strip().upper() or "UNKNOWN"
        raw_bver = str(bundled_doc.get("engine_version") or "").strip()
        bundled_ver = raw_bver if _ENGINE_VERSION_RE.fullmatch(raw_bver) else None
    bundled_finalized = bundled_doc is not None and bundled_status in ("RELEASED", "ACTIVE")

    # Bypass #4: Strict air-gap offline mode (QF_ENGINE_OFFLINE_MANIFEST=1) — ZERO remote HTTP (incl. version.json)!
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

    # Enterprise custom --base-url / QF_ENGINE_BASE_URL mirror path
    if custom_base is not None:
        if active_pubkeys:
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
                return None, "CUSTOM_LEGACY_404"
            return None, "CUSTOM_LEGACY_NET"
        return None, "BYPASSED"

    # Bypass #3: Test global base URL override hook (_DEFAULT_ENGINE_BASE_URL != _ENGINE_SOURCES["r2"])
    if _DEFAULT_ENGINE_BASE_URL != _ENGINE_SOURCES["r2"]:
        if eff_source == "cn":
            raise ValueError(
                "Engine source 'cn' is not currently enabled (cn_base is null); "
                "use '--source auto' or '--source r2'."
            )
        return None, "BYPASSED"

    # Official R2 remote signed manifest path (State 3 / State 4a / State 4b)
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
        if target_version is not None and fetch_err == "http_404" and bundled_status != "PENDING_STAGE1_RELEASE":
            raise EngineNotInstallable(
                f"Requested engine version {target_version} was not found at {env_url} (HTTP 404)"
            )

    # State 2: Finalized bundled manifest fallback (when remote skipped, 404, or unreachable)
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

    # State 1 / Bypass #5: No finalized manifest with enabled cn_base available
    if eff_source == "cn":
        raise ValueError(
            "Engine source 'cn' is not currently enabled (no active manifest with cn_base is available); "
            "use '--source auto' or '--source r2', or pass '--base-url <https://...>'."
        )
    return None, bundled_status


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
    """Fallback for custom R2 mirrors where both signed envelope and legacy version.json return 404."""
    if not os.path.isfile(_ENGINE_MANIFEST_PATH):
        return None
    bundled_doc = load_engine_manifest(_ENGINE_MANIFEST_PATH)
    if str(bundled_doc.get("status") or "").strip().upper() not in ("RELEASED", "ACTIVE"):
        return None
    raw_bver = str(bundled_doc.get("engine_version") or "").strip()
    bundled_ver = raw_bver if _ENGINE_VERSION_RE.fullmatch(raw_bver) else None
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


# ── Pure-stdlib ELF / PE readers & zero-CUDA-host toolchain guard ────────────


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


def pe_imports(path: str | os.PathLike[str]) -> list[str]:
    """Return lowercased DLL names imported by a Windows PE image (import + delay-load tables)."""

    def read(data):
        if data[:2] != b"MZ":
            return []
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe : pe + 4] != b"PE\0\0":
            return []
        nsec, opt_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
        opt = pe + 24
        dirs = opt + (112 if struct.unpack_from("<H", data, opt)[0] == 0x20B else 96)
        secs = [struct.unpack_from("<IIII", data, opt + opt_size + 40 * i + 8) for i in range(nsec)]

        def at(rva: int) -> int:
            return next(ptr + rva - va for vsize, va, raw, ptr in secs if va <= rva < va + max(vsize, raw))

        names = []
        for index, size, name_at in ((1, 20, 12), (13, 32, 4)):
            rva = struct.unpack_from("<I", data, dirs + 8 * index)[0]
            if not rva:
                continue
            off = at(rva)
            while True:
                name_rva = struct.unpack_from("<I", data, off + name_at)[0]
                if not name_rva:
                    break
                names.append(_cstr(data, at(name_rva)).lower())
                off += size
        return names

    return _mmap_read(os.fspath(path), read) or []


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
    use_win = (_BIN_SUBDIR == "windows") if is_pe is None else bool(is_pe)
    return _ENGINE_KERNEL_WIN_RE if use_win else _ENGINE_KERNEL_RE


def _kernel_filename(major: int = 13, is_pe: bool | None = None) -> str:
    use_win = (_BIN_SUBDIR == "windows") if is_pe is None else bool(is_pe)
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
    if os.path.islink(dir_path):
        raise RuntimeError(f"quantfunc: refusing symlinked QF_KERNEL_PLUGIN_DIR: {dir_path}")
    if not os.path.isdir(dir_path):
        raise RuntimeError(f"quantfunc: QF_KERNEL_PLUGIN_DIR is not a directory: {dir_path}")
    torch_major = _torch_cuda_major()
    allow_unverified = _allow_unverified_toolchain()
    for entry in sorted(os.listdir(dir_path)):
        if not entry.lower().endswith(".dll"):
            continue
        entry_path = os.path.join(dir_path, entry)
        if os.path.islink(entry_path):
            raise RuntimeError(f"quantfunc: refusing symlinked plugin DLL: {entry_path}")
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
        elif _is_pe(entry_path):
            leaked = _host_forbidden_cuda_pe(entry_path)
            if leaked:
                raise RuntimeError(
                    f"quantfunc: non-kernel DLL ({entry_path}) in QF_KERNEL_PLUGIN_DIR has forbidden "
                    f"CUDA PE imports ({', '.join(leaked)})"
                )
    return dir_path


# ── Marker / pair management ─────────────────────────────────────────────────


def _pair_dir(m: dict[str, Any]) -> str:
    return f"{m['version']}-{m['set']}-cu{m['cuda']}"


def _read_marker(path: str) -> dict[str, Any] | None:
    name = _ENGINE_MARKER_RE.fullmatch(os.path.basename(path))
    plat = _engine_platform()
    if plat is None:
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        files = [m["host"], m["kernel"]] if plat["kernel"] else [m["host"]]
        ok = (
            name is not None
            and m["set"] == name.group(1)
            and type(m["cuda"]) is int
            and m["cuda"] == int(name.group(2))
            and _ENGINE_VERSION_RE.fullmatch(m["version"]) is not None
            and m["host"] == plat["hosts"].get(m["cuda"])
            and (
                _kernel_regex().fullmatch(m["kernel"]) is not None
                and m["kernel"].lower() == _kernel_filename(m["cuda"]).lower()
                if plat["kernel"]
                else m["kernel"] is None
            )
            and all(type(s) is int and s in _CONSUMER_SMS for s in m["sms"])
            and sorted(m["sha256"]) == sorted(files)
            and all(_ENGINE_SHA256_RE.fullmatch(h) for h in m["sha256"].values())
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return m if ok else None


def _markers(engine_dir: str | os.PathLike[str] | None = None) -> list[tuple[str, dict[str, Any]]]:
    d = _engine_bin_dir(engine_dir)
    try:
        names = sorted(n for n in os.listdir(d) if _ENGINE_MARKER_RE.fullmatch(n))
    except OSError:
        return []
    out = []
    for n in names:
        p = os.path.join(d, n)
        m = _read_marker(p)
        if m:
            out.append((p, m))
    return out


def _installed_pair(
    device_id: int | None = None,
    engine_dir: str | os.PathLike[str] | None = None,
    *,
    cuda_major: int | str | None = None,
    sm: int | str | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    dev = _validate_device_idx(device_id)
    major = _normalize_cuda_major(cuda_major) if cuda_major is not None else _torch_cuda_major()
    eff_sm = _normalize_sm(sm) if sm is not None else _gpu_sm(dev)
    mine = [(p, m) for p, m in _markers(engine_dir) if m["cuda"] == major and eff_sm in m["sms"]]
    return max(mine, key=lambda pm: _version_key(pm[1]["version"])) if mine else (None, None)


def _marker_of(
    so_path: str,
    engine_dir: str | os.PathLike[str] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    here = os.path.realpath(os.path.dirname(so_path))
    bdir = _engine_bin_dir(engine_dir)
    return next(
        ((p, m) for p, m in _markers(engine_dir) if os.path.realpath(os.path.join(bdir, _pair_dir(m))) == here),
        (None, None),
    )


def _pair_intact(m: dict[str, Any], engine_dir: str | os.PathLike[str] | None = None) -> bool:
    pair = os.path.join(_engine_bin_dir(engine_dir), _pair_dir(m))
    try:
        return all(_sha256_of(os.path.join(pair, n)) == h for n, h in m["sha256"].items())
    except OSError:
        return False


def _claim(
    bin_dir: str,
    marker: str,
    sms: list[int],
    chosen: dict[str, Any] | None = None,
    engine_dir: str | os.PathLike[str] | None = None,
) -> None:
    """Assign ownership of ``sms`` for one CUDA major to ``marker``, stripping or removing superseded pairs."""
    m_re = _ENGINE_MARKER_RE.fullmatch(os.path.basename(marker))
    assert m_re is not None
    major = int(m_re.group(2))
    want = sorted(set(sms))
    for p, m in _markers(engine_dir):
        if m["cuda"] != major or p == marker:
            continue
        left = [s for s in m["sms"] if s not in sms]
        if left == m["sms"]:
            continue
        if left:
            _engine_write_file(p, json.dumps(dict(m, sms=left)).encode("utf-8"))
        else:
            os.remove(p)
            shutil.rmtree(os.path.join(bin_dir, _pair_dir(m)), ignore_errors=True)
    if chosen is None:
        chosen = _read_marker(marker)
        if chosen is None or sorted(chosen["sms"]) == want:
            return
        chosen = dict(chosen, sms=want)
    _engine_write_file(marker, json.dumps(chosen).encode("utf-8"))


def _manifest_key(gpu_set: str, name: str) -> str:
    plat = _engine_platform()
    if plat and plat["kernel"] and name in plat["hosts"].values():
        return name
    return f"{gpu_set}/{name}"


def _resolve_kernel_for_set(
    version: str,
    gpu_set: str,
    sm: int,
    major: int,
    hashes: dict[str, str],
) -> str:
    cand = _kernel_filename(major)
    if _BIN_SUBDIR == "windows":
        prefix = f"{gpu_set}/"
        found = [
            k[len(prefix) :]
            for k in hashes
            if k.startswith(prefix) and k[len(prefix) :].lower() == cand.lower()
        ]
        if len(found) == 1:
            return found[0]
    elif _manifest_key(gpu_set, cand) in hashes:
        return cand
    raise RuntimeError(
        f"Release {version} manifest has no per-SM CUDA kernel plugin for {gpu_set} (SM {sm}, CUDA {major})"
    )


def _engine_pick_version(
    versions: dict[str, Any] | None,
    compat_version: str,
    major: int,
) -> str | None:
    """Select the newest compatible engine version, preferring ``sdk`` key with ``comfy`` fallback."""
    suffix = "-12" if major == 12 else ""
    best = best_lib = None
    for key, info_entry in (versions or {}).items():
        if not (
            isinstance(key, str)
            and _ENGINE_VERSION_RE.fullmatch(key)
            and isinstance(info_entry, dict)
            and info_entry.get("kernel_so")
        ):
            continue
        req = info_entry.get(
            "sdk" + suffix,
            info_entry.get("sdk", info_entry.get("comfy" + suffix, info_entry.get("comfy"))),
        )
        lib = info_entry.get("lib" + suffix, info_entry.get("lib", key))
        if not all(isinstance(x, str) and _ENGINE_VERSION_RE.fullmatch(x) for x in (req, lib)):
            continue
        if _version_key(req) <= _version_key(compat_version) and (
            best is None or _version_key(lib) > _version_key(best_lib)
        ):
            best, best_lib = key, lib
    return best


def _engine_sets(version: str, hashes: dict[str, str], base_url: str) -> dict[str, list[int]]:
    if "sets.json" not in hashes:
        raise RuntimeError(f"Release {version} publishes no sets.json; no engine was installed")
    raw = _engine_http_get(f"{base_url}/{version}/{_BIN_SUBDIR}/sets.json")
    if hashlib.sha256(raw).hexdigest() != hashes["sets.json"]:
        raise RuntimeError(f"Release {version} sets.json does not match its published SHA-256")
    doc = json.loads(raw)
    schema = doc.get("schema") if isinstance(doc, dict) else None
    if not (type(schema) is int and schema == _ENGINE_SETS_SCHEMA):
        raise RuntimeError(
            f"Release {version} sets.json has schema {schema!r}; expected schema {_ENGINE_SETS_SCHEMA}"
        )
    sets = doc.get("sets")
    if not (
        isinstance(sets, dict)
        and sets
        and all(
            isinstance(k, str)
            and _ENGINE_SET_RE.fullmatch(k)
            and isinstance(v, list)
            and v
            and all(type(s) is int for s in v)
            for k, v in sets.items()
        )
    ):
        raise RuntimeError(f"Release {version} sets.json has an invalid GPU-class map")
    consumer = {k: [s for s in v if s in _CONSUMER_SMS] for k, v in sets.items()}
    consumer = {k: v for k, v in consumer.items() if v}
    if not consumer:
        raise RuntimeError(f"Release {version} sets.json publishes no supported consumer GPU architectures")
    return consumer


def _install_addons(
    pair: str,
    version: str,
    info_entry: dict[str, Any],
    gpu_set: str,
    major: int,
    hashes: dict[str, str],
    base_url: str,
) -> None:
    """Install optional add-on shared libraries declared in version.json without overwriting host/kernel."""
    names = info_entry.get("addons-12" if major == 12 else "addons")
    plat = _engine_platform()
    reserved = set(plat["hosts"].values()) if plat else set()
    kpat = _kernel_regex()
    for name in names if isinstance(names, list) else ():
        if not (isinstance(name, str) and _ENGINE_ADDON_RE.fullmatch(name)) or name in reserved or kpat.fullmatch(name):
            continue
        key = _manifest_key(gpu_set, name)
        want = hashes.get(key)
        if want is None:
            continue
        dest = os.path.join(pair, name)
        part = _make_part_path(pair, name)
        try:
            if not os.path.islink(dest) and os.path.isfile(dest) and _sha256_of(dest) == want:
                _harden_posix_mode(dest, 0o755)
                continue
            if _engine_fetch_to(f"{base_url}/{version}/{_BIN_SUBDIR}/{key}", part, f"engine {version}: {name}") != want:
                raise RuntimeError(f"{key} does not match its published SHA-256")
            os.replace(part, dest)
        except Exception:  # noqa: BLE001
            for leftover in (part, dest):
                try:
                    os.remove(leftover)
                except OSError:
                    pass


@contextlib.contextmanager
def _install_lock(path: str):
    with open(path, "a+b") as fh:
        if os.name == "nt" or _BIN_SUBDIR == "windows":
            import errno
            import msvcrt

            fh.seek(0)
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.2)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX)
            yield


def _validate_release_version(
    versions: dict[str, Any] | None,
    target_version: str,
    compat_version: str,
    major: int,
) -> str:
    if not isinstance(versions, dict) or target_version not in versions:
        raise EngineNotInstallable(
            f"Requested engine version {target_version} is not published for this platform"
        )
    info_entry = versions[target_version]
    if not isinstance(info_entry, dict) or not info_entry.get("kernel_so"):
        raise EngineNotInstallable(
            f"Requested engine version {target_version} has no per-SM kernel layout"
        )
    suffix = "-12" if major == 12 else ""
    req = info_entry.get(
        "sdk" + suffix,
        info_entry.get("sdk", info_entry.get("comfy" + suffix, info_entry.get("comfy"))),
    )
    if not isinstance(req, str) or not _ENGINE_VERSION_RE.fullmatch(req):
        raise EngineNotInstallable(
            f"Requested engine version {target_version} has invalid compatibility metadata"
        )
    if _version_key(req) > _version_key(compat_version):
        raise EngineNotInstallable(
            f"Requested engine version {target_version} requires compatibility version {req} "
            f"(current: {compat_version})"
        )
    return target_version


def _resolve_base_url(
    base_url: str | None = None,
    *,
    allow_private_mirror: bool = False,
) -> str:
    raw = (base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "")).strip()
    if raw:
        eff_private = bool(allow_private_mirror or _allow_private_mirror_env())
        return validate_https_url(raw, allow_private_mirror=eff_private).rstrip("/")
    return validate_https_url(_DEFAULT_ENGINE_BASE_URL, allow_private_mirror=False).rstrip("/")


def _check_engine_update_from_source(
    *,
    base_url: str,
    plat: dict[str, Any],
    major: int,
    sm: int,
    installed: dict[str, Any] | None,
    installed_ver: str | None,
    target_version: str | None,
    engine_dir: str | os.PathLike[str] | None,
) -> UpdateInfo:
    compat_version = _engine_compat_version()
    versions = json.loads(_engine_http_get(f"{base_url}/version.json")).get(plat["key"])
    if target_version is not None:
        latest = _validate_release_version(versions, target_version, compat_version, major)
    else:
        latest = _engine_pick_version(versions, compat_version, major)
    if latest is None:
        return UpdateInfo(
            installed_version=installed_ver,
            latest_version=None,
            update_available=False,
            cuda_major=major,
            detail=f"No published release compatible with {compat_version} (CUDA {major})",
            status="unavailable",
            manifest_source="legacy_fallback",
        )
    manifest = json.loads(_engine_http_get(f"{base_url}/{latest}/verify.json"))
    if not (
        isinstance(manifest, dict)
        and isinstance(manifest.get("schema"), int)
        and 1 <= manifest["schema"] <= _ENGINE_VERIFY_SCHEMA_MAX
        and isinstance(manifest.get(plat["key"]), dict)
    ):
        raise RuntimeError(f"Release {latest} verify.json is not a recognized manifest")
    hashes = manifest[plat["key"]]
    sets = _engine_sets(latest, hashes, base_url)
    gpu_set = next((k for k, sms in sets.items() if sm in sms), None)
    if gpu_set is None:
        return UpdateInfo(
            installed_version=installed_ver,
            latest_version=latest,
            update_available=False,
            cuda_major=major,
            detail=f"No kernel plugin published for SM {sm // 10}.{sm % 10}",
            status="unavailable",
            manifest_source="legacy_fallback",
        )

    if installed is None:
        return UpdateInfo(
            installed_version=None,
            latest_version=latest,
            update_available=True,
            gpu_set=gpu_set,
            cuda_major=major,
            detail=f"Engine {latest} available for installation ({gpu_set}, CUDA {major})",
            status="update_available",
            manifest_source="legacy_fallback",
        )

    if installed_ver != latest:
        return UpdateInfo(
            installed_version=installed_ver,
            latest_version=latest,
            update_available=True,
            gpu_set=gpu_set,
            cuda_major=major,
            detail=f"Update available: {installed_ver} -> {latest} ({gpu_set}, CUDA {major})",
            status="update_available",
            manifest_source="legacy_fallback",
        )

    hashes_match = all(hashes.get(_manifest_key(gpu_set, n)) == h for n, h in installed["sha256"].items())
    intact = _pair_intact(installed, engine_dir=engine_dir)
    if not hashes_match or not intact:
        return UpdateInfo(
            installed_version=installed_ver,
            latest_version=latest,
            update_available=True,
            gpu_set=gpu_set,
            cuda_major=major,
            detail=f"SHA-256 refresh required for engine {latest} ({gpu_set}, CUDA {major})",
            status="update_available",
            manifest_source="legacy_fallback",
        )

    return UpdateInfo(
        installed_version=installed_ver,
        latest_version=latest,
        update_available=False,
        gpu_set=gpu_set,
        cuda_major=major,
        detail=f"Engine {installed_ver} is up to date ({gpu_set}, CUDA {major})",
        status="up_to_date",
        manifest_source="legacy_fallback",
    )


def _update_info_from_manifest_plan(
    m_plan: dict[str, Any],
    *,
    installed: dict[str, Any] | None,
    installed_ver: str | None,
    major: int,
    engine_dir: str | os.PathLike[str] | None,
) -> UpdateInfo:
    m_ver = m_plan["version"]
    m_set = m_plan.get("gpu_set")
    notes_url = m_plan.get("release_notes_url")
    msrc = m_plan.get("manifest_source")

    if m_plan.get("sdk_update_required"):
        req_sdk = m_plan.get("required_sdk_version")
        return UpdateInfo(
            installed_version=installed_ver,
            latest_version=m_ver,
            update_available=False,
            gpu_set=m_set,
            cuda_major=major,
            detail=(
                f"Engine {m_ver} requires QuantFunc Python SDK >= {req_sdk} "
                f"(installed: {_current_sdk_version()}); run `quantfunc update --upgrade-pkg`"
            ),
            status="sdk_update_required",
            release_notes_url=notes_url,
            required_sdk_version=req_sdk,
            manifest_source=msrc,
        )

    m_hashes = {
        m_plan["host"]["filename"]: m_plan["host"]["sha256"],
        m_plan["kernel"]["filename"]: m_plan["kernel"]["sha256"],
    }
    if installed is None:
        return UpdateInfo(
            installed_version=None,
            latest_version=m_ver,
            update_available=True,
            gpu_set=m_set,
            cuda_major=major,
            detail=f"Engine {m_ver} available from signed manifest ({m_set}, CUDA {major})",
            status="update_available",
            release_notes_url=notes_url,
            manifest_source=msrc,
        )
    if installed_ver != m_ver:
        return UpdateInfo(
            installed_version=installed_ver,
            latest_version=m_ver,
            update_available=True,
            gpu_set=m_set,
            cuda_major=major,
            detail=f"Update available: {installed_ver} -> {m_ver} ({m_set}, CUDA {major})",
            status="update_available",
            release_notes_url=notes_url,
            manifest_source=msrc,
        )
    hashes_match = all(m_hashes.get(n) == h for n, h in installed["sha256"].items())
    if not hashes_match or not _pair_intact(installed, engine_dir=engine_dir):
        return UpdateInfo(
            installed_version=installed_ver,
            latest_version=m_ver,
            update_available=True,
            gpu_set=m_set,
            cuda_major=major,
            detail=f"SHA-256 refresh required for engine {m_ver} ({m_set}, CUDA {major})",
            status="update_available",
            release_notes_url=notes_url,
            manifest_source=msrc,
        )
    return UpdateInfo(
        installed_version=installed_ver,
        latest_version=m_ver,
        update_available=False,
        gpu_set=m_set,
        cuda_major=major,
        detail=f"Engine {installed_ver} is up to date ({m_set}, CUDA {major})",
        status="up_to_date",
        release_notes_url=notes_url,
        manifest_source=msrc,
    )


def check_engine_update(
    device_idx: int = 0,
    engine_dir: str | os.PathLike[str] | None = None,
    base_url: str | None = None,
    *,
    source: str = "auto",
    allow_private_mirror: bool = False,
    mirror: str | None = None,
    version: str | None = None,
    cuda_major: int | str | None = None,
    sm: int | str | None = None,
) -> UpdateInfo:
    """Read-only check for newer or drifted engine releases without modifying disk state."""
    eff_dev = _validate_device_idx(device_idx)
    target_version = _validate_explicit_version(version)
    eff_cuda = _normalize_cuda_major(cuda_major) if cuda_major is not None else None
    eff_sm = _normalize_sm(sm) if sm is not None else None
    why = _engine_local_choice(engine_dir)
    if why:
        return UpdateInfo(
            installed_version=None,
            latest_version=None,
            update_available=False,
            detail=why,
            status="local",
        )
    sources = _resolve_engine_sources(
        source=source,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
        mirror=mirror,
    )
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
    major, chosen_sm = engine_choice(eff_dev, cuda_major=eff_cuda, sm=eff_sm)
    _, installed = _installed_pair(
        device_id=eff_dev,
        engine_dir=engine_dir,
        cuda_major=major,
        sm=chosen_sm,
    )
    installed_ver = installed["version"] if installed else None
    intact_installed_ver = (
        installed_ver if (installed is not None and _pair_intact(installed, engine_dir=engine_dir)) else None
    )

    m_plan, m_status = _resolve_effective_manifest(
        plat_key=plat["key"],
        major=major,
        sm=chosen_sm,
        mirror=mirror,
        source=source,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
        target_version=target_version,
        installed_ver=intact_installed_ver,
    )
    if m_plan is not None:
        return _update_info_from_manifest_plan(
            m_plan,
            installed=installed,
            installed_ver=installed_ver,
            major=major,
            engine_dir=engine_dir,
        )

    last_net_exc: Exception | None = None
    for idx, (_src_name, src_url, eff_priv) in enumerate(sources):
        try:
            with _private_mirror_scope(eff_priv):
                return _check_engine_update_from_source(
                    base_url=src_url,
                    plat=plat,
                    major=major,
                    sm=chosen_sm,
                    installed=installed,
                    installed_ver=installed_ver,
                    target_version=target_version,
                    engine_dir=engine_dir,
                )
        except urllib.error.HTTPError as exc:
            if getattr(exc, "code", None) == 404 and m_status == "CUSTOM_LEGACY_404":
                bundled_fb = _try_bundled_custom_fallback(
                    plat_key=plat["key"],
                    major=major,
                    sm=chosen_sm,
                    mirror=mirror,
                    source=source,
                    custom_base=src_url,
                    allow_private_mirror=eff_priv,
                    target_version=target_version,
                    installed_ver=intact_installed_ver,
                )
                if bundled_fb is not None:
                    return _update_info_from_manifest_plan(
                        bundled_fb,
                        installed=installed,
                        installed_ver=installed_ver,
                        major=major,
                        engine_dir=engine_dir,
                    )
            last_net_exc = exc
            if idx + 1 < len(sources):
                continue
            raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            if isinstance(exc, PermissionError):
                raise
            last_net_exc = exc
            if idx + 1 < len(sources):
                continue
            raise
    assert last_net_exc is not None  # pragma: no cover
    raise last_net_exc


def install_engine(
    device_idx: int | None = None,
    force: bool = False,
    engine_dir: str | os.PathLike[str] | None = None,
    base_url: str | None = None,
    *,
    source: str = "auto",
    allow_private_mirror: bool = False,
    mirror: str | None = None,
    version: str | None = None,
    cuda_major: int | str | None = None,
    sm: int | str | None = None,
) -> dict[str, Any] | None:
    """Download, verify (HTTPS + Anti-SSRF + SHA-256 + binary toolchain + pair-id), and atomically install the engine pair."""
    # Strict preflight validation BEFORE touching the filesystem (zero dir/lock creation on invalid args).
    eff_dev = _validate_device_idx(device_idx)
    target_version = _validate_explicit_version(version)
    eff_cuda = _normalize_cuda_major(cuda_major) if cuda_major is not None else None
    eff_sm = _normalize_sm(sm) if sm is not None else None
    sources = _resolve_engine_sources(
        source=source,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
        mirror=mirror,
    )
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
    why = _engine_local_choice(engine_dir)
    if why:
        _engine_status("local", why)
        return None
    major, chosen_sm = engine_choice(eff_dev, cuda_major=eff_cuda, sm=eff_sm)

    root_dir = default_engine_dir(engine_dir)
    _refuse_symlink_dir(root_dir, "engine cache root")
    bin_dir = _engine_bin_dir(engine_dir)
    _refuse_symlink_dir(bin_dir, "engine bin")
    os.makedirs(bin_dir, exist_ok=True)
    _harden_posix_mode(bin_dir, 0o755)
    with _install_lock(os.path.join(bin_dir, _ENGINE_INSTALL_LOCKFILE)):
        _, installed = _installed_pair(
            device_id=eff_dev,
            engine_dir=engine_dir,
            cuda_major=major,
            sm=chosen_sm,
        )
        intact_installed_ver = (
            installed["version"] if (installed is not None and _pair_intact(installed, engine_dir=engine_dir)) else None
        )
        m_plan, m_status = _resolve_effective_manifest(
            plat_key=plat["key"],
            major=major,
            sm=chosen_sm,
            mirror=mirror,
            source=source,
            base_url=base_url,
            allow_private_mirror=allow_private_mirror,
            target_version=target_version,
            installed_ver=intact_installed_ver,
        )
        if m_plan is not None:
            if m_plan.get("sdk_update_required"):
                req_sdk = m_plan.get("required_sdk_version")
                notes = m_plan.get("release_notes_url")
                notes_hint = f" Release notes: {notes}" if notes else ""
                raise EngineNotInstallable(
                    f"Engine {m_plan['version']} requires QuantFunc Python SDK >= {req_sdk} "
                    f"(installed: {_current_sdk_version()}). Upgrade the SDK first via "
                    f"`quantfunc update --upgrade-pkg`.{notes_hint}"
                )
            return _install_pair_from_manifest(
                bin_dir,
                force=bool(force),
                engine_dir=engine_dir,
                manifest_release=m_plan,
            )
        if m_status == "PENDING_STAGE1_RELEASE":
            _engine_status(
                "fallback",
                "engine_manifest.json status=PENDING_STAGE1_RELEASE; falling back to release mirror index",
            )
        last_net_exc: Exception | None = None
        for idx, (_src_name, src_url, eff_priv) in enumerate(sources):
            try:
                with _private_mirror_scope(eff_priv):
                    return _install_pair(
                        bin_dir,
                        eff_dev,
                        force=bool(force),
                        engine_dir=engine_dir,
                        base_url=src_url,
                        version=target_version,
                        cuda_major=major,
                        sm=chosen_sm,
                    )
            except urllib.error.HTTPError as exc:
                if getattr(exc, "code", None) == 404 and m_status == "CUSTOM_LEGACY_404":
                    bundled_fb = _try_bundled_custom_fallback(
                        plat_key=plat["key"],
                        major=major,
                        sm=chosen_sm,
                        mirror=mirror,
                        source=source,
                        custom_base=src_url,
                        allow_private_mirror=eff_priv,
                        target_version=target_version,
                        installed_ver=intact_installed_ver,
                    )
                    if bundled_fb is not None:
                        if bundled_fb.get("sdk_update_required"):
                            req_sdk = bundled_fb.get("required_sdk_version")
                            raise EngineNotInstallable(
                                f"Engine {bundled_fb['version']} requires QuantFunc Python SDK >= {req_sdk} "
                                f"(installed: {_current_sdk_version()}). Upgrade via `quantfunc update --upgrade-pkg`."
                            ) from exc
                        return _install_pair_from_manifest(
                            bin_dir,
                            force=bool(force),
                            engine_dir=engine_dir,
                            manifest_release=bundled_fb,
                        )
                last_net_exc = exc
                if idx + 1 < len(sources):
                    continue
                raise
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                if isinstance(exc, PermissionError):
                    raise
                last_net_exc = exc
                if idx + 1 < len(sources):
                    continue
                raise
        assert last_net_exc is not None  # pragma: no cover
        raise last_net_exc


def _try_reuse_cached_pair(
    *,
    bin_dir: str,
    marker: str,
    have: dict[str, Any] | None,
    force: bool,
    version: str,
    hashes_match: bool,
    sms: list[int],
    engine_dir: str | os.PathLike[str] | None,
    gpu_set: str,
    major: int,
    addons_ctx: tuple[dict[str, Any], dict[str, str], str] | None = None,
) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
    if have and not force and have["version"] == version:
        if hashes_match:
            pair_have = os.path.join(bin_dir, _pair_dir(have))
            _refuse_symlink_dir(pair_have, "engine pair")
            if _pair_intact(have, engine_dir=engine_dir):
                _harden_posix_mode(pair_have, 0o755)
                for n in have["sha256"]:
                    _harden_posix_mode(os.path.join(pair_have, n), 0o755)
                _harden_posix_mode(marker, 0o644)
                _claim(bin_dir, marker, sms, engine_dir=engine_dir)
                if addons_ctx is not None:
                    _install_addons(pair_have, version, addons_ctx[0], gpu_set, major, addons_ctx[1], addons_ctx[2])
                _cleanup_stale(pair_have)
                _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
                return have, None, have
        return None, version, None
    return None, None, have


def _verify_and_commit_installed_pair(
    *,
    bin_dir: str,
    pair: str,
    marker: str,
    m: dict[str, Any],
    order: list[str],
    part_by_name: dict[str, str],
    have: dict[str, Any] | None,
    known_bad: str | None,
    engine_dir: str | os.PathLike[str] | None,
    host: str,
    kernel: str | None,
    version: str,
    gpu_set: str,
    major: int,
    sms: list[int],
    addons_ctx: tuple[dict[str, Any], dict[str, str], str] | None = None,
    authenticode_policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    backups: dict[str, str] = {}
    stales: dict[str, str] = {}
    replaced: list[str] = []
    rollback_failed = False
    try:
        host_part = part_by_name[host]
        if kernel:
            kernel_part = part_by_name[kernel]
            if _BIN_SUBDIR == "windows":
                host_cuda = _host_forbidden_cuda_pe(host_part)
                if host_cuda:
                    raise RuntimeError(
                        f"Release {version} host library unexpectedly imports CUDA ({', '.join(host_cuda)}); "
                        "PC Engine host must have zero CUDA PE imports"
                    )
            else:
                host_cuda = _host_forbidden_cuda(host_part)
                if host_cuda:
                    raise RuntimeError(
                        f"Release {version} host library unexpectedly links CUDA ({', '.join(host_cuda)}); "
                        "PC Engine host must have zero CUDA DT_NEEDED imports"
                    )
                ids = [elf_pair_id(host_part), elf_pair_id(kernel_part)]
                if ids[0] is None or ids[0] != ids[1]:
                    raise RuntimeError(
                        f"Release {version} host and kernel libraries are not from one build "
                        f"(pair ids {ids[0]} / {ids[1]}); nothing was installed"
                    )
        if _BIN_SUBDIR == "windows" and _IS_WINDOWS:
            req_auth, expected_org = _resolve_windows_authenticode_policy(authenticode_policy)
            if req_auth:
                win_parts = (host_part, part_by_name[kernel]) if kernel else (host_part,)
                for bin_part in win_parts:
                    ok_auth, auth_msg = verify_windows_authenticode(bin_part, expected_org=expected_org)
                    if ok_auth is not True:
                        raise RuntimeError(
                            f"Release {version} Windows Authenticode verification failed for "
                            f"{os.path.basename(bin_part)}: {auth_msg}"
                        )
        for n in order:
            dst = os.path.join(pair, n)
            if os.path.exists(dst):
                bak = os.path.join(pair, f".{n}.bak-{os.getpid()}-{secrets.token_hex(6)}")
                shutil.copy2(dst, bak)
                _harden_posix_mode(bak, 0o755)
                backups[n] = bak
        for n in order:
            part_path = part_by_name[n]
            dst = os.path.join(pair, n)
            try:
                os.replace(part_path, dst)
                replaced.append(n)
            except PermissionError:
                if _BIN_SUBDIR != "windows" or not os.path.exists(dst):
                    raise
                stale = os.path.join(pair, f".{n}.stale-{os.getpid()}-{secrets.token_hex(4)}")
                try:
                    os.rename(dst, stale)
                except PermissionError as rename_exc:
                    raise PermissionError(
                        f"Cannot replace locked Windows engine binary {dst}: "
                        "close all running Python/QuantFunc processes and re-run `quantfunc update --engine-only`."
                    ) from rename_exc
                stales[n] = stale
                replaced.append(n)
                os.replace(part_path, dst)
        info_entry, hashes, addons_base = addons_ctx if addons_ctx is not None else ({}, {}, "")
        _install_addons(pair, version, info_entry, gpu_set, major, hashes, addons_base)
        _claim(bin_dir, marker, sms, chosen=m, engine_dir=engine_dir)
    except Exception as exc:
        for n in reversed(replaced):
            dst = os.path.join(pair, n)
            bak = backups.get(n)
            stale = stales.get(n)
            try:
                if stale is not None and os.path.exists(stale):
                    if os.path.exists(dst):
                        os.remove(dst)
                    os.rename(stale, dst)
                    stales.pop(n, None)
                elif bak is not None and os.path.exists(bak):
                    os.replace(bak, dst)
                    _harden_posix_mode(dst, 0o755)
                elif os.path.exists(dst):
                    os.remove(dst)
            except OSError:
                rollback_failed = True
        if rollback_failed:
            try:
                os.remove(marker)
            except OSError:
                pass
            raise RuntimeError(
                console_safe(
                    f"Engine {version} update failed ({type(exc).__name__}: {exc}) and rollback failed; "
                    "stale marker removed"
                )
            ) from exc
        if known_bad:
            raise RuntimeError(
                console_safe(
                    f"Installed engine {known_bad} no longer matches SHA-256 and re-download failed "
                    f"({type(exc).__name__}: {exc}); existing installation preserved"
                )
            ) from exc
        raise
    finally:
        for p in list(part_by_name.values()) + list(backups.values()) + list(stales.values()):
            try:
                os.remove(p)
            except OSError:
                pass

    keep = {_pair_dir(m), have and _pair_dir(have)}
    for d in os.listdir(bin_dir):
        p_match = _ENGINE_PAIR_RE.fullmatch(d)
        if p_match and p_match.group(2) == gpu_set and int(p_match.group(3)) == major and d not in keep:
            shutil.rmtree(os.path.join(bin_dir, d), ignore_errors=True)
    _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
    return m


def _install_pair_from_manifest(
    bin_dir: str,
    *,
    force: bool,
    engine_dir: str | os.PathLike[str] | None,
    manifest_release: dict[str, Any],
) -> dict[str, Any]:
    """Install host+kernel pair directly from signed static ``engine_manifest.json`` entries."""
    _engine_status("checking")
    version = manifest_release["version"]
    gpu_set = manifest_release["gpu_set"]
    major = int(manifest_release["cuda_major"])
    sms = list(manifest_release["sms"])
    host_entry = manifest_release["host"]
    kernel_entry = manifest_release["kernel"]
    host = host_entry["filename"]
    kernel = kernel_entry["filename"]
    expected_hashes = {host: host_entry["sha256"], kernel: kernel_entry["sha256"]}
    marker = os.path.join(bin_dir, f".engine-{gpu_set}-cu{major}.json")
    have = _read_marker(marker)
    addons_ctx = (
        dict(manifest_release.get("addons_info") or {}),
        dict(manifest_release.get("addons_hashes") or {}),
        str(manifest_release.get("addons_base_url") or ""),
    )
    reused, known_bad, have = _try_reuse_cached_pair(
        bin_dir=bin_dir,
        marker=marker,
        have=have,
        force=force,
        version=version,
        hashes_match=bool(have and all(expected_hashes.get(n) == h for n, h in have["sha256"].items())),
        sms=sms,
        engine_dir=engine_dir,
        gpu_set=gpu_set,
        major=major,
        addons_ctx=addons_ctx,
    )
    if reused is not None:
        return reused

    pair = os.path.join(bin_dir, f"{version}-{gpu_set}-cu{major}")
    _refuse_symlink_dir(pair, "engine pair")
    os.makedirs(pair, exist_ok=True)
    _harden_posix_mode(pair, 0o755)
    _cleanup_stale(pair)
    got: dict[str, str] = {}
    part_by_name: dict[str, str] = {}
    m = {
        "version": version,
        "set": gpu_set,
        "cuda": major,
        "sms": sms,
        "host": host,
        "kernel": kernel,
        "sha256": got,
    }
    use_priv = bool(manifest_release.get("allow_private_mirror", False))
    try:
        with _private_mirror_scope(use_priv):
            for entry in (host_entry, kernel_entry):
                name = entry["filename"]
                want_sha = entry["sha256"]
                want_size = int(entry["size_bytes"])
                part_path = _make_part_path(pair, name)
                part_by_name[name] = part_path
                urls = entry["urls"]
                last_exc: Exception | None = None
                fetched_sha: str | None = None
                for u_idx, (_s_name, u_url) in enumerate(urls):
                    try:
                        fetched_sha = _engine_fetch_to(
                            u_url,
                            part_path,
                            f"engine {version}: {name}",
                            expected_size=want_size,
                        )
                        break
                    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                        if isinstance(exc, PermissionError):
                            raise
                        last_exc = exc
                        if u_idx + 1 >= len(urls):
                            raise
                if fetched_sha is None:  # pragma: no cover
                    assert last_exc is not None
                    raise last_exc
                got_size = os.path.getsize(part_path)
                if got_size != want_size:
                    raise RuntimeError(
                        f"{name} size {got_size} does not match manifest size_bytes {want_size} (refusing fallback)"
                    )
                if fetched_sha != want_sha:
                    raise RuntimeError(f"{name} does not match its manifest SHA-256 (download corrupt or tampered)")
                got[name] = fetched_sha
    except Exception:
        for p in part_by_name.values():
            try:
                os.remove(p)
            except OSError:
                pass
        raise

    return _verify_and_commit_installed_pair(
        bin_dir=bin_dir,
        pair=pair,
        marker=marker,
        m=m,
        order=[kernel, host],
        part_by_name=part_by_name,
        have=have,
        known_bad=known_bad,
        engine_dir=engine_dir,
        host=host,
        kernel=kernel,
        version=version,
        gpu_set=gpu_set,
        major=major,
        sms=sms,
        addons_ctx=addons_ctx,
        authenticode_policy=manifest_release.get("windows_authenticode"),
    )


def _install_pair(
    bin_dir: str,
    device_idx: int,
    *,
    force: bool,
    engine_dir: str | os.PathLike[str] | None,
    base_url: str,
    version: str | None = None,
    cuda_major: int | None = None,
    sm: int | None = None,
) -> dict[str, Any]:
    _engine_status("checking")
    if cuda_major is not None and sm is not None:
        major, chosen_sm = int(cuda_major), int(sm)
    else:
        major, chosen_sm = engine_choice(device_idx, cuda_major=cuda_major, sm=sm)
    compat_version = _engine_compat_version()
    plat = _engine_platform()
    assert plat is not None
    versions = json.loads(_engine_http_get(f"{base_url}/version.json")).get(plat["key"])
    if version is not None:
        resolved_version = _validate_release_version(versions, version, compat_version, major)
    else:
        resolved_version = _engine_pick_version(versions, compat_version, major)
    if resolved_version is None:
        raise EngineNotInstallable(
            f"No published QuantFunc engine with per-SM layout is compatible with {compat_version} (CUDA {major})"
        )
    version = resolved_version
    manifest = json.loads(_engine_http_get(f"{base_url}/{version}/verify.json"))
    if not (
        isinstance(manifest, dict)
        and isinstance(manifest.get("schema"), int)
        and 1 <= manifest["schema"] <= _ENGINE_VERIFY_SCHEMA_MAX
        and isinstance(manifest.get(plat["key"]), dict)
    ):
        raise RuntimeError(f"Release {version} verify.json is not a recognized manifest")
    hashes = manifest[plat["key"]]
    sets = _engine_sets(version, hashes, base_url)
    gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)
    if gpu_set is None:
        published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
        raise EngineNotInstallable(
            f"No QuantFunc engine is published for SM {chosen_sm // 10}.{chosen_sm % 10}; "
            f"release {version} publishes SM {published}"
        )
    host = plat["hosts"][major]
    marker = os.path.join(bin_dir, f".engine-{gpu_set}-cu{major}.json")
    have = _read_marker(marker)
    addons_ctx = (versions[version], hashes, base_url)
    reused, known_bad, have = _try_reuse_cached_pair(
        bin_dir=bin_dir,
        marker=marker,
        have=have,
        force=force,
        version=version,
        hashes_match=bool(have and all(hashes.get(_manifest_key(gpu_set, n)) == h for n, h in have["sha256"].items())),
        sms=sets[gpu_set],
        engine_dir=engine_dir,
        gpu_set=gpu_set,
        major=major,
        addons_ctx=addons_ctx,
    )
    if reused is not None:
        return reused

    kernel = _resolve_kernel_for_set(version, gpu_set, chosen_sm, major, hashes) if plat["kernel"] else None
    pair = os.path.join(bin_dir, f"{version}-{gpu_set}-cu{major}")
    _refuse_symlink_dir(pair, "engine pair")
    os.makedirs(pair, exist_ok=True)
    _harden_posix_mode(pair, 0o755)
    _cleanup_stale(pair)
    got: dict[str, str] = {}
    part_by_name: dict[str, str] = {}
    m = {
        "version": version,
        "set": gpu_set,
        "cuda": major,
        "sms": sets[gpu_set],
        "host": host,
        "kernel": kernel,
        "sha256": got,
    }
    try:
        for name in ((host, kernel) if kernel else (host,)):
            key = _manifest_key(gpu_set, name)
            if not _ENGINE_SHA256_RE.fullmatch(str(hashes.get(key, ""))):
                raise RuntimeError(f"Release {version} manifest has no SHA-256 for {key}")
            part_path = _make_part_path(pair, name)
            part_by_name[name] = part_path
            got[name] = _engine_fetch_to(
                f"{base_url}/{version}/{_BIN_SUBDIR}/{key}",
                part_path,
                f"engine {version}: {name}",
            )
            if got[name] != hashes[key]:
                raise RuntimeError(f"{key} does not match its published SHA-256 (download corrupt or tampered)")
    except Exception:
        for p in part_by_name.values():
            try:
                os.remove(p)
            except OSError:
                pass
        raise

    return _verify_and_commit_installed_pair(
        bin_dir=bin_dir,
        pair=pair,
        marker=marker,
        m=m,
        order=([kernel] if kernel else []) + [host],
        part_by_name=part_by_name,
        have=have,
        known_bad=known_bad,
        engine_dir=engine_dir,
        host=host,
        kernel=kernel,
        version=version,
        gpu_set=gpu_set,
        major=major,
        sms=sets[gpu_set],
        addons_ctx=addons_ctx,
        authenticode_policy=None,
    )


def _cleanup_stale(pair_dir: str) -> None:
    for stale_fn in os.listdir(pair_dir):
        if _ENGINE_STALE_RE.fullmatch(stale_fn):
            stale_p = os.path.join(pair_dir, stale_fn)
            if os.path.islink(stale_p) or not os.path.isfile(stale_p):
                continue
            try:
                os.remove(stale_p)
            except OSError:
                pass


# ── Deprecated background installer shims & offline load diagnostics ─────────


def start_engine_install(
    device_idx: int | None = None,
    engine_dir: str | os.PathLike[str] | None = None,
    base_url: str | None = None,
) -> threading.Thread:
    """Deprecated no-op compatibility shim; automatic background downloads are permanently disabled."""
    _ = (device_idx, engine_dir, base_url)
    warnings.warn(
        "quantfunc.start_engine_install() is deprecated and performs no network download; "
        "run `quantfunc update` or call `quantfunc.install_engine()` explicitly.",
        DeprecationWarning,
        stacklevel=2,
    )
    t = threading.Thread(target=lambda: None, name="qf-engine-install-noop", daemon=True)
    t.start()
    return t


def _engine_load_failed(
    so_path: str,
    err: BaseException,
    *,
    engine_dir: str | os.PathLike[str] | None = None,
    trigger_reinstall: bool = False,
) -> str:
    """Format an offline fail-closed diagnostic on CDLL failure without deleting markers or downloading."""
    if trigger_reinstall:
        warnings.warn(
            "trigger_reinstall=True is deprecated and ignored; "
            "run `quantfunc update --force` to reinstall the native engine.",
            DeprecationWarning,
            stacklevel=2,
        )
    detail = str(err)[:400]
    _mpath, m = _marker_of(so_path, engine_dir=engine_dir)
    _engine_status("failed", detail)
    if not m:
        return (
            f"the engine library failed to load: {detail}. "
            "Run `quantfunc update --force` to reinstall the native engine."
        )
    return (
        f"the engine library {m['version']} failed to load: {detail}. "
        "Automatic re-download is disabled; run `quantfunc update --force` "
        "(or `quantfunc install-engine --force`) after checking your NVIDIA driver and GPU."
    )


def _engine_load_ok(
    so_path: str,
    *,
    engine_dir: str | os.PathLike[str] | None = None,
) -> None:
    """Compatibility no-op retained after removing legacy automatic reinstall sentinels."""
    _ = (so_path, engine_dir)


# ── Resolution & toolchain compatibility check ───────────────────────────────


def _local_host_names(plat: dict[str, Any] | None) -> list[str]:
    names: list[str] = []
    if plat is not None:
        preferred = plat["hosts"].get(_torch_cuda_major())
        if preferred:
            names.append(preferred)
    if _LIB_BASENAME not in names:
        names.append(_LIB_BASENAME)
    return names


def has_ready_so(
    device_id: int | None = None,
    engine_dir: str | os.PathLike[str] | None = None,
) -> bool:
    """Read-only probe mirroring ``resolve_so_path`` priority without downloading or deleting markers."""
    try:
        override = os.environ.get(_ENV_SO_OVERRIDE, "").strip()
        if override:
            return os.path.isfile(override)
        root_dir = default_engine_dir(engine_dir)
        if os.path.islink(root_dir):
            return False
        bin_dir = _engine_bin_dir(engine_dir)
        if os.path.islink(bin_dir):
            return False
        plat = _engine_platform()
        local = _has_local_build_lock(engine_dir)
        if local or plat is None:
            names = _local_host_names(plat)
            return any(
                os.path.isfile(os.path.join(d, name))
                for name in names
                for d in (bin_dir, root_dir)
            )
        _, m = _installed_pair(device_id=device_id, engine_dir=engine_dir)
        if not m:
            return False
        pair = os.path.join(bin_dir, _pair_dir(m))
        if os.path.islink(pair):
            return False
        return _pair_intact(m, engine_dir=engine_dir)
    except OSError:
        return False


def resolve_so_path(
    device_id: int | None = None,
    engine_dir: str | os.PathLike[str] | None = None,
    *,
    trigger_self_heal: bool = False,
) -> str:
    """Resolve the verified engine host library path offline; removes corrupt markers and fails closed."""
    if trigger_self_heal:
        warnings.warn(
            "resolve_so_path(trigger_self_heal=True) is deprecated and performs no network download; "
            "run `quantfunc update` or `quantfunc install-engine` explicitly.",
            DeprecationWarning,
            stacklevel=2,
        )
    override = os.environ.get(_ENV_SO_OVERRIDE, "").strip()
    if override:
        if not os.path.isfile(override):
            raise RuntimeError(f"quantfunc: {_ENV_SO_OVERRIDE} names {override!r}, which is not an existing file")
        return os.path.realpath(override)
    root_dir = default_engine_dir(engine_dir)
    _refuse_symlink_dir(root_dir, "engine cache root")
    bin_dir = _engine_bin_dir(engine_dir)
    _refuse_symlink_dir(bin_dir, "engine bin")
    plat = _engine_platform()
    local = _has_local_build_lock(engine_dir)
    if local or plat is None:
        names = _local_host_names(plat)
        for name in names:
            for d in (bin_dir, root_dir):
                cand = os.path.join(d, name)
                if os.path.isfile(cand):
                    return os.path.realpath(cand)
        raise RuntimeError(
            f"quantfunc: no engine library found in {bin_dir}; run `quantfunc update` "
            f"(or `quantfunc install-engine`) or set {_ENV_SO_OVERRIDE}=<abs path>"
        )
    mpath, m = _installed_pair(device_id=device_id, engine_dir=engine_dir)
    if m and mpath:
        pair = os.path.join(bin_dir, _pair_dir(m))
        _refuse_symlink_dir(pair, "engine pair")
        if _pair_intact(m, engine_dir=engine_dir):
            _harden_posix_mode(bin_dir, 0o755)
            _harden_posix_mode(pair, 0o755)
            for n in m["sha256"]:
                _harden_posix_mode(os.path.join(pair, n), 0o755)
            return os.path.realpath(os.path.join(pair, m["host"]))
        try:
            os.remove(mpath)
        except OSError:
            pass
        _engine_status("offline_corrupt", f"engine {m['version']} failed SHA-256 verification on disk")
        raise RuntimeError(
            f"quantfunc: installed engine {m['version']} failed SHA-256 verification on disk "
            "(corrupt marker removed); run `quantfunc update --force` (or `quantfunc install-engine --force`)."
        )
    state, detail = engine_install_status()
    if state in ("checking", "downloading"):
        raise RuntimeError(f"quantfunc: engine library is still downloading ({detail}); retry once complete")
    raise RuntimeError(
        f"quantfunc: no QuantFunc engine is installed in {bin_dir} "
        f"({state}{f': {detail}' if detail else ''}); "
        f"run `quantfunc update` (or `quantfunc install-engine`) or set {_ENV_SO_OVERRIDE}=<abs path>."
    )


def _find_kernel_in_dir(d: str, want: str, pat, is_pe: bool) -> str | None:
    try:
        entries = sorted(n for n in os.listdir(d) if pat.fullmatch(n) and os.path.isfile(os.path.join(d, n)))
    except OSError:
        return None
    for n in entries:
        if (n.lower() == want.lower()) if is_pe else (n == want):
            return os.path.join(d, n)
    return None


def _select_kernel_plugin(
    so_path: str,
    *,
    engine_dir: str | os.PathLike[str] | None = None,
) -> str | None:
    is_pe = _is_pe(so_path)
    want = _kernel_filename(_host_cuda_major(so_path, is_pe), is_pe)
    pat = _kernel_regex(is_pe)
    so_dir = os.path.dirname(os.path.realpath(so_path))
    env_dir = os.environ.get(_ENV_KERNEL_PLUGIN_DIR, "").strip()
    if env_dir:
        safe_dir = validate_plugin_dir(env_dir)
        found = _find_kernel_in_dir(safe_dir, want, pat, is_pe)
        if found is not None:
            return found
    _, marker = _marker_of(so_path, engine_dir=engine_dir)
    if marker and marker.get("kernel") and (
        marker["kernel"].lower() == want.lower() if is_pe else marker["kernel"] == want
    ):
        p = os.path.join(so_dir, marker["kernel"])
        if os.path.isfile(p):
            return p
    return _find_kernel_in_dir(so_dir, want, pat, is_pe)


def assert_toolchain_compatible(so_path: str | os.PathLike[str]) -> None:
    """Fail-closed CUDA toolchain guard (zero-CUDA host + per-SM kernel plugin match)."""
    env_plugin_dir = os.environ.get(_ENV_KERNEL_PLUGIN_DIR, "").strip()
    if env_plugin_dir:
        validate_plugin_dir(env_plugin_dir)
    if _allow_unverified_toolchain():
        return
    path_str = os.fspath(so_path)
    torch_major = _torch_cuda_major()
    is_elf, is_pe = _is_elf(path_str), _is_pe(path_str)
    if not is_elf and not is_pe:
        raise RuntimeError(
            f"quantfunc: refusing to load {path_str} — expected Linux ELF or Windows PE engine binary "
            f"(torch CUDA={torch_major or 'none'}; set {_ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1 only if verified)"
        )
    leaked = _host_forbidden_cuda(path_str) if is_elf else _host_forbidden_cuda_pe(path_str)
    if leaked:
        kind = "DT_NEEDED" if is_elf else "PE"
        raise RuntimeError(
            f"quantfunc: refusing to load host library ({path_str}) — forbidden CUDA {kind} imports "
            f"({', '.join(leaked)}); CUDA must live exclusively in the per-SM kernel plugin"
        )
    target_bin = _select_kernel_plugin(path_str)
    if target_bin is None:
        want_name = _kernel_filename(_host_cuda_major(path_str, is_pe), is_pe)
        raise RuntimeError(
            f"quantfunc: refusing to load — missing per-SM CUDA kernel plugin ({want_name}) beside {path_str}"
        )
    so_major = _so_cuda_major(target_bin)
    if torch_major is None or so_major is None:
        raise RuntimeError(
            f"quantfunc: refusing to load — cannot verify CUDA toolchain match "
            f"(torch CUDA={torch_major or 'none'}, kernel plugin CUDA={so_major or 'unknown'} from {target_bin})"
        )
    if torch_major != so_major:
        raise RuntimeError(
            f"quantfunc: refusing to load — CUDA toolchain mismatch "
            f"(torch CUDA {torch_major} vs kernel plugin CUDA {so_major} in {target_bin})"
        )


# ── Native Windows WinVerifyTrust & Crypt32 Authenticode verifier (0 shell) ──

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
    expected_org: str = _EXPECTED_WINDOWS_ORG,
    windll: Any | None = None,
    is_windows: bool | None = None,
) -> tuple[bool | None, str]:
    """Verify Windows PE Authenticode signature, chain, timestamp, and signer org via native Win32 ctypes."""
    win_host = _IS_WINDOWS if is_windows is None else bool(is_windows)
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


__all__ = [
    "ENGINE_COMPAT_VERSION",
    "UpdateInfo",
    "default_engine_dir",
    "validate_https_url",
    "validate_plugin_dir",
    "engine_choice",
    "check_engine_update",
    "install_engine",
    "start_engine_install",
    "engine_install_status",
    "has_ready_so",
    "resolve_so_path",
    "elf_needed",
    "pe_imports",
    "elf_pair_id",
    "assert_toolchain_compatible",
    "load_engine_manifest",
    "validate_engine_manifest",
    "verify_signed_manifest_envelope",
    "build_manifest_direct_urls",
    "resolve_manifest_release",
    "verify_windows_authenticode",
]
