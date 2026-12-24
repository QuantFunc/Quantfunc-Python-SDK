"""L0 SSRF-safe HTTPS fetch, engine install/update orchestration, and toolchain validation."""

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

from . import atomic_store as _a
from . import binary_inspect as _b
from . import manifest as _m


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
        if eff in _m._CLOUD_METADATA_IPS or eff.is_link_local or eff.is_multicast or eff.is_unspecified:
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
    if cleaned in _m._CLOUD_METADATA_HOSTS or cleaned.endswith(".metadata.google.internal"):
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
        if _m._NUMERIC_IPV4_HOST_RE.fullmatch(cleaned):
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
        _validate_redirect_url(resolved, allow_private_mirror=_m._ALLOW_PRIVATE_MIRROR_CTX.get())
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
    allow_private = _m._ALLOW_PRIVATE_MIRROR_CTX.get()
    validate_https_url(url, allow_private_mirror=allow_private)
    handlers: list[Any] = []
    if allow_private:
        handlers.append(urllib.request.ProxyHandler({}))
    handlers.append(_SafeHTTPSHandler(allow_private_mirror=allow_private))
    handlers.append(_HttpsOnlyRedirectHandler)
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", _ENGINE_HTTP_USER_AGENT)]
    req_target: Any = urllib.request.Request(url, headers=dict(headers)) if headers else url
    resp = opener.open(req_target, timeout=_m._ENGINE_HTTP_TIMEOUT_S)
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
    fd = os.open(dest, _a._atomic_rw_open_flags(), 0o600)
    try:
        with os.fdopen(fd, "w+b") as fh:
            fd = -1
            completed = False
            offset = 0
            pinned_etag: str | None = None
            expected_total: int | None = None

            for attempt in range(1, _m._ENGINE_DOWNLOAD_MAX_ATTEMPTS + 1):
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
                        m_416 = _m._CONTENT_RANGE_416_RE.fullmatch(cr_hdr.strip()) if cr_hdr else None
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
                        if attempt < _m._ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                            _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                            continue
                        break
                    if code in retryable_http_codes and attempt < _m._ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                        _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                        continue
                    raise
                except (TimeoutError, http.client.HTTPException, urllib.error.URLError, OSError) as exc:
                    if isinstance(exc, PermissionError):
                        raise
                    if attempt < _m._ENGINE_DOWNLOAD_MAX_ATTEMPTS:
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
                            m_206 = _m._CONTENT_RANGE_206_RE.fullmatch(cr_hdr.strip()) if cr_hdr else None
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
                                if attempt < _m._ENGINE_DOWNLOAD_MAX_ATTEMPTS:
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
                            if attempt < _m._ENGINE_DOWNLOAD_MAX_ATTEMPTS:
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
                            _m._engine_status(
                                "downloading",
                                f"{label}: {offset >> 20} of {total_display >> 20 if total_display else '?'} MB",
                            )
                except (TimeoutError, http.client.HTTPException, urllib.error.URLError, OSError) as exc:
                    if isinstance(exc, PermissionError):
                        raise
                    if attempt < _m._ENGINE_DOWNLOAD_MAX_ATTEMPTS:
                        _sleep(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])
                        continue
                    raise

                want_len = expected_size if expected_size is not None else expected_total
                if want_len is not None and offset > want_len:
                    raise RuntimeError(f"download exceeded expected size ({offset} > {want_len})")
                if want_len is None or offset == want_len:
                    completed = True
                    break
                if attempt < _m._ENGINE_DOWNLOAD_MAX_ATTEMPTS:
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


def _pair_dir(m: dict[str, Any]) -> str:
    return f"{m['version']}-{m['set']}-cu{m['cuda']}"


def _read_marker(path: str) -> dict[str, Any] | None:
    name = _m._ENGINE_MARKER_RE.fullmatch(os.path.basename(path))
    plat = _m._engine_platform()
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
            and _m._ENGINE_VERSION_RE.fullmatch(m["version"]) is not None
            and m["host"] == plat["hosts"].get(m["cuda"])
            and (
                _b._kernel_regex().fullmatch(m["kernel"]) is not None
                and m["kernel"].lower() == _b._kernel_filename(m["cuda"]).lower()
                if plat["kernel"]
                else m["kernel"] is None
            )
            and all(type(s) is int and s in _m._CONSUMER_SMS for s in m["sms"])
            and sorted(m["sha256"]) == sorted(files)
            and all(_m._ENGINE_SHA256_RE.fullmatch(h) for h in m["sha256"].values())
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return m if ok else None


def _markers(engine_dir: str | os.PathLike[str] | None = None) -> list[tuple[str, dict[str, Any]]]:
    d = _m._engine_bin_dir(engine_dir)
    try:
        names = sorted(n for n in os.listdir(d) if _m._ENGINE_MARKER_RE.fullmatch(n))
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
    dev = _m._validate_device_idx(device_id)
    major = _m._normalize_cuda_major(cuda_major) if cuda_major is not None else _m._torch_cuda_major()
    eff_sm = _m._normalize_sm(sm) if sm is not None else _m._gpu_sm(dev)
    mine = [(p, m) for p, m in _markers(engine_dir) if m["cuda"] == major and eff_sm in m["sms"]]
    return max(mine, key=lambda pm: _m._version_key(pm[1]["version"])) if mine else (None, None)


def _marker_of(
    so_path: str,
    engine_dir: str | os.PathLike[str] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    here = os.path.realpath(os.path.dirname(so_path))
    bdir = _m._engine_bin_dir(engine_dir)
    return next(
        ((p, m) for p, m in _markers(engine_dir) if os.path.realpath(os.path.join(bdir, _pair_dir(m))) == here),
        (None, None),
    )


def _pair_intact(m: dict[str, Any], engine_dir: str | os.PathLike[str] | None = None) -> bool:
    root_dir = _m.default_engine_dir(engine_dir)
    if os.path.islink(root_dir):
        return False
    bin_dir = _m._engine_bin_dir(engine_dir)
    if os.path.islink(bin_dir):
        return False
    pair = os.path.join(bin_dir, _pair_dir(m))
    if os.path.islink(pair):
        return False
    try:
        for n, h in m["sha256"].items():
            fp = os.path.join(pair, n)
            if os.path.islink(fp):
                return False
            if _a._sha256_of(fp) != h:
                return False
        return True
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
    m_re = _m._ENGINE_MARKER_RE.fullmatch(os.path.basename(marker))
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
            _a._engine_write_file(p, json.dumps(dict(m, sms=left)).encode("utf-8"))
        else:
            os.remove(p)
            shutil.rmtree(os.path.join(bin_dir, _pair_dir(m)), ignore_errors=True)
    if chosen is None:
        chosen = _read_marker(marker)
        if chosen is None or sorted(chosen["sms"]) == want:
            return
        chosen = dict(chosen, sms=want)
    _a._engine_write_file(marker, json.dumps(chosen).encode("utf-8"))


def _manifest_key(gpu_set: str, name: str) -> str:
    plat = _m._engine_platform()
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
    cand = _b._kernel_filename(major)
    if _m._BIN_SUBDIR == "windows":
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
            and _m._ENGINE_VERSION_RE.fullmatch(key)
            and isinstance(info_entry, dict)
            and info_entry.get("kernel_so")
        ):
            continue
        req = info_entry.get(
            "sdk" + suffix,
            info_entry.get("sdk", info_entry.get("comfy" + suffix, info_entry.get("comfy"))),
        )
        lib = info_entry.get("lib" + suffix, info_entry.get("lib", key))
        if not all(isinstance(x, str) and _m._ENGINE_VERSION_RE.fullmatch(x) for x in (req, lib)):
            continue
        if _m._version_key(req) <= _m._version_key(compat_version) and (
            best is None or _m._version_key(lib) > _m._version_key(best_lib)
        ):
            best, best_lib = key, lib
    return best


def _engine_sets(version: str, hashes: dict[str, str], base_url: str) -> dict[str, list[int]]:
    if "sets.json" not in hashes:
        raise RuntimeError(f"Release {version} publishes no sets.json; no engine was installed")
    raw = _engine_http_get(f"{base_url}/{version}/{_m._BIN_SUBDIR}/sets.json")
    if hashlib.sha256(raw).hexdigest() != hashes["sets.json"]:
        raise RuntimeError(f"Release {version} sets.json does not match its published SHA-256")
    doc = json.loads(raw)
    schema = doc.get("schema") if isinstance(doc, dict) else None
    if not (type(schema) is int and schema == _m._ENGINE_SETS_SCHEMA):
        raise RuntimeError(
            f"Release {version} sets.json has schema {schema!r}; expected schema {_m._ENGINE_SETS_SCHEMA}"
        )
    sets = doc.get("sets")
    if not (
        isinstance(sets, dict)
        and sets
        and all(
            isinstance(k, str)
            and _m._ENGINE_SET_RE.fullmatch(k)
            and isinstance(v, list)
            and v
            and all(type(s) is int for s in v)
            for k, v in sets.items()
        )
    ):
        raise RuntimeError(f"Release {version} sets.json has an invalid GPU-class map")
    consumer = {k: [s for s in v if s in _m._CONSUMER_SMS] for k, v in sets.items()}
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
    plat = _m._engine_platform()
    reserved = set(plat["hosts"].values()) if plat else set()
    kpat = _b._kernel_regex()
    for name in names if isinstance(names, list) else ():
        if not (isinstance(name, str) and _m._ENGINE_ADDON_RE.fullmatch(name)) or name in reserved or kpat.fullmatch(name):
            continue
        key = _manifest_key(gpu_set, name)
        want = hashes.get(key)
        if want is None:
            continue
        dest = os.path.join(pair, name)
        part = _a._make_part_path(pair, name)
        try:
            if not os.path.islink(dest) and os.path.isfile(dest) and _a._sha256_of(dest) == want:
                _a._harden_posix_mode(dest, 0o755)
                continue
            if _engine_fetch_to(f"{base_url}/{version}/{_m._BIN_SUBDIR}/{key}", part, f"engine {version}: {name}") != want:
                raise RuntimeError(f"{key} does not match its published SHA-256")
            os.replace(part, dest)
        except Exception:  # noqa: BLE001
            for leftover in (part, dest):
                try:
                    os.remove(leftover)
                except OSError:
                    pass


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
    if not isinstance(req, str) or not _m._ENGINE_VERSION_RE.fullmatch(req):
        raise EngineNotInstallable(
            f"Requested engine version {target_version} has invalid compatibility metadata"
        )
    if _m._version_key(req) > _m._version_key(compat_version):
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
    raw = (base_url if base_url is not None else os.environ.get(_m._ENV_ENGINE_BASE_URL, "")).strip()
    if raw:
        eff_private = bool(allow_private_mirror or _m._allow_private_mirror_env())
        return validate_https_url(raw, allow_private_mirror=eff_private).rstrip("/")
    return validate_https_url(_m._DEFAULT_ENGINE_BASE_URL, allow_private_mirror=False).rstrip("/")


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
) -> _m.UpdateInfo:
    compat_version = _m._engine_compat_version()
    versions = json.loads(_engine_http_get(f"{base_url}/version.json")).get(plat["key"])
    if target_version is not None:
        latest = _validate_release_version(versions, target_version, compat_version, major)
    else:
        latest = _engine_pick_version(versions, compat_version, major)
    if latest is None:
        return _m.UpdateInfo(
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
        and 1 <= manifest["schema"] <= _m._ENGINE_VERIFY_SCHEMA_MAX
        and isinstance(manifest.get(plat["key"]), dict)
    ):
        raise RuntimeError(f"Release {latest} verify.json is not a recognized manifest")
    hashes = manifest[plat["key"]]
    sets = _engine_sets(latest, hashes, base_url)
    gpu_set = next((k for k, sms in sets.items() if sm in sms), None)
    if gpu_set is None:
        return _m.UpdateInfo(
            installed_version=installed_ver,
            latest_version=latest,
            update_available=False,
            cuda_major=major,
            detail=f"No kernel plugin published for SM {sm // 10}.{sm % 10}",
            status="unavailable",
            manifest_source="legacy_fallback",
        )

    if installed is None:
        return _m.UpdateInfo(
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
        return _m.UpdateInfo(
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
        return _m.UpdateInfo(
            installed_version=installed_ver,
            latest_version=latest,
            update_available=True,
            gpu_set=gpu_set,
            cuda_major=major,
            detail=f"SHA-256 refresh required for engine {latest} ({gpu_set}, CUDA {major})",
            status="update_available",
            manifest_source="legacy_fallback",
        )

    return _m.UpdateInfo(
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
) -> _m.UpdateInfo:
    m_ver = m_plan["version"]
    m_set = m_plan.get("gpu_set")
    notes_url = m_plan.get("release_notes_url")
    msrc = m_plan.get("manifest_source")

    if m_plan.get("sdk_update_required"):
        req_sdk = m_plan.get("required_sdk_version")
        return _m.UpdateInfo(
            installed_version=installed_ver,
            latest_version=m_ver,
            update_available=False,
            gpu_set=m_set,
            cuda_major=major,
            detail=(
                f"Engine {m_ver} requires QuantFunc Python SDK >= {req_sdk} "
                f"(installed: {_m._current_sdk_version()}); run `quantfunc update --upgrade-pkg`"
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
        return _m.UpdateInfo(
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
        return _m.UpdateInfo(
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
        return _m.UpdateInfo(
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
    return _m.UpdateInfo(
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
) -> _m.UpdateInfo:
    """Read-only check for newer or drifted engine releases without modifying disk state."""
    eff_dev = _m._validate_device_idx(device_idx)
    target_version = _m._validate_explicit_version(version)
    eff_cuda = _m._normalize_cuda_major(cuda_major) if cuda_major is not None else None
    eff_sm = _m._normalize_sm(sm) if sm is not None else None
    why = _m._engine_local_choice(engine_dir)
    if why:
        return _m.UpdateInfo(
            installed_version=None,
            latest_version=None,
            update_available=False,
            detail=why,
            status="local",
        )
    sources = _m._resolve_engine_sources(
        source=source,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
        mirror=mirror,
    )
    plat = _m._engine_platform()
    if plat is None:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only (current platform: {platform.system()})"
        )
    if platform.machine() not in plat["arches"]:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for {'/'.join(plat['arches'])} only, "
            f"and this machine is {platform.machine() or 'unknown'}"
        )
    major, chosen_sm = _m.engine_choice(eff_dev, cuda_major=eff_cuda, sm=eff_sm)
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

    m_plan, m_status = _m._resolve_effective_manifest(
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
            with _m._private_mirror_scope(eff_priv):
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
                bundled_fb = _m._try_bundled_custom_fallback(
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
    eff_dev = _m._validate_device_idx(device_idx)
    target_version = _m._validate_explicit_version(version)
    eff_cuda = _m._normalize_cuda_major(cuda_major) if cuda_major is not None else None
    eff_sm = _m._normalize_sm(sm) if sm is not None else None
    sources = _m._resolve_engine_sources(
        source=source,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
        mirror=mirror,
    )
    plat = _m._engine_platform()
    if plat is None:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only (current platform: {platform.system()})"
        )
    if platform.machine() not in plat["arches"]:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for {'/'.join(plat['arches'])} only, "
            f"and this machine is {platform.machine() or 'unknown'}"
        )
    why = _m._engine_local_choice(engine_dir)
    if why:
        _m._engine_status("local", why)
        return None
    major, chosen_sm = _m.engine_choice(eff_dev, cuda_major=eff_cuda, sm=eff_sm)

    root_dir = _m.default_engine_dir(engine_dir)
    _a._refuse_symlink_dir(root_dir, "engine cache root")
    bin_dir = _m._engine_bin_dir(engine_dir)
    _a._refuse_symlink_dir(bin_dir, "engine bin")
    os.makedirs(bin_dir, exist_ok=True)
    _a._harden_posix_mode(bin_dir, 0o755)
    with _a._install_lock(os.path.join(bin_dir, _m._ENGINE_INSTALL_LOCKFILE)):
        _, installed = _installed_pair(
            device_id=eff_dev,
            engine_dir=engine_dir,
            cuda_major=major,
            sm=chosen_sm,
        )
        intact_installed_ver = (
            installed["version"] if (installed is not None and _pair_intact(installed, engine_dir=engine_dir)) else None
        )
        m_plan, m_status = _m._resolve_effective_manifest(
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
                    f"(installed: {_m._current_sdk_version()}). Upgrade the SDK first via "
                    f"`quantfunc update --upgrade-pkg`.{notes_hint}"
                )
            return _install_pair_from_manifest(
                bin_dir,
                force=bool(force),
                engine_dir=engine_dir,
                manifest_release=m_plan,
            )
        if m_status == "PENDING_STAGE1_RELEASE":
            _m._engine_status(
                "fallback",
                "engine_manifest.json status=PENDING_STAGE1_RELEASE; falling back to release mirror index",
            )
        last_net_exc: Exception | None = None
        for idx, (_src_name, src_url, eff_priv) in enumerate(sources):
            try:
                with _m._private_mirror_scope(eff_priv):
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
                    bundled_fb = _m._try_bundled_custom_fallback(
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
                                f"(installed: {_m._current_sdk_version()}). Upgrade via `quantfunc update --upgrade-pkg`."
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
            _a._refuse_symlink_dir(pair_have, "engine pair")
            if _pair_intact(have, engine_dir=engine_dir):
                _a._harden_posix_mode(pair_have, 0o755)
                for n in have["sha256"]:
                    _a._harden_posix_mode(os.path.join(pair_have, n), 0o755)
                _a._harden_posix_mode(marker, 0o644)
                _claim(bin_dir, marker, sms, engine_dir=engine_dir)
                if addons_ctx is not None:
                    _install_addons(pair_have, version, addons_ctx[0], gpu_set, major, addons_ctx[1], addons_ctx[2])
                _cleanup_stale(pair_have)
                _m._engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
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
            if _m._BIN_SUBDIR == "windows":
                host_cuda = _b._host_forbidden_cuda_pe(host_part)
                if host_cuda:
                    raise RuntimeError(
                        f"Release {version} host library unexpectedly imports CUDA ({', '.join(host_cuda)}); "
                        "PC Engine host must have zero CUDA PE imports"
                    )
                h_pid = _b.pe_pair_id(host_part)
                k_pid = _b.pe_pair_id(kernel_part)
                if (h_pid is not None or k_pid is not None) and h_pid != k_pid:
                    raise RuntimeError(
                        f"Release {version} Windows host and kernel libraries are not from one build "
                        f"(pair ids {h_pid} / {k_pid}); nothing was installed"
                    )
            else:
                host_cuda = _b._host_forbidden_cuda(host_part)
                if host_cuda:
                    raise RuntimeError(
                        f"Release {version} host library unexpectedly links CUDA ({', '.join(host_cuda)}); "
                        "PC Engine host must have zero CUDA DT_NEEDED imports"
                    )
                ids = [_b.elf_pair_id(host_part), _b.elf_pair_id(kernel_part)]
                if ids[0] is None or ids[0] != ids[1]:
                    raise RuntimeError(
                        f"Release {version} host and kernel libraries are not from one build "
                        f"(pair ids {ids[0]} / {ids[1]}); nothing was installed"
                    )
        if _m._BIN_SUBDIR == "windows" and _m._IS_WINDOWS:
            req_auth, expected_org = _m._resolve_windows_authenticode_policy(authenticode_policy)
            if req_auth:
                win_parts = (host_part, part_by_name[kernel]) if kernel else (host_part,)
                for bin_part in win_parts:
                    ok_auth, auth_msg = _b.verify_windows_authenticode(bin_part, expected_org=expected_org)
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
                _a._harden_posix_mode(bak, 0o755)
                backups[n] = bak
        for n in order:
            part_path = part_by_name[n]
            dst = os.path.join(pair, n)
            try:
                os.replace(part_path, dst)
                replaced.append(n)
            except PermissionError:
                if _m._BIN_SUBDIR != "windows" or not os.path.exists(dst):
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
                _a._atomic_replace_with_retry(part_path, dst)
        info_entry, hashes, addons_base = addons_ctx if addons_ctx is not None else ({}, {}, "")
        _install_addons(pair, version, info_entry, gpu_set, major, hashes, addons_base)
        _claim(bin_dir, marker, sms, chosen=m, engine_dir=engine_dir)
        # Publish immutable release store + active.json when host embeds a valid .qfpid pair_id
        if _m._BIN_SUBDIR == "windows":
            committed_host = os.path.join(pair, host)
            host_pid = _b.pe_pair_id(committed_host) if os.path.isfile(committed_host) else None
            if isinstance(host_pid, str) and _b._ENGINE_PAIR_ID_RE.fullmatch(host_pid):
                staging_dir = os.path.join(bin_dir, f".staging-{os.getpid()}-{secrets.token_hex(6)}")
                try:
                    os.makedirs(staging_dir, exist_ok=True)
                    for fname in os.listdir(pair):
                        src_f = os.path.join(pair, fname)
                        if fname.startswith("."):
                            continue
                        try:
                            src_st = os.lstat(src_f)
                        except OSError:
                            continue
                        if stat.S_ISLNK(src_st.st_mode) or _a._is_reparse_point(src_st):
                            continue
                        if stat.S_ISREG(src_st.st_mode):
                            shutil.copy2(src_f, os.path.join(staging_dir, fname))
                        elif _b._SM_SUBDIR_RE.fullmatch(fname) and stat.S_ISDIR(src_st.st_mode):
                            dst_sub = os.path.join(staging_dir, fname)
                            os.makedirs(dst_sub, exist_ok=True)
                            for sub_f in os.listdir(src_f):
                                sub_src = os.path.join(src_f, sub_f)
                                if sub_f.startswith("."):
                                    continue
                                try:
                                    sub_st = os.lstat(sub_src)
                                except OSError:
                                    continue
                                if (
                                    not stat.S_ISLNK(sub_st.st_mode)
                                    and not _a._is_reparse_point(sub_st)
                                    and stat.S_ISREG(sub_st.st_mode)
                                ):
                                    shutil.copy2(sub_src, os.path.join(dst_sub, sub_f))
                    _a.commit_staging_release(
                        bin_dir,
                        staging_dir,
                        version=version,
                        gpu_set=gpu_set,
                        cuda_major=major,
                        pair_id=host_pid,
                    )
                    _a.gc_stale_releases(bin_dir)
                except Exception:  # noqa: BLE001
                    shutil.rmtree(staging_dir, ignore_errors=True)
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
                    _a._harden_posix_mode(dst, 0o755)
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
        p_match = _m._ENGINE_PAIR_RE.fullmatch(d)
        if p_match and p_match.group(2) == gpu_set and int(p_match.group(3)) == major and d not in keep:
            shutil.rmtree(os.path.join(bin_dir, d), ignore_errors=True)
    _m._engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
    return m


def _install_pair_from_manifest(
    bin_dir: str,
    *,
    force: bool,
    engine_dir: str | os.PathLike[str] | None,
    manifest_release: dict[str, Any],
) -> dict[str, Any]:
    """Install host+kernel pair directly from signed static ``engine_manifest.json`` entries."""
    _m._engine_status("checking")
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
    _a._refuse_symlink_dir(pair, "engine pair")
    os.makedirs(pair, exist_ok=True)
    _a._harden_posix_mode(pair, 0o755)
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
        with _m._private_mirror_scope(use_priv):
            for entry in (host_entry, kernel_entry):
                name = entry["filename"]
                want_sha = entry["sha256"]
                want_size = int(entry["size_bytes"])
                part_path = _a._make_part_path(pair, name)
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
    _m._engine_status("checking")
    if cuda_major is not None and sm is not None:
        major, chosen_sm = int(cuda_major), int(sm)
    else:
        major, chosen_sm = _m.engine_choice(device_idx, cuda_major=cuda_major, sm=sm)
    compat_version = _m._engine_compat_version()
    plat = _m._engine_platform()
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
        and 1 <= manifest["schema"] <= _m._ENGINE_VERIFY_SCHEMA_MAX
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
    _a._refuse_symlink_dir(pair, "engine pair")
    os.makedirs(pair, exist_ok=True)
    _a._harden_posix_mode(pair, 0o755)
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
            if not _m._ENGINE_SHA256_RE.fullmatch(str(hashes.get(key, ""))):
                raise RuntimeError(f"Release {version} manifest has no SHA-256 for {key}")
            part_path = _a._make_part_path(pair, name)
            part_by_name[name] = part_path
            got[name] = _engine_fetch_to(
                f"{base_url}/{version}/{_m._BIN_SUBDIR}/{key}",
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
        if _m._ENGINE_STALE_RE.fullmatch(stale_fn):
            stale_p = os.path.join(pair_dir, stale_fn)
            if os.path.islink(stale_p) or not os.path.isfile(stale_p):
                continue
            try:
                os.remove(stale_p)
            except OSError:
                pass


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
    _m._engine_status("failed", detail)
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


def _local_host_names(plat: dict[str, Any] | None) -> list[str]:
    names: list[str] = []
    if plat is not None:
        preferred = plat["hosts"].get(_m._torch_cuda_major())
        if preferred:
            names.append(preferred)
    if _m._LIB_BASENAME not in names:
        names.append(_m._LIB_BASENAME)
    return names


def has_ready_so(
    device_id: int | None = None,
    engine_dir: str | os.PathLike[str] | None = None,
) -> bool:
    """Read-only probe mirroring ``resolve_so_path`` priority without downloading or deleting markers."""
    try:
        override = os.environ.get(_m._ENV_SO_OVERRIDE, "").strip()
        if override:
            return os.path.isfile(override)
        root_dir = _m.default_engine_dir(engine_dir)
        if os.path.islink(root_dir):
            return False
        bin_dir = _m._engine_bin_dir(engine_dir)
        if os.path.islink(bin_dir):
            return False
        plat = _m._engine_platform()
        local = _m._has_local_build_lock(engine_dir)
        if local or plat is None:
            names = _local_host_names(plat)
            return any(
                os.path.isfile(os.path.join(d, name))
                for name in names
                for d in (bin_dir, root_dir)
            )
        try:
            active_hit = _a.resolve_active_release_dir(bin_dir, host_names=_local_host_names(plat))
        except ValueError:
            return False
        if active_hit is not None:
            return True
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
    override = os.environ.get(_m._ENV_SO_OVERRIDE, "").strip()
    if override:
        if not os.path.isfile(override):
            raise RuntimeError(f"quantfunc: {_m._ENV_SO_OVERRIDE} names {override!r}, which is not an existing file")
        return os.path.realpath(override)
    root_dir = _m.default_engine_dir(engine_dir)
    _a._refuse_symlink_dir(root_dir, "engine cache root")
    bin_dir = _m._engine_bin_dir(engine_dir)
    _a._refuse_symlink_dir(bin_dir, "engine bin")
    plat = _m._engine_platform()
    local = _m._has_local_build_lock(engine_dir)
    if local or plat is None:
        names = _local_host_names(plat)
        for name in names:
            for d in (bin_dir, root_dir):
                cand = os.path.join(d, name)
                if os.path.isfile(cand):
                    return os.path.realpath(cand)
        raise RuntimeError(
            f"quantfunc: no engine library found in {bin_dir}; run `quantfunc update` "
            f"(or `quantfunc install-engine`) or set {_m._ENV_SO_OVERRIDE}=<abs path>"
        )
    active_hit = _a.resolve_active_release_dir(bin_dir, host_names=_local_host_names(plat))
    if active_hit is not None:
        try:
            _a.gc_stale_releases(bin_dir)
        except Exception:  # noqa: BLE001
            pass
        return active_hit[0]
    mpath, m = _installed_pair(device_id=device_id, engine_dir=engine_dir)
    if m and mpath:
        pair = os.path.join(bin_dir, _pair_dir(m))
        _a._refuse_symlink_dir(pair, "engine pair")
        if _pair_intact(m, engine_dir=engine_dir):
            _a._harden_posix_mode(bin_dir, 0o755)
            _a._harden_posix_mode(pair, 0o755)
            for n in m["sha256"]:
                _a._harden_posix_mode(os.path.join(pair, n), 0o755)
            return os.path.realpath(os.path.join(pair, m["host"]))
        try:
            os.remove(mpath)
        except OSError:
            pass
        _m._engine_status("offline_corrupt", f"engine {m['version']} failed SHA-256 verification on disk")
        raise RuntimeError(
            f"quantfunc: installed engine {m['version']} failed SHA-256 verification on disk "
            "(corrupt marker removed); run `quantfunc update --force` (or `quantfunc install-engine --force`)."
        )
    state, detail = _m.engine_install_status()
    if state in ("checking", "downloading"):
        raise RuntimeError(f"quantfunc: engine library is still downloading ({detail}); retry once complete")
    raise RuntimeError(
        f"quantfunc: no QuantFunc engine is installed in {bin_dir} "
        f"({state}{f': {detail}' if detail else ''}); "
        f"run `quantfunc update` (or `quantfunc install-engine`) or set {_m._ENV_SO_OVERRIDE}=<abs path>."
    )


def _find_kernel_in_dir(
    d: str,
    want: str,
    pat,
    is_pe: bool,
    *,
    host_dll: str | None = None,
    expected_cuda_major: int | None = None,
) -> str | None:
    if is_pe:
        # Always validate pe_pair_id & CUDA major via _discover_windows_kernel_dlls before returning
        # any primary or sm*/ Windows kernel plugin DLL (zero bypass on libquantfunc_kernels*.dll).
        found = _b._discover_windows_kernel_dlls(
            d,
            host_dll=host_dll,
            expected_cuda_major=expected_cuda_major,
        )
        for cand in found:
            if os.path.basename(cand).lower() == want.lower():
                return cand
        if found:
            return found[0]
        return None
    try:
        entries = sorted(n for n in os.listdir(d) if pat.fullmatch(n) and os.path.isfile(os.path.join(d, n)))
    except OSError:
        return None
    for n in entries:
        if n == want:
            return os.path.join(d, n)
    return None


def _select_kernel_plugin(
    so_path: str,
    *,
    engine_dir: str | os.PathLike[str] | None = None,
) -> str | None:
    is_pe = _b._is_pe(so_path)
    want = _b._kernel_filename(_b._host_cuda_major(so_path, is_pe), is_pe)
    pat = _b._kernel_regex(is_pe)
    so_dir = os.path.dirname(os.path.realpath(so_path))
    exp_cu = _m._torch_cuda_major()
    env_dir = os.environ.get(_m._ENV_KERNEL_PLUGIN_DIR, "").strip()
    if env_dir:
        safe_dir = _b.validate_plugin_dir(env_dir)
        found = _find_kernel_in_dir(
            safe_dir, want, pat, is_pe, host_dll=so_path, expected_cuda_major=exp_cu
        )
        if found is not None:
            return found
    # On Windows PE, NEVER bypass _find_kernel_in_dir / _discover_windows_kernel_dlls
    # (which enforces pe_pair_id, CUDA major, and non-symlink/non-reparse checks) via marker shortcut.
    if not is_pe:
        _, marker = _marker_of(so_path, engine_dir=engine_dir)
        if marker and marker.get("kernel") and marker["kernel"] == want:
            p = os.path.join(so_dir, marker["kernel"])
            if os.path.isfile(p) and not os.path.islink(p):
                return p
    return _find_kernel_in_dir(
        so_dir, want, pat, is_pe, host_dll=so_path, expected_cuda_major=exp_cu
    )


def assert_toolchain_compatible(so_path: str | os.PathLike[str]) -> None:
    """Fail-closed CUDA toolchain guard (zero-CUDA host + per-SM kernel plugin match)."""
    env_plugin_dir = os.environ.get(_m._ENV_KERNEL_PLUGIN_DIR, "").strip()
    if env_plugin_dir:
        _b.validate_plugin_dir(env_plugin_dir)
    if _m._allow_unverified_toolchain():
        return
    path_str = os.fspath(so_path)
    torch_major = _m._torch_cuda_major()
    is_elf, is_pe = _b._is_elf(path_str), _b._is_pe(path_str)
    if not is_elf and not is_pe:
        raise RuntimeError(
            f"quantfunc: refusing to load {path_str} — expected Linux ELF or Windows PE engine binary "
            f"(torch CUDA={torch_major or 'none'}; set {_m._ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1 only if verified)"
        )
    leaked = _b._host_forbidden_cuda(path_str) if is_elf else _b._host_forbidden_cuda_pe(path_str)
    if leaked:
        kind = "DT_NEEDED" if is_elf else "PE"
        raise RuntimeError(
            f"quantfunc: refusing to load host library ({path_str}) — forbidden CUDA {kind} imports "
            f"({', '.join(leaked)}); CUDA must live exclusively in the per-SM kernel plugin"
        )
    target_bin = _select_kernel_plugin(path_str)
    if target_bin is None:
        want_name = _b._kernel_filename(_b._host_cuda_major(path_str, is_pe), is_pe)
        raise RuntimeError(
            f"quantfunc: refusing to load — missing per-SM CUDA kernel plugin ({want_name}) beside {path_str}"
        )
    if is_pe:
        try:
            t_st = os.lstat(target_bin)
        except OSError as exc:
            raise RuntimeError(
                f"quantfunc: refusing to load — cannot stat kernel plugin {target_bin}: {exc}"
            ) from exc
        if stat.S_ISLNK(t_st.st_mode) or _a._is_reparse_point(t_st):
            raise RuntimeError(
                f"quantfunc: refusing to load — kernel plugin {target_bin} is a symlink or reparse point"
            )
        host_pid = _b.pe_pair_id(path_str)
        kern_pid = _b.pe_pair_id(target_bin)
        if (host_pid is not None or kern_pid is not None) and kern_pid != host_pid:
            raise RuntimeError(
                f"quantfunc: refusing to load — Windows kernel plugin {os.path.basename(target_bin)} "
                f"pair_id={kern_pid!r} does not match host pair_id={host_pid!r}"
            )
    so_major = _b._so_cuda_major(target_bin)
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

