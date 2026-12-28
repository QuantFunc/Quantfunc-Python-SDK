"""L0 unit, security, engine-update parity, and M1 mutation tests (pure CPU)."""

from __future__ import annotations

import base64
import ctypes
import gc
import hashlib
import inspect
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import textwrap
import threading
import time
import types
import urllib.error
import weakref
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeQFLib

from quantfunc.core.config import WIRE_QUALITY_RATIO_KEY
from quantfunc.native import capi, errors, handle, installer, loader

# ── Pure-stdlib synthetic ELF64 & PE32+ builders for binary-guard testing ────


def _build_synthetic_elf(needed: list[str], pair_id: str | None = None) -> bytes:
    """Construct a minimal valid little-endian ELF64 image with dynamic dependencies and optional build pair-id."""
    shstrtab = bytearray(b"\x00")
    dynstr = bytearray(b"\x00")

    def add_str(buf: bytearray, s: str) -> int:
        off = len(buf)
        buf += s.encode("ascii") + b"\x00"
        return off

    name_dyn = add_str(shstrtab, ".dynamic")
    name_dynstr = add_str(shstrtab, ".dynstr")
    name_shstrtab = add_str(shstrtab, ".shstrtab")
    name_pair = add_str(shstrtab, ".qf_pair_id") if pair_id is not None else None

    dyn_entries = bytearray()
    for lib in needed:
        str_off = add_str(dynstr, lib)
        dyn_entries += struct.pack("<qQ", 1, str_off)  # DT_NEEDED
    dyn_entries += struct.pack("<qQ", 0, 0)  # DT_NULL

    pair_bytes = (pair_id.encode("ascii") + b"\x00") if pair_id is not None else b""

    ehdr_size = 64
    shdr_size = 64
    cur = ehdr_size

    dyn_off = cur
    cur += len(dyn_entries)
    dynstr_off = cur
    cur += len(dynstr)
    shstr_off = cur
    cur += len(shstrtab)
    pair_off = cur
    cur += len(pair_bytes)

    shoff = cur
    sections = [
        # (name_idx, sh_type, sh_offset, sh_size, sh_link)
        (0, 0, 0, 0, 0),
        (name_dyn, 6, dyn_off, len(dyn_entries), 2),  # SHT_DYNAMIC -> links to section 2 (.dynstr)
        (name_dynstr, 3, dynstr_off, len(dynstr), 0),  # SHT_STRTAB
        (name_shstrtab, 3, shstr_off, len(shstrtab), 0),
    ]
    if pair_id is not None and name_pair is not None:
        sections.append((name_pair, 1, pair_off, len(pair_bytes), 0))  # SHT_PROGBITS

    shstrndx = 3
    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1
    struct.pack_into("<Q", ehdr, 0x28, shoff)
    struct.pack_into("<HHH", ehdr, 0x3A, shdr_size, len(sections), shstrndx)

    shdrs = bytearray()
    for n_idx, s_type, s_off, s_sz, s_link in sections:
        ent = bytearray(shdr_size)
        struct.pack_into("<II", ent, 0, n_idx, s_type)
        struct.pack_into("<QQ", ent, 0x18, s_off, s_sz)
        struct.pack_into("<I", ent, 0x28, s_link)
        shdrs += ent

    return bytes(ehdr + dyn_entries + dynstr + shstrtab + pair_bytes + shdrs)


def _build_synthetic_pe(dll_names: list[str]) -> bytes:
    """Construct a minimal valid PE32+ image with an import directory listing ``dll_names``."""
    pe_off = 0x80
    opt_size = 240  # PE32+ optional header (112 bytes + 16 data directories * 8)
    sec_va = 0x1000
    sec_raw_ptr = 0x200

    # Build .idata section content: (len(dll_names) + 1) descriptors * 20 bytes + NUL-terminated names
    desc_table_size = (len(dll_names) + 1) * 20
    names_buf = bytearray()
    descs = bytearray()
    for name in dll_names:
        name_rva = sec_va + desc_table_size + len(names_buf)
        names_buf += name.encode("ascii") + b"\x00"
        desc = bytearray(20)
        struct.pack_into("<I", desc, 12, name_rva)
        descs += desc
    descs += bytes(20)  # null terminator descriptor
    idata = bytes(descs + names_buf)
    raw_size = max(0x200, ((len(idata) + 0x1FF) // 0x200) * 0x200)

    buf = bytearray(sec_raw_ptr + raw_size)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<H", buf, pe_off + 6, 1)  # NumberOfSections
    struct.pack_into("<H", buf, pe_off + 20, opt_size)  # SizeOfOptionalHeader

    opt = pe_off + 24
    struct.pack_into("<H", buf, opt, 0x20B)  # PE32+ magic
    dirs = opt + 112
    # DataDirectory[1] = Import Table (RVA, Size)
    struct.pack_into("<II", buf, dirs + 8 * 1, sec_va, len(idata))

    sec_hdr = opt + opt_size
    buf[sec_hdr : sec_hdr + 6] = b".idata"
    # VirtualSize, VirtualAddress, SizeOfRawData, PointerToRawData at +8
    struct.pack_into("<IIII", buf, sec_hdr + 8, len(idata), sec_va, raw_size, sec_raw_ptr)
    buf[sec_raw_ptr : sec_raw_ptr + len(idata)] = idata
    return bytes(buf)


class _FakeHttpResponse:
    def __init__(self, url: str, data: bytes) -> None:
        self._url = url
        self._stream = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def geturl(self) -> str:
        return self._url

    def read(self, n: int = -1) -> bytes:
        return self._stream.read(n)

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


from _manifest_fixture import (
    MANIFEST_PATH as _TEST_MANIFEST_BASE,
    TEST_ED25519_PUB_HEX as _TEST_ED25519_PUB_HEX,
    TEST_ED25519_SEED as _TEST_ED25519_SEED,
    TEST_KEY_ID as _TEST_KEY_ID,
    ed25519_sign as _ed25519_sign_test,
    make_signed_envelope as _sign_manifest_doc,
    make_signed_manifest_doc as _make_signed_manifest_doc,
)


def _open_mock_routes(routes: dict[str, bytes]) -> Any:
    """Mock single-arg _engine_http_open returning 404 for unknown URLs."""

    def _open(url: str) -> _FakeHttpResponse:
        if url not in routes:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _FakeHttpResponse(url, routes[url])

    return _open


def _make_mock_release(
    *,
    version: str = "0.0.18",
    cuda: int = 13,
    gpu_set: str = "sm89",
    sms: list[int] | None = None,
    pair_id: str = "0123456789abcdef0123456789abcdef",
    host_needed: list[str] | None = None,
    kernel_needed: list[str] | None = None,
    kernel_pair_id: str | None = None,
    version_entry_extra: dict[str, Any] | None = None,
    base_url: str = "https://releases.quantfunc.example/engine",
) -> tuple[dict[str, bytes], bytes, bytes]:
    sms = sms or [89]
    host_name = "libquantfunc-12.so" if cuda == 12 else "libquantfunc.so"
    kernel_name = "libquantfunc_kernels-12.so" if cuda == 12 else "libquantfunc_kernels.so"
    host_bytes = _build_synthetic_elf(host_needed if host_needed is not None else ["libc.so.6"], pair_id=pair_id)
    kernel_bytes = _build_synthetic_elf(
        kernel_needed if kernel_needed is not None else [f"libcudart.so.{cuda}"],
        pair_id=pair_id if kernel_pair_id is None else kernel_pair_id,
    )
    min_sdk = str((version_entry_extra or {}).get("sdk") or "0.0.08")
    doc = _make_signed_manifest_doc(
        version=version,
        plat_key="linux",
        plat_subdir="linux",
        cuda=cuda,
        gpu_set=gpu_set,
        sms=sms,
        host_name=host_name,
        host_bytes=host_bytes,
        kernel_name=kernel_name,
        kernel_bytes=kernel_bytes,
        min_sdk=min_sdk,
    )
    env_bytes = _sign_manifest_doc(doc)
    routes: dict[str, bytes] = {
        f"{base_url}/latest_manifest.json": env_bytes,
        f"{base_url}/{version}/signed_manifest.json": env_bytes,
        f"{base_url}/{version}/linux/{host_name}": host_bytes,
        f"{base_url}/{version}/linux/{gpu_set}/{kernel_name}": kernel_bytes,
    }
    return routes, host_bytes, kernel_bytes


@pytest.fixture(autouse=True)
def _isolate_test_manifest_pubkeys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Provide deterministic test Ed25519 pubkey and non-blocking pending bundled manifest for legacy-base fixtures."""
    pend_path = tmp_path / "_test_pending_manifest.json"
    pend_doc = json.loads(_TEST_MANIFEST_BASE.read_text(encoding="utf-8"))
    pend_doc["status"] = "PENDING_STAGE1_RELEASE"
    pend_doc["engine_version"] = "0.0.08"
    pend_path.write_text(json.dumps(pend_doc), encoding="utf-8")
    monkeypatch.setattr(installer, "_MANIFEST_VERIFY_PUBKEYS", {_TEST_KEY_ID: _TEST_ED25519_PUB_HEX})
    monkeypatch.setattr(installer, "_ENGINE_MANIFEST_PATH", str(pend_path))


# ── Test 1: 25 symbols + 8 structs + constants ───────────────────────────────


def test_abi_25_symbols_and_structs(fake_qf_lib: FakeQFLib) -> None:
    assert len(capi._CAPI_SIGNATURES) == 25
    names = [n for n, _, _ in capi._CAPI_SIGNATURES]
    assert len(set(names)) == 25
    assert "qf_set_cancel_cb" not in names

    bound = loader._bind(fake_qf_lib)
    assert bound is fake_qf_lib
    for name, restype, argtypes in capi._CAPI_SIGNATURES:
        fn = getattr(bound, name)
        assert fn.restype == restype
        assert fn.argtypes == argtypes

    # Constants parity
    assert capi.QF_OK == 0
    assert capi.QF_ERR_UNSUPPORTED == 8
    assert capi.QF_ERR_CANCELLED == 9
    assert issubclass(capi.QF_CANCEL_CB_TYPE, ctypes._CFuncPtr)
    assert capi.QF_DTYPE_FP32 == 0
    assert capi.QF_DTYPE_E2M1_PACKED == 7
    assert capi.QF_ATTN_CAP_FP16 == 1
    assert capi.QF_ATTN_CAP_INT8 == 2
    assert capi.QF_ATTN_CAP_INT4 == 4
    assert capi.QF_MAX_STEP_REFS == 16
    assert capi.QF_MAX_STEP_REF_AREA == 1 << 24
    assert capi.QF_UINT64_MAX == (1 << 64) - 1

    # Verify exact field ordering of all 8 structs
    assert [f[0] for f in capi.QFAuthConfig._fields_] == [
        "struct_size",
        "server_url",
        "api_key",
        "cache_dir",
        "device_id",
        "plugin_promo_code",
        "fallback_endpoints",
    ]
    assert [f[0] for f in capi.QFDeviceCaps._fields_] == [
        "struct_size",
        "backend_type",
        "device_id",
        "arch_code",
        "compute_unit_count",
        "total_vram_bytes",
        "free_vram_bytes",
        "attn_caps_mask",
        "reserved",
        "backend_feature_flags",
        "device_name",
        "uuid_hex",
        "plugin_path",
    ]
    assert [f[0] for f in capi.QFXfmCreateParams._fields_] == [
        "struct_size",
        "weights_path",
        "device_id",
        "config_json",
    ]
    assert [f[0] for f in capi.QFVramEstimate._fields_] == [
        "struct_size",
        "resident_weight_bytes",
        "min_offload_bytes",
        "working_set_floor_bytes",
        "recommended_offload_mode",
        "reserved",
    ]
    assert [f[0] for f in capi.QFSessionBeginParams._fields_] == [
        "struct_size",
        "width",
        "height",
        "num_steps",
        "max_context_dims",
        "cond_dtype",
        "producer_stream",
        "options_json",
    ]
    assert [f[0] for f in capi.QFStepParams._fields_] == [
        "struct_size",
        "latent_in",
        "velocity_out",
        "velocity_out_capacity",
        "dims",
        "dtype",
        "sigma",
        "step_index",
        "total_steps",
        "context",
        "context_dims",
        "context_dtype",
        "cfg_context_key",
        "producer_stream",
    ]
    assert [f[0] for f in capi.QFStepAvParams._fields_] == [
        "struct_size",
        "base",
        "audio_latent_in",
        "audio_velocity_out",
        "audio_velocity_out_capacity",
        "audio_dims",
        "audio_dtype",
        "audio_scale",
        "audio_reference_active",
    ]
    assert [f[0] for f in capi.QFStepRefsParams._fields_] == [
        "struct_size",
        "base",
        "num_refs",
        "ref_latents",
        "ref_dims",
        "image_slots",
    ]
    assert ctypes.sizeof(capi.QFStepAvParams) > ctypes.sizeof(capi.QFStepParams)
    assert ctypes.sizeof(capi.QFStepRefsParams) > ctypes.sizeof(capi.QFStepParams)


# ── Test 2: Missing symbol fail-closed ───────────────────────────────────────


def test_bind_missing_symbol_raises(fake_qf_lib: FakeQFLib) -> None:
    delattr(fake_qf_lib, "qf_xfm_step_refs")
    with pytest.raises(RuntimeError, match="qf_xfm_step_refs"):
        loader._bind(fake_qf_lib)


# ── Test 3: Status code -> 8 exception subclasses + console_safe ─────────────


def test_status_exception_mapping_and_console_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    assert errors.status_to_exception(capi.QF_OK, "ctx", "ok") is None

    expected = {
        capi.QF_ERR_INVALID_ARG: errors.InvalidArgError,
        capi.QF_ERR_BACKEND: errors.BackendError,
        capi.QF_ERR_OOM: errors.OutOfMemoryError,
        capi.QF_ERR_IO: errors.EngineIOError,
        capi.QF_ERR_INTERNAL: errors.InternalEngineError,
        capi.QF_ERR_BUSY: errors.EngineBusyError,
        capi.QF_ERR_AUTH: errors.AuthError,
        capi.QF_ERR_UNSUPPORTED: errors.UnsupportedError,
        capi.QF_ERR_CANCELLED: errors.CancelledError,
    }
    for code, cls in expected.items():
        exc = errors.status_to_exception(code, context="op", detail="boom")
        assert isinstance(exc, cls)
        assert isinstance(exc, errors.QuantFuncError)
        assert isinstance(exc, RuntimeError)
        assert exc.status_code == code
        assert "boom" in exc.detail

    # Unknown non-zero status falls back to base QuantFuncError
    unk = errors.status_to_exception(99, context="op", detail="weird")
    assert type(unk) is errors.QuantFuncError
    assert unk.status_code == 99

    # Simulate GBK Windows stdout codepage where emoji/box characters fail encoding
    fake_stream = types.SimpleNamespace(encoding="gbk")
    monkeypatch.setattr(sys, "stdout", fake_stream)
    monkeypatch.setattr(sys, "stderr", fake_stream)
    safe = errors.console_safe("engine error \U0001f680 \u2026 done")
    safe.encode("gbk")  # must not raise UnicodeEncodeError
    assert "\\U0001f680" in safe


# ── Test 4: default_engine_dir never points inside site-packages / quantfunc ─


def test_default_engine_dir_not_site_packages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QF_ENGINE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    default_dir = Path(installer.default_engine_dir()).resolve()
    pkg_dir = Path(installer.__file__).resolve().parent.parent
    assert not default_dir.is_relative_to(pkg_dir)
    if os.name == "posix":
        assert default_dir == (Path.home() / ".cache" / "quantfunc" / "engine").resolve()

    xdg_dir = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    if os.name == "posix":
        assert Path(installer.default_engine_dir()) == (xdg_dir / "quantfunc" / "engine").resolve()

    custom = tmp_path / "custom_engine"
    monkeypatch.setenv("QF_ENGINE_DIR", str(custom))
    assert Path(installer.default_engine_dir()) == custom.resolve()


# ── Test 5: Happy path installer POSIX + Windows mock branch ─────────────────


def test_installer_atomic_happy_path_posix_and_win(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "https://releases.quantfunc.example/engine"
    routes, _, _ = _make_mock_release(
        version="0.0.18",
        cuda=13,
        gpu_set="sm89",
        sms=[89],
        version_entry_extra={"sdk": "0.0.08"},
        base_url=base_url,
    )
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(routes))

    # Track os.open calls to verify O_CREAT|O_EXCL, mode 0o600, and random part suffix
    open_calls: list[tuple[str, int, int]] = []
    real_open = os.open

    def spy_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        open_calls.append((str(path), flags, mode))
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy_open)

    eng_dir = tmp_path / "engine_cache"
    res = installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert res is not None
    assert res["version"] == "0.0.18"
    assert installer.has_ready_so(engine_dir=eng_dir) is True

    part_opens = [(p, f, m) for p, f, m in open_calls if ".part-" in os.path.basename(p)]
    assert len(part_opens) >= 2
    for p, f, m in part_opens:
        assert (f & os.O_CREAT) and (f & os.O_EXCL) and (f & (os.O_WRONLY | os.O_RDWR))
        assert m == 0o600
        # Random hex suffix after pid
        assert len(os.path.basename(p).rsplit("-", 1)[-1]) == 16

    resolved = installer.resolve_so_path(engine_dir=eng_dir)
    assert os.path.isfile(resolved)
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(resolved).st_mode) == 0o755

    # Windows mock branch: os.name == "nt", no O_NOFOLLOW, no fchmod, O_BINARY present
    monkeypatch.setattr(os, "open", real_open)
    monkeypatch.setattr(installer.os, "name", "nt")
    monkeypatch.delattr(installer.os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(installer.os, "fchmod", raising=False)
    monkeypatch.setattr(installer.os, "O_BINARY", 0, raising=False)
    win_target = tmp_path / "win_atomic.json"
    installer._engine_write_file(str(win_target), b'{"ok":true}')
    assert win_target.read_bytes() == b'{"ok":true}'


# ── Test 6: Installer security refusals & rollback ───────────────────────────


def test_installer_security_refusals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Strict URL validation refusals
    for bad_url in (
        "http://service.quantfunc.com",
        "https://user:pass@service.quantfunc.com",
        "https://user@service.quantfunc.com",
        "https://service.quantfunc.com?foo=bar",
        "https://service.quantfunc.com#frag",
        "https:///no-host",
        "ftp://service.quantfunc.com",
        "https://service.quantfunc.com\nX-Injected: 1",
    ):
        with pytest.raises(ValueError):
            installer.validate_https_url(bad_url)

    assert installer.validate_https_url("https://service.quantfunc.com") == "https://service.quantfunc.com"

    # HTTP redirect downgrade refused before plaintext request
    handler = installer._HttpsOnlyRedirectHandler()
    req = installer.urllib.request.Request("https://releases.quantfunc.example/a")
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://evil.example/a")
    with pytest.raises(RuntimeError, match="userinfo"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://u:p@evil.example/a")

    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    # Symlinked engine directory refused
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    sym_dir = tmp_path / "sym_engine"
    sym_dir.symlink_to(real_target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.install_engine(engine_dir=sym_dir, base_url=base_url)

    # SHA-256 tamper refused with zero leftovers
    routes, _, _ = _make_mock_release(base_url=base_url)
    tampered = dict(routes)
    host_url = f"{base_url}/0.0.18/linux/libquantfunc.so"
    tampered[host_url] = b"X" * len(routes[host_url])
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(tampered))
    d_tamper = tmp_path / "tamper"
    with pytest.raises(RuntimeError, match="SHA-256"):
        installer.install_engine(engine_dir=d_tamper, base_url=base_url)
    assert not installer.has_ready_so(engine_dir=d_tamper)

    # Host ELF importing libcudart.so.12 refused
    routes_cuda_host, _, _ = _make_mock_release(host_needed=["libc.so.6", "libcudart.so.12"], base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(routes_cuda_host))
    with pytest.raises(RuntimeError, match="zero CUDA"):
        installer.install_engine(engine_dir=tmp_path / "cuda_host", base_url=base_url)

    # Mismatched build pair-id refused
    routes_pair_bad, _, _ = _make_mock_release(
        pair_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        kernel_pair_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        base_url=base_url,
    )
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(routes_pair_bad))
    with pytest.raises(RuntimeError, match="not from one build"):
        installer.install_engine(engine_dir=tmp_path / "pair_bad", base_url=base_url)

    # PyTorch CUDA mismatch refused in assert_toolchain_compatible
    ok_dir = tmp_path / "tc_mismatch"
    ok_dir.mkdir()
    host_p = ok_dir / "libquantfunc.so"
    kern_p = ok_dir / "libquantfunc_kernels.so"
    host_p.write_bytes(_build_synthetic_elf(["libc.so.6"]))
    kern_p.write_bytes(_build_synthetic_elf(["libcudart.so.12"]))
    monkeypatch.delenv("QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN", raising=False)
    monkeypatch.delenv("QF_KERNEL_PLUGIN_DIR", raising=False)
    with pytest.raises(RuntimeError, match="CUDA toolchain mismatch"):
        installer.assert_toolchain_compatible(host_p)


# ── Test 7: QF_KERNEL_PLUGIN_DIR cross-platform + env overrides ──────────────


def test_plugin_dir_posix_win_and_env_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # QF_NATIVE_SO_PATH missing file fails closed
    monkeypatch.setenv("QF_NATIVE_SO_PATH", str(tmp_path / "nonexistent.so"))
    assert installer.has_ready_so() is False
    with pytest.raises(RuntimeError, match="not an existing file"):
        installer.resolve_so_path()
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    # POSIX plugin dir validation
    pdir = tmp_path / "plugins_posix"
    pdir.mkdir(mode=0o755)
    os.chmod(pdir, 0o755)
    kern_so = pdir / "libquantfunc_kernels.so"
    kern_so.write_bytes(_build_synthetic_elf(["libcudart.so.13"]))
    os.chmod(kern_so, 0o755)
    assert installer.validate_plugin_dir(pdir) == str(pdir.resolve())

    # Reject world-writable dir (0o777) and group-writable file (0o775)
    os.chmod(pdir, 0o777)
    with pytest.raises(RuntimeError, match="writable"):
        installer.validate_plugin_dir(pdir)
    os.chmod(pdir, 0o755)

    os.chmod(kern_so, 0o775)
    with pytest.raises(RuntimeError, match="writable"):
        installer.validate_plugin_dir(pdir)
    os.chmod(kern_so, 0o755)

    # Reject symlinked .so
    sym_so = pdir / "libquantfunc_kernels-12.so"
    sym_so.symlink_to(kern_so)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.validate_plugin_dir(pdir)
    sym_so.unlink()

    # Reject untrusted owner uid
    real_lstat = os.lstat

    def fake_untrusted_lstat(p: Any) -> Any:
        st = real_lstat(p)
        if os.path.basename(str(p)) == "libquantfunc_kernels.so":
            return os.stat_result(
                (st.st_mode, st.st_ino, st.st_dev, st.st_nlink, 65534, st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime)
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_untrusted_lstat)
    with pytest.raises(RuntimeError, match="untrusted uid"):
        installer.validate_plugin_dir(pdir)
    monkeypatch.setattr(os, "lstat", real_lstat)

    # Windows mock branch: reject symlinked .dll and host DLL importing CUDA
    wdir = tmp_path / "plugins_win"
    wdir.mkdir()
    good_kdll = wdir / "libquantfunc_kernels.dll"
    good_kdll.write_bytes(_build_synthetic_pe(["kernel32.dll", "cudart64_13.dll"]))
    monkeypatch.setattr(installer.os, "name", "nt")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    assert installer.validate_plugin_dir(wdir) == str(wdir.resolve())

    # Symlink .dll rejected on Windows branch
    sym_dll = wdir / "extra.dll"
    sym_dll.symlink_to(good_kdll)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.validate_plugin_dir(wdir)
    sym_dll.unlink()

    # NVIDIA CUDA runtime redistributable DLLs matching torch CUDA major are allowed alongside kernels
    for redist_name, redist_imps in (
        ("cudart64_13.dll", ["kernel32.dll"]),
        ("cublas64_13.dll", ["kernel32.dll", "cublasLt64_13.dll"]),
        ("cudnn64_9.dll", ["kernel32.dll", "cudart64_13.dll"]),
        ("cudnn_ops64_9.dll", ["kernel32.dll", "cudart64_13.dll"]),
        ("curand64_10.dll", ["kernel32.dll", "cudart64_13.dll"]),
        ("cufft64_11.dll", ["kernel32.dll", "cudart64_13.dll"]),
        ("cusolver64_11.dll", ["kernel32.dll", "cudart64_13.dll"]),
        ("cusparse64_12.dll", ["kernel32.dll", "cudart64_13.dll"]),
        ("nvrtc64_130_0.dll", ["kernel32.dll"]),
        ("nvJitLink_130_0.dll", ["kernel32.dll"]),
    ):
        rdll = wdir / redist_name
        rdll.write_bytes(_build_synthetic_pe(redist_imps))
        assert installer.validate_plugin_dir(wdir) == str(wdir.resolve())
        rdll.unlink()

    # Mismatched CUDA toolkit redistributable DLL is still rejected
    bad_cublas = wdir / "cublas64_12.dll"
    bad_cublas.write_bytes(_build_synthetic_pe(["kernel32.dll", "cublasLt64_12.dll"]))
    with pytest.raises(RuntimeError, match="mismatched with torch CUDA 13"):
        installer.validate_plugin_dir(wdir)
    bad_cublas.unlink()

    # Spoofed CUDA 13 redist DLL or cuDNN library importing CUDA 12 PE is rejected
    for spoof_name, spoof_imps, err_pat in (
        ("cublas64_13.dll", ["kernel32.dll", "cudart64_12.dll"], "incompatible CUDA PE"),
        ("cudnn64_9.dll", ["kernel32.dll", "cudart64_12.dll"], "incompatible CUDA PE"),
        ("cudnn_evil_13.dll", ["kernel32.dll", "cudart64_12.dll"], "forbidden CUDA PE imports"),
    ):
        sdll = wdir / spoof_name
        sdll.write_bytes(_build_synthetic_pe(spoof_imps))
        with pytest.raises(RuntimeError, match=err_pat):
            installer.validate_plugin_dir(wdir)
        sdll.unlink()

    # Non-PE masquerading as CUDA redist DLL is rejected
    bad_pe_redist = wdir / "cublas64_13.dll"
    bad_pe_redist.write_bytes(b"NOT_A_PE_HEADER")
    with pytest.raises(RuntimeError, match="not a valid PE binary"):
        installer.validate_plugin_dir(wdir)
    bad_pe_redist.unlink()

    # Non-kernel DLL importing CUDA rejected on Windows branch
    bad_host_dll = wdir / "quantfunc.dll"
    bad_host_dll.write_bytes(_build_synthetic_pe(["kernel32.dll", "cudart64_12.dll"]))
    with pytest.raises(RuntimeError, match="forbidden CUDA PE imports"):
        installer.validate_plugin_dir(wdir)
    bad_host_dll.unlink()

    # QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1 bypasses version mismatch check
    monkeypatch.setattr(installer.os, "name", "posix")
    host_so = tmp_path / "libquantfunc.so"
    host_so.write_bytes(_build_synthetic_elf(["libc.so.6"]))
    (tmp_path / "libquantfunc_kernels.so").write_bytes(_build_synthetic_elf(["libcudart.so.12"]))
    monkeypatch.delenv("QF_KERNEL_PLUGIN_DIR", raising=False)
    monkeypatch.setenv("QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN", "1")
    installer.assert_toolchain_compatible(host_so)  # does not raise


# ── Test 8: PE guard, Windows add_dll_directory, Linux dlinfo, QF_LOG_LEVEL ──


def test_pe_guard_windows_dll_dir_dlinfo_and_log_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Synthetic PE with forbidden cudart64_12.dll rejected
    bad_pe = tmp_path / "quantfunc.dll"
    bad_pe.write_bytes(_build_synthetic_pe(["kernel32.dll", "cudart64_12.dll"]))
    assert "cudart64_12.dll" in installer.pe_imports(bad_pe)
    monkeypatch.delenv("QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN", raising=False)
    monkeypatch.delenv("QF_KERNEL_PLUGIN_DIR", raising=False)
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 12)
    with pytest.raises(RuntimeError, match="forbidden CUDA PE imports"):
        installer.assert_toolchain_compatible(bad_pe)

    # Windows os.add_dll_directory called and persisted in _DLL_DIR_HANDLES
    added_dirs: list[str] = []

    class _DummyHandle:
        pass

    monkeypatch.setattr(loader, "_IS_WINDOWS", True)
    monkeypatch.setattr(os, "add_dll_directory", lambda d: (added_dirs.append(d), _DummyHandle())[1], raising=False)
    before_count = len(loader._DLL_DIR_HANDLES)
    loader._register_windows_dll_dirs(str(bad_pe))
    assert str(tmp_path.resolve()) in added_dirs
    assert len(loader._DLL_DIR_HANDLES) >= before_count + 1

    # Linux dlinfo guard refuses external non-torch CUDA soname
    with pytest.raises(RuntimeError, match="outside PyTorch's CUDA library set"):
        loader._assert_torch_cuda_family(
            provided={"libcublas.so.13"},
            dirs={"/opt/torch/lib"},
            linker=lambda name: "/usr/local/cuda-12/lib64/libcublas.so.13",
        )
    # Matching torch directory passes cleanly
    loader._assert_torch_cuda_family(
        provided={"libcublas.so.13"},
        dirs={"/opt/torch/lib"},
        linker=lambda name: "/opt/torch/lib/libcublas.so.13",
    )

    # set_log_level / get_log_level / set_log_stderr never trigger library loading
    monkeypatch.setattr(loader, "_LIB", None)
    monkeypatch.setattr(loader, "_LOG_LEVEL", None)
    loader.set_log_level(2)
    loader.set_log_stderr(1)
    assert loader._LIB is None
    assert loader.get_log_level() == 2


# ── Test 9: 12/21 allowlists, 25/11 rejections, 256KiB / 1MiB / depth 16 ─────


def test_allowlists_legacy_rejection_and_json_bounds(fake_qf_lib: FakeQFLib) -> None:
    assert len(handle.CREATE_CONFIG_ALLOWLIST) == 23
    assert "keep_host_backup" in handle.CREATE_CONFIG_ALLOWLIST
    assert "weight_bit_mode" in handle.CREATE_CONFIG_ALLOWLIST
    assert len(handle.FORBIDDEN_CREATE_KEYS) == 26
    assert "step_cache_diff_beta" in handle.FORBIDDEN_CREATE_KEYS
    assert len(handle.SESSION_OPTIONS_ALLOWLIST) == 50
    assert "attn_head_chunks" in handle.SESSION_OPTIONS_ALLOWLIST
    assert handle.TRACK2_IMAGE_SESSION_KEYS.issubset(handle.SESSION_OPTIONS_ALLOWLIST)
    assert handle.T16_COND_SELECT_SESSION_KEYS.issubset(handle.SESSION_OPTIONS_ALLOWLIST)
    assert handle.V027_FLUX_SESSION_KEYS.issubset(handle.SESSION_OPTIONS_ALLOWLIST)
    assert handle.V027_QWEN_IMAGE_SESSION_KEYS.issubset(handle.SESSION_OPTIONS_ALLOWLIST)
    assert handle.DUAL_XFM_SESSION_KEYS.issubset(handle.SESSION_OPTIONS_ALLOWLIST)
    assert handle.V028_SESSION_KEYS.issubset(handle.SESSION_OPTIONS_ALLOWLIST)
    assert handle.V030_SESSION_KEYS.issubset(handle.SESSION_OPTIONS_ALLOWLIST)
    assert handle.V031_SESSION_KEYS.issubset(handle.SESSION_OPTIONS_ALLOWLIST)
    assert (
        len(
            handle.SESSION_OPTIONS_ALLOWLIST
            - handle.TRACK2_IMAGE_SESSION_KEYS
            - handle.T16_COND_SELECT_SESSION_KEYS
            - handle.V028_SESSION_KEYS
            - handle.V030_SESSION_KEYS
            - handle.V031_SESSION_KEYS
        )
        == 26
    )
    assert len(handle.REJECTED_LEGACY_OPTION_KEYS) == 11
    assert WIRE_QUALITY_RATIO_KEY in handle.FORBIDDEN_CREATE_KEYS
    assert WIRE_QUALITY_RATIO_KEY in handle.SESSION_OPTIONS_ALLOWLIST

    # All 13 valid create keys pass
    valid_create = {
        "model_arch": "krea2",
        "config_path": "/tmp/config.json",
        "connectors_path": "",
        "attention_backend": "auto",
        "offload_mode": "auto",
        "pinned_memory": False,
        "vram_budget_mb": 0,
        "act_scale_g32": False,
        "glu_fuse": True,
        "server_url": "https://service.quantfunc.com",
        "api_key": "",
        "cache_dir": "/tmp/cache",
        "keep_host_backup": "auto",
    }
    encoded = handle.validate_create_config(valid_create)
    assert encoded is not None

    # Every one of the 26 FORBIDDEN_CREATE_KEYS is rejected even when nested inside dict/list
    for bad_key in handle.FORBIDDEN_CREATE_KEYS:
        with pytest.raises(errors.InvalidArgError):
            handle.validate_create_config({bad_key: 1})
        with pytest.raises(errors.InvalidArgError):
            handle.validate_create_config({"model_arch": [{"nested": {bad_key: 1}}]})

    # Unknown create key rejected
    with pytest.raises(errors.InvalidArgError):
        handle.validate_create_config({"unknown_key": True})

    # All 21 valid session keys pass
    valid_session = {
        "attention_backend": "int8",
        "step_cache_thresh": 0.1,
        "block_cache_thresh": 0.05,
        WIRE_QUALITY_RATIO_KEY: 0.8,
        "cat_external_signal": False,
        "sparse": {"enabled": True, "selector": "svg2", "tau": 1.3, "min_tokens": 4096},
        "num_frames": 17,
        "fps": 24.0,
        "audio_dims": [1, 32, 2, 10],
        "av_sigma_shift_video": 12.0,
        "av_sigma_shift_audio": 3.0,
        "av_unprocessed_ctx": False,
        "av_conds": [],
        "text_vision_row_ranges": [[0, 4]],
        "frame_t_scales": [1.0],
        "audio_frame_t_scales": [1.0],
        "stg_blocks": [0, 1],
        "disable_av_cross_attn": False,
        "audio_ref_step_gating": True,
        "audio_cond_noise_aug": 0.5,
        "idle_timeout_ms": 60000,
    }
    assert handle.validate_session_options(valid_session) is not None
    for bad_gating in ("true", 1, None):
        with pytest.raises(errors.InvalidArgError, match="audio_ref_step_gating"):
            handle.validate_session_options({"audio_ref_step_gating": bad_gating})
    for bad_aug in (True, False, -0.01, 1.01, "0.5", None, 10**400, 10**500):
        with pytest.raises(errors.InvalidArgError, match="audio_cond_noise_aug"):
            handle.validate_session_options({"audio_cond_noise_aug": bad_aug})
    with pytest.raises(errors.InvalidArgError, match="audio_cond_noise_aug"):
        handle.validate_session_options(f'{{"audio_cond_noise_aug":{"9" * 400}}}')

    # FakeQFLib enforces minimax_h3_image rejection for audio_ref_step_gating and audio_cond_noise_aug
    for disallowed_key, disallowed_val in (("audio_ref_step_gating", True), ("audio_cond_noise_aug", 0.5)):
        parsed_img, st_img, msg_img = fake_qf_lib._validate_session_json(
            json.dumps({disallowed_key: disallowed_val}),
            "minimax_h3_image",
        )
        assert parsed_img is None and st_img == capi.QF_ERR_INVALID_ARG
        assert disallowed_key in msg_img and "minimax_h3_image" in msg_img

    # Every one of the 11 REJECTED_LEGACY_OPTION_KEYS is rejected
    for leg_key in handle.REJECTED_LEGACY_OPTION_KEYS:
        with pytest.raises(errors.InvalidArgError):
            handle.validate_session_options({leg_key: True})

    # Size bounds: create > 256 KiB, session > 1 MiB
    oversize_create = {"config_path": "a" * (handle.MAX_CREATE_JSON_BYTES + 16)}
    with pytest.raises(errors.InvalidArgError, match="byte size"):
        handle.validate_create_config(oversize_create)

    oversize_session = {"av_conds": ["x" * (handle.MAX_SESSION_JSON_BYTES + 16)]}
    with pytest.raises(errors.InvalidArgError, match="byte size"):
        handle.validate_session_options(oversize_session)

    # Depth bound: depth 17 rejected for both create and session
    deep: Any = "leaf"
    for _ in range(16):
        deep = [deep]
    with pytest.raises(errors.InvalidArgError, match="depth"):
        handle.validate_create_config({"model_arch": deep})
    with pytest.raises(errors.InvalidArgError, match="depth"):
        handle.validate_session_options({"av_conds": deep})

    # Verify QFEngineHandle.session_begin enforces validation before calling C-API
    eng = handle.QFEngineHandle.create(fake_qf_lib, "/fake/model.safetensors", {"model_arch": "ltx25"})
    with pytest.raises(errors.InvalidArgError):
        eng.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16, {"audio_enhance": True})
    assert len(fake_qf_lib.sessions) == 0
    eng.destroy()


# ── Test 10: QFEngineHandle VRAM helpers & ref-audio lifecycle ───────────────


def test_handle_vram_helpers_and_ref_audio_lifecycle(fake_qf_lib: FakeQFLib) -> None:
    params = handle.make_create_params(weights_path="/fake/m.safetensors", device_id=0, config_json={"model_arch": "ltx25"})
    cold = handle.estimate_vram(fake_qf_lib, params)
    assert cold.resident_weight_bytes == fake_qf_lib.estimate_resident_bytes
    assert cold.effective_model_bytes(total_vram_bytes=24 << 30) == fake_qf_lib.estimate_resident_bytes
    # Tight VRAM forces offload estimate below full resident bytes
    tight = cold.effective_model_bytes(total_vram_bytes=6 << 30)
    assert cold.min_offload_bytes is not None
    assert cold.min_offload_bytes <= tight < fake_qf_lib.estimate_resident_bytes

    eng = handle.QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "ltx25"})
    assert eng.resident_vram_bytes() == fake_qf_lib.initial_resident_bytes
    assert eng.vram_need_bytes([1, 16, 4, 8, 8]) > 0

    with pytest.raises(ValueError):
        eng.unload_vram(-1)
    with pytest.raises(ValueError):
        eng.unload_vram(capi.QF_UINT64_MAX + 1)

    freed = eng.unload_vram(1 << 30)
    assert freed == (1 << 30)
    assert eng.resident_vram_bytes() == fake_qf_lib.initial_resident_bytes - (1 << 30)

    # Reference-audio borrow prevents destroy until unload_sync() completes
    owner = object()
    eng.retain_reference_audio(owner)
    assert eng.reference_audio_pending() is True
    with pytest.raises(RuntimeError, match="pending"):
        eng.destroy()
    assert eng.xfm is not None  # handle still alive

    assert eng.unload_sync() == capi.QF_OK
    assert eng.reference_audio_pending() is False
    eng.destroy()
    assert eng.xfm is None
    assert len(fake_qf_lib.destroyed) == 1


# ── Test 11 (Mutation M1): Breaking L0 security guards must fail assertions ──


def test_mutation_l0_security_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # M1a: mutating host CUDA guard to ignore libcudart must fail the security check
    host_bad = tmp_path / "libquantfunc.so"
    kern_ok = tmp_path / "libquantfunc_kernels.so"
    host_bad.write_bytes(_build_synthetic_elf(["libc.so.6", "libcudart.so.13"]))
    kern_ok.write_bytes(_build_synthetic_elf(["libcudart.so.13"]))
    monkeypatch.delenv("QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN", raising=False)
    monkeypatch.delenv("QF_KERNEL_PLUGIN_DIR", raising=False)
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)

    # Baseline passes (security guard rejects bad host)
    with pytest.raises(RuntimeError, match="forbidden CUDA"):
        installer.assert_toolchain_compatible(host_bad)

    # Mutate: disable _host_forbidden_cuda -> guard stops rejecting!
    monkeypatch.setattr(installer, "_host_forbidden_cuda", lambda p: [])
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(RuntimeError, match="forbidden CUDA"):
            installer.assert_toolchain_compatible(host_bad)

    # M1b: mutating validate_https_url to accept http:// breaks security assertion
    with pytest.raises(ValueError):
        installer.validate_https_url("http://insecure.example")
    monkeypatch.setattr(installer, "validate_https_url", lambda u: u)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(ValueError):
            installer.validate_https_url("http://insecure.example")

    # M1c: mutating validate_plugin_dir to skip symlink check breaks symlink assertion
    real_d = tmp_path / "real_p"
    real_d.mkdir(mode=0o755)
    sym_d = tmp_path / "sym_p"
    sym_d.symlink_to(real_d)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.validate_plugin_dir(sym_d)
    monkeypatch.setattr(installer, "validate_plugin_dir", lambda p: str(p))
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(RuntimeError, match="symlink"):
            installer.validate_plugin_dir(sym_d)


# ── Engine Update Parity Tests (ComfyUI-QuantFunc qf_engine.py alignment) ────


def test_engine_compat_version_override_and_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    """5a migration: QF_ENGINE_COMPAT_VERSION default, override, blank fallback, and invalid-value refusal."""
    monkeypatch.delenv("QF_ENGINE_COMPAT_VERSION", raising=False)
    assert installer._engine_compat_version() == installer.ENGINE_COMPAT_VERSION == "0.0.08"
    monkeypatch.setenv("QF_ENGINE_COMPAT_VERSION", "   ")
    assert installer._engine_compat_version() == "0.0.08"
    monkeypatch.setenv("QF_ENGINE_COMPAT_VERSION", "0.0.09")
    assert installer._engine_compat_version() == "0.0.09"
    for bad_ver in ("bad", "0.0", "1.2.3.4", "0.0.09-beta"):
        monkeypatch.setenv("QF_ENGINE_COMPAT_VERSION", bad_ver)
        with pytest.raises(ValueError, match="Malformed engine compatibility version"):
            installer._engine_compat_version()


def test_claim_strips_superseded_sms_and_removes_old_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    eng_dir = tmp_path / "claim_test"
    # Install v0.0.17 claiming [86, 89] under gpu_set "legacy"
    r17, _, _ = _make_mock_release(version="0.0.17", gpu_set="legacy", sms=[86, 89], base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r17))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    bin_dir = eng_dir / "linux"
    assert (bin_dir / ".engine-legacy-cu13.json").is_file()

    # Now install v0.0.18 claiming [89] under gpu_set "ada" -> legacy marker should be stripped to [86]
    r18, _, _ = _make_mock_release(version="0.0.18", gpu_set="ada", sms=[89], base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r18))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    legacy_m = json.loads((bin_dir / ".engine-legacy-cu13.json").read_text(encoding="utf-8"))
    assert legacy_m["sms"] == [86]

    # Now install v0.0.19 claiming [86, 89] under "ada" -> legacy marker + dir completely removed, old 0.0.18 kept as previous until next upgrade
    r19, _, _ = _make_mock_release(version="0.0.19", gpu_set="ada", sms=[86, 89], base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r19))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert not (bin_dir / ".engine-legacy-cu13.json").exists()
    assert not (bin_dir / "0.0.17-legacy-cu13").exists()

    # Install v0.0.20 under "ada" -> 0.0.18-ada-cu13 must now be removed (keep only 0.0.20 and previous 0.0.19)
    r20, _, _ = _make_mock_release(version="0.0.20", gpu_set="ada", sms=[86, 89], base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r20))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert (bin_dir / "0.0.20-ada-cu13").is_dir()
    assert (bin_dir / "0.0.19-ada-cu13").is_dir()
    assert not (bin_dir / "0.0.18-ada-cu13").exists()


def test_same_version_sha256_drift_redownload_and_atomic_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    eng_dir = tmp_path / "drift"
    r1, host1, kern1 = _make_mock_release(
        version="0.0.18",
        pair_id="11111111111111111111111111111111",
        base_url=base_url,
    )
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r1))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    host_path = Path(installer.resolve_so_path(engine_dir=eng_dir))
    assert host_path.read_bytes() == host1

    # Same version 0.0.18 republishes with new SHA-256, but replace fails mid-way -> rollback preserves host1!
    r2, host2, kern2 = _make_mock_release(
        version="0.0.18",
        pair_id="22222222222222222222222222222222",
        base_url=base_url,
    )
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r2))
    real_replace = os.replace
    replace_calls = {"n": 0}

    def fail_on_host_replace(src: Any, dst: Any) -> None:
        replace_calls["n"] += 1
        if str(dst).endswith("libquantfunc.so"):
            raise OSError("simulated disk full during host replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_host_replace)
    with pytest.raises(RuntimeError, match="existing installation preserved"):
        installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    monkeypatch.setattr(os, "replace", real_replace)

    # Original pair is completely intact after rollback!
    assert host_path.read_bytes() == host1
    assert (host_path.parent / "libquantfunc_kernels.so").read_bytes() == kern1

    # Now allow replace to succeed -> same-version SHA-256 drift upgrades cleanly to host2/kern2
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert host_path.read_bytes() == host2
    assert (host_path.parent / "libquantfunc_kernels.so").read_bytes() == kern2


def test_windows_locked_dll_same_version_update_renames_aside(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "windows")
    monkeypatch.setattr(installer, "_install_lock", lambda path: installer.contextlib.nullcontext())
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 120)
    monkeypatch.setattr(installer.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(installer, "_host_forbidden_cuda_pe", lambda path: [])
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    def _win_routes(host_b: bytes, kern_b: bytes, addons: dict[str, bytes] | None = None) -> dict[str, bytes]:
        _ = addons
        doc = _make_signed_manifest_doc(
            version="0.0.18",
            plat_key="win32",
            plat_subdir="windows",
            cuda=13,
            gpu_set="sm120a",
            sms=[120],
            host_name="quantfunc.dll",
            host_bytes=host_b,
            kernel_name="libquantfunc_kernels.dll",
            kernel_bytes=kern_b,
            win_auth_required=False,
        )
        env_bytes = _sign_manifest_doc(doc)
        return {
            f"{base_url}/latest_manifest.json": env_bytes,
            f"{base_url}/0.0.18/windows/quantfunc.dll": host_b,
            f"{base_url}/0.0.18/windows/sm120a/libquantfunc_kernels.dll": kern_b,
        }

    real_replace = os.replace
    real_remove = os.remove
    real_rename = os.rename

    # Guard 1: Windows fresh install (no existing dst) PermissionError propagates without rename-aside
    fresh_dir = tmp_path / "win_fresh_perm"
    r_fresh = _win_routes(b"MZ-FRESH-H", b"MZ-FRESH-K")
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r_fresh))

    def fresh_perm(src: Any, dst: Any) -> None:
        if os.path.basename(str(dst)) == "libquantfunc_kernels.dll":
            raise PermissionError(13, "WinError 5 fresh", str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fresh_perm)
    with pytest.raises(PermissionError):
        installer.install_engine(engine_dir=fresh_dir, base_url=base_url)
    monkeypatch.setattr(os, "replace", real_replace)

    eng_dir = tmp_path / "win_eng"
    h1, k1 = b"MZ-WIN-HOST-1", b"MZ-WIN-KERN-1"
    r1 = _win_routes(h1, k1)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r1))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    host_path = Path(installer.resolve_so_path(engine_dir=eng_dir))
    pair_dir = host_path.parent
    marker_path = eng_dir / "windows" / ".engine-sm120a-cu13.json"
    addon_file = pair_dir / "helper.stale-1.dll"
    addon_file.write_bytes(b"ADDON-KEEP")
    assert host_path.read_bytes() == h1
    assert addon_file.read_bytes() == b"ADDON-KEEP"

    # Simulate Windows loaded-DLL PermissionError on os.replace AND locked stale in finally
    h2, k2 = b"MZ-WIN-HOST-2", b"MZ-WIN-KERN-2"
    r2 = _win_routes(h2, k2)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r2))
    perm_hits = {"n": 0}
    locked_stales: set[str] = set()

    def locked_replace(src: Any, dst: Any) -> None:
        if os.path.exists(dst) and os.path.basename(str(dst)) in ("quantfunc.dll", "libquantfunc_kernels.dll"):
            perm_hits["n"] += 1
            raise PermissionError(13, "WinError 5 locked DLL", str(dst))
        real_replace(src, dst)

    def block_stale_remove(p: Any) -> None:
        if ".stale-" in os.path.basename(str(p)):
            locked_stales.add(os.path.basename(str(p)))
            raise PermissionError(13, "WinError 5 locked stale", str(p))
        real_remove(p)

    monkeypatch.setattr(os, "replace", locked_replace)
    monkeypatch.setattr(os, "remove", block_stale_remove)
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    monkeypatch.setattr(os, "replace", real_replace)
    assert perm_hits["n"] == 2
    assert len(locked_stales) == 2
    assert host_path.read_bytes() == h2
    assert (pair_dir / "libquantfunc_kernels.dll").read_bytes() == k2
    assert (pair_dir / "helper.stale-1.dll").read_bytes() == b"ADDON-KEEP"

    # Skip branch tolerates locked stale OSError, then cleans unlocked stale while preserving add-on, symlink & dir
    victim = tmp_path / "outside_victim.bin"
    victim.write_bytes(b"SAFE")
    stale_sym = pair_dir / ".quantfunc.dll.stale-999-abcdef01"
    os.symlink(victim, stale_sym)
    stale_sub = pair_dir / ".quantfunc.dll.stale-998-abcdef02"
    stale_sub.mkdir()

    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert all((pair_dir / s).exists() for s in locked_stales)

    monkeypatch.setattr(os, "remove", real_remove)
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert not any((pair_dir / s).exists() for s in locked_stales)
    assert (pair_dir / "helper.stale-1.dll").read_bytes() == b"ADDON-KEEP"
    assert victim.exists() and stale_sym.is_symlink() and stale_sub.is_dir()
    stale_sym.unlink()
    stale_sub.rmdir()

    # Update branch cleans pre-existing unlocked stale file
    pre_stale = pair_dir / ".quantfunc.dll.stale-777-deadbeef"
    pre_stale.write_bytes(b"OLD")
    h2b, k2b = b"MZ-WIN-HOST-2B", b"MZ-WIN-KERN-2B"
    r2b = _win_routes(h2b, k2b)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r2b))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert not pre_stale.exists()
    assert host_path.read_bytes() == h2b
    assert (pair_dir / "helper.stale-1.dll").read_bytes() == b"ADDON-KEEP"

    # Negative 1: kernel renames aside, then host fails -> rollback restores h2b/k2b intact
    h3, k3 = b"MZ-WIN-HOST-3", b"MZ-WIN-KERN-3"
    r3 = _win_routes(h3, k3)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r3))

    def fail_host_after_stale(src: Any, dst: Any) -> None:
        if os.path.basename(str(dst)) == "libquantfunc_kernels.dll" and os.path.exists(dst):
            raise PermissionError(13, "WinError 5 locked kernel", str(dst))
        if os.path.basename(str(dst)) == "quantfunc.dll":
            raise OSError("simulated disk full on host")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_host_after_stale)
    with pytest.raises(RuntimeError, match="existing installation preserved"):
        installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    monkeypatch.setattr(os, "replace", real_replace)
    assert host_path.read_bytes() == h2b
    assert (pair_dir / "libquantfunc_kernels.dll").read_bytes() == k2b

    # Negative 2: BOTH kernel & host rename aside + replace, then _claim fails -> rollback restores both
    monkeypatch.setattr(os, "replace", locked_replace)
    orig_claim = installer._claim
    monkeypatch.setattr(installer, "_claim", lambda *a, **kw: (_ for _ in ()).throw(OSError("claim failed")))
    with pytest.raises(RuntimeError, match="existing installation preserved"):
        installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    monkeypatch.setattr(os, "replace", real_replace)
    monkeypatch.setattr(installer, "_claim", orig_claim)
    assert host_path.read_bytes() == h2b
    assert (pair_dir / "libquantfunc_kernels.dll").read_bytes() == k2b

    # Negative 3: rename dst->stale succeeds, retry replace fails -> outer rollback restores dst from stale
    retry_hits = {"k": 0}

    def fail_retry_replace(src: Any, dst: Any) -> None:
        if os.path.basename(str(dst)) == "libquantfunc_kernels.dll":
            retry_hits["k"] += 1
            if retry_hits["k"] == 1:
                raise PermissionError(13, "WinError 5 locked", str(dst))
            raise OSError("AV locked .part on retry")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_retry_replace)
    with pytest.raises(RuntimeError, match="existing installation preserved"):
        installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    monkeypatch.setattr(os, "replace", real_replace)
    assert (pair_dir / "libquantfunc_kernels.dll").read_bytes() == k2b
    assert marker_path.exists()

    # Negative 4 (fail-closed): rename dst->stale succeeds, retry replace fails AND rename(stale,dst) fails
    # MUST set rollback_failed=True, remove marker, and NEVER claim "existing installation preserved"
    retry_hits["k"] = 0

    def fail_restore_rename(src: Any, dst: Any) -> None:
        if ".stale-" in os.path.basename(str(src)):
            raise OSError("simulated restore rename failure")
        real_rename(src, dst)

    monkeypatch.setattr(os, "replace", fail_retry_replace)
    monkeypatch.setattr(os, "rename", fail_restore_rename)
    with pytest.raises(RuntimeError, match="rollback failed") as exc_info:
        installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert "existing installation preserved" not in str(exc_info.value)
    monkeypatch.setattr(os, "replace", real_replace)
    monkeypatch.setattr(os, "rename", real_rename)
    assert not marker_path.exists()


def test_linux_permission_error_does_not_rename_aside(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    routes1, _, _ = _make_mock_release(base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(routes1))
    eng_dir = tmp_path / "lin_perm_eng"
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    pair_dir = Path(installer.resolve_so_path(engine_dir=eng_dir)).parent

    # Corrupt kernel so re-download runs, then inject PermissionError on replace
    (pair_dir / "libquantfunc_kernels.so").write_bytes(b"corrupt")
    real_replace = os.replace

    def lin_perm(src: Any, dst: Any) -> None:
        if os.path.basename(str(dst)) == "libquantfunc.so":
            raise PermissionError(13, "POSIX EACCES", str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", lin_perm)
    with pytest.raises(RuntimeError, match="PermissionError"):
        installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    monkeypatch.setattr(os, "replace", real_replace)
    assert not any(".stale-" in p.name for p in pair_dir.iterdir())


def test_zero_auto_pull_no_self_heal_and_disk_corruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Track D5 S02/S05: Zero automatic reinstall on load failure or disk corruption; _ENGINE_REINSTALLED removed."""
    import warnings

    assert not hasattr(installer, "_ENGINE_REINSTALLED")

    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    routes, _, _ = _make_mock_release(base_url=base_url)
    http_calls: list[str] = []

    def _spy_open(url: str, **_kw: Any) -> Any:
        http_calls.append(url)
        if url not in routes:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _FakeHttpResponse(url, routes[url])

    monkeypatch.setattr(installer, "_engine_http_open", _spy_open)

    eng_dir = tmp_path / "no_self_heal"
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    so_path = installer.resolve_so_path(engine_dir=eng_dir)
    http_before = len(http_calls)

    # CDLL load failure MUST NOT trigger any reinstall and MUST mention `quantfunc update`
    msg1 = installer._engine_load_failed(so_path, OSError("missing libcudart"), engine_dir=eng_dir)
    assert "quantfunc update" in msg1
    assert len(http_calls) == http_before

    # Windows double PermissionError (in-use DLL) surfaces actionable close-process guidance
    win_msg = installer._engine_load_failed(
        so_path,
        PermissionError("WinError 5"),
        engine_dir=eng_dir,
    )
    assert "quantfunc update" in win_msg

    # _engine_load_ok is a clean no-op
    installer._engine_load_ok(so_path, engine_dir=eng_dir)

    # Disk corruption fails closed with SHA-256 mismatch and zero automatic download (even if deprecated kwarg passed)
    Path(so_path).write_bytes(b"tampered-on-disk")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="SHA-256"):
            installer.resolve_so_path(engine_dir=eng_dir, trigger_self_heal=True)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert len(http_calls) == http_before
    assert not installer.has_ready_so(engine_dir=eng_dir)


def test_check_engine_update_readonly_and_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    eng_dir = tmp_path / "update_check"
    r18, _, _ = _make_mock_release(version="0.0.18", base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r18))

    # Before install: read-only check reports update available and creates no files
    info0 = installer.check_engine_update(engine_dir=eng_dir, base_url=base_url)
    assert info0.installed_version is None
    assert info0.latest_version == "0.0.18"
    assert info0.update_available is True
    assert not eng_dir.exists()

    # After install: up to date
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    info1 = installer.check_engine_update(engine_dir=eng_dir, base_url=base_url)
    assert info1.installed_version == "0.0.18"
    assert info1.latest_version == "0.0.18"
    assert info1.update_available is False

    # Newer remote release -> update_available True
    r19, _, _ = _make_mock_release(version="0.0.19", base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r19))
    info2 = installer.check_engine_update(engine_dir=eng_dir, base_url=base_url)
    assert info2.installed_version == "0.0.18"
    assert info2.latest_version == "0.0.19"
    assert info2.update_available is True


def test_start_engine_install_deprecated_noop_and_preflight_zero_side_effect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Track D5 S03/M-S4: start_engine_install is deprecated 0-download no-op; invalid args fail BEFORE mkdir."""
    import warnings

    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    # Pre-FS validation: invalid device_idx / base_url / source MUST fail BEFORE creating engine_dir or network I/O
    net_called = False

    def _boom_net(url: str, **_kw: Any) -> Any:
        nonlocal net_called
        net_called = True
        raise AssertionError(f"Network must not be called for invalid args: {url}")

    monkeypatch.setattr(installer, "_engine_http_open", _boom_net)
    nonexistent_dir = tmp_path / "must_not_be_created"
    with pytest.raises(ValueError, match="device_idx"):
        installer.install_engine(device_idx=-1, engine_dir=nonexistent_dir)
    assert not nonexistent_dir.exists()
    assert not net_called

    with pytest.raises(ValueError, match="HTTPS"):
        installer.install_engine(engine_dir=nonexistent_dir, base_url="http://insecure.example/engine")
    assert not nonexistent_dir.exists()
    assert not net_called

    with pytest.raises(ValueError, match="source"):
        installer.install_engine(engine_dir=nonexistent_dir, source="bogus_mirror")
    assert not nonexistent_dir.exists()
    assert not net_called

    # Unsupported architecture (aarch64) fails closed with zero network
    monkeypatch.setattr(installer.platform, "machine", lambda: "aarch64")
    with pytest.raises(RuntimeError, match="x86_64|AMD64|aarch64"):
        installer.install_engine(engine_dir=nonexistent_dir)
    assert not nonexistent_dir.exists()
    assert not net_called
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")

    # Deprecated start_engine_install emits DeprecationWarning, starts no network call, keeps existing pair
    eng_dir = tmp_path / "offline_test"
    r18, _, _ = _make_mock_release(version="0.0.18", base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r18))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)

    monkeypatch.setattr(installer, "_engine_http_open", _boom_net)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = installer.start_engine_install(device_idx=0, engine_dir=eng_dir, base_url=base_url)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    t.join(timeout=2.0)
    assert not net_called
    assert installer.has_ready_so(engine_dir=eng_dir) is True

    # Local override lock file skips download with status "local"
    dev_dir = tmp_path / "dev_lock_dir"
    (dev_dir / "linux").mkdir(parents=True)
    (dev_dir / "linux" / ".dev_lib_lock").write_text("local", encoding="utf-8")
    assert installer.install_engine(engine_dir=dev_dir, base_url=base_url) is None
    assert installer.engine_install_status()[0] == "local"


def test_load_lib_zero_auto_pull_and_explicit_auto_install_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_qf_lib: FakeQFLib,
) -> None:
    """Track D5 S02/M-S1: load_lib defaults to auto_install=False & zero background pull even with QF_AUTO_UPDATE=1."""
    import warnings

    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    # 1. Missing engine with default auto_install=False fails closed with actionable `quantfunc update` hint
    empty_dir = tmp_path / "empty_engine_dir"
    monkeypatch.setenv("QF_ENGINE_DIR", str(empty_dir))
    monkeypatch.setattr(loader, "_LIB", None)
    monkeypatch.setattr(loader, "_LIB_PATH", None)
    monkeypatch.setattr(loader, "_engine_local_choice", lambda: None)
    net_calls: list[str] = []
    monkeypatch.setattr(installer, "_engine_http_open", lambda url, **_kw: net_calls.append(url))
    with pytest.raises(RuntimeError, match="quantfunc update"):
        loader.load_lib(device_id=0)
    assert net_calls == []

    # 2. Installed engine loads cleanly with ZERO network calls even if legacy QF_AUTO_UPDATE=1 is set
    eng_dir = tmp_path / "load_zero_pull"
    monkeypatch.setenv("QF_ENGINE_DIR", str(eng_dir))
    routes, _, _ = _make_mock_release(base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(routes))
    installer.install_engine(engine_dir=eng_dir, base_url=base_url)

    monkeypatch.setattr(installer, "_engine_http_open", lambda url, **_kw: (_ for _ in ()).throw(AssertionError(url)))
    monkeypatch.setattr(loader, "_LIB", None)
    monkeypatch.setattr(loader, "_LIB_PATH", None)
    monkeypatch.setattr(loader, "_IS_WINDOWS", False)
    monkeypatch.setattr(loader, "assert_toolchain_compatible", lambda p: None)
    monkeypatch.setattr(loader, "_torch_cuda_plan", lambda *a: (set(), set(), []))
    monkeypatch.setattr(loader, "_sidecar_preloads", lambda p: [])
    monkeypatch.setattr(loader, "_assert_torch_cuda_family", lambda *a: None)
    monkeypatch.setattr(ctypes, "CDLL", lambda path, **kw: fake_qf_lib)

    for env_val in ("0", "1"):
        monkeypatch.setattr(loader, "_LIB", None)
        monkeypatch.setattr(loader, "_LIB_PATH", None)
        monkeypatch.setenv("QF_AUTO_UPDATE", env_val)
        loaded = loader.load_lib(device_id=0)
        assert loaded is fake_qf_lib

    # 3. Explicit auto_install=True emits DeprecationWarning and synchronously installs when missing
    compat_dir = tmp_path / "compat_auto_install"
    monkeypatch.setenv("QF_ENGINE_DIR", str(compat_dir))
    monkeypatch.setattr(loader, "_LIB", None)
    monkeypatch.setattr(loader, "_LIB_PATH", None)
    install_called: list[dict[str, Any]] = []

    def _spy_install(**kw: Any) -> str:
        install_called.append(kw)
        monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(routes))
        return installer.install_engine(engine_dir=compat_dir, base_url=base_url) or ""

    monkeypatch.setattr(loader, "install_engine", _spy_install)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded3 = loader.load_lib(device_id=0, auto_install=True)
    assert loaded3 is fake_qf_lib
    assert len(install_called) == 1
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


# ── Track 3 (SDK 0.1.1): Handle WeakSet, atexit Drain & 0.0.19 Matrix (S01-S08, S-M1-S-M3) ──


class _TrackableOwner:
    """Minimal weakref-capable owner simulating a borrowed host reference-audio buffer."""


def _drain_live_handles_for_test() -> None:
    gc.collect()
    handle._shutdown_all_handles()
    with handle._LIVE_HANDLES_LOCK:
        handle._LIVE_HANDLES.clear()
        handle._REFERENCE_AUDIO_PENDING_OWNERS.clear()


def test_s01_weakset_gc_and_null_xfm_exclusion(fake_qf_lib: FakeQFLib) -> None:
    _drain_live_handles_for_test()
    try:
        eng_null = handle.QFEngineHandle(fake_qf_lib, None)
        with handle._LIVE_HANDLES_LOCK:
            assert eng_null not in handle._LIVE_HANDLES

        eng = handle.QFEngineHandle.create(fake_qf_lib, "/fake/s01.safetensors", {"model_arch": "krea2"})
        hid = fake_qf_lib.created_configs[-1]["handle_id"]
        with handle._LIVE_HANDLES_LOCK:
            assert eng in handle._LIVE_HANDLES

        ref = weakref.ref(eng)
        del eng
        gc.collect()

        assert ref() is None
        # Non-blocking GC __del__ enqueues raw C destroy without synchronous C++ call inside __del__
        assert fake_qf_lib.destroyed == []
        handle._drain_deferred_raw_c_destroys(suppress_errors=True)
        assert fake_qf_lib.destroyed == [hid]
        with handle._LIVE_HANDLES_LOCK:
            assert len(handle._LIVE_HANDLES) == 0
    finally:
        _drain_live_handles_for_test()


def test_s02_destroy_thread_safe_idempotent_and_raising(fake_qf_lib: FakeQFLib) -> None:
    _drain_live_handles_for_test()
    try:
        eng = handle.QFEngineHandle.create(fake_qf_lib, "/fake/s02.safetensors", {"model_arch": "krea2"})
        orig_destroy = fake_qf_lib.qf_xfm_destroy
        destroy_calls = 0

        def _slow_destroy(xfm: Any) -> None:
            nonlocal destroy_calls
            destroy_calls += 1
            time.sleep(0.01)
            orig_destroy(xfm)

        fake_qf_lib.qf_xfm_destroy = _slow_destroy

        barrier = threading.Barrier(8)
        thread_errors: list[BaseException] = []

        def _worker() -> None:
            try:
                barrier.wait(timeout=5.0)
                eng.destroy()
            except BaseException as exc:  # noqa: BLE001
                thread_errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert thread_errors == []
        assert destroy_calls == 1
        assert eng.xfm is None
        with handle._LIVE_HANDLES_LOCK:
            assert eng not in handle._LIVE_HANDLES

        # Idempotent 2nd call + context manager __enter__/__exit__
        eng.destroy()
        assert destroy_calls == 1
        with handle.QFEngineHandle.create(fake_qf_lib, "/fake/s02ctx.safetensors", {"model_arch": "krea2"}) as ctx_eng:
            assert ctx_eng.xfm is not None
        assert ctx_eng.xfm is None
        assert destroy_calls == 2

        # Raising qf_xfm_destroy MUST still clear xfm=None and discard from _LIVE_HANDLES
        err_lib = FakeQFLib()
        err_calls = 0

        def _boom_destroy(xfm: Any) -> None:
            nonlocal err_calls
            err_calls += 1
            raise RuntimeError("boom-destroy")

        err_lib.qf_xfm_destroy = _boom_destroy
        eng2 = handle.QFEngineHandle.create(err_lib, "/fake/s02b.safetensors", {"model_arch": "krea2"})
        with handle._LIVE_HANDLES_LOCK:
            assert eng2 in handle._LIVE_HANDLES

        with pytest.raises(RuntimeError, match="boom-destroy"):
            eng2.destroy()
        assert err_calls == 1
        assert eng2.xfm is None
        with handle._LIVE_HANDLES_LOCK:
            assert eng2 not in handle._LIVE_HANDLES

        eng2.destroy()
        assert err_calls == 1
    finally:
        _drain_live_handles_for_test()


def test_s03_shutdown_all_handles_drains_isolates_and_is_idempotent(fake_qf_lib: FakeQFLib) -> None:
    _drain_live_handles_for_test()
    try:
        bad_lib = FakeQFLib()
        bad_calls = 0

        def _bad_destroy(xfm: Any) -> None:
            nonlocal bad_calls
            bad_calls += 1
            raise RuntimeError("bad-handle-1")

        bad_lib.qf_xfm_destroy = _bad_destroy

        h1 = handle.QFEngineHandle.create(bad_lib, "/fake/m1.safetensors", {"model_arch": "krea2"})
        h2 = handle.QFEngineHandle.create(fake_qf_lib, "/fake/m2.safetensors", {"model_arch": "krea2"})
        h2.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16)
        h3 = handle.QFEngineHandle.create(fake_qf_lib, "/fake/m3.safetensors", {"model_arch": "krea2"})

        with handle._LIVE_HANDLES_LOCK:
            assert {h1, h2, h3}.issubset(set(handle._LIVE_HANDLES))

        # Must isolate h1's error and cleanly destroy h2 (with active session) and h3
        handle._shutdown_all_handles()

        assert bad_calls == 1
        assert h1.xfm is None
        assert h2.xfm is None
        assert h3.xfm is None
        assert len(fake_qf_lib.destroyed) == 2
        assert fake_qf_lib.sessions[-1]["ended"] is True
        with handle._LIVE_HANDLES_LOCK:
            assert len(handle._LIVE_HANDLES) == 0

        # Idempotent 2nd call performs 0 additional destroys
        handle._shutdown_all_handles()
        assert bad_calls == 1
        assert len(fake_qf_lib.destroyed) == 2
    finally:
        _drain_live_handles_for_test()


def test_s04_shutdown_pending_reference_audio_and_concurrency() -> None:
    _drain_live_handles_for_test()
    try:
        # (a) unload_sync() succeeds
        lib_a = FakeQFLib()
        h_a = handle.QFEngineHandle.create(lib_a, "/fake/a.safetensors", {"model_arch": "ltx25"})
        owner_a = _TrackableOwner()
        ref_a = weakref.ref(owner_a)
        h_a.retain_reference_audio(owner_a)
        del owner_a

        # Runtime destroy() MUST still refuse while pending
        with pytest.raises(RuntimeError, match="pending"):
            h_a.destroy()
        assert h_a.xfm is not None

        handle._shutdown_all_handles()
        gc.collect()
        assert h_a.xfm is None
        assert h_a.reference_audio_pending() is False
        assert len(lib_a.unloads) == 1
        assert len(lib_a.destroyed) == 1
        assert ref_a() is None
        with handle._LIVE_HANDLES_LOCK:
            assert len(handle._REFERENCE_AUDIO_PENDING_OWNERS) == 0

        # (b) unload_sync() fails, end_session_if_open() succeeds
        lib_b = FakeQFLib()
        lib_b.qf_xfm_unload_vram = lambda *a: (_ for _ in ()).throw(RuntimeError("unload failed"))
        h_b = handle.QFEngineHandle.create(lib_b, "/fake/b.safetensors", {"model_arch": "ltx25"})
        h_b.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16)
        owner_b = _TrackableOwner()
        ref_b = weakref.ref(owner_b)
        h_b.retain_reference_audio(owner_b)
        del owner_b

        handle._shutdown_all_handles()
        gc.collect()
        assert lib_b.sessions[-1]["ended"] is True
        assert h_b.xfm is None
        assert h_b.reference_audio_pending() is False
        assert len(lib_b.destroyed) == 1
        assert ref_b() is None
        with handle._LIVE_HANDLES_LOCK:
            assert len(handle._REFERENCE_AUDIO_PENDING_OWNERS) == 0

        # (c) Both unload_sync() and end_session_if_open() fail -> owner_keep stays alive inside _destroy_lock across qf_xfm_destroy
        lib_c = FakeQFLib(fail_session_end_status=capi.QF_ERR_INTERNAL)
        lib_c.qf_xfm_unload_vram = lambda *a: (_ for _ in ()).throw(RuntimeError("unload failed"))
        h_c = handle.QFEngineHandle.create(lib_c, "/fake/c.safetensors", {"model_arch": "ltx25"})
        h_c.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16)
        owner_c = _TrackableOwner()
        ref_c = weakref.ref(owner_c)
        h_c.retain_reference_audio(owner_c)
        del owner_c

        observed_c: dict[str, bool] = {}
        orig_c_destroy = lib_c.qf_xfm_destroy

        def _spy_c_destroy(xfm: Any) -> None:
            observed_c["owner_alive"] = ref_c() is not None
            observed_c["lock_held"] = h_c._destroy_lock._is_owned()
            orig_c_destroy(xfm)

        lib_c.qf_xfm_destroy = _spy_c_destroy
        handle._shutdown_all_handles()
        gc.collect()

        assert observed_c == {"owner_alive": True, "lock_held": True}
        assert ref_c() is None
        assert h_c.xfm is None
        assert h_c.reference_audio_pending() is False
        assert len(lib_c.destroyed) == 1
        with handle._LIVE_HANDLES_LOCK:
            assert len(handle._REFERENCE_AUDIO_PENDING_OWNERS) == 0

        # (d.1) Multi-orphan _REFERENCE_AUDIO_PENDING_OWNERS exception isolation
        lib_o1 = FakeQFLib()
        lib_o1.qf_xfm_unload_vram = lambda *a: (_ for _ in ()).throw(RuntimeError("u1"))
        orig_o1_destroy = lib_o1.qf_xfm_destroy

        def _o1_destroy(xfm: Any) -> None:
            orig_o1_destroy(xfm)
            raise RuntimeError("orphan1 boom")

        lib_o1.qf_xfm_destroy = _o1_destroy
        lib_o2 = FakeQFLib()

        o1 = handle.QFEngineHandle.create(lib_o1, "/fake/o1.safetensors", {"model_arch": "ltx25"})
        o2 = handle.QFEngineHandle.create(lib_o2, "/fake/o2.safetensors", {"model_arch": "ltx25"})
        with handle._LIVE_HANDLES_LOCK:
            handle._LIVE_HANDLES.discard(o1)
            handle._LIVE_HANDLES.discard(o2)
        o1.retain_reference_audio(_TrackableOwner())
        o2.retain_reference_audio(_TrackableOwner())

        handle._shutdown_all_handles()
        assert o1.xfm is None
        assert o2.xfm is None
        assert len(lib_o2.destroyed) == 1
        with handle._LIVE_HANDLES_LOCK:
            assert len(handle._REFERENCE_AUDIO_PENDING_OWNERS) == 0
            assert len(handle._LIVE_HANDLES) == 0

        # (d.2) Concurrent mutation safety under _LIVE_HANDLES_LOCK
        conc_lib = FakeQFLib()
        barrier = threading.Barrier(5)
        conc_errors: list[BaseException] = []

        def _mutator() -> None:
            try:
                barrier.wait(timeout=5.0)
                for i in range(40):
                    h = handle.QFEngineHandle.create(conc_lib, f"/fake/c_{i}.safetensors", {"model_arch": "ltx25"})
                    h.retain_reference_audio(_TrackableOwner())
                    if i % 2 == 0:
                        h.reference_audio_copy_completed()
                        h._reference_audio_owner = None
                        h.destroy()
            except BaseException as exc:  # noqa: BLE001
                conc_errors.append(exc)

        def _shutter() -> None:
            try:
                barrier.wait(timeout=5.0)
                for _ in range(40):
                    handle._shutdown_all_handles()
            except BaseException as exc:  # noqa: BLE001
                conc_errors.append(exc)

        workers = [threading.Thread(target=_mutator) for _ in range(4)] + [threading.Thread(target=_shutter)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=10.0)

        assert conc_errors == []
        handle._shutdown_all_handles()
        with handle._LIVE_HANDLES_LOCK:
            assert len(handle._LIVE_HANDLES) == 0
            assert len(handle._REFERENCE_AUDIO_PENDING_OWNERS) == 0
    finally:
        _drain_live_handles_for_test()


def test_s05_base_transformer_close_and_del_after_shutdown_all_handles(fake_qf_lib: FakeQFLib) -> None:
    import torch

    from quantfunc.models.base import QuantFuncBaseTransformer

    _drain_live_handles_for_test()
    try:
        eng1 = handle.QFEngineHandle.create(fake_qf_lib, "/fake/m1.safetensors", {"model_arch": "krea2"})
        model1 = QuantFuncBaseTransformer(handle=eng1, config={"model_arch": "krea2"}, torch_dtype=torch.float32)
        eng1.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16)

        handle._shutdown_all_handles()
        assert len(fake_qf_lib.destroyed) == 1
        assert eng1.xfm is None
        assert fake_qf_lib.sessions[-1]["ended"] is True

        # Subsequent explicit close() MUST be a safe 0-call no-op
        model1.close()
        assert len(fake_qf_lib.destroyed) == 1
        assert model1._closed is True

        # Subsequent __del__() on a second model MUST also be a safe 0-call no-op
        eng2 = handle.QFEngineHandle.create(fake_qf_lib, "/fake/m2.safetensors", {"model_arch": "krea2"})
        model2 = QuantFuncBaseTransformer(handle=eng2, config={"model_arch": "krea2"}, torch_dtype=torch.float32)
        handle._shutdown_all_handles()
        assert len(fake_qf_lib.destroyed) == 2
        del model2
        gc.collect()
        assert len(fake_qf_lib.destroyed) == 2
    finally:
        _drain_live_handles_for_test()


def test_s06_subprocess_atexit_destroys_surviving_handles_before_finalizing() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script = """
import atexit
import sys

events = []

def _report():
    before_fin = bool(events) and all(not fin for _, fin in events)
    print(f"destroyed_before_finalizing={before_fin}, count={len(events)}")

# Register reporter BEFORE importing quantfunc.native.handle so LIFO runs _shutdown_all_handles first.
atexit.register(_report)

from quantfunc.native.handle import QFEngineHandle

class _StubLib:
    def qf_xfm_destroy(self, xfm):
        events.append((xfm, sys.is_finalizing()))

lib = _StubLib()
_KEEP = [QFEngineHandle(lib, 101), QFEngineHandle(lib, 102)]
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stderr == ""
    assert "destroyed_before_finalizing=True, count=2" in proc.stdout


def test_s07_handle_del_and_object_new_boundary_guards(
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _drain_live_handles_for_test()
    try:
        # (a) sys.is_finalizing() == True -> no-op
        eng_a = handle.QFEngineHandle.create(fake_qf_lib, "/fake/a.safetensors", {"model_arch": "krea2"})
        eng_a._sys = types.SimpleNamespace(is_finalizing=lambda: True)
        eng_a.__del__()
        assert fake_qf_lib.destroyed == []
        assert eng_a.xfm is not None
        eng_a._sys = sys
        eng_a.destroy()

        # (b) sys is None -> no-op
        eng_b = handle.QFEngineHandle.create(fake_qf_lib, "/fake/b.safetensors", {"model_arch": "krea2"})
        eng_b._sys = None
        with monkeypatch.context() as mp:
            mp.setattr(handle, "sys", None)
            eng_b.__del__()
        assert len(fake_qf_lib.destroyed) == 1
        assert eng_b.xfm is not None
        eng_b._sys = sys
        eng_b.destroy()

        # (c) _reference_audio_pending == True -> no-op
        eng_c = handle.QFEngineHandle.create(fake_qf_lib, "/fake/c.safetensors", {"model_arch": "ltx25"})
        eng_c.retain_reference_audio(object())
        eng_c.__del__()
        assert len(fake_qf_lib.destroyed) == 2
        assert eng_c.xfm is not None
        assert eng_c.reference_audio_pending() is True
        eng_c.reference_audio_copy_completed()
        eng_c._reference_audio_owner = None
        eng_c.destroy()

        # (d) _destroy_lock held on another thread -> non-blocking immediate return without deadlock
        eng_d = handle.QFEngineHandle.create(fake_qf_lib, "/fake/d.safetensors", {"model_arch": "krea2"})
        other_locked = threading.Event()
        release_other = threading.Event()

        def _hold_lock() -> None:
            eng_d._destroy_lock.acquire()
            try:
                other_locked.set()
                release_other.wait(timeout=5.0)
            finally:
                eng_d._destroy_lock.release()

        holder = threading.Thread(target=_hold_lock)
        holder.start()
        try:
            assert other_locked.wait(timeout=5.0)
            eng_d.__del__()
            assert len(fake_qf_lib.destroyed) == 3
            assert eng_d.xfm is not None
        finally:
            release_other.set()
            holder.join(timeout=5.0)
        eng_d.destroy()
        assert len(fake_qf_lib.destroyed) == 4

        # (d2) _destroying=True reentrancy guard & __del__ TOCTOU double-check + exception isolation
        eng_toctou = handle.QFEngineHandle.create(fake_qf_lib, "/fake/t.safetensors", {"model_arch": "krea2"})
        eng_toctou._destroying = True
        eng_toctou.__del__()
        eng_toctou.destroy()
        eng_toctou._destroy_for_shutdown()
        assert len(fake_qf_lib.destroyed) == 4
        assert eng_toctou.xfm is not None
        eng_toctou._destroying = False

        class _ToctouLock:
            def __init__(self, inner: threading.RLock, mutator: Any) -> None:
                self._inner = inner
                self._mutator = mutator
                self.released = False

            def acquire(self, blocking: bool = True) -> bool:
                if self._inner.acquire(blocking=blocking):
                    self._mutator()
                    return True
                return False

            def release(self) -> None:
                self.released = True
                self._inner.release()

        # TOCTOU case 1: _reference_audio_pending flipped True between outer check and post-lock check
        real_lock_t = eng_toctou._destroy_lock
        tlock1 = _ToctouLock(real_lock_t, lambda: setattr(eng_toctou, "_reference_audio_pending", True))
        eng_toctou._destroy_lock = tlock1  # type: ignore[assignment]
        eng_toctou.__del__()
        assert tlock1.released is True
        assert len(fake_qf_lib.destroyed) == 4
        assert eng_toctou.xfm is not None
        eng_toctou._reference_audio_pending = False

        # TOCTOU case 2: xfm cleared to None between outer check and post-lock check
        saved_xfm = eng_toctou.xfm
        tlock2 = _ToctouLock(real_lock_t, lambda: setattr(eng_toctou, "xfm", None))
        eng_toctou._destroy_lock = tlock2  # type: ignore[assignment]
        eng_toctou.__del__()
        assert tlock2.released is True
        assert len(fake_qf_lib.destroyed) == 4
        eng_toctou.xfm = saved_xfm
        eng_toctou._destroy_lock = real_lock_t
        eng_toctou.destroy()
        assert len(fake_qf_lib.destroyed) == 5

        # __del__ exception isolation when qf_xfm_destroy raises on deferred drain
        del_err_lib = FakeQFLib()

        def _del_boom(xfm: Any) -> None:
            raise RuntimeError("del-boom")

        del_err_lib.qf_xfm_destroy = _del_boom
        eng_del_err = handle.QFEngineHandle.create(del_err_lib, "/fake/de.safetensors", {"model_arch": "krea2"})
        eng_del_err.__del__()
        assert eng_del_err.xfm is None
        assert eng_del_err._destroying is False
        assert eng_del_err._destroy_lock._is_owned() is False
        handle._drain_deferred_raw_c_destroys(suppress_errors=True)
        eng_del_err_ref = weakref.ref(eng_del_err)
        del eng_del_err
        gc.collect()
        assert eng_del_err_ref() is None
        with handle._LIVE_HANDLES_LOCK:
            assert len(handle._LIVE_HANDLES) == 0

        # end_session_if_open exception branch + retain_reference_audio double-retain branch
        sess_err_lib = FakeQFLib()
        eng_sess = handle.QFEngineHandle.create(sess_err_lib, "/fake/se.safetensors", {"model_arch": "ltx25"})
        sess = eng_sess.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16)
        sess_err_lib.qf_xfm_session_end = lambda s: (_ for _ in ()).throw(RuntimeError("sess-end-boom"))
        assert eng_sess.end_session_if_open() == (True, False)
        assert eng_sess.current_session == sess
        eng_sess.retain_reference_audio(_TrackableOwner())
        with pytest.raises(RuntimeError, match="prior reference-audio"):
            eng_sess.retain_reference_audio(_TrackableOwner())
        eng_sess.reference_audio_copy_completed()
        eng_sess._reference_audio_owner = None
        eng_sess.destroy()

        # (e) object.__new__(QFEngineHandle) with ONLY lib & xfm set across ALL teardown methods
        xfm1 = handle.create_transformer(fake_qf_lib, weights_path="/fake/e1.safetensors", config_json={"model_arch": "krea2"})
        h1 = object.__new__(handle.QFEngineHandle)
        h1.lib = fake_qf_lib
        h1.xfm = xfm1
        assert h1.end_session_if_open() == (False, True)
        assert h1.reference_audio_pending() is False
        h1.destroy()
        assert h1.xfm is None
        assert len(fake_qf_lib.destroyed) == 6

        xfm2 = handle.create_transformer(fake_qf_lib, weights_path="/fake/e2.safetensors", config_json={"model_arch": "krea2"})
        h2 = object.__new__(handle.QFEngineHandle)
        h2.lib = fake_qf_lib
        h2.xfm = xfm2
        h2._destroy_for_shutdown()
        assert h2.xfm is None
        assert len(fake_qf_lib.destroyed) == 7

        xfm3 = handle.create_transformer(fake_qf_lib, weights_path="/fake/e3.safetensors", config_json={"model_arch": "krea2"})
        h3 = object.__new__(handle.QFEngineHandle)
        h3.lib = fake_qf_lib
        h3.xfm = xfm3
        h3.__del__()
        assert h3.xfm is None
        handle._drain_deferred_raw_c_destroys(suppress_errors=True)
        assert len(fake_qf_lib.destroyed) == 8

        # (e.1) object.__new__ with active current_session + normal FakeQFLib (QF_OK) across ALL 4 methods
        for idx in range(4):
            xfm_ok = handle.create_transformer(
                fake_qf_lib,
                weights_path=f"/fake/ok_{idx}.safetensors",
                config_json={"model_arch": "krea2"},
            )
            bpx = capi.QFSessionBeginParams(
                struct_size=ctypes.sizeof(capi.QFSessionBeginParams),
                width=512,
                height=512,
                num_steps=4,
                max_context_dims=(ctypes.c_int32 * 3)(1, 16, 64),
                cond_dtype=capi.QF_DTYPE_BF16,
            )
            sess_ok = ctypes.c_void_p()
            assert fake_qf_lib.qf_xfm_session_begin(xfm_ok, ctypes.byref(bpx), ctypes.byref(sess_ok)) == capi.QF_OK
            h_ok = object.__new__(handle.QFEngineHandle)
            h_ok.lib = fake_qf_lib
            h_ok.xfm = xfm_ok
            h_ok.current_session = sess_ok
            if idx == 0:
                assert h_ok.end_session_if_open() == (True, True)
                assert h_ok.current_session is None
                h_ok.destroy()
            elif idx == 1:
                h_ok.destroy()
            elif idx == 2:
                h_ok._destroy_for_shutdown()
            else:
                h_ok.__del__()
                handle._drain_deferred_raw_c_destroys(suppress_errors=True)
            assert h_ok.current_session is None
            assert h_ok.xfm is None
        assert len(fake_qf_lib.destroyed) == 12

        # (e.2) object.__new__ with _reference_audio_pending=True + _reference_audio_owner across destroy/__del__/_destroy_for_shutdown
        pending_lib = FakeQFLib(fail_session_end_status=capi.QF_ERR_INTERNAL)
        pending_lib.qf_xfm_unload_vram = lambda *a: (_ for _ in ()).throw(RuntimeError("unload boom"))
        xfm_p = handle.create_transformer(pending_lib, weights_path="/fake/p.safetensors", config_json={"model_arch": "ltx25"})
        owner_p = _TrackableOwner()
        ref_p = weakref.ref(owner_p)
        h_p = object.__new__(handle.QFEngineHandle)
        h_p.lib = pending_lib
        h_p.xfm = xfm_p
        h_p._reference_audio_pending = True
        h_p._reference_audio_owner = owner_p
        del owner_p

        with pytest.raises(RuntimeError, match="pending"):
            h_p.destroy()
        assert h_p.xfm is not None
        h_p.__del__()
        assert h_p.xfm is not None
        assert pending_lib.destroyed == []

        observed_p: dict[str, bool] = {}
        orig_p_destroy = pending_lib.qf_xfm_destroy

        def _spy_p_destroy(xfm_arg: Any) -> None:
            observed_p["owner_alive"] = ref_p() is not None
            orig_p_destroy(xfm_arg)

        pending_lib.qf_xfm_destroy = _spy_p_destroy
        h_p._destroy_for_shutdown()
        gc.collect()
        assert observed_p == {"owner_alive": True}
        assert ref_p() is None
        assert h_p.xfm is None
        assert h_p.reference_audio_pending() is False
        assert len(pending_lib.destroyed) == 1

        # object.__new__ with open current_session and stub/None lib lacking C-API methods
        class _StubLib:
            pass

        for idx, stub_lib in enumerate((_StubLib(), None)):
            h_stub = object.__new__(handle.QFEngineHandle)
            h_stub.lib = stub_lib
            h_stub.xfm = 0x9000 + idx
            h_stub.current_session = 0x8000 + idx
            assert h_stub.end_session_if_open() == (True, False)
            assert h_stub.reference_audio_pending() is False
            if idx == 0:
                h_stub.destroy()
            else:
                h_stub._destroy_for_shutdown()
            assert h_stub.xfm is None
            h_stub.__del__()
    finally:
        _drain_live_handles_for_test()


def test_s08_version_bump_l0_zero_torch_and_0_0_19_compat_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc

    assert quantfunc.__version__ == "0.1.13"
    assert installer.ENGINE_COMPAT_VERSION == "0.0.08"

    # L0 pure-stdlib direct import check with torch + all 7 optional deps blocked
    repo_root = Path(__file__).resolve().parent.parent
    l0_script = """
import sys

BLOCKED = (
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "modelscope",
    "fastapi",
    "uvicorn",
    "torch",
)
for mod in BLOCKED:
    sys.modules[mod] = None

import quantfunc.native.handle as h

for mod in BLOCKED:
    assert sys.modules.get(mod) is None, f"Blocked dependency imported by quantfunc.native.handle: {mod}"

destroyed = []
class _Lib:
    def qf_xfm_destroy(self, xfm):
        destroyed.append(xfm)

eng = h.QFEngineHandle(_Lib(), 777)
assert eng in h._LIVE_HANDLES
h._shutdown_all_handles()
assert eng.xfm is None and destroyed == [777]
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", l0_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stderr == ""

    # 0.0.19 backward-compatibility matrix across linux & win32, cu12 & cu13
    entry_017 = {
        "comfy": "0.0.07",
        "comfy-12": "0.0.07",
        "sdk": "0.0.07",
        "sdk-12": "0.0.07",
        "lib": "0.0.17",
        "lib-12": "0.0.17",
        "kernel_so": True,
    }
    entry_018 = {
        "comfy": "0.0.08",
        "comfy-12": "0.0.08",
        "sdk": "0.0.08",
        "sdk-12": "0.0.08",
        "lib": "0.0.18",
        "lib-12": "0.0.18",
        "kernel_so": True,
    }
    entry_019 = {
        "comfy": "0.0.08",
        "comfy-12": "0.0.08",
        "sdk": "0.0.08",
        "sdk-12": "0.0.08",
        "lib": "0.0.19",
        "lib-12": "0.0.19",
        "kernel_so": True,
    }
    full_manifest = {
        "linux": {"0.0.17": dict(entry_017), "0.0.18": dict(entry_018), "0.0.19": dict(entry_019)},
        "win32": {"0.0.17": dict(entry_017), "0.0.18": dict(entry_018), "0.0.19": dict(entry_019)},
    }
    monkeypatch.delenv("QF_ENGINE_COMPAT_VERSION", raising=False)
    # Signed-manifest path replaces legacy _engine_pick_version; verify min_sdk_version compatibility directly
    for plat_key in ("linux", "win32"):
        for cu_major in (13, 12):
            doc_ok = _make_signed_manifest_doc(
                version="0.0.19", plat_key=plat_key, plat_subdir="windows" if plat_key == "win32" else "linux",
                cuda=cu_major, gpu_set="sm89", sms=[89],
                host_name="quantfunc.dll" if plat_key == "win32" else "libquantfunc.so", host_bytes=b"h",
                kernel_name="libquantfunc_kernels.dll" if plat_key == "win32" else "libquantfunc_kernels.so", kernel_bytes=b"k",
                min_sdk="0.0.08",
            )
            assert installer.validate_engine_manifest(doc_ok, require_hashes=True)["engine_version"] == "0.0.19"
            doc_too_new = dict(doc_ok, min_sdk_version="9.9.9")
            plan_new = installer._extract_manifest_plan(doc_too_new, plat_key=plat_key, major=cu_major, sm=89)
            assert plan_new is not None and plan_new["sdk_update_required"] is True

    # End-to-end installer mock upgrade 0.0.18 -> 0.0.19 with signed manifest (zero addons)
    base_url = "https://releases.quantfunc.example/engine"
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    eng_dir = tmp_path / "upgrade_019"
    r18, _, _ = _make_mock_release(version="0.0.18", version_entry_extra={"sdk": "0.0.08", "sdk-12": "0.0.08"}, base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r18))
    res18 = installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert res18 is not None and res18["version"] == "0.0.18"

    r19, host19, _ = _make_mock_release(version="0.0.19", version_entry_extra={"sdk": "0.0.08", "sdk-12": "0.0.08"}, base_url=base_url)
    monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(r19))
    res19 = installer.install_engine(engine_dir=eng_dir, base_url=base_url)
    assert res19 is not None and res19["version"] == "0.0.19"
    assert Path(installer.resolve_so_path(engine_dir=eng_dir)).read_bytes() == host19


def test_mutation_s_m1_m2_m3_lifecycle_and_compat(
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent

    # S-M1: unregistering atexit handler causes surviving globals to skip pre-finalizing cleanup (S06 turns RED)
    sm1_script = """
import atexit
import sys

events = []

def _report():
    print(f"count={len(events)}")

atexit.register(_report)

import quantfunc.native.handle as h
atexit.unregister(h._shutdown_all_handles)

class _StubLib:
    def qf_xfm_destroy(self, xfm):
        events.append((xfm, sys.is_finalizing()))

_KEEP = [h.QFEngineHandle(_StubLib(), 101), h.QFEngineHandle(_StubLib(), 102)]
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", sm1_script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert "count=0" in proc.stdout

    # S-M2: swapping WeakSet to strong set leaks handle after del + gc.collect() (S01 turns RED)
    _drain_live_handles_for_test()
    strong_set: set[Any] = set()
    monkeypatch.setattr(handle, "_LIVE_HANDLES", strong_set)
    try:
        eng = handle.QFEngineHandle.create(fake_qf_lib, "/fake/sm2.safetensors", {"model_arch": "krea2"})
        ref = weakref.ref(eng)
        del eng
        gc.collect()
        assert ref() is not None  # S01 assertion `assert ref() is None` would turn RED!
    finally:
        strong_set.clear()
        monkeypatch.undo()
        _drain_live_handles_for_test()

    # S-M3: mutating 0.0.19 signed manifest min_sdk_version > current SDK blocks install (sdk_update_required)
    doc_019_mut = _make_signed_manifest_doc(
        version="0.0.19", plat_key="linux", plat_subdir="linux", cuda=13, gpu_set="sm89", sms=[89],
        host_name="libquantfunc.so", host_bytes=b"h", kernel_name="libquantfunc_kernels.so", kernel_bytes=b"k",
        min_sdk="9.9.9",
    )
    mut_plan = installer._extract_manifest_plan(doc_019_mut, plat_key="linux", major=13, sm=89)
    assert mut_plan is not None and mut_plan["sdk_update_required"] is True
    monkeypatch.setattr(installer, "ENGINE_COMPAT_VERSION", "0.0.09")
    with pytest.raises(AssertionError):
        assert installer.ENGINE_COMPAT_VERSION == "0.0.08"


def test_s09_cyclic_gc_reentrancy_and_zero_lock_nesting(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from quantfunc.models.base import QuantFuncBaseTransformer

    _drain_live_handles_for_test()
    old_thresh = gc.get_threshold()
    tracked_locks: list[threading.RLock] = []
    nesting_violations: list[str] = []

    class _NoNestRLock:
        def __init__(self) -> None:
            self._inner = threading.RLock()

        def acquire(self, blocking: bool = True) -> bool:
            for dlock in tracked_locks:
                if dlock._is_owned():
                    nesting_violations.append("acquired _LIVE_HANDLES_LOCK while _destroy_lock was owned")
            return self._inner.acquire(blocking=blocking)

        def release(self) -> None:
            self._inner.release()

        def __enter__(self) -> bool:
            return self.acquire()

        def __exit__(self, *args: Any) -> None:
            self.release()

        def _is_owned(self) -> bool:
            return self._inner._is_owned()

    no_nest_lock = _NoNestRLock()
    monkeypatch.setattr(handle, "_LIVE_HANDLES_LOCK", no_nest_lock)

    def _run_with_timeout(fn: Any) -> None:
        errs: list[BaseException] = []

        def _runner() -> None:
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        t = threading.Thread(target=_runner)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive(), "Deadlock detected in cyclic GC handle teardown!"
        assert errs == []

    try:
        # (1) Cyclic QuantFuncBaseTransformer (with open session) + self-referencing L0 QFEngineHandle under gc(1, 0, 0) during _shutdown_all_handles()
        lib1 = FakeQFLib()
        orig_destroy1 = lib1.qf_xfm_destroy
        orig_sess_end1 = lib1.qf_xfm_session_end

        def _checked_destroy1(xfm: Any) -> None:
            if no_nest_lock._is_owned():
                nesting_violations.append("_LIVE_HANDLES_LOCK owned inside qf_xfm_destroy")
            orig_destroy1(xfm)

        def _checked_sess_end1(sess: Any) -> int:
            if no_nest_lock._is_owned():
                nesting_violations.append("_LIVE_HANDLES_LOCK owned inside qf_xfm_session_end")
            return orig_sess_end1(sess)

        lib1.qf_xfm_destroy = _checked_destroy1
        lib1.qf_xfm_session_end = _checked_sess_end1

        h_keep = handle.QFEngineHandle.create(lib1, "/fake/cyc_keep.safetensors", {"model_arch": "krea2"})
        h_model = handle.QFEngineHandle.create(lib1, "/fake/cyc_model.safetensors", {"model_arch": "krea2"})
        h_self = handle.QFEngineHandle.create(lib1, "/fake/cyc_self.safetensors", {"model_arch": "krea2"})
        tracked_locks.extend([h_keep._destroy_lock, h_model._destroy_lock, h_self._destroy_lock])

        m_cyc = QuantFuncBaseTransformer(handle=h_model, config={"model_arch": "krea2"}, torch_dtype=torch.float32)
        h_model.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16)
        h_model.retain_reference_audio(_TrackableOwner())
        h_self._self_cycle = h_self  # type: ignore[attr-defined]
        h_self_ref = weakref.ref(h_self)
        m_cyc_ref = weakref.ref(m_cyc)

        del m_cyc
        del h_self
        del h_model

        def _phase1() -> None:
            gc.set_threshold(1, 0, 0)
            try:
                handle._shutdown_all_handles()
                gc.collect()
            finally:
                gc.set_threshold(*old_thresh)

        _run_with_timeout(_phase1)
        assert nesting_violations == []
        assert h_keep.xfm is None
        assert m_cyc_ref() is None
        assert h_self_ref() is None
        assert len(lib1.destroyed) == 3

        # (2a) Synchronous nested destroy depth >= 2: call h_outer.destroy() directly (outside GC)
        #      and drop cyclic handles inside qf_xfm_destroy so inner __del__/destroy runs at depth >= 2
        lib2a = FakeQFLib()
        orig_destroy2a = lib2a.qf_xfm_destroy
        nested_lib = FakeQFLib()
        orig_nested_destroy = nested_lib.qf_xfm_destroy
        max_observed_depth = 0

        def _spy_nested_destroy(xfm: Any) -> None:
            nonlocal max_observed_depth
            max_observed_depth = max(max_observed_depth, handle._thread_destroy_depth())
            orig_nested_destroy(xfm)

        nested_lib.qf_xfm_destroy = _spy_nested_destroy

        h_outer = handle.QFEngineHandle.create(lib2a, "/fake/outer2a.safetensors", {"model_arch": "krea2"})
        h_nested = handle.QFEngineHandle.create(nested_lib, "/fake/nested_self.safetensors", {"model_arch": "krea2"})
        h_nested_m = handle.QFEngineHandle.create(nested_lib, "/fake/nested_model.safetensors", {"model_arch": "krea2"})
        tracked_locks.extend([h_outer._destroy_lock, h_nested._destroy_lock, h_nested_m._destroy_lock])
        h_nested._self_cycle = h_nested  # type: ignore[attr-defined]
        m_nested = QuantFuncBaseTransformer(handle=h_nested_m, config={"model_arch": "krea2"}, torch_dtype=torch.float32)
        nested_ref = weakref.ref(h_nested)
        nested_m_ref = weakref.ref(m_nested)
        nested_box: list[Any] = [h_nested, m_nested]
        del h_nested, h_nested_m, m_nested

        def _nested_gc_inside_destroy(xfm: Any) -> None:
            if no_nest_lock._is_owned():
                nesting_violations.append("_LIVE_HANDLES_LOCK owned inside _nested_gc_inside_destroy")
            if nested_box:
                nested_box.clear()
            gc.collect()
            orig_destroy2a(xfm)

        lib2a.qf_xfm_destroy = _nested_gc_inside_destroy
        _run_with_timeout(h_outer.destroy)

        # Nested GC __del__ defers raw C destroys cleanly until outer destroy exits (0 lock nesting, 0 UAF)
        assert max_observed_depth == 0
        assert nesting_violations == []
        assert h_outer.xfm is None
        assert nested_ref() is None
        assert nested_m_ref() is None
        assert len(lib2a.destroyed) == 1
        assert len(nested_lib.destroyed) == 2
        with no_nest_lock:
            assert len(handle._LIVE_HANDLES) == 0

        # (2b) Cyclic QuantFuncBaseTransformer + self-referencing QFEngineHandle under gc(1, 0, 0) during h.destroy() / _destroy_for_shutdown()
        lib2 = FakeQFLib()
        orig_destroy2 = lib2.qf_xfm_destroy

        h_outer2 = handle.QFEngineHandle.create(lib2, "/fake/outer.safetensors", {"model_arch": "krea2"})
        h_inner_self = handle.QFEngineHandle.create(lib2, "/fake/inner_self.safetensors", {"model_arch": "krea2"})
        h_shutdown = handle.QFEngineHandle.create(lib2, "/fake/shut_reent.safetensors", {"model_arch": "ltx25"})
        tracked_locks.extend([h_outer2._destroy_lock, h_inner_self._destroy_lock, h_shutdown._destroy_lock])

        m_same = QuantFuncBaseTransformer(handle=h_outer2, config={"model_arch": "krea2"}, torch_dtype=torch.float32)
        h_inner_self._self_cycle = h_inner_self  # type: ignore[attr-defined]
        m_same_ref = weakref.ref(m_same)
        h_inner_ref = weakref.ref(h_inner_self)

        m_shut = QuantFuncBaseTransformer(handle=h_shutdown, config={"model_arch": "ltx25"}, torch_dtype=torch.float32)
        h_shutdown.retain_reference_audio(_TrackableOwner())
        m_shut_ref = weakref.ref(m_shut)

        del m_same
        del h_inner_self
        del m_shut

        def _gc_inside_destroy(xfm: Any) -> None:
            if no_nest_lock._is_owned():
                nesting_violations.append("_LIVE_HANDLES_LOCK owned inside _gc_inside_destroy")
            gc.collect()
            orig_destroy2(xfm)

        lib2.qf_xfm_destroy = _gc_inside_destroy

        def _phase2() -> None:
            gc.set_threshold(1, 0, 0)
            try:
                h_outer2.destroy()
                h_shutdown._destroy_for_shutdown()
                gc.collect()
            finally:
                gc.set_threshold(*old_thresh)

        _run_with_timeout(_phase2)
        assert nesting_violations == []
        assert h_outer2.xfm is None
        assert h_shutdown.xfm is None
        assert m_same_ref() is None
        assert h_inner_ref() is None
        assert m_shut_ref() is None
        assert len(lib2.destroyed) == 3

        # (3) Mid-snapshot reentrant destroy() & reference_audio_copy_completed() under _REGISTRY_SNAPSHOT_DEPTH > 0
        #     plus raising end_session_if_open() inside _destroy_for_shutdown()
        lib3 = FakeQFLib()
        lib3.qf_xfm_unload_vram = lambda *a: (_ for _ in ()).throw(RuntimeError("unload3"))
        h_s1 = handle.QFEngineHandle.create(lib3, "/fake/s1.safetensors", {"model_arch": "ltx25"})
        h_s2 = handle.QFEngineHandle.create(lib3, "/fake/s2.safetensors", {"model_arch": "ltx25"})
        h_s3 = handle.QFEngineHandle.create(lib3, "/fake/s3.safetensors", {"model_arch": "krea2"})
        tracked_locks.extend([h_s1._destroy_lock, h_s2._destroy_lock, h_s3._destroy_lock])
        h_s1.retain_reference_audio(_TrackableOwner())
        h_s2.retain_reference_audio(_TrackableOwner())

        def _boom_end_session() -> tuple[bool, bool]:
            raise RuntimeError("boom end_session_if_open")

        orig_s1_end = h_s1.end_session_if_open
        end_calls = 0

        def _s1_end_once() -> tuple[bool, bool]:
            nonlocal end_calls
            end_calls += 1
            if end_calls == 1:
                return _boom_end_session()
            return orig_s1_end()

        h_s1.end_session_if_open = _s1_end_once  # type: ignore[method-assign]

        real_ws = handle._LIVE_HANDLES
        triggered = False

        class _MidIterWeakSetProxy:
            def __iter__(self) -> Any:
                nonlocal triggered
                for item in real_ws:
                    yield item
                    if not triggered:
                        triggered = True
                        h_s3.destroy()
                        h_s2.reference_audio_copy_completed()
                        h_s2._reference_audio_owner = None

            def discard(self, item: Any) -> None:
                real_ws.discard(item)

            def add(self, item: Any) -> None:
                real_ws.add(item)

            def clear(self) -> None:
                real_ws.clear()

            def __len__(self) -> int:
                return len(real_ws)

            def __contains__(self, item: Any) -> bool:
                return item in real_ws

        with monkeypatch.context() as mp:
            mp.setattr(handle, "_LIVE_HANDLES", _MidIterWeakSetProxy())
            _run_with_timeout(handle._shutdown_all_handles)

        assert triggered is True
        assert nesting_violations == []
        assert h_s1.xfm is None and h_s2.xfm is None and h_s3.xfm is None
        assert len(lib3.destroyed) == 3

        # Verify registries completely empty
        with no_nest_lock:
            assert len(handle._LIVE_HANDLES) == 0
            assert len(handle._REFERENCE_AUDIO_PENDING_OWNERS) == 0
    finally:
        gc.set_threshold(*old_thresh)
        monkeypatch.undo()
        _drain_live_handles_for_test()


# ── Engine 0.0.22 sparse subkey allowlist parity & fail-closed validation ────


def test_sparse_subkey_allowlist_engine_0022_parity(fake_qf_lib: FakeQFLib) -> None:
    expected_36_keys = {
        "profile",
        "preset",
        "enabled",
        "selector",
        "tau",
        "version",
        "top_p",
        "cdf",
        "min_tokens",
        "first_layers_dense",
        "first_steps_dense",
        "first_steps_dense_frac",
        "last_layers_dense",
        "last_steps_dense",
        "plan_interval",
        "auto_dense_guard",
        "require_permute",
        "window",
        "sink_conditioning",
        "dense_fallback_precision",
        "final_step_precision",
        "enable_brick_perm",
        "enable_halo6",
        "enable_tcol_pin",
        "centroid_tail",
        "enable_centroid_tail",
        "spread_guard_boost",
        "spread_guard_thresh",
        "budget_edge_layers",
        "budget_edge_steps",
        "edge_keep_max_boost",
        "edge_top_p_boost",
        "skip_covered_prefix_q_4bit",
        "cdf_temp",
        "keep_min",
        "keep_max",
    }
    assert handle.SPARSE_SUBKEY_ALLOWLIST == expected_36_keys

    # Representative Engine 0.0.22 full-key sparse payload passes validation & session_begin
    full_sparse = {
        "profile": "balanced",
        "preset": "golden",
        "enabled": True,
        "selector": "unified",
        "tau": 1.3,
        "version": 3,
        "top_p": 0.88,
        "cdf": 0.88,
        "min_tokens": 0,
        "first_layers_dense": 2,
        "first_steps_dense": 0,
        "first_steps_dense_frac": 0.0,
        "last_layers_dense": 2,
        "last_steps_dense": 1,
        "plan_interval": 2,
        "auto_dense_guard": True,
        "require_permute": False,
        "window": None,
        "sink_conditioning": "exact_kv_and_rows",
        "dense_fallback_precision": "int8",
        "final_step_precision": "int8",
        "enable_brick_perm": True,
        "enable_halo6": True,
        "enable_tcol_pin": True,
        "centroid_tail": False,
        "enable_centroid_tail": False,
        "spread_guard_boost": 0.06,
        "spread_guard_thresh": 1.5,
        "budget_edge_layers": 2,
        "budget_edge_steps": 2,
        "edge_keep_max_boost": 0.15,
        "edge_top_p_boost": 0.06,
        "skip_covered_prefix_q_4bit": True,
        "cdf_temp": 1.0,
        "keep_min": 0.12,
        "keep_max": 0.45,
    }
    assert set(full_sparse.keys()) == expected_36_keys
    encoded = handle.validate_session_options({"sparse": full_sparse})
    assert encoded is not None
    decoded = json.loads(encoded.decode("utf-8"))
    assert decoded["sparse"]["profile"] == "balanced"
    assert decoded["sparse"]["last_steps_dense"] == 1

    eng = handle.QFEngineHandle.create(fake_qf_lib, "/fake/model.safetensors", {"model_arch": "ltx25"})
    try:
        sess = eng.session_begin(512, 512, 8, (1, 16, 64), capi.QF_DTYPE_BF16, {"sparse": full_sparse})
        assert sess is not None
        assert eng.current_session is not None
        eng.session_end()
        assert eng.current_session is None

        # Unknown sparse subkey is refused fail-closed before touching C-API
        with pytest.raises(errors.InvalidArgError, match="Unknown session options_json.sparse key"):
            eng.session_begin(
                512,
                512,
                8,
                (1, 16, 64),
                capi.QF_DTYPE_BF16,
                {"sparse": {"profile": "balanced", "nonexistent_sparse_knob": 1}},
            )
    finally:
        eng.destroy()


# ── U2: Optional qf_set_host_oom_reclaim_cb & v0.0.24 25-sym compat ──────────


def test_u2_host_oom_reclaim_cb_registration_trampoline_drain_and_compat(
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import atexit as _atexit
    import sys as _sys

    import torch

    # Reset module callback state cleanly for isolated test
    monkeypatch.setattr(loader, "_HOST_OOM_CB_REF", None)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_FN", None)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_ATEXIT_REGISTERED", False)

    # 1. Legacy v0.0.24 25-symbol FakeQFLib WITHOUT qf_set_host_oom_reclaim_cb binds cleanly!
    assert getattr(fake_qf_lib, "qf_set_host_oom_reclaim_cb", None) is None
    assert loader._bind(fake_qf_lib) is fake_qf_lib
    assert loader._HOST_OOM_CB_FN is None
    assert loader._HOST_OOM_CB_ATEXIT_REGISTERED is False

    # 2. Engine WITH qf_set_host_oom_reclaim_cb registers CFUNCTYPE + strong ref + deduped atexit
    atexit_calls: list[Any] = []
    monkeypatch.setattr(_atexit, "register", lambda fn: atexit_calls.append(fn))

    registered_events: list[tuple[Any, Any, bool]] = []

    def _register_cb(cb: Any, user_data: Any) -> int:
        # Must keep module strong ref alive BEFORE invoking unregister!
        registered_events.append((cb, user_data, loader._HOST_OOM_CB_REF is not None))
        return capi.QF_OK

    fake_qf_lib.qf_set_host_oom_reclaim_cb = _register_cb
    assert loader._bind(fake_qf_lib) is fake_qf_lib
    assert loader._HOST_OOM_CB_REF is not None
    assert loader._HOST_OOM_CB_FN is _register_cb
    assert len(atexit_calls) == 1 and atexit_calls[0] is loader._unregister_host_oom_reclaim_cb
    assert registered_events[-1][0] is loader._HOST_OOM_CB_REF
    assert registered_events[-1][1] is None

    # Second bind on same process stays idempotent on atexit registration
    assert loader._bind(fake_qf_lib) is fake_qf_lib
    assert len(atexit_calls) == 1
    assert len(registered_events) == 2

    # 3. Trampoline calls torch.cuda.empty_cache() only when cuda available and interpreter NOT finalizing
    empty_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))
    loader._host_oom_reclaim_trampoline(None)
    assert len(empty_calls) == 1

    # No-op when CUDA unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loader._host_oom_reclaim_trampoline(None)
    assert len(empty_calls) == 1

    # No-op during interpreter shutdown (sys.is_finalizing() == True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_sys, "is_finalizing", lambda: True)
    loader._host_oom_reclaim_trampoline(None)
    assert len(empty_calls) == 1
    monkeypatch.setattr(_sys, "is_finalizing", lambda: False)

    # Swallows BaseException cleanly (never unwinds across extern "C")
    def _boom_base() -> None:
        raise KeyboardInterrupt("simulated interrupt inside empty_cache")

    monkeypatch.setattr(torch.cuda, "empty_cache", _boom_base)
    loader._host_oom_reclaim_trampoline(None)  # must not raise

    # 4. Unregister drains C++ via fn(None, None) WHILE _HOST_OOM_CB_REF is STILL alive, then clears ref
    drain_observed_ref: list[bool] = []

    def _drain_aware_cb(cb: Any, user_data: Any) -> int:
        if cb is None:
            drain_observed_ref.append(loader._HOST_OOM_CB_REF is not None)
        return capi.QF_OK

    loader._HOST_OOM_CB_FN = _drain_aware_cb
    loader._unregister_host_oom_reclaim_cb()
    assert drain_observed_ref == [True]
    assert loader._HOST_OOM_CB_REF is None and loader._HOST_OOM_CB_FN is None
    # Idempotent double-unregister & exception safety inside unregister
    loader._unregister_host_oom_reclaim_cb()
    loader._HOST_OOM_CB_FN = lambda _a, _b: (_ for _ in ()).throw(RuntimeError("drain boom"))
    loader._unregister_host_oom_reclaim_cb()
    assert loader._HOST_OOM_CB_FN is None and loader._HOST_OOM_CB_REF is None

    # 5. Non-QF_OK or exception during registration cleanly returns False without breaking _bind
    monkeypatch.setattr(loader, "_HOST_OOM_CB_FN", None)
    fake_qf_lib.qf_set_host_oom_reclaim_cb = lambda _cb, _ud: capi.QF_ERR_INTERNAL
    assert loader._register_host_oom_reclaim_cb(fake_qf_lib) is False
    assert loader._HOST_OOM_CB_FN is None
    fake_qf_lib.qf_set_host_oom_reclaim_cb = lambda _cb, _ud: (_ for _ in ()).throw(OSError("cb fail"))
    assert loader._register_host_oom_reclaim_cb(fake_qf_lib) is False
    assert loader._HOST_OOM_CB_FN is None

    # 6. Mutation M_U2 (real source-mutated AST/body verification, zero tautology):
    #    (a) Mutating _unregister_host_oom_reclaim_cb to clear _HOST_OOM_CB_REF before fn(None, None) drain turns RED
    unreg_src = textwrap.dedent(inspect.getsource(loader._unregister_host_oom_reclaim_cb))
    assert "        _HOST_OOM_CB_REF = None\n" in unreg_src
    assert "        if fn is not None:\n" in unreg_src
    mut_unreg_src = (
        unreg_src.replace(
            "def _unregister_host_oom_reclaim_cb",
            "def _mut_unregister_early_drop",
            1,
        )
        .replace(
            "        _HOST_OOM_CB_REF = None\n",
            "",
            1,
        )
        .replace(
            "        if fn is not None:\n",
            "        _HOST_OOM_CB_REF = None\n        if fn is not None:\n",
            1,
        )
    )
    mut_ns: dict[str, Any] = {}
    exec(mut_unreg_src, loader.__dict__, mut_ns)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_REF", loader._HOST_OOM_CB_TYPE(loader._host_oom_reclaim_trampoline))
    monkeypatch.setattr(
        loader,
        "_HOST_OOM_CB_FN",
        lambda cb, _ud: drain_observed_ref.append(loader._HOST_OOM_CB_REF is not None) if cb is None else 0,
    )
    drain_observed_ref.clear()
    mut_ns["_mut_unregister_early_drop"]()
    assert drain_observed_ref == [False]
    with pytest.raises(AssertionError):
        assert drain_observed_ref == [True]

    #    (b) Mutating _unregister_host_oom_reclaim_cb to skip fn(None, None) drain leaves C++ undrained -> RED
    mut_skip_drain_src = unreg_src.replace(
        "def _unregister_host_oom_reclaim_cb",
        "def _mut_unregister_skip_drain",
        1,
    ).replace("                fn(None, None)\n", "                pass\n", 1)
    assert mut_skip_drain_src != unreg_src
    exec(mut_skip_drain_src, loader.__dict__, mut_ns)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_REF", loader._HOST_OOM_CB_TYPE(loader._host_oom_reclaim_trampoline))
    monkeypatch.setattr(
        loader,
        "_HOST_OOM_CB_FN",
        lambda cb, _ud: drain_observed_ref.append(loader._HOST_OOM_CB_REF is not None) if cb is None else 0,
    )
    drain_observed_ref.clear()
    mut_ns["_mut_unregister_skip_drain"]()
    with pytest.raises(AssertionError):
        assert drain_observed_ref == [True]

    #    (c) Mutating _host_oom_reclaim_trampoline BaseException / is_finalizing guards breaks C-FFI safety -> RED
    tramp_src = textwrap.dedent(inspect.getsource(loader._host_oom_reclaim_trampoline))
    mut_no_base_src = tramp_src.replace(
        "def _host_oom_reclaim_trampoline",
        "def _mut_tramp_no_base_exc",
        1,
    ).replace("except BaseException:", "except Exception:", 1)
    assert mut_no_base_src != tramp_src
    mut_no_fin_src = tramp_src.replace(
        "def _host_oom_reclaim_trampoline",
        "def _mut_tramp_no_finalizing",
        1,
    ).replace("if _sys is None or _sys.is_finalizing():", "if False:", 1)
    assert mut_no_fin_src != tramp_src
    exec(mut_no_base_src, loader.__dict__, mut_ns)
    exec(mut_no_fin_src, loader.__dict__, mut_ns)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", _boom_base)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        mut_ns["_mut_tramp_no_base_exc"](None)

    fin_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: fin_calls.append(1))
    monkeypatch.setattr(_sys, "is_finalizing", lambda: True)
    try:
        mut_ns["_mut_tramp_no_finalizing"](None)
        with pytest.raises(AssertionError):
            assert fin_calls == []
    finally:
        monkeypatch.setattr(_sys, "is_finalizing", lambda: False)

    # 7. Subprocess L0 zero-torch check for loader + handle remains clean
    repo_root = Path(__file__).resolve().parent.parent
    probe = "import sys; sys.modules['torch'] = None; import quantfunc.native.loader; assert sys.modules.get('torch') is None"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"


# ── Tests #1–#4 & M_SDK_1–M_SDK_3: Track-2 Session Allowlist, JSON Guards & Loader Version ──


def test_session_options_track2_allowlist_valid() -> None:
    assert handle.REF_LATENTS_METHODS == frozenset(
        {
            "index_timestep_zero_isolated",
            "index_timestep_zero_text_start",
            "index_timestep_zero",
            "index",
        }
    )
    assert "offset" not in handle.REF_LATENTS_METHODS
    assert handle.ROPE_OPTIONS_SUBKEY_ALLOWLIST == frozenset(
        {"scale_x", "scale_y", "shift_t", "shift_y", "shift_x"}
    )

    max_bias = [0.0] * handle.MAX_CONTEXT_BIAS_LEN
    max_entries = [
        {"cfg_context_key": i, "bias": [float(i), -0.5]} for i in range(handle.MAX_CONTEXT_BIAS_ENTRIES)
    ]
    valid_payloads: list[dict[str, object]] = [
        {"sample_sigmas": [1.0, 0.5, 0.0]},
        {"sample_sigmas": [1.0, 1.0, -0.0]},
        {"sample_sigmas": [float(handle.MAX_SAMPLE_SIGMAS_LEN - i) for i in range(handle.MAX_SAMPLE_SIGMAS_LEN)]},
        {
            "rope_options": {
                "scale_x": handle.ROPE_SCALE_MIN,
                "scale_y": handle.ROPE_SCALE_MAX,
                "shift_t": -2.5,
                "shift_y": -0.0,
                "shift_x": 3.5,
            }
        },
        {"rope_options": {"scale_x": 0.0, "scale_y": 0.0}},
        *({"ref_latents_method": method} for method in sorted(handle.REF_LATENTS_METHODS)),
        {
            "context_attention_biases": [
                {"cfg_context_key": 0, "bias": [0.0, -3.5, 1.25]},
                {"cfg_context_key": (1 << 64) - 1, "bias": max_bias},
            ]
        },
        {"context_attention_biases": max_entries},
        {"context_attention_biases": []},
    ]
    for opts in valid_payloads:
        validated = handle.validate_session_options(opts)
        assert isinstance(validated, bytes)
        parsed = json.loads(validated.decode("utf-8"))
        for key in opts:
            assert key in parsed

    lib_unknown = FakeQFLib(engine_version=None)
    lib_v0025 = FakeQFLib(engine_version=(0, 0, 25))
    h3_img_opts = {"sample_sigmas": [1.0, 0.5, -0.0]}
    moss_opts = {
        "rope_options": {"scale_x": 1.0, "scale_y": 1.0, "shift_t": 0.0},
        "ref_latents_method": "index_timestep_zero_isolated",
        "context_attention_biases": [{"cfg_context_key": 1, "bias": [0.5] * 16}],
    }
    for lib_inst in (lib_unknown, lib_v0025):
        eng_h3i = handle.QFEngineHandle.create(lib_inst, "/fake/h3i.safetensors", {"model_arch": "minimax_h3_image"})
        try:
            eng_h3i.session_begin(1024, 1024, 2, (1, 16, 128), capi.QF_DTYPE_BF16, h3_img_opts)
            eng_h3i.session_end()
        finally:
            eng_h3i.destroy()
        eng_moss = handle.QFEngineHandle.create(lib_inst, "/fake/moss.safetensors", {"model_arch": "moss_image"})
        try:
            eng_moss.session_begin(1024, 1024, 2, (1, 16, 128), capi.QF_DTYPE_BF16, moss_opts)
            eng_moss.session_end()
        finally:
            eng_moss.destroy()

    assert len(lib_v0025.sessions) == 2
    assert len(lib_v0025.sessions[0]["options"]["sample_sigmas"]) == 3
    assert lib_v0025.sessions[0]["options"]["sample_sigmas"][-1] == 0.0
    assert lib_v0025.sessions[1]["options"]["ref_latents_method"] == "index_timestep_zero_isolated"
    assert lib_v0025.sessions[1]["context_biases"] == {1: [0.5] * 16}


def test_session_options_track2_rejects_and_json_dos_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    invalid_options: list[dict[str, object]] = [
        # ref_latents_method invalid / "offset" forbidden
        {"ref_latents_method": "offset"},
        {"ref_latents_method": "INDEX"},
        {"ref_latents_method": 123},
        {"ref_latents_method": None},
        # sample_sigmas invalid lengths, types, range, monotonicity, non-finite
        {"sample_sigmas": []},
        {"sample_sigmas": [1.0]},
        {"sample_sigmas": [1.0] * (handle.MAX_SAMPLE_SIGMAS_LEN + 1)},
        {"sample_sigmas": (1.0, 0.0)},
        {"sample_sigmas": [True, False]},
        {"sample_sigmas": [1.0, -1e-4]},
        {"sample_sigmas": [0.5, 1.0]},
        {"sample_sigmas": [1.0, 0.5, 0.5001]},
        {"sample_sigmas": [1.0, float("nan")]},
        {"sample_sigmas": [float("inf"), 0.0]},
        {"sample_sigmas": [1e39, 0.0]},
        {"sample_sigmas": [10**400, 0.0]},
        # rope_options invalid subkeys, bools, scale bounds, non-finite
        {"rope_options": []},
        {"rope_options": {"unknown": 1.0}},
        {"rope_options": {"scale_x": True}},
        {"rope_options": {"shift_t": False}},
        {"rope_options": {"scale_x": 0.0005}},
        {"rope_options": {"scale_x": -1.0}},
        {"rope_options": {"scale_y": 1000.1}},
        {"rope_options": {"scale_x": 1e39}},
        {"rope_options": {"scale_y": float("nan")}},
        {"rope_options": {"shift_t": float("inf")}},
        {"rope_options": {"shift_y": 1e39}},
        {"rope_options": {"shift_x": 10**400}},
        # context_attention_biases invalid types, lengths, keys, ranges, duplicates
        {"context_attention_biases": {}},
        {
            "context_attention_biases": [
                {"cfg_context_key": i, "bias": [0.0]} for i in range(handle.MAX_CONTEXT_BIAS_ENTRIES + 1)
            ]
        },
        {"context_attention_biases": [{"cfg_context_key": 0}]},
        {"context_attention_biases": [{"bias": [0.0]}]},
        {"context_attention_biases": [{"cfg_context_key": 0, "bias": [0.0], "extra": 1}]},
        {"context_attention_biases": [{"cfg_context_key": True, "bias": [0.0]}]},
        {"context_attention_biases": [{"cfg_context_key": -1, "bias": [0.0]}]},
        {"context_attention_biases": [{"cfg_context_key": 1.0, "bias": [0.0]}]},
        {"context_attention_biases": [{"cfg_context_key": 1 << 64, "bias": [0.0]}]},
        {
            "context_attention_biases": [
                {"cfg_context_key": 7, "bias": [0.0]},
                {"cfg_context_key": 7, "bias": [1.0]},
            ]
        },
        {"context_attention_biases": [{"cfg_context_key": 0, "bias": []}]},
        {
            "context_attention_biases": [
                {"cfg_context_key": 0, "bias": [0.0] * (handle.MAX_CONTEXT_BIAS_LEN + 1)}
            ]
        },
        {"context_attention_biases": [{"cfg_context_key": 0, "bias": (0.0, 1.0)}]},
        {"context_attention_biases": [{"cfg_context_key": 0, "bias": [True]}]},
        {"context_attention_biases": [{"cfg_context_key": 0, "bias": [float("nan")]}]},
        {"context_attention_biases": [{"cfg_context_key": 0, "bias": [1e39]}]},
        {"context_attention_biases": [{"cfg_context_key": 0, "bias": [10**400]}]},
    ]
    for bad in invalid_options:
        with pytest.raises(errors.InvalidArgError):
            handle.validate_session_options(bad)

    # _parse_json_payload guards via validate_session_options & direct call:
    # bad JSON, non-UTF8 bytes, deep recursion, >int-digits ValueError, 10**400
    for bad_raw in (
        "{bad json",
        b"\xff\xfe",
        "[" * 5000 + "0" + "]" * 5000,
    ):
        with pytest.raises(errors.InvalidArgError):
            handle.validate_session_options(bad_raw)  # type: ignore[arg-type]

    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options('{"sample_sigmas": [' + ("1" + "0" * 5000) + ", 0.0]}")
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options('{"sample_sigmas": [' + ("1" + "0" * 400) + ", 0.0]}")

    # O(1) preflight rejects oversized Track-2 containers BEFORE _check_json_depth_and_finiteness traverses
    depth_calls = {"n": 0}

    def _forbid_depth_traversal(*args: object, **kwargs: object) -> None:
        depth_calls["n"] += 1
        raise AssertionError("_check_json_depth_and_finiteness must not run on oversized Track-2 payload")

    monkeypatch.setattr(handle, "_check_json_depth_and_finiteness", _forbid_depth_traversal)
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options({"sample_sigmas": [1.0] * 1_000_000})
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options(
            {"context_attention_biases": [{"cfg_context_key": 0, "bias": [0.0] * 100_000}]}
        )
    assert depth_calls["n"] == 0


def test_legacy_v0024_and_loader_version_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Part A: v0.0.24 fails closed BEFORE calling qf_xfm_session_begin when Track-2 session options are present
    lib24 = FakeQFLib(legacy_v0024=True, engine_version=(0, 0, 24))
    assert lib24._qf_engine_version == (0, 0, 24)
    eng24 = handle.QFEngineHandle.create(lib24, "/fake/m.safetensors", {"model_arch": "minimax_h3"})
    try:
        eng24.session_begin(512, 512, 4, (1, 16, 128), capi.QF_DTYPE_BF16, {})
        eng24.session_end()

        before_calls = len(lib24.sessions)
        for key, val in (
            ("sample_sigmas", [1.0, 0.0]),
            ("rope_options", {"scale_x": 1.0}),
            ("ref_latents_method", "index"),
            ("context_attention_biases", [{"cfg_context_key": 0, "bias": [1.0]}]),
        ):
            with pytest.raises(errors.UnsupportedError, match="quantfunc update-engine"):
                eng24.session_begin(512, 512, 2, (1, 16, 128), capi.QF_DTYPE_BF16, {key: val})
        assert len(lib24.sessions) == before_calls
    finally:
        eng24.destroy()

    # Part B: load_lib() _qf_engine_version injection & anti-spoofing rules
    cache_dir = tmp_path / "managed_cache"
    direct_so = cache_dir / "0.0.25-sm89-cu12" / "libquantfunc.so"
    nested_so = cache_dir / "0.0.25-sm89-cu12" / "nested" / "libquantfunc.so"
    direct_so.parent.mkdir(parents=True, exist_ok=True)
    nested_so.parent.mkdir(parents=True, exist_ok=True)
    direct_so.write_bytes(_build_synthetic_elf([]))
    nested_so.write_bytes(_build_synthetic_elf([]))

    class _DummyBoundCapi:
        def __init__(self) -> None:
            for sym, _, _ in (*capi._CAPI_SIGNATURES, *capi._OPTIONAL_VAE_CAPI_SIGNATURES):
                setattr(self, sym, lambda *a, **kw: 0)
            self.qf_version = lambda: b"0.0.25"
            self.qf_last_error = lambda: b""
            self.qf_get_log_level = lambda: 2

    monkeypatch.setenv("QF_ENGINE_DIR", str(cache_dir))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.setattr(loader, "_engine_local_choice", lambda: None)
    monkeypatch.setattr(loader, "has_ready_so", lambda *a, **kw: False)
    monkeypatch.setattr(loader, "assert_toolchain_compatible", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "_register_windows_dll_dirs", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "_engine_cuda_needs", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "_torch_cuda_plan", lambda *a, **kw: ([], set(), []))
    monkeypatch.setattr(loader, "_sidecar_preloads", lambda *a, **kw: [])
    monkeypatch.setattr(loader, "_assert_torch_cuda_family", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "_engine_load_ok", lambda *a, **kw: True)
    monkeypatch.setattr(loader, "_bind", lambda raw: raw)
    monkeypatch.setattr(
        loader.ctypes,
        "CDLL",
        lambda *a, **kw: _DummyBoundCapi(),
    )

    def _run_load(
        target_so: Path | None,
        marker_ret: dict[str, object] | None,
        explicit_path: Path | None = None,
    ) -> tuple[int, int, int] | None:
        monkeypatch.setattr(loader, "_LIB", None)
        monkeypatch.setattr(loader, "_LIB_PATH", None)
        marker_path_str = str((target_so or direct_so).parent / ".installed.json")
        monkeypatch.setattr(installer, "_marker_of", lambda _p: (marker_path_str, marker_ret))
        if target_so is not None:
            monkeypatch.setattr(loader, "resolve_so_path", lambda *a, **kw: str(target_so))
        lib_loaded = loader.load_lib(
            device_id=0,
            so_path=str(explicit_path) if explicit_path is not None else None,
            auto_install=False,
            check_updates=False,
        )
        return getattr(lib_loaded, "_qf_engine_version", "MISSING")  # type: ignore[return-value]

    # 1. Valid marker under managed cache -> marker version wins
    assert _run_load(direct_so, {"version": "0.0.25"}) == (0, 0, 25)
    # 2. No marker under managed cache, direct parent matches _ENGINE_PAIR_RE -> parsed from parent dir
    assert _run_load(direct_so, None) == (0, 0, 25)
    # 3. No marker under managed cache, nested subdir under 0.0.25-sm89-cu12 -> None (no ancestor scan!)
    assert _run_load(nested_so, None) is None
    # 4. Explicit so_path (even inside 0.0.25-sm89-cu12) -> None
    assert _run_load(None, {"version": "0.0.25"}, explicit_path=direct_so) is None


def test_capi_25_plus_11_symbols_frozen() -> None:
    assert len(capi._CAPI_SIGNATURES) == 25
    assert len(capi._OPTIONAL_VAE_CAPI_SIGNATURES) == 11
    fake_lib = FakeQFLib()
    for sym, _, argtypes in capi._CAPI_SIGNATURES:
        assert hasattr(fake_lib, sym)
        assert isinstance(argtypes, list)
    for sym, _, argtypes in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
        assert sym.startswith("qf_") and "vae" in sym
        assert isinstance(argtypes, list)


def test_mutation_track2_allowlist_and_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    # M_SDK_1: removing a Track-2 key from SESSION_OPTIONS_ALLOWLIST causes valid Track-2 payload to fail
    def _assert_track2_options_valid() -> None:
        handle.validate_session_options(
            {
                "sample_sigmas": [1.0, 0.0],
                "rope_options": {"scale_x": 1.0},
                "ref_latents_method": "index",
                "context_attention_biases": [{"cfg_context_key": 0, "bias": [1.0]}],
            }
        )

    _assert_track2_options_valid()
    monkeypatch.setattr(
        handle,
        "SESSION_OPTIONS_ALLOWLIST",
        handle.SESSION_OPTIONS_ALLOWLIST - {"context_attention_biases"},
    )
    with pytest.raises(errors.InvalidArgError):
        _assert_track2_options_valid()
    monkeypatch.undo()

    # M_SDK_2: adding forbidden "offset" to REF_LATENTS_METHODS breaks negative validation
    def _assert_offset_rejected() -> None:
        try:
            handle.validate_session_options({"ref_latents_method": "offset"})
        except errors.InvalidArgError:
            return
        raise AssertionError("offset should be rejected by REF_LATENTS_METHODS")

    _assert_offset_rejected()
    monkeypatch.setattr(handle, "REF_LATENTS_METHODS", handle.REF_LATENTS_METHODS | {"offset"})
    with pytest.raises(AssertionError):
        _assert_offset_rejected()
    monkeypatch.undo()

    # M_SDK_3: downgrading MIN_ENGINE_VERSION_FOR_SESSION_KEYS to (0, 0, 24) bypasses pre-CAPI gate on v0.0.24
    lib24 = FakeQFLib(legacy_v0024=True, engine_version=(0, 0, 24))
    eng24 = handle.QFEngineHandle.create(lib24, "/fake/m.safetensors", {"model_arch": "minimax_h3"})
    try:
        def _assert_v0024_blocks_before_capi() -> None:
            calls_before = len(lib24.sessions)
            try:
                eng24.session_begin(
                    512, 512, 2, (1, 16, 128), capi.QF_DTYPE_BF16, {"sample_sigmas": [1.0, 0.0]}
                )
            except errors.UnsupportedError:
                assert len(lib24.sessions) == calls_before
                return
            raise AssertionError("v0.0.24 failed to block Track-2 key with UnsupportedError before C-API")

        _assert_v0024_blocks_before_capi()
        monkeypatch.setattr(handle, "MIN_ENGINE_VERSION_FOR_SESSION_KEYS", (0, 0, 24))
        with pytest.raises((AssertionError, errors.InvalidArgError)):
            _assert_v0024_blocks_before_capi()
    finally:
        eng24.destroy()


# ── Track 9: Backward-Compatible Cancel Support & Mutation Arms (#33) ────────


def test_track9_cancel_error_optional_callback_and_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import atexit as _atexit
    import sys as _sys

    import quantfunc
    from quantfunc import native

    # 1. Core 25-symbol ABI frozen; QF_ERR_CANCELLED=9 & CancelledError(QuantFuncError) exported cleanly
    assert len(capi._CAPI_SIGNATURES) == 25
    assert capi.QF_ERR_CANCELLED == 9
    assert issubclass(errors.CancelledError, errors.QuantFuncError)
    err_obj = errors.CancelledError("cancelled by user")
    assert isinstance(err_obj, errors.QuantFuncError)
    assert err_obj.status_code == 9
    assert errors.STATUS_EXCEPTION_MAP[capi.QF_ERR_CANCELLED] is errors.CancelledError
    with pytest.raises(errors.CancelledError) as exc_info:
        errors.raise_for_status(capi.QF_ERR_CANCELLED, context="qf_xfm_step", detail="user abort")
    assert exc_info.value.status_code == 9
    assert "user abort" in exc_info.value.detail
    assert quantfunc.CancelledError is errors.CancelledError
    assert native.CancelledError is errors.CancelledError
    assert native.QF_ERR_CANCELLED == 9
    assert native.set_cancel_callback is loader.set_cancel_callback
    assert native.has_cancel_callback_api is loader.has_cancel_callback_api

    # Verify ctypes.c_void_p.from_param accepts both QF_CANCEL_CB_TYPE and None for real CDLLs
    sample_c_cb = capi.QF_CANCEL_CB_TYPE(lambda _ud: 1)
    assert ctypes.c_void_p.from_param(sample_c_cb) is not None
    assert ctypes.c_void_p.from_param(None) is None
    assert sample_c_cb(None) == 1

    # Isolate module-level cancel & host-OOM callback globals
    monkeypatch.setattr(loader, "_CANCEL_CB_REF", None)
    monkeypatch.setattr(loader, "_CANCEL_CB_FN", None)
    monkeypatch.setattr(loader, "_CANCEL_CB_LIB", None)
    monkeypatch.setattr(loader, "_CANCEL_CB_USER_DATA", None)
    monkeypatch.setattr(loader, "_CANCEL_CB_ATEXIT_REGISTERED", False)
    monkeypatch.setattr(loader, "_CANCEL_CB_ACTIVE_DEPTH", 0)
    monkeypatch.setattr(loader, "_CANCEL_CB_RETIRED", [])
    monkeypatch.setattr(loader, "_HOST_OOM_CB_REF", None)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_FN", None)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_ATEXIT_REGISTERED", False)
    monkeypatch.setattr(loader, "_LIB", None)

    # 2. Legacy 25-symbol & 37-symbol engines bind cleanly without qf_set_cancel_cb and return False
    lib25 = FakeQFLib()
    assert loader._bind(lib25) is lib25
    assert lib25._qf_has_cancel_cb_api is False
    assert loader.has_cancel_callback_api(lib25) is False
    assert loader.set_cancel_callback(lib25, lambda: True) is False
    assert loader.set_cancel_callback(lib25, None) is False

    lib37 = FakeQFLib()
    lib37.qf_set_host_oom_reclaim_cb = lambda _cb, _ud: capi.QF_OK
    for sym_name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
        setattr(lib37, sym_name, lambda *a, **kw: capi.QF_OK)
    assert loader._bind(lib37) is lib37
    assert lib37._qf_has_cancel_cb_api is False
    assert loader.has_cancel_callback_api(lib37) is False
    assert loader.set_cancel_callback(lib37, lambda: True) is False
    assert loader.set_cancel_callback(lib37, None) is False
    assert loader.has_cancel_callback_api(None) is False
    assert loader.set_cancel_callback(None, lambda: True) is False

    with pytest.raises(TypeError, match="callable or None"):
        loader.set_cancel_callback(lib37, 123)  # type: ignore[arg-type]

    # 3. 38-symbol engine binds qf_set_cancel_cb, retains ref, forwards 0/1-arg & raw CFUNCTYPE, drains before drop
    atexit_calls: list[Any] = []
    monkeypatch.setattr(_atexit, "register", lambda fn: atexit_calls.append(fn))

    lib38 = FakeQFLib()
    lib38.qf_set_host_oom_reclaim_cb = lambda _cb, _ud: capi.QF_OK
    for sym_name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
        setattr(lib38, sym_name, lambda *a, **kw: capi.QF_OK)

    cancel_events: list[tuple[Any, Any, bool, bool]] = []
    active_c_cb: list[Any] = [None, None]
    prev_weak_alive_during_swap: list[bool] = []
    watched_prev_weak: list[weakref.ref[Any]] = []

    def _mock_set_cancel_cb(cb: Any, user_data: Any) -> int:
        if watched_prev_weak:
            prev_weak_alive_during_swap.append(watched_prev_weak[0]() is not None)
        active_c_cb[0] = cb
        active_c_cb[1] = user_data
        cancel_events.append((cb, user_data, loader._CANCEL_CB_REF is not None, cb is None))
        return capi.QF_OK

    lib38.qf_set_cancel_cb = _mock_set_cancel_cb
    assert loader._bind(lib38) is lib38
    assert lib38._qf_has_cancel_cb_api is True
    assert loader.has_cancel_callback_api(lib38) is True
    assert lib38.qf_set_cancel_cb.restype == ctypes.c_int
    assert lib38.qf_set_cancel_cb.argtypes == [ctypes.c_void_p, ctypes.c_void_p]
    # Binding alone does not register a cancel callback
    assert cancel_events == []

    # 3a. 0-arg callback (e.g., processing_interrupted-style)
    flag = [False]
    assert loader.set_cancel_callback(lib38, lambda: flag[0]) is True
    assert len(cancel_events) == 1
    assert cancel_events[-1][2] is True and cancel_events[-1][3] is False
    assert loader._CANCEL_CB_REF is cancel_events[-1][0]
    assert loader._CANCEL_CB_FN is _mock_set_cancel_cb
    assert atexit_calls == [loader._unregister_cancel_cb]
    assert active_c_cb[0](active_c_cb[1]) == 0
    flag[0] = True
    assert active_c_cb[0](active_c_cb[1]) == 1

    # 3b. Replacing callback keeps previous callback alive during C++ swap & drain, dedupes atexit
    watched_prev_weak.append(weakref.ref(loader._CANCEL_CB_REF))
    assert loader.set_cancel_callback(lib38, lambda ud: 2 if ud == 77 else 0, user_data=77) is True
    assert prev_weak_alive_during_swap == [True]
    assert len(atexit_calls) == 1
    assert active_c_cb[0](active_c_cb[1]) == 2
    watched_prev_weak.clear()
    prev_weak_alive_during_swap.clear()
    gc.collect()

    # 3c. Explicit unregister via set_cancel_callback(lib38, None) calls fn(None, None) BEFORE dropping ref
    assert loader.set_cancel_callback(lib38, None) is True
    assert cancel_events[-1][0] is None and cancel_events[-1][1] is None
    assert cancel_events[-1][2] is True  # _CANCEL_CB_REF STILL alive during fn(None, None) drain!
    assert loader._CANCEL_CB_REF is None
    assert loader._CANCEL_CB_FN is None
    assert loader._CANCEL_CB_USER_DATA is None

    # 3d. Raw QF_CANCEL_CB_TYPE callback is also trampoline-wrapped; _unregister_cancel_cb drains before drop
    raw_c_cb = capi.QF_CANCEL_CB_TYPE(lambda ud: 9 if ud == 99 else 0)
    assert loader.set_cancel_callback(lib38, raw_c_cb, user_data=99) is True
    assert isinstance(loader._CANCEL_CB_REF, capi.QF_CANCEL_CB_TYPE)
    assert active_c_cb[0](active_c_cb[1]) == 9
    loader._unregister_cancel_cb()
    assert cancel_events[-1][0] is None and cancel_events[-1][1] is None
    assert cancel_events[-1][2] is True
    assert loader._CANCEL_CB_REF is None and loader._CANCEL_CB_FN is None
    loader._unregister_cancel_cb()  # idempotent double unregister

    # _drain_cancel_cb_locked tolerates BaseException from fn(None, None) and clears refs
    monkeypatch.setattr(loader, "_CANCEL_CB_REF", capi.QF_CANCEL_CB_TYPE(lambda _ud: 0))
    monkeypatch.setattr(loader, "_CANCEL_CB_USER_DATA", 123)
    monkeypatch.setattr(loader, "_CANCEL_CB_LIB", lib38)
    monkeypatch.setattr(
        loader,
        "_CANCEL_CB_FN",
        lambda _cb, _ud: (_ for _ in ()).throw(KeyboardInterrupt("drain interrupted")),
    )
    loader._unregister_cancel_cb()
    assert loader._CANCEL_CB_REF is None
    assert loader._CANCEL_CB_FN is None
    assert loader._CANCEL_CB_LIB is None
    assert loader._CANCEL_CB_USER_DATA is None

    # 3e. Trampoline swallows BaseException, handles non-bool/int returns, and guards sys.is_finalizing()
    def _boom_cancel() -> bool:
        raise KeyboardInterrupt("simulated interrupt inside cancel callback")

    assert loader.set_cancel_callback(lib38, _boom_cancel) is True
    assert active_c_cb[0](None) == 0  # must not unwind across extern "C"

    for ret_val, expected_c_int in (("yes", 1), ("", 0), (None, 0), (True, 1), (False, 0), (3, 3)):
        assert loader.set_cancel_callback(lib38, (lambda v: (lambda: v))(ret_val)) is True
        assert active_c_cb[0](None) == expected_c_int

    called_during_shutdown = [0]
    assert loader.set_cancel_callback(lib38, lambda: (called_during_shutdown.__setitem__(0, 1) or True)) is True
    monkeypatch.setattr(_sys, "is_finalizing", lambda: True)
    try:
        assert active_c_cb[0](None) == 0
        assert called_during_shutdown == [0]
    finally:
        monkeypatch.setattr(_sys, "is_finalizing", lambda: False)
        loader.set_cancel_callback(lib38, None)

    # 3f. Failed or raising registration AND unregistration roll back state cleanly (preserve refs!)
    prev_sentinel = object()
    prev_ud_sentinel = 456
    prev_fn_ok = _mock_set_cancel_cb
    monkeypatch.setattr(loader, "_CANCEL_CB_REF", prev_sentinel)
    monkeypatch.setattr(loader, "_CANCEL_CB_USER_DATA", prev_ud_sentinel)
    monkeypatch.setattr(loader, "_CANCEL_CB_FN", prev_fn_ok)
    monkeypatch.setattr(loader, "_CANCEL_CB_LIB", lib38)

    lib38.qf_set_cancel_cb = lambda _cb, _ud: capi.QF_ERR_INTERNAL
    assert loader.set_cancel_callback(lib38, lambda: True) is False
    assert loader._CANCEL_CB_REF is prev_sentinel and loader._CANCEL_CB_FN is prev_fn_ok
    assert loader._CANCEL_CB_USER_DATA == prev_ud_sentinel and loader._CANCEL_CB_LIB is lib38

    lib38.qf_set_cancel_cb = lambda _cb, _ud: capi.QF_ERR_BUSY
    assert loader.set_cancel_callback(lib38, None) is False
    assert loader._CANCEL_CB_REF is prev_sentinel and loader._CANCEL_CB_FN is prev_fn_ok
    assert loader._CANCEL_CB_USER_DATA == prev_ud_sentinel and loader._CANCEL_CB_LIB is lib38

    lib38.qf_set_cancel_cb = lambda _cb, _ud: (_ for _ in ()).throw(OSError("cancel register/unreg fail"))
    assert loader.set_cancel_callback(lib38, lambda: True) is False
    assert loader._CANCEL_CB_REF is prev_sentinel and loader._CANCEL_CB_FN is prev_fn_ok
    assert loader.set_cancel_callback(lib38, None) is False
    assert loader._CANCEL_CB_REF is prev_sentinel and loader._CANCEL_CB_FN is prev_fn_ok
    assert loader._CANCEL_CB_USER_DATA == prev_ud_sentinel and loader._CANCEL_CB_LIB is lib38

    # Once library recovers, unregister succeeds and clears refs cleanly
    lib38.qf_set_cancel_cb = _mock_set_cancel_cb
    assert loader.set_cancel_callback(lib38, None) is True
    assert loader._CANCEL_CB_REF is None
    assert loader._CANCEL_CB_FN is None
    assert loader._CANCEL_CB_LIB is None
    assert loader._CANCEL_CB_USER_DATA is None

    # 3g. _callable_accepts_arg signature edge cases (ValueError/TypeError builtins, CFUNCTYPE 0/1-arg)
    class _UninspectableCallable:
        @property
        def __signature__(self) -> Any:
            raise TypeError("broken signature")

        def __call__(self) -> bool:
            return True

    assert loader._callable_accepts_arg(vars) is False  # inspect.signature raises ValueError
    assert loader._callable_accepts_arg(_UninspectableCallable()) is False
    assert loader._callable_accepts_arg(ctypes.CFUNCTYPE(ctypes.c_int)(lambda: 1)) is False
    assert loader._callable_accepts_arg(capi.QF_CANCEL_CB_TYPE(lambda _ud: 1)) is True
    assert loader.set_cancel_callback(lib38, _UninspectableCallable()) is True
    assert active_c_cb[0](None) == 1
    assert loader.set_cancel_callback(lib38, None) is True

    # 3h. bind_optional_cancel_cb handles non-callable symbol & read-only __slots__ objects
    class _ReadOnlySlottedFn:
        __slots__ = ()

        def __call__(self, _cb: Any, _ud: Any) -> int:
            return capi.QF_OK

    class _ReadOnlySlottedLib:
        __slots__ = ("qf_set_cancel_cb",)

        def __init__(self, fn_val: Any) -> None:
            object.__setattr__(self, "qf_set_cancel_cb", fn_val)

    ro_noncallable = _ReadOnlySlottedLib(123)
    assert loader.bind_optional_cancel_cb(ro_noncallable) is False
    assert loader.has_cancel_callback_api(ro_noncallable) is False
    ro_callable = _ReadOnlySlottedLib(_ReadOnlySlottedFn())
    assert loader.bind_optional_cancel_cb(ro_callable) is True
    assert loader.has_cancel_callback_api(ro_callable) is True

    # 3i. Global _LIB resolution (lib=None) when _LIB is non-None
    monkeypatch.setattr(loader, "_LIB", lib38)
    assert loader.has_cancel_callback_api(None) is True
    assert loader.set_cancel_callback(None, lambda: True) is True
    assert active_c_cb[0](None) == 1
    assert loader.set_cancel_callback(None, None) is True
    assert loader._CANCEL_CB_REF is None
    monkeypatch.setattr(loader, "_LIB", None)

    # 3j. Pre-validated user_data (must reject invalid types BEFORE draining lib1) & cross-lib switch/unreg
    lib1_events: list[tuple[Any, Any]] = []
    lib2_events: list[tuple[Any, Any]] = []
    lib1 = FakeQFLib()
    lib1.qf_set_cancel_cb = lambda cb, ud: (lib1_events.append((cb, ud)) or capi.QF_OK)
    lib2 = FakeQFLib()
    lib2.qf_set_cancel_cb = lambda cb, ud: (lib2_events.append((cb, ud)) or capi.QF_OK)

    assert loader.set_cancel_callback(lib1, lambda: True) is True
    lib1_ref = loader._CANCEL_CB_REF
    assert len(lib1_events) == 1 and lib1_events[-1][0] is lib1_ref

    for bad_ud in ({"bad": 1}, object()):
        with pytest.raises(TypeError):
            loader.set_cancel_callback(lib2, lambda _ud: 1, user_data=bad_ud)
    # lib1 was NOT drained and its ref remained intact!
    assert len(lib1_events) == 1
    assert loader._CANCEL_CB_REF is lib1_ref
    assert loader._CANCEL_CB_LIB is lib1

    # Unregistering on unrelated lib2 calls lib2.qf_set_cancel_cb(None, None) WITHOUT touching lib1 state
    assert loader.set_cancel_callback(lib2, None) is True
    assert lib2_events == [(None, None)]
    assert loader._CANCEL_CB_REF is lib1_ref
    assert loader._CANCEL_CB_LIB is lib1

    # Switching lib1 -> lib2 drains lib1 automatically before registering lib2
    assert loader.set_cancel_callback(lib2, lambda: False) is True
    assert lib1_events[-1] == (None, None)
    assert len(lib2_events) == 2 and lib2_events[-1][0] is loader._CANCEL_CB_REF
    assert loader._CANCEL_CB_LIB is lib2
    assert loader.set_cancel_callback(lib2, None) is True

    # 3k. Same-thread reentrant unregister/replace keeps retired refs alive until outermost frame exits
    # Use a slot that drops strong ref on unregister so ONLY _CANCEL_CB_RETIRED holds retired thunks alive.
    reent_slot: list[Any] = [None]
    reent_lib = FakeQFLib()
    reent_lib.qf_set_cancel_cb = lambda cb, _ud: (reent_slot.__setitem__(0, cb) or capi.QF_OK)

    reent_weak: list[weakref.ref[Any]] = []
    reent_alive_inside_cb: list[bool] = []
    reent_retired_len_inside_cb: list[int] = []

    def _reent_unregister_cb() -> int:
        assert loader._CANCEL_CB_ACTIVE_DEPTH == 1
        assert loader.set_cancel_callback(reent_lib, None) is True
        assert reent_slot[0] is None and loader._CANCEL_CB_REF is None
        gc.collect()
        reent_alive_inside_cb.append(reent_weak[0]() is not None)
        reent_retired_len_inside_cb.append(len(loader._CANCEL_CB_RETIRED))
        return 7

    assert loader.set_cancel_callback(reent_lib, _reent_unregister_cb) is True
    reent_weak.append(weakref.ref(loader._CANCEL_CB_REF))
    assert reent_slot[0](None) == 7
    assert reent_alive_inside_cb == [True]
    assert reent_retired_len_inside_cb == [1]
    assert loader._CANCEL_CB_ACTIVE_DEPTH == 0
    assert loader._CANCEL_CB_RETIRED == []
    gc.collect()
    assert reent_weak[0]() is None

    # Nested replacement cb1 -> cb2 -> None keeps both retired thunks alive until outermost exits
    nested_weak: list[weakref.ref[Any]] = []
    nested_observations: list[tuple[int, int, bool]] = []

    def _nested_inner() -> int:
        nested_weak.append(weakref.ref(loader._CANCEL_CB_REF))
        assert loader.set_cancel_callback(reent_lib, None) is True
        assert reent_slot[0] is None and loader._CANCEL_CB_REF is None
        gc.collect()
        nested_observations.append(
            (loader._CANCEL_CB_ACTIVE_DEPTH, len(loader._CANCEL_CB_RETIRED), all(w() is not None for w in nested_weak))
        )
        return 5

    def _nested_outer() -> int:
        nested_weak.append(weakref.ref(loader._CANCEL_CB_REF))
        assert loader.set_cancel_callback(reent_lib, _nested_inner) is True
        assert reent_slot[0](None) == 5
        gc.collect()
        nested_observations.append(
            (loader._CANCEL_CB_ACTIVE_DEPTH, len(loader._CANCEL_CB_RETIRED), all(w() is not None for w in nested_weak))
        )
        return 8

    assert loader.set_cancel_callback(reent_lib, _nested_outer) is True
    assert reent_slot[0](None) == 8
    assert nested_observations == [(2, 2, True), (1, 2, True)]
    assert loader._CANCEL_CB_ACTIVE_DEPTH == 0
    assert loader._CANCEL_CB_RETIRED == []
    gc.collect()
    assert all(w() is None for w in nested_weak)

    # 3l. Multi-threaded concurrent replace / unregister / invoke stress test (with simulated in_flight drain)
    mt_lock = threading.Lock()
    mt_cond = threading.Condition(mt_lock)
    mt_slot: dict[str, Any] = {"cb": None, "ud": None, "in_flight": 0}
    mt_lib = FakeQFLib()

    def _mt_set_cancel(cb: Any, ud: Any) -> int:
        with mt_cond:
            mt_slot["cb"] = cb
            mt_slot["ud"] = ud
            if loader._CANCEL_CB_ACTIVE_DEPTH == 0:
                while mt_slot["in_flight"] > 0:
                    mt_cond.wait(timeout=1.0)
        return capi.QF_OK

    mt_lib.qf_set_cancel_cb = _mt_set_cancel
    mt_errors: list[BaseException] = []

    def _mt_caller() -> None:
        try:
            for _ in range(40):
                with mt_cond:
                    fn_ptr = mt_slot["cb"]
                    ud_ptr = mt_slot["ud"]
                    if fn_ptr is not None:
                        mt_slot["in_flight"] += 1
                if fn_ptr is not None:
                    try:
                        res = fn_ptr(ud_ptr)
                        assert res in (0, 1)
                    finally:
                        with mt_cond:
                            mt_slot["in_flight"] -= 1
                            mt_cond.notify_all()
        except BaseException as exc:  # noqa: BLE001
            mt_errors.append(exc)

    def _mt_mutator(idx: int) -> None:
        try:
            for j in range(30):
                if j % 3 == 0:
                    loader.set_cancel_callback(mt_lib, None)
                elif j % 2 == 0:
                    loader.set_cancel_callback(mt_lib, lambda u: int(bool(u)), user_data=(idx + 1))
                else:
                    loader.set_cancel_callback(mt_lib, lambda: 1)
        except BaseException as exc:  # noqa: BLE001
            mt_errors.append(exc)

    workers = [threading.Thread(target=_mt_caller) for _ in range(3)] + [
        threading.Thread(target=_mt_mutator, args=(k,)) for k in range(2)
    ]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert mt_errors == []
    assert loader.set_cancel_callback(mt_lib, None) is True or loader._CANCEL_CB_REF is None
    loader._unregister_cancel_cb()
    assert loader._CANCEL_CB_ACTIVE_DEPTH == 0
    assert loader._CANCEL_CB_RETIRED == []

    # 4. Mutation arms (per Rev 5 §4 #33):
    # M_T9_1: Breaking QF_ERR_CANCELLED -> CancelledError mapping in STATUS_EXCEPTION_MAP turns RED
    def _assert_cancelled_mapping() -> None:
        with pytest.raises(errors.CancelledError):
            errors.raise_for_status(capi.QF_ERR_CANCELLED, context="step", detail="abort")

    _assert_cancelled_mapping()
    with monkeypatch.context() as mp:
        mp.delitem(errors.STATUS_EXCEPTION_MAP, capi.QF_ERR_CANCELLED)
        with pytest.raises(errors.QuantFuncError) as mut_exc:
            _assert_cancelled_mapping()
        assert mut_exc.type is errors.QuantFuncError

    # M_T9_2: Adding a 26th entry to _CAPI_SIGNATURES turns both len==25 and 25-sym _bind RED
    mutated_sigs = capi._CAPI_SIGNATURES + (
        ("qf_set_cancel_cb", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]),
    )
    with monkeypatch.context() as mp:
        mp.setattr(capi, "_CAPI_SIGNATURES", mutated_sigs)
        mp.setattr(loader, "_CAPI_SIGNATURES", mutated_sigs)
        with pytest.raises(AssertionError):
            assert len(capi._CAPI_SIGNATURES) == 25
        with pytest.raises(RuntimeError, match="qf_set_cancel_cb"):
            loader._bind(FakeQFLib())

    # M_T9_3: Mutating _drain_cancel_cb_locked to drop _CANCEL_CB_REF before fn(None, None) turns RED
    drain_src = textwrap.dedent(inspect.getsource(loader._drain_cancel_cb_locked))
    assert "    _CANCEL_CB_REF = None\n" in drain_src
    assert "    if fn is not None:\n" in drain_src
    mut_drain_src = (
        drain_src.replace(
            "def _drain_cancel_cb_locked",
            "def _mut_drain_early_drop",
            1,
        )
        .replace("    _CANCEL_CB_REF = None\n", "", 1)
        .replace("    if fn is not None:\n", "    _CANCEL_CB_REF = None\n    if fn is not None:\n", 1)
    )
    assert mut_drain_src != drain_src
    mut_ns: dict[str, Any] = {}
    exec(mut_drain_src, loader.__dict__, mut_ns)
    drain_observed_ref: list[bool] = []
    monkeypatch.setattr(loader, "_CANCEL_CB_REF", capi.QF_CANCEL_CB_TYPE(lambda _ud: 0))
    monkeypatch.setattr(
        loader,
        "_CANCEL_CB_FN",
        lambda cb, _ud: drain_observed_ref.append(loader._CANCEL_CB_REF is not None) if cb is None else 0,
    )
    mut_ns["_mut_drain_early_drop"]()
    assert drain_observed_ref == [False]
    with pytest.raises(AssertionError):
        assert drain_observed_ref == [True]

    # M_T9_4: Mutating _make_cancel_trampoline to drop BaseException or is_finalizing guard turns RED
    make_tramp_src = textwrap.dedent(inspect.getsource(loader._make_cancel_trampoline))
    mut_make_tramp_src = make_tramp_src.replace(
        "def _make_cancel_trampoline",
        "def _mut_make_cancel_trampoline",
        1,
    ).replace("except BaseException:", "except Exception:", 1)
    assert mut_make_tramp_src != make_tramp_src
    exec(mut_make_tramp_src, loader.__dict__, mut_ns)
    mut_tramp = mut_ns["_mut_make_cancel_trampoline"](_boom_cancel)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        mut_tramp(None)

    mut_no_fin_src = make_tramp_src.replace(
        "def _make_cancel_trampoline",
        "def _mut_make_cancel_trampoline_no_fin",
        1,
    ).replace("if _sys is None or _sys.is_finalizing():", "if False:", 1)
    assert mut_no_fin_src != make_tramp_src
    exec(mut_no_fin_src, loader.__dict__, mut_ns)
    fin_calls = [0]
    mut_tramp_no_fin = mut_ns["_mut_make_cancel_trampoline_no_fin"](lambda: (fin_calls.__setitem__(0, 1) or True))
    monkeypatch.setattr(_sys, "is_finalizing", lambda: True)
    try:
        mut_tramp_no_fin(None)
        with pytest.raises(AssertionError):
            assert fin_calls == [0]
    finally:
        monkeypatch.setattr(_sys, "is_finalizing", lambda: False)

    # 5. Subprocess zero-torch check for capi + errors + loader + top-level lazy CancelledError
    repo_root = Path(__file__).resolve().parent.parent
    probe = (
        "import sys; sys.modules['torch'] = None; "
        "import quantfunc; "
        "from quantfunc.native import capi, errors, loader; "
        "assert capi.QF_ERR_CANCELLED == 9; "
        "assert quantfunc.CancelledError is errors.CancelledError; "
        "assert callable(loader.set_cancel_callback); "
        "assert sys.modules.get('torch') is None"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"


def test_track9_real_cdll_reentrant_pythonmalloc_debug_and_mt_stress(tmp_path: Path) -> None:
    """Real compiled CDLL + PYTHONMALLOC=debug verification for reentrant FFI safety & MT drain."""
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available on host for real CDLL test")

    c_src = textwrap.dedent(
        """
        #include <pthread.h>
        #include <stddef.h>

        typedef int (*qf_cancel_cb_t)(void* user_data);

        static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
        static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
        static qf_cancel_cb_t g_cb = NULL;
        static void* g_ud = NULL;
        static int g_in_flight = 0;
        static __thread int tl_depth = 0;

        int qf_set_cancel_cb(qf_cancel_cb_t cb, void* ud) {
            pthread_mutex_lock(&g_mu);
            g_cb = cb;
            g_ud = ud;
            if (tl_depth == 0) {
                while (g_in_flight > 0) {
                    pthread_cond_wait(&g_cv, &g_mu);
                }
            }
            pthread_mutex_unlock(&g_mu);
            return 0;
        }

        int invoke_cancel_step(void) {
            pthread_mutex_lock(&g_mu);
            qf_cancel_cb_t cb = g_cb;
            void* ud = g_ud;
            if (!cb) {
                pthread_mutex_unlock(&g_mu);
                return 0;
            }
            g_in_flight++;
            pthread_mutex_unlock(&g_mu);

            tl_depth++;
            int rc = cb(ud);
            tl_depth--;

            pthread_mutex_lock(&g_mu);
            g_in_flight--;
            if (g_in_flight == 0) {
                pthread_cond_broadcast(&g_cv);
            }
            pthread_mutex_unlock(&g_mu);
            return rc != 0 ? 9 : 0;
        }
        """
    )
    c_file = tmp_path / "cdll_cancel_reent.c"
    so_file = tmp_path / "libcdll_cancel_reent.so"
    c_file.write_text(c_src, encoding="utf-8")
    subprocess.check_call([gcc, "-shared", "-fPIC", "-pthread", str(c_file), "-o", str(so_file)])

    repo_root = Path(__file__).resolve().parent.parent
    probe = textwrap.dedent(
        f"""
        import ctypes, gc, threading
        from quantfunc.native import capi, errors, loader

        lib = ctypes.CDLL({str(so_file)!r})
        lib.invoke_cancel_step.restype = ctypes.c_int
        assert loader.bind_optional_cancel_cb(lib) is True

        # 1. Reentrant unregister + replace with normal callables & raw QF_CANCEL_CB_TYPE
        def _py_reent_unreg():
            assert loader.set_cancel_callback(lib, None) is True
            gc.collect()
            return 1

        assert loader.set_cancel_callback(lib, _py_reent_unreg) is True
        assert lib.invoke_cancel_step() == capi.QF_ERR_CANCELLED
        assert loader._CANCEL_CB_ACTIVE_DEPTH == 0 and loader._CANCEL_CB_RETIRED == []

        def _py_reent_replace():
            assert loader.set_cancel_callback(lib, lambda: 0) is True
            gc.collect()
            return 1

        assert loader.set_cancel_callback(lib, _py_reent_replace) is True
        assert lib.invoke_cancel_step() == capi.QF_ERR_CANCELLED
        assert lib.invoke_cancel_step() == 0
        assert loader._CANCEL_CB_ACTIVE_DEPTH == 0 and loader._CANCEL_CB_RETIRED == []

        # Raw QF_CANCEL_CB_TYPE reentrancy (valid int, None return, raising RuntimeError)
        def _raw_reent_body(_ud):
            loader.set_cancel_callback(lib, None)
            gc.collect()
            return 1

        assert loader.set_cancel_callback(lib, capi.QF_CANCEL_CB_TYPE(_raw_reent_body)) is True
        assert lib.invoke_cancel_step() == capi.QF_ERR_CANCELLED
        assert loader._CANCEL_CB_ACTIVE_DEPTH == 0 and loader._CANCEL_CB_RETIRED == []

        assert loader.set_cancel_callback(
            lib,
            capi.QF_CANCEL_CB_TYPE(lambda _ud: (loader.set_cancel_callback(lib, None), None)[1]),
        ) is True
        lib.invoke_cancel_step()

        def _raw_raise(_ud):
            loader.set_cancel_callback(lib, None)
            raise RuntimeError("boom inside raw CFUNCTYPE")

        assert loader.set_cancel_callback(lib, capi.QF_CANCEL_CB_TYPE(_raw_raise)) is True
        lib.invoke_cancel_step()

        # Python callable returning None or raising inside CDLL callback cleanly returns 0 (no cancel)
        assert loader.set_cancel_callback(lib, lambda: None) is True
        assert lib.invoke_cancel_step() == 0
        assert loader.set_cancel_callback(lib, lambda: (_ for _ in ()).throw(RuntimeError("boom"))) is True
        assert lib.invoke_cancel_step() == 0

        # 2. Multi-threaded CDLL stress with C-level in_flight drain
        errs = []

        def _caller():
            try:
                for _ in range(40):
                    rc = lib.invoke_cancel_step()
                    assert rc in (0, capi.QF_ERR_CANCELLED)
            except BaseException as exc:
                errs.append(exc)

        def _mutator(i):
            try:
                for j in range(30):
                    if j % 3 == 0:
                        loader.set_cancel_callback(lib, None)
                    else:
                        loader.set_cancel_callback(lib, lambda ud, x=j: (x + int(ud or 0)) % 2, user_data=i)
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=_caller) for _ in range(3)] + [
            threading.Thread(target=_mutator, args=(k,)) for k in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive()
        assert errs == [], f"MT errors: {{errs}}"
        loader.set_cancel_callback(lib, None)
        assert loader._CANCEL_CB_ACTIVE_DEPTH == 0 and loader._CANCEL_CB_RETIRED == []
        """
    )
    env = dict(os.environ)
    env["PYTHONMALLOC"] = "debug"
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ── Engine 0.0.25 version.json (sdk/sdk-12) & cublasLt sidecar resolution ────


def test_engine_0025_manifest_and_cublaslt_sidecar_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "https://releases.quantfunc.example/engine"
    entry_024 = {
        "comfy": "0.0.08",
        "sdk": "0.0.08",
        "lib": "0.0.24",
        "comfy-12": "0.0.08",
        "sdk-12": "0.0.08",
        "lib-12": "0.0.24",
        "kernel_so": True,
    }
    entry_025 = {
        "comfy": "0.0.08",
        "sdk": "0.0.08",
        "lib": "0.0.25",
        "comfy-12": "0.0.08",
        "sdk-12": "0.0.08",
        "lib-12": "0.0.25",
        "kernel_so": True,
    }
    versions_doc = {"0.0.24": dict(entry_024), "0.0.25": dict(entry_025)}
    monkeypatch.delenv("QF_ENGINE_COMPAT_VERSION", raising=False)
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.delenv("QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN", raising=False)
    monkeypatch.delenv("QF_KERNEL_PLUGIN_DIR", raising=False)

    # 1. Signed-manifest min_sdk_version gate replaces legacy _engine_pick_version for CUDA 12/13
    for cu_major in (13, 12):
        doc_ok = _make_signed_manifest_doc(
            version="0.0.25", plat_key="linux", plat_subdir="linux", cuda=cu_major, gpu_set="sm89", sms=[89],
            host_name="libquantfunc-12.so" if cu_major == 12 else "libquantfunc.so", host_bytes=b"h",
            kernel_name="libquantfunc_kernels-12.so" if cu_major == 12 else "libquantfunc_kernels.so", kernel_bytes=b"k",
            min_sdk="0.0.08",
        )
        ok_plan = installer._extract_manifest_plan(doc_ok, plat_key="linux", major=cu_major, sm=89)
        assert ok_plan is not None and ok_plan["sdk_update_required"] is False and ok_plan["version"] == "0.0.25"
        incompat_plan = installer._extract_manifest_plan(dict(doc_ok, min_sdk_version="9.9.9"), plat_key="linux", major=cu_major, sm=89)
        assert incompat_plan is not None and incompat_plan["sdk_update_required"] is True

    # 2. Full Linux & Windows 0.0.25 signed-manifest/URL/sets/pair_id resolution across sm75/sm86/sm89/sm120a & CUDA 12/13
    sm_sets = {"sm75": [75], "sm86": [86], "sm89": [89], "sm120a": [120]}
    real_install_lock = installer._install_lock
    for plat_subdir, plat_key, arch, is_win in (
        ("linux", "linux", "x86_64", False),
        ("windows", "win32", "AMD64", True),
    ):
        monkeypatch.setattr(
            installer,
            "_install_lock",
            (lambda path: installer.contextlib.nullcontext()) if is_win else real_install_lock,
        )
        for cu_major in (13, 12):
            host_name = (
                ("quantfunc-12.dll" if cu_major == 12 else "quantfunc.dll")
                if is_win
                else ("libquantfunc-12.so" if cu_major == 12 else "libquantfunc.so")
            )
            kern_name = (
                ("libquantfunc_kernels-12.dll" if cu_major == 12 else "libquantfunc_kernels.dll")
                if is_win
                else ("libquantfunc_kernels-12.so" if cu_major == 12 else "libquantfunc_kernels.so")
            )
            pair_id = "fedcba9876543210fedcba9876543210"
            if is_win:
                host_b = _build_synthetic_pe(["kernel32.dll"])
                kern_b = _build_synthetic_pe(["kernel32.dll", f"cudart64_{cu_major}.dll", f"cublasLt64_{cu_major}.dll"])
            else:
                host_b = _build_synthetic_elf(["libc.so.6"], pair_id=pair_id)
                kern_b = _build_synthetic_elf([f"libcudart.so.{cu_major}", f"libcublasLt.so.{cu_major}"], pair_id=pair_id)

            doc_25 = _make_signed_manifest_doc(
                version="0.0.25",
                plat_key=plat_key,
                plat_subdir=plat_subdir,
                cuda=cu_major,
                gpu_set="sm89",
                sms=[89],
                host_name=host_name,
                host_bytes=host_b,
                kernel_name=kern_name,
                kernel_bytes=kern_b,
                win_auth_required=False,
            )
            doc_25["sets"] = dict(sm_sets)
            routes: dict[str, bytes] = {f"{base_url}/0.0.25/{plat_subdir}/{host_name}": host_b}
            kernels_map: dict[str, Any] = {}
            for gset in sm_sets:
                kernels_map[gset] = {
                    "filename": kern_name,
                    "asset_name": f"quantfunc-0.0.25-{plat_key}-{gset}-cu{cu_major}-{kern_name}",
                    "rel_path": f"0.0.25/{plat_subdir}/{gset}/{kern_name}",
                    "sha256": hashlib.sha256(kern_b).hexdigest(),
                    "size_bytes": len(kern_b),
                }
                routes[f"{base_url}/0.0.25/{plat_subdir}/{gset}/{kern_name}"] = kern_b
            doc_25["platforms"][plat_key]["cuda_majors"][str(cu_major)]["kernels"] = kernels_map
            routes[f"{base_url}/latest_manifest.json"] = _sign_manifest_doc(doc_25)

            monkeypatch.setattr(installer, "_BIN_SUBDIR", plat_subdir)
            monkeypatch.setattr(installer, "_torch_cuda_major", lambda c=cu_major: c)
            monkeypatch.setattr(installer, "_driver_cuda_major", lambda c=cu_major: c)
            monkeypatch.setattr(installer.platform, "machine", lambda a=arch: a)
            monkeypatch.setattr(installer, "_engine_http_open", _open_mock_routes(routes))

            for gset, sms in sm_sets.items():
                monkeypatch.setattr(installer, "_gpu_sm", lambda idx=0, s=sms[0]: s)
                eng_dir = tmp_path / f"eng_{plat_subdir}_cu{cu_major}_{gset}"
                res = installer.install_engine(engine_dir=eng_dir, base_url=base_url)
                assert res is not None
                assert res["version"] == "0.0.25"
                assert res["set"] == gset
                assert res["cuda"] == cu_major
                assert res["kernel"] == kern_name
                resolved = installer.resolve_so_path(engine_dir=eng_dir)
                assert Path(resolved).name == host_name
                assert (Path(resolved).parent / kern_name).is_file()
                installer.assert_toolchain_compatible(resolved)
                upd = installer.check_engine_update(engine_dir=eng_dir, base_url=base_url)
                assert upd.update_available is False and upd.latest_version == "0.0.25"

    # 3. cublasLt sidecar ELF & PE guard matrix (positive cudart_static, host-leak refusal, mixed-major refusal)
    monkeypatch.setattr(installer, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 13)

    elf_static_dir = tmp_path / "elf_cublaslt_only"
    elf_static_dir.mkdir()
    (elf_static_dir / "libquantfunc.so").write_bytes(_build_synthetic_elf(["libc.so.6"]))
    (elf_static_dir / "libquantfunc_kernels.so").write_bytes(_build_synthetic_elf(["libcublasLt.so.13"]))
    assert installer._so_cuda_major(str(elf_static_dir / "libquantfunc_kernels.so")) == 13
    installer.assert_toolchain_compatible(elf_static_dir / "libquantfunc.so")

    elf_mixed_dir = tmp_path / "elf_mixed_cuda"
    elf_mixed_dir.mkdir()
    (elf_mixed_dir / "libquantfunc.so").write_bytes(_build_synthetic_elf(["libc.so.6"]))
    (elf_mixed_dir / "libquantfunc_kernels.so").write_bytes(
        _build_synthetic_elf(["libcudart.so.13", "libcublasLt.so.12"])
    )
    assert installer._so_cuda_major(str(elf_mixed_dir / "libquantfunc_kernels.so")) is None
    with pytest.raises(RuntimeError, match="cannot verify CUDA toolchain match"):
        installer.assert_toolchain_compatible(elf_mixed_dir / "libquantfunc.so")

    elf_host_leak = tmp_path / "elf_host_cublaslt"
    elf_host_leak.mkdir()
    (elf_host_leak / "libquantfunc.so").write_bytes(_build_synthetic_elf(["libc.so.6", "libcublasLt.so.13"]))
    (elf_host_leak / "libquantfunc_kernels.so").write_bytes(_build_synthetic_elf(["libcudart.so.13"]))
    with pytest.raises(RuntimeError, match="forbidden CUDA DT_NEEDED"):
        installer.assert_toolchain_compatible(elf_host_leak / "libquantfunc.so")

    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 12)
    pe_static_dir = tmp_path / "pe_cublaslt_only"
    pe_static_dir.mkdir()
    (pe_static_dir / "quantfunc-12.dll").write_bytes(_build_synthetic_pe(["kernel32.dll"]))
    (pe_static_dir / "libquantfunc_kernels-12.dll").write_bytes(
        _build_synthetic_pe(["kernel32.dll", "cublasLt64_12.dll"])
    )
    assert installer._so_cuda_major(str(pe_static_dir / "libquantfunc_kernels-12.dll")) == 12
    installer.assert_toolchain_compatible(pe_static_dir / "quantfunc-12.dll")

    pe_mixed_dir = tmp_path / "pe_mixed_cuda"
    pe_mixed_dir.mkdir()
    (pe_mixed_dir / "quantfunc.dll").write_bytes(_build_synthetic_pe(["kernel32.dll"]))
    (pe_mixed_dir / "libquantfunc_kernels.dll").write_bytes(
        _build_synthetic_pe(["kernel32.dll", "cudart64_13.dll", "cublasLt64_12.dll"])
    )
    assert installer._so_cuda_major(str(pe_mixed_dir / "libquantfunc_kernels.dll")) is None
    with pytest.raises(RuntimeError, match="cannot verify CUDA toolchain match"):
        installer.assert_toolchain_compatible(pe_mixed_dir / "quantfunc.dll")

    pe_host_leak = tmp_path / "pe_host_cublaslt"
    pe_host_leak.mkdir()
    (pe_host_leak / "quantfunc-12.dll").write_bytes(_build_synthetic_pe(["kernel32.dll", "cublasLt64_12.dll"]))
    (pe_host_leak / "libquantfunc_kernels-12.dll").write_bytes(_build_synthetic_pe(["kernel32.dll", "cudart64_12.dll"]))
    with pytest.raises(RuntimeError, match="forbidden CUDA PE imports"):
        installer.assert_toolchain_compatible(pe_host_leak / "quantfunc-12.dll")

    # 4. Linux _engine_cuda_needs + _torch_cuda_plan canonicalizes /../../ paths, anchors/preloads libcublasLt,
    #    and _assert_torch_cuda_family rejects external libcublasLt.so.12/.13
    needs_dir = tmp_path / "linux_needs_cublaslt"
    needs_dir.mkdir()
    host_so = needs_dir / "libquantfunc-12.so"
    kern_so = needs_dir / "libquantfunc_kernels-12.so"
    host_so.write_bytes(_build_synthetic_elf(["libc.so.6"]))
    kern_so.write_bytes(_build_synthetic_elf(["libcudart.so.12", "libcublasLt.so.12"]))
    cuda_needs = loader._engine_cuda_needs(str(host_so))
    assert cuda_needs == {"libcudart.so.12", "libcublasLt.so.12"}

    # PyTorch tree with unnormalized /torch/lib/../../nvidia/... path and unbound libcublasLt.so.12 on disk
    site_root = tmp_path / "site"
    torch_lib = site_root / "torch" / "lib"
    torch_lib.mkdir(parents=True)
    nv_rt = site_root / "nvidia" / "cuda_runtime" / "lib"
    nv_cublas = site_root / "nvidia" / "cublas" / "lib"
    nv_rt.mkdir(parents=True)
    nv_cublas.mkdir(parents=True)
    (nv_rt / "libcudart.so.12").write_bytes(b"rt")
    (nv_cublas / "libcublas.so.12").write_bytes(b"cublas")
    (nv_cublas / "libcublasLt.so.12").write_bytes(b"cublaslt")

    unnorm_rt = str(torch_lib / ".." / ".." / "nvidia" / "cuda_runtime" / "lib" / "libcudart.so.12")
    unnorm_cublas = str(torch_lib / ".." / ".." / "nvidia" / "cublas" / "lib" / "libcublas.so.12")

    def _fake_linker_unbound(soname: str) -> str | None:
        return {"libcudart.so.12": unnorm_rt, "libcublas.so.12": unnorm_cublas}.get(soname)

    dirs, provided, preloads = loader._torch_cuda_plan(cuda_needs, _fake_linker_unbound, 12)
    assert str(nv_rt.resolve()) in dirs
    assert str(nv_cublas.resolve()) in dirs
    assert provided == {"libcudart.so.12", "libcublasLt.so.12"}
    assert any(Path(p).resolve() == (nv_cublas / "libcublasLt.so.12").resolve() for p in preloads)

    # Also verify libcublasLt anchor works even when libcublas is not yet loaded by torch
    dirs_lt, provided_lt, _ = loader._torch_cuda_plan(
        {"libcublasLt.so.12"},
        lambda name: str(nv_cublas / "libcublasLt.so.12") if name == "libcublasLt.so.12" else None,
        12,
    )
    assert str(nv_cublas.resolve()) in dirs_lt
    assert provided_lt == {"libcublasLt.so.12"}

    # External /usr/local/cuda/lib64/libcublasLt.so.12 refused by _assert_torch_cuda_family
    with pytest.raises(RuntimeError, match="libcublasLt.so.12"):
        loader._assert_torch_cuda_family(
            provided={"libcudart.so.12", "libcublasLt.so.12"},
            dirs={str(nv_rt.resolve()), str(nv_cublas.resolve())},
            linker=lambda name: "/usr/local/cuda-12/lib64/libcublasLt.so.12"
            if name == "libcublasLt.so.12"
            else str(nv_rt / "libcudart.so.12"),
        )

    # Symlink mutation arm: _torch_cuda_plan MUST resolve symlinks with os.path.realpath (normpath/abspath fails)
    real_sym_target = tmp_path / "real_cuda_sym_target"
    real_sym_target.mkdir()
    real_rt_so = real_sym_target / "libcudart.so.12"
    real_lt_so = real_sym_target / "libcublasLt.so.12"
    real_rt_so.write_bytes(b"rt")
    real_lt_so.write_bytes(b"lt")
    sym_dir = tmp_path / "sym_cuda_dir"
    os.symlink(real_sym_target, sym_dir)
    sym_lt_link = tmp_path / "sym_libcublasLt.so.12"
    os.symlink(real_lt_so, sym_lt_link)

    dirs_sym, provided_sym, _ = loader._torch_cuda_plan(
        {"libcudart.so.12", "libcublasLt.so.12"},
        lambda name: {
            "libcudart.so.12": str(sym_dir / "libcudart.so.12"),
            "libcublasLt.so.12": str(sym_lt_link),
        }.get(name),
        12,
    )
    assert str(real_sym_target.resolve()) in dirs_sym
    assert str(sym_dir) not in dirs_sym
    assert str(tmp_path) not in dirs_sym
    assert provided_sym == {"libcudart.so.12", "libcublasLt.so.12"}
    loader._assert_torch_cuda_family(
        provided=provided_sym,
        dirs=dirs_sym,
        linker=lambda name: str(real_sym_target.resolve() / name),
    )

    # Direct validate_plugin_dir rejection of mixed-major Windows PE kernel DLL
    monkeypatch.setattr(installer.os, "name", "nt")
    with pytest.raises(RuntimeError, match="missing or conflicting CUDA PE imports"):
        installer.validate_plugin_dir(pe_mixed_dir)


# ── v0.0.27 Tests: Anti-SSRF / Dual-Stack / Proxy Tunnel / Per-Arch Options / VAE Encode ABI ──


def test_installer_anti_ssrf_dual_stack_proxy_tunnel_and_private_mirror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Track D5 S05 + M-S2: validate_https_url, dual-stack [AAAA,A] fallback, HTTPS_PROXY tunnel & allow_private_mirror."""
    import socket

    # 1. URL scheme, userinfo, and private literal IP rejections
    with pytest.raises(ValueError, match="HTTPS"):
        installer.validate_https_url("http://releases.example.com/manifest.json")
    with pytest.raises(ValueError, match="credentials|userinfo"):
        installer.validate_https_url("https://user:pass@releases.example.com/manifest.json")
    for priv in (
        "https://127.0.0.1/m.json",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.1/m.json",
        "https://192.168.1.10/m.json",
        "https://[::1]/m.json",
        "https://localhost/m.json",
    ):
        with pytest.raises(ValueError, match="private|local|non-public|loopback|metadata|non-routable"):
            installer.validate_https_url(priv, allow_private_mirror=False)

    # allow_private_mirror=True permits private HTTPS mirror, still rejects HTTP & userinfo
    assert installer.validate_https_url("https://10.0.0.5/engine", allow_private_mirror=True) == "https://10.0.0.5/engine"
    with pytest.raises(ValueError, match="HTTPS"):
        installer.validate_https_url("http://10.0.0.5/engine", allow_private_mirror=True)

    # 2. DNS rebinding / mixed public+private A/AAAA answers rejected fail-closed
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port)),
        ],
    )
    with pytest.raises((ValueError, RuntimeError), match="non-public|private|169\\.254\\.169\\.254|metadata|non-routable"):
        installer._resolve_and_validate_host_ips("rebind.example.com", 443, allow_private_mirror=False)

    # 3. _SafeHTTPSConnection dual-stack fallback: unreachable IPv6 [AAAA] falls back to reachable IPv4 [A]
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:2800:220:1::1", port, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
        ],
    )
    attempted_addrs: list[tuple[str, int]] = []

    class _FakeSock:
        def __init__(self, af: int, _st: int, _proto: int) -> None:
            self.af = af

        def settimeout(self, _t: Any) -> None:
            pass

        def setsockopt(self, *_a: Any) -> None:
            pass

        def connect(self, sa: tuple[Any, ...]) -> None:
            attempted_addrs.append((str(sa[0]), int(sa[1])))
            if ":" in str(sa[0]):
                raise OSError("IPv6 unreachable")

        def close(self) -> None:
            pass

    monkeypatch.setattr(socket, "socket", _FakeSock)
    conn = installer._SafeHTTPSConnection("mirror.example.com", 443, allow_private_mirror=False)
    monkeypatch.setattr(conn._context, "wrap_socket", lambda sock, server_hostname=None: (sock, server_hostname))
    conn.connect()
    assert attempted_addrs == [("2606:2800:220:1::1", 443), ("93.184.216.34", 443)]
    assert conn.sock[1] == "mirror.example.com"  # SNI preserves hostname

    # 4. HTTPS_PROXY CONNECT tunnel still validates _tunnel_host (both .local hostname and DNS -> loopback)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))],
    )
    proxy_conn = installer._SafeHTTPSConnection("93.184.216.34", 8443, allow_private_mirror=False)
    proxy_conn.set_tunnel("internal.corp.local", 443)
    with pytest.raises((ValueError, RuntimeError), match="HTTPS_PROXY tunnel|local/internal"):
        proxy_conn.connect()
    proxy_conn2 = installer._SafeHTTPSConnection("93.184.216.34", 8443, allow_private_mirror=False)
    proxy_conn2.set_tunnel("rebind.example.com", 443)
    with pytest.raises((ValueError, RuntimeError), match="127\\.0\\.0\\.1|loopback|non-public"):
        proxy_conn2.connect()

    # 5. allow_private_mirror=True passes ProxyHandler({}) to build_opener to bypass corporate HTTPS_PROXY
    import urllib.request as _ur

    seen_handlers: list[tuple[Any, ...]] = []

    class _DummyOpener:
        def open(self, url: str, timeout: Any = None) -> Any:
            return _FakeHttpResponse(url, b"{}")

    monkeypatch.setattr(_ur, "build_opener", lambda *hs: seen_handlers.append(hs) or _DummyOpener())
    tok = installer._ALLOW_PRIVATE_MIRROR_CTX.set(True)
    try:
        installer._engine_http_open("https://10.0.0.5/manifest.json")
    finally:
        installer._ALLOW_PRIVATE_MIRROR_CTX.reset(tok)
    proxy_handlers = [h for h in seen_handlers[-1] if isinstance(h, _ur.ProxyHandler)]
    assert proxy_handlers and proxy_handlers[0].proxies == {}

    # 6. RFC 2544 TUN Fake-IP (198.18.0.0/15, e.g. Clash/Mihomo/sing-box):
    # allowed ONLY for DNS-resolved public hostnames (both direct TUN and HTTPS_PROXY),
    # while IP literal https://198.18.0.192/..., default _assert_allowed_ip, and ::ffff:198.18.0.192 are rejected.
    import http.client as _hc
    import ipaddress as _ipaddr

    with pytest.raises(ValueError, match="non-public|private|non-routable"):
        installer.validate_https_url("https://198.18.0.192/engine/latest_manifest.json", allow_private_mirror=False)
    with pytest.raises(ValueError, match="non-public|private|non-routable"):
        installer._assert_allowed_ip(_ipaddr.ip_address("198.18.0.192"), allow_private_mirror=False)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.192", port))],
    )
    attempted_addrs.clear()
    tun_conn = installer._SafeHTTPSConnection("releases.quantfunc.com", 443, allow_private_mirror=False)
    monkeypatch.setattr(tun_conn._context, "wrap_socket", lambda sock, server_hostname=None: (sock, server_hostname))
    tun_conn.connect()
    assert attempted_addrs == [("198.18.0.192", 443)]
    assert tun_conn.sock[1] == "releases.quantfunc.com"
    proxy_tunnels: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        _hc.HTTPConnection,
        "connect",
        lambda self_c: (proxy_tunnels.append((self_c.host, self_c._tunnel_host)), setattr(self_c, "sock", object())),
    )
    tun_px = installer._SafeHTTPSConnection("127.0.0.1", 7891, allow_private_mirror=False)
    tun_px.set_tunnel("releases.quantfunc.com", 443)
    monkeypatch.setattr(tun_px._context, "wrap_socket", lambda sock, server_hostname=None: (sock, server_hostname))
    tun_px.connect()
    assert proxy_tunnels == [("127.0.0.1", "releases.quantfunc.com")]
    assert tun_px.sock[1] == "releases.quantfunc.com"
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:198.18.0.192", port, 0, 0))
        ],
    )
    with pytest.raises(RuntimeError, match="Refusing resolved IP|non-public"):
        installer._resolve_and_validate_host_ips("releases.quantfunc.com", 443, allow_private_mirror=False)
    # Mutation: removing _TUN_FAKE_IP_V4 allowance rejects Clash Fake-IP DNS resolution for releases.quantfunc.com
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.192", port))],
    )
    with monkeypatch.context() as mp:
        mp.setattr(installer, "_TUN_FAKE_IP_V4", _ipaddr.IPv4Network("0.0.0.0/32"))
        with pytest.raises(RuntimeError, match="Refusing resolved IP|non-public"):
            installer._resolve_and_validate_host_ips("releases.quantfunc.com", 443, allow_private_mirror=False)


def test_v027_per_arch_session_validation_and_version_gate(fake_qf_lib: FakeQFLib) -> None:
    """Track D1/D2/D4/D6 U22 + M8: Global allowlists preserved; per-arch extensions & < (0,0,27) fail-closed."""
    # Global constants strictly preserved (backward-compatible)
    assert "offset" not in handle.REF_LATENTS_METHODS
    assert "uxo" not in handle.REF_LATENTS_METHODS
    assert "negative_index" not in handle.REF_LATENTS_METHODS
    assert "scale_t" not in handle.ROPE_OPTIONS_SUBKEY_ALLOWLIST

    # Per-arch acceptance on >= (0, 0, 27)
    assert handle.validate_session_options({"ref_latents_method": "offset", "guidance": 3.5}, model_arch="flux2", engine_version=(0, 0, 27))
    assert handle.validate_session_options({"ref_latents_method": "uxo"}, model_arch="flux2", engine_version=(0, 0, 27))
    assert handle.validate_session_options({"ref_latents_method": "negative_index", "additional_t_cond": 1}, model_arch="qwen_image", engine_version=(0, 0, 27))
    assert handle.validate_session_options({"rope_options": {"scale_t": 0.5, "scale_x": 1.0}}, model_arch="wan", engine_version=(0, 0, 27))
    assert handle.validate_session_options({"rope_options": {"shift_t": 0.0, "scale_x": 1.0}}, model_arch="fibo2", engine_version=(0, 0, 27))
    assert handle.validate_session_options({"release_on_last_step": True, "peer_policy": "co_resident_pair"}, engine_version=(0, 0, 27))

    # Cross-arch rejections
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options({"ref_latents_method": "negative_index"}, model_arch="flux2", engine_version=(0, 0, 27))
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options({"ref_latents_method": "offset"}, model_arch="moss_image", engine_version=(0, 0, 27))
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options({"rope_options": {"scale_t": 0.5}}, model_arch="moss_image", engine_version=(0, 0, 27))
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options({"rope_options": {"shift_t": 1.0}}, model_arch="fibo2", engine_version=(0, 0, 27))
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options({"additional_t_cond": True}, model_arch="qwen_image", engine_version=(0, 0, 27))
    with pytest.raises(errors.InvalidArgError):
        handle.validate_session_options({"peer_policy": "invalid"}, engine_version=(0, 0, 27))

    # < (0, 0, 27) engine version fail-closed with UnsupportedError
    for opts, arch in (
        ({"guidance": 2.5}, "flux2"),
        ({"ref_latents_method": "offset"}, "flux2"),
        ({"ref_latents_method": "negative_index"}, "qwen_image"),
        ({"additional_t_cond": 0}, "qwen_image"),
        ({"rope_options": {"scale_t": 1.0}}, "wan"),
        ({"release_on_last_step": True}, "krea2"),
        ({"peer_policy": "co_resident_pair"}, "krea2"),
    ):
        with pytest.raises(errors.UnsupportedError, match="0\\.0\\.27"):
            handle.validate_session_options(opts, model_arch=arch, engine_version=(0, 0, 26))

    # keep_host_backup rejected on < (0, 0, 27) engine handle BEFORE C-API create
    lib26 = FakeQFLib(engine_version=(0, 0, 26))
    loader._bind(lib26)
    with pytest.raises(errors.UnsupportedError, match="0\\.0\\.27"):
        handle.QFEngineHandle.create(
            lib26,
            "/tmp/fake.safetensors",
            create_cfg={"model_arch": "krea2", "keep_host_backup": "auto"},
        )
    assert lib26.created_configs == []


def test_v027_optional_vae_encode_capi_and_device_bf16_query(fake_qf_lib: FakeQFLib) -> None:
    """Track D7: 4 optional qf_vae_encode* bindings, QFVaeEncodeParams layout, and device_supports_native_bf16."""
    assert len(capi._OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES) == 4
    assert capi.QF_VAE_COLOR_RGB_NEG1_1 == 3
    assert capi.QF_VAE_ENC_FLAGS_KNOWN_MASK == 0x0F

    enc_params = capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(capi.QFVaeEncodeParams))
    assert enc_params.struct_size == ctypes.sizeof(capi.QFVaeEncodeParams)

    # FakeQFLib has the 4 encode symbols, lacks the 11 decode symbols -> has_native_vae_encode_api False until decode symbols exist
    loader._bind(fake_qf_lib)
    assert loader.has_native_vae_api(fake_qf_lib) is False
    assert loader.has_native_vae_encode_api(fake_qf_lib) is False

    # Add dummy decode symbols and re-bind to verify has_native_vae_encode_api turns True iff ALL 4 encode symbols exist
    for sym_name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
        setattr(fake_qf_lib, sym_name, lambda *a, **kw: 0)
    loader._bind(fake_qf_lib)
    assert loader.has_native_vae_api(fake_qf_lib) is True
    assert loader.has_native_vae_encode_api(fake_qf_lib) is True
    delattr(fake_qf_lib, "qf_vae_encode")
    assert loader.has_native_vae_encode_api(fake_qf_lib) is False

    # device_supports_native_bf16 uses qf_device_query_caps arch_code (SM89 -> True; SM75 -> False)
    assert loader.device_supports_native_bf16(0, lib=fake_qf_lib) is True

    def _sm75_caps(dev_id: int, out_ptr: Any) -> int:
        out = out_ptr._obj if hasattr(out_ptr, "_obj") else out_ptr.contents
        out.device_id = int(dev_id)
        out.arch_code = 75
        return capi.QF_OK

    fake_qf_lib.qf_device_query_caps = _sm75_caps
    assert loader.device_supports_native_bf16(0, lib=fake_qf_lib) is False


def test_native_exports_superset_and_exact_cpp_session_parity(fake_qf_lib: FakeQFLib) -> None:
    """Verify quantfunc.native exports all capi.__all__ symbols and exact per-arch C++ session parity."""
    import quantfunc.native as qf_native

    assert set(capi.__all__).issubset(set(qf_native.__all__))
    assert qf_native.QF_DTYPE_UINT8 == 9
    assert qf_native.QFVaeEncodeParams is capi.QFVaeEncodeParams
    assert qf_native.QFVaeDecodeParams is capi.QFVaeDecodeParams
    assert qf_native.QFVaeCreateParams is capi.QFVaeCreateParams
    assert qf_native.FLUX3_REF_LATENTS_METHODS == frozenset({"index", "index_timestep_zero_isolated"})
    assert "qwen_image" in qf_native.VALID_MODEL_ARCHES
    assert "qwen_image_edit" not in qf_native.VALID_MODEL_ARCHES

    # 0. Engine model_arch validation: "qwen_image" accepted, "qwen_image_edit" rejected in BOTH create & session
    assert handle.validate_create_config({"model_arch": "qwen_image"}) is not None
    with pytest.raises(errors.InvalidArgError, match="model_arch"):
        handle.validate_create_config({"model_arch": "qwen_image_edit"})
    with pytest.raises(errors.InvalidArgError, match="Unsupported model_arch"):
        handle.validate_session_options({"attention_backend": "auto"}, model_arch="qwen_image_edit", engine_version=(0, 0, 27))

    # 1. rope_options: ONLY allowed on moss_image, wan, scail2, flux2, fibo2; rejected (even {}) on all other specific archs
    for ok_arch, ok_rope in (
        ("moss_image", {"scale_x": 1.0, "scale_y": 1.0, "shift_t": 0.5}),
        ("wan", {"scale_x": 1.0, "scale_y": 1.0, "scale_t": 1.2, "shift_t": 0.25}),
        ("scail2", {"scale_x": 1.0, "scale_y": 1.0, "scale_t": 1.2, "shift_x": 120.5}),
        ("flux2", {"scale_x": 1.5, "scale_y": 0.5}),
        ("fibo2", {"scale_x": 1.0, "scale_y": 1.0, "shift_t": 0.0}),
    ):
        raw = handle.validate_session_options({"rope_options": ok_rope}, model_arch=ok_arch, engine_version=(0, 0, 31))
        assert raw is not None

    for bad_arch in (
        "qwen_image",
        "flux3",
        "ideogram46",
        "zimage",
        "minimax_h3",
        "minimax_h3_image",
        "krea2",
        "ltx25",
        "qwenimage21",
    ):
        for bad_rope in ({}, {"scale_x": 1.0}):
            with pytest.raises(errors.InvalidArgError, match="rope_options"):
                handle.validate_session_options({"rope_options": bad_rope}, model_arch=bad_arch, engine_version=(0, 0, 27))

    # scale_t only on wan; shift_t != 0 rejected on fibo2
    for no_scale_t_arch in ("moss_image", "flux2", "fibo2"):
        with pytest.raises(errors.InvalidArgError, match="scale_t"):
            handle.validate_session_options(
                {"rope_options": {"scale_t": 1.0}}, model_arch=no_scale_t_arch, engine_version=(0, 0, 27)
            )
    with pytest.raises(errors.InvalidArgError, match="shift_t"):
        handle.validate_session_options(
            {"rope_options": {"shift_t": 0.5}}, model_arch="fibo2", engine_version=(0, 0, 27)
        )

    # 2. ref_latents_method: exact per-arch sets
    exact_ref_sets = {
        "moss_image": {"index", "index_timestep_zero", "index_timestep_zero_isolated", "index_timestep_zero_text_start"},
        "qwen_image": {"index", "index_timestep_zero", "negative_index", "offset"},
        "flux2": {"index", "index_timestep_zero", "offset", "uxo"},
        "flux3": {"index", "index_timestep_zero_isolated"},
    }
    all_methods = {
        "index",
        "index_timestep_zero",
        "index_timestep_zero_isolated",
        "index_timestep_zero_text_start",
        "negative_index",
        "offset",
        "uxo",
    }
    for arch, allowed in exact_ref_sets.items():
        for m in allowed:
            assert handle.validate_session_options({"ref_latents_method": m}, model_arch=arch, engine_version=(0, 0, 27)) is not None
        for m in all_methods - allowed:
            with pytest.raises(errors.InvalidArgError, match="ref_latents_method"):
                handle.validate_session_options({"ref_latents_method": m}, model_arch=arch, engine_version=(0, 0, 27))

    for refused_arch in ("wan", "scail2", "ideogram46", "zimage", "fibo2", "minimax_h3", "minimax_h3_image", "krea2", "ltx25", "qwenimage21"):
        with pytest.raises(errors.InvalidArgError, match="ref_latents_method"):
            handle.validate_session_options({"ref_latents_method": "index"}, model_arch=refused_arch, engine_version=(0, 0, 27))

    # 3. attn_head_chunks: ONLY flux2/flux3 on >=0.0.27, strict non-neg int32
    for ok_arch in ("flux2", "flux3"):
        assert handle.validate_session_options({"attn_head_chunks": 0}, model_arch=ok_arch, engine_version=(0, 0, 27)) is not None
        assert handle.validate_session_options({"attn_head_chunks": 4}, model_arch=ok_arch, engine_version=(0, 0, 27)) is not None
        with pytest.raises(errors.UnsupportedError, match="0\\.0\\.27"):
            handle.validate_session_options({"attn_head_chunks": 4}, model_arch=ok_arch, engine_version=(0, 0, 26))
        for bad_val in (-1, True, 2.5, "4", 0x80000000):
            with pytest.raises(errors.InvalidArgError, match="attn_head_chunks"):
                handle.validate_session_options({"attn_head_chunks": bad_val}, model_arch=ok_arch, engine_version=(0, 0, 27))
    for bad_arch in ("moss_image", "qwen_image", "wan", "scail2", "ideogram46", "zimage", "fibo2", "krea2"):
        with pytest.raises(errors.InvalidArgError, match="attn_head_chunks"):
            handle.validate_session_options({"attn_head_chunks": 2}, model_arch=bad_arch, engine_version=(0, 0, 27))

    # 4. guidance (flux2 only) & additional_t_cond (qwen_image only)
    assert handle.validate_session_options({"guidance": 3.5}, model_arch="flux2", engine_version=(0, 0, 27)) is not None
    for bad_arch in ("flux3", "wan", "fibo2", "qwen_image"):
        with pytest.raises(errors.InvalidArgError, match="guidance"):
            handle.validate_session_options({"guidance": 3.5}, model_arch=bad_arch, engine_version=(0, 0, 27))
    assert handle.validate_session_options({"additional_t_cond": 1}, model_arch="qwen_image", engine_version=(0, 0, 27)) is not None
    for bad_arch in ("flux2", "flux3", "wan", "moss_image"):
        with pytest.raises(errors.InvalidArgError, match="additional_t_cond"):
            handle.validate_session_options({"additional_t_cond": 1}, model_arch=bad_arch, engine_version=(0, 0, 27))

    # 5. All remaining native C-API per-arch capability gates (positive & negative across full concrete arch set)
    concrete_arches = sorted(qf_native.VALID_MODEL_ARCHES - {"auto"})
    assert len(concrete_arches) == 20
    valid_b64_4 = "BQ=="  # 4 tokens: bits 1,0,1,0 (canonical base64, non-zero)
    per_arch_matrix: list[tuple[str, dict[str, Any], set[str]]] = [
        ("sample_sigmas", {"sample_sigmas": [1.0, 0.0]}, {"minimax_h3", "minimax_h3_image", "flux3"}),
        (
            "context_attention_biases",
            {"context_attention_biases": [{"cfg_context_key": 1, "bias": [0.0]}]},
            {"moss_image", "qwen_image"},
        ),
        (
            "text_keep_plan",
            {"text_keep_plan": {"orig_len": 4, "keep_mask_b64": valid_b64_4}},
            {"minimax_h3", "minimax_h3_image"},
        ),
        ("audio_ref_step_gating", {"audio_ref_step_gating": True}, {"minimax_h3"}),
        ("audio_cond_noise_aug", {"audio_cond_noise_aug": 0.25}, {"minimax_h3"}),
        ("audio_dims", {"audio_dims": [1, 32, 2, 10]}, {"minimax_h3", "ltx25"}),
        ("audio_frame_t_scales", {"audio_frame_t_scales": [1.0]}, {"minimax_h3", "ltx25"}),
        ("frame_t_scales", {"frame_t_scales": [1.0]}, {"minimax_h3", "ltx25", "wan", "pssr", "seedvr2", "relayvsr", "flashvsr", "kandinsky_vsr"}),
        (
            "step_ref_keep_masks",
            {"step_ref_keep_masks": [{"orig_tokens": 4, "keep_mask_b64": valid_b64_4}]},
            {"ltx25", "qwenimage21", "moss_image", "qwen_image", "flux2", "flux3", "ideogram46", "zimage", "fibo2"},
        ),
        (
            "cond_select_schedule",
            {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 0}},
            {
                "minimax_h3",
                "minimax_h3_image",
                "ltx25",
                "qwenimage21",
                "moss_image",
                "qwen_image",
                "flux2",
                "flux3",
                "ideogram46",
                "zimage",
                "fibo2",
            },
        ),
        ("av_conds", {"av_conds": []}, set(concrete_arches) - {"moss_image"}),
        ("text_vision_row_ranges", {"text_vision_row_ranges": [[0, 4]]}, set(concrete_arches) - {"moss_image"}),
        ("ref_mask_flag", {"ref_mask_flag": False}, {"scail2"}),
    ]
    for opt_key, payload, allowed_arches in per_arch_matrix:
        for arch in concrete_arches:
            if arch in allowed_arches:
                assert (
                    handle.validate_session_options(payload, model_arch=arch, engine_version=(0, 0, 31)) is not None
                ), f"Expected {opt_key} accepted on {arch}"
            else:
                with pytest.raises(errors.InvalidArgError, match=opt_key):
                    handle.validate_session_options(payload, model_arch=arch, engine_version=(0, 0, 31))
        # Permissive when model_arch is None or "auto"
        assert handle.validate_session_options(payload, model_arch=None, engine_version=(0, 0, 31)) is not None
        assert handle.validate_session_options(payload, model_arch="auto", engine_version=(0, 0, 31)) is not None


def test_fake_qf_lib_vae_encode_exact_4arg_abi(fake_qf_lib: FakeQFLib) -> None:
    """Direct ABI check: FakeQFLib.qf_vae_query_encode_output_shape (4-arg) and qf_vae_encode with real QFVaeEncodeParams."""
    vae_ptr = ctypes.c_void_p(0xBEEF)
    params = fake_qf_lib.qf_default_vae_encode_params()
    assert isinstance(params, capi.QFVaeEncodeParams)
    assert params.struct_size == ctypes.sizeof(capi.QFVaeEncodeParams)
    params.dims[0] = 1
    params.dims[1] = 3
    params.dims[2] = 5
    params.dims[3] = 64
    params.dims[4] = 80
    params.pixels_dtype = capi.QF_DTYPE_FP16
    params.out_dtype = capi.QF_DTYPE_FP32
    params.in_layout = capi.QF_VAE_LAYOUT_BCTHW
    params.color_space = capi.QF_VAE_COLOR_RGB_NEG1_1
    params.flags = capi.QF_VAE_ENC_FLAG_RETURN_MOMENTS
    params.tile_h = 32
    params.tile_w = 32
    params.tile_overlap = 8

    out_dims = (ctypes.c_int32 * 5)()
    out_bytes = ctypes.c_uint64(0)
    st = fake_qf_lib.qf_vae_query_encode_output_shape(
        vae_ptr, ctypes.byref(params), out_dims, ctypes.byref(out_bytes)
    )
    assert st == capi.QF_OK
    assert list(out_dims) == [1, 32, 2, 8, 10]
    assert out_bytes.value == 1 * 32 * 2 * 8 * 10 * 4

    st_enc = fake_qf_lib.qf_vae_encode(vae_ptr, ctypes.byref(params))
    assert st_enc == capi.QF_OK
    assert len(fake_qf_lib.vae_encode_calls) == 1
    rec = fake_qf_lib.vae_encode_calls[-1]
    assert rec["dims"] == [1, 3, 5, 64, 80]
    assert rec["pixels_dtype"] == capi.QF_DTYPE_FP16
    assert rec["out_dtype"] == capi.QF_DTYPE_FP32
    assert rec["color_space"] == capi.QF_VAE_COLOR_RGB_NEG1_1
    assert rec["flags"] == capi.QF_VAE_ENC_FLAG_RETURN_MOMENTS
    assert rec["tile_h"] == 32 and rec["tile_w"] == 32 and rec["tile_overlap"] == 8

    # Negative: bad struct_size and unknown flags rejected
    bad_params = capi.QFVaeEncodeParams(struct_size=8)
    assert (
        fake_qf_lib.qf_vae_query_encode_output_shape(
            vae_ptr, ctypes.byref(bad_params), out_dims, ctypes.byref(out_bytes)
        )
        == capi.QF_ERR_INVALID_ARG
    )
    assert fake_qf_lib.qf_vae_encode(vae_ptr, ctypes.byref(bad_params)) == capi.QF_ERR_INVALID_ARG

    bad_flag_params = fake_qf_lib.qf_default_vae_encode_params()
    bad_flag_params.dims[:] = [1, 3, 1, 16, 16]
    bad_flag_params.flags = 0x100
    assert fake_qf_lib.qf_vae_encode(vae_ptr, ctypes.byref(bad_flag_params)) == capi.QF_ERR_INVALID_ARG


# ── S01 & M-S1: Optional 4-symbol Enhance C-API ABI & Legacy Compatibility ───


def test_optional_enhance_4_symbol_abi_and_mutation_ms1(
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S01 + M-S1: Core 25-symbol freeze intact, 4 optional enhance symbols + exact 5 struct layouts."""
    from types import SimpleNamespace

    import quantfunc
    import quantfunc.native as qf_native

    # 1. Core 25-symbol table strictly frozen; enhance symbols live ONLY in optional group
    assert len(capi._CAPI_SIGNATURES) == 25
    core_names = {name for name, _, _ in capi._CAPI_SIGNATURES}
    opt_names = [name for name, _, _ in capi._OPTIONAL_ENHANCE_CAPI_SIGNATURES]
    assert opt_names == [
        "qf_enhance_plan_regions",
        "qf_enhance_crop_regions",
        "qf_enhance_stitch_regions",
        "qf_enhance_progressive_step",
    ]
    assert core_names.isdisjoint(opt_names)
    for _name, restype, argtypes in capi._OPTIONAL_ENHANCE_CAPI_SIGNATURES:
        assert restype is ctypes.c_int
        assert len(argtypes) == 1

    # 2. Exact C-API struct byte sizes & field layouts matching engine Track E2 / Design §2.1
    assert ctypes.sizeof(capi.QFRegionDet) == 68
    assert ctypes.sizeof(capi.QFEnhancePlanRegionsParams) == 160
    assert ctypes.sizeof(capi.QFEnhanceCropRegionsParams) == 104
    assert ctypes.sizeof(capi.QFEnhanceStitchRegionsParams) == 144
    assert ctypes.sizeof(capi.QFEnhanceProgressiveStepParams) == 144

    assert [f[0] for f in capi.QFRegionDet._fields_] == [
        "x0", "y0", "x1", "y1", "confidence", "frame_index", "has_kpts", "kpts",
    ]
    plan_fields = [f[0] for f in capi.QFEnhancePlanRegionsParams._fields_]
    assert plan_fields[-1] == "out_num_tracks"
    for cap_field in (
        "out_crop_boxes_capacity",
        "out_region_rects_capacity",
        "out_frame_weights_capacity",
        "out_roll_angles_capacity",
        "out_track_areas_capacity",
    ):
        assert cap_field in plan_fields
    prog_fields = [f[0] for f in capi.QFEnhanceProgressiveStepParams._fields_]
    assert "audio_scale" in prog_fields

    # Superset & top-level lazy exports
    assert set(capi.__all__).issubset(set(qf_native.__all__))
    assert quantfunc.has_native_enhance_api is loader.has_native_enhance_api
    assert qf_native.bind_optional_enhance is loader.bind_optional_enhance

    # 3. Legacy 53-symbol library (no qf_enhance_* symbols) loads cleanly with has_native_enhance_api()==False
    legacy_lib = SimpleNamespace()
    for name, _, _ in capi._CAPI_SIGNATURES:
        setattr(legacy_lib, name, getattr(fake_qf_lib, name))
    bound_legacy = loader._bind(legacy_lib)
    assert bound_legacy is legacy_lib
    assert loader.has_native_enhance_api(legacy_lib) is False
    assert getattr(legacy_lib, "_qf_has_enhance_api", None) is False
    assert loader.bind_optional_enhance(legacy_lib) is False

    # 4. Full 57-symbol library (all 4 enhance symbols present) binds all 4 & reports True
    def _make_stub():
        class _Fn:
            restype = None
            argtypes = None

            def __call__(self, *_a: Any, **_kw: Any) -> int:
                return capi.QF_OK

        return _Fn()

    full_lib = SimpleNamespace()
    for name, _, _ in capi._CAPI_SIGNATURES:
        setattr(full_lib, name, getattr(fake_qf_lib, name))
    for name in opt_names:
        setattr(full_lib, name, _make_stub())
    loader._bind(full_lib)
    assert loader.has_native_enhance_api(full_lib) is True
    assert getattr(full_lib, "_qf_has_enhance_api", None) is True
    for name, restype, argtypes in capi._OPTIONAL_ENHANCE_CAPI_SIGNATURES:
        fn = getattr(full_lib, name)
        assert fn.restype == restype
        assert fn.argtypes == argtypes

    # 5. Missing ANY 1 of the 4 symbols -> loads cleanly, binds none atomically, reports False
    for drop_name in opt_names:
        partial_lib = SimpleNamespace()
        for name, _, _ in capi._CAPI_SIGNATURES:
            setattr(partial_lib, name, getattr(fake_qf_lib, name))
        for name in opt_names:
            if name != drop_name:
                setattr(partial_lib, name, _make_stub())
        loader._bind(partial_lib)
        assert loader.has_native_enhance_api(partial_lib) is False
        assert getattr(partial_lib, "_qf_has_enhance_api", None) is False
        for name in opt_names:
            if name != drop_name:
                assert getattr(partial_lib, name).argtypes is None

    # 6. Mutation arm M-S1: adding qf_enhance_plan_regions into core _CAPI_SIGNATURES MUST break
    #    both the 25-symbol freeze and legacy 53-symbol _bind compatibility!
    mutated_core = capi._CAPI_SIGNATURES + (capi._OPTIONAL_ENHANCE_CAPI_SIGNATURES[0],)
    with monkeypatch.context() as mp:
        mp.setattr(loader, "_CAPI_SIGNATURES", mutated_core)
        with pytest.raises(RuntimeError, match="qf_enhance_plan_regions"):
            loader._bind(legacy_lib)


def test_v028_abi17_symbols_safe_fallback_and_refine_validation(fake_qf_lib: FakeQFLib) -> None:
    """Verify ABI v17 (#58..#85) optional groups degrade cleanly on <0.0.28 and validate v0.0.28 session/create contracts."""
    from types import SimpleNamespace

    from quantfunc.core.config import (
        DEFAULT_REFINE_ALGO,
        VALID_REFINE_ALGOS,
        ParallelConfig,
        validate_refine_options,
    )

    assert capi.QF_ABI_VERSION == 17
    assert capi.QF_SDK_EXPECTED_ENGINE_VERSION == "0.0.31"

    # Optional v0.0.28 C-API groups must degrade cleanly to False on a 57-symbol engine
    legacy_57 = SimpleNamespace()
    for name, _, _ in capi._CAPI_SIGNATURES:
        setattr(legacy_57, name, getattr(fake_qf_lib, name))
    loader._bind(legacy_57)
    assert loader.has_native_audio_vae_ex_api(legacy_57) is False
    assert loader.has_native_upscaler_api(legacy_57) is False
    assert loader.has_native_openh3_regen_vsr_post_api(legacy_57) is False
    assert loader.has_native_vsr_api(legacy_57) is False
    assert loader.has_native_flow_lock_api(legacy_57) is False
    assert loader.has_native_hardware_ids_api(legacy_57) is False
    assert loader.has_native_license_tier_api(legacy_57) is False

    with pytest.raises(errors.UnsupportedError, match="0.0.28"):
        handle.query_hardware_ids(legacy_57)
    with pytest.raises(errors.UnsupportedError, match="0.0.28"):
        handle.get_license_tier_info(legacy_57)

    # Full ABI 17 signature binding when optional #58..#85 symbols exist
    def _mk_fn():
        class _F:
            restype = None
            argtypes = None

            def __call__(self, *_a: Any, **_kw: Any) -> int:
                return capi.QF_OK

        return _F()

    lib17 = SimpleNamespace()
    for name, _, _ in capi._CAPI_SIGNATURES:
        setattr(lib17, name, getattr(fake_qf_lib, name))
    for grp in (
        capi._OPTIONAL_AUDIO_VAE_CAPI_SIGNATURES,
        capi._OPTIONAL_AUDIO_VAE_EX_CAPI_SIGNATURES,
        capi._OPTIONAL_UPSCALER_CAPI_SIGNATURES,
        capi._OPTIONAL_OPENH3_REGEN_VSR_POST_CAPI_SIGNATURES,
        capi._OPTIONAL_VSR_CAPI_SIGNATURES,
        capi._OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES,
        capi._OPTIONAL_COMMERCIAL_TRUST_CAPI_SIGNATURES,
        capi._OPTIONAL_CLIP_CAPI_SIGNATURES,
    ):
        for name, _, _ in grp:
            setattr(lib17, name, _mk_fn())
    loader._bind(lib17)
    assert loader.has_native_audio_vae_ex_api(lib17) is True
    assert loader.has_native_upscaler_api(lib17) is True
    assert loader.has_native_openh3_regen_vsr_post_api(lib17) is True
    assert loader.has_native_vsr_api(lib17) is True
    assert loader.has_native_flow_lock_api(lib17) is True
    assert loader.has_native_hardware_ids_api(lib17) is True
    assert loader.has_native_license_tier_api(lib17) is True
    assert loader.has_native_clip_api(lib17) is True

    # Fail-closed validation of step-level refine options & ParallelConfig create gate
    assert DEFAULT_REFINE_ALGO == "int8convrot"
    assert VALID_REFINE_ALGOS == frozenset({"int8convrot"})
    assert handle.DEFAULT_REFINE_ALGO == "int8convrot"
    assert handle.VALID_REFINE_ALGOS == frozenset({"int8convrot"})
    assert validate_refine_options(refine_step_pct=25.0, refine_step_anchor="first") == {
        "refine_step_pct": 25.0,
        "refine_step_anchor": "first",
    }
    for bad_pct in (-1.0, 100.5, True, float("nan"), "25"):
        with pytest.raises((ValueError, TypeError)):
            validate_refine_options(refine_step_pct=bad_pct)
    for forbidden_algo in ("int8convrot", "2xq4", "invalid_algo"):
        with pytest.raises(TypeError, match="refine_algo"):
            validate_refine_options(refine_algo=forbidden_algo)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="refine_step_anchor"):
        validate_refine_options(refine_step_anchor="middle")

    with pytest.raises(errors.UnsupportedError, match="0.0.28"):
        handle.validate_session_options({"refine_step_pct": 25.0}, engine_version=(0, 0, 27))
    with pytest.raises(errors.InvalidArgError, match="refine_algo"):
        handle.validate_session_options({"refine_step_pct": 25.0, "refine_algo": "2xq4"}, engine_version=(0, 0, 28))
    assert (
        handle.validate_session_options(
            {"refine_step_pct": 25.0, "refine_algo": "int8convrot"},
            engine_version=(0, 0, 28),
        )
        is not None
    )
    # Track A / v0.0.30..v0.0.31 frozen ABI: allowlist expanded to 50 keys; "ends" anchor gated on >= 0.0.30
    assert len(handle.SESSION_OPTIONS_ALLOWLIST) == 50
    assert "ends" in handle.VALID_REFINE_STEP_ANCHORS
    assert validate_refine_options(refine_step_pct=25.0, refine_step_anchor="ends") == {
        "refine_step_pct": 25.0,
        "refine_step_anchor": "ends",
    }
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.30"):
        handle.validate_session_options(
            {"refine_step_pct": 25.0, "refine_step_anchor": "ends"},
            engine_version=(0, 0, 29),
        )
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.30"):
        handle.validate_session_options(
            {"refine_step_pct": 25.0, "refine_step_anchor": "ends"},
            engine_version=(0, 0, 27),
        )
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.30"):
        handle.validate_session_options(
            {"refine_step_anchor": "ends"},
            engine_version=(0, 0, 27),
        )
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.30"):
        handle.validate_session_options(
            {"refine_step_pct": 25.0, "refine_step_anchor": "ends"},
            _lib=FakeQFLib(engine_version=(0, 0, 27)),
        )
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.30"):
        handle.validate_session_options(
            {"refine_step_anchor": "ends"},
            _lib=FakeQFLib(engine_version=(0, 0, 29)),
        )
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.30"):
        handle.validate_session_options(
            {"refine_step_pct": 25.0, "refine_step_anchor": "ends"},
            _lib=SimpleNamespace(),
        )
    assert (
        handle.validate_session_options(
            {"refine_step_pct": 25.0, "refine_step_anchor": "ends"},
            engine_version=(0, 0, 30),
        )
        is not None
    )
    assert (
        handle.validate_session_options(
            {"refine_step_anchor": "ends"},
            _lib=FakeQFLib(engine_version=(0, 0, 30)),
        )
        is not None
    )
    with pytest.raises(errors.InvalidArgError, match="refine_step_anchor"):
        handle.validate_session_options(
            {"refine_step_anchor": "both"},
            engine_version=(0, 0, 30),
        )

    parallel_cfg = {"parallel": ParallelConfig(devices=(0, 1)).to_wire_dict()}
    assert handle.validate_create_config(parallel_cfg) is not None
    with pytest.raises(errors.UnsupportedError, match="0.0.28"):
        handle.QFEngineHandle.create(
            FakeQFLib(engine_version=(0, 0, 27)),
            weights_path="dummy.safetensors",
            device_id=0,
            create_cfg=parallel_cfg,
        )
    ok_h = handle.QFEngineHandle.create(
        fake_qf_lib,
        weights_path="dummy.safetensors",
        device_id=0,
        create_cfg=parallel_cfg,
    )
    ok_h.destroy()

    # RankPinnedEngineHandle isolates step_count & session pointer without destroying parent xfm
    parent_h = handle.QFEngineHandle(fake_qf_lib, 0x1234)
    view_h = parent_h.fork_rank_view(rank=1, device_id=1)
    assert view_h.xfm == parent_h.xfm and view_h.device_id == 1
    view_h.current_session = 0x9999
    view_h.step_count = 3
    assert parent_h.current_session is None and parent_h.step_count == 0
    view_h.destroy()
    assert parent_h.xfm == 0x1234
    parent_h.xfm = None


def test_engine_http_open_sets_custom_user_agent_for_cloudflare_r2(monkeypatch):
    """_engine_http_open must send QuantFunc-SDK/* User-Agent (never bare Python-urllib) for Cloudflare R2."""
    captured: dict[str, object] = {}

    class _FakeResp:
        def __init__(self, url: str) -> None:
            self._url = url

        def geturl(self) -> str:
            return self._url

        def close(self) -> None:
            pass

    class _FakeOpener:
        def __init__(self) -> None:
            self.addheaders: list[tuple[str, str]] = []

        def open(self, req_obj, timeout=None):
            captured["addheaders"] = list(self.addheaders)
            captured["req_type"] = type(req_obj).__name__
            if isinstance(req_obj, str):
                captured["url"] = req_obj
                return _FakeResp(req_obj)
            captured["ua"] = req_obj.get_header("User-agent")
            captured["range"] = req_obj.get_header("Range")
            return _FakeResp(req_obj.full_url)

    monkeypatch.setattr(installer.urllib.request, "build_opener", lambda *h: _FakeOpener())
    expected_ua = f"QuantFunc-SDK/{installer.QF_SDK_EXPECTED_ENGINE_VERSION}"
    assert installer._ENGINE_HTTP_USER_AGENT == expected_ua == "QuantFunc-SDK/0.0.31"
    resp = installer._engine_http_open(
        "https://releases.quantfunc.com/engine/latest_manifest.json",
        headers={"Range": "bytes=0-15"},
    )
    resp.close()
    assert captured["range"] == "bytes=0-15"
    assert any(
        k.lower() == "user-agent" and v == expected_ua and "python-urllib" not in v.lower()
        for k, v in captured["addheaders"]  # type: ignore[union-attr]
    )

    captured.clear()
    resp_plain = installer._engine_http_open("https://releases.quantfunc.com/engine/latest_manifest.json")
    resp_plain.close()
    assert captured["req_type"] == "str"
    assert any(
        k.lower() == "user-agent" and v == expected_ua
        for k, v in captured["addheaders"]  # type: ignore[union-attr]
    )

    captured.clear()
    resp2 = installer._engine_http_open(
        "https://releases.quantfunc.com/engine/latest_manifest.json",
        headers={"User-Agent": "Explicit-Caller/2.0"},
    )
    resp2.close()
    assert captured["ua"] == "Explicit-Caller/2.0"



