"""Tests for R2 engine_manifest.json, Ed25519 signed envelopes, Range 206 resume, CLI, skills, and mutations."""

from __future__ import annotations

import ast
import base64
import copy
import hashlib
import http.client
import json
import re
import sys
import types
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from quantfunc import cli as qf_cli
from quantfunc.native import installer as qf_inst
from quantfunc.native.errors import EngineNotInstallable
from _manifest_fixture import (
    MANIFEST_PATH,
    REPO_ROOT,
    RFC8032_VECTORS as _RFC8032_VECTORS,
    ed25519_group_ops as _test_ed25519_group_ops,
    ed25519_pubkey_from_seed as _test_ed25519_pubkey_from_seed,
    ed25519_sign as _test_ed25519_sign,
    load_bundled_manifest_version,
    make_signed_envelope as _make_signed_envelope,
)

VALID_TAG_ASSET_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
BUNDLED_VERSION = load_bundled_manifest_version()


def _make_populated_r2_manifest(
    *,
    engine_version: str = "0.0.29",
    min_sdk_version: str = "0.1.9",
    status: str = "RELEASED",
    r2_base: str = "https://releases.quantfunc.com/engine",
    cn_base: str | None = None,
    host_bytes: bytes = b"\x7fELF-quantfunc-host-v029",
    kern_bytes: bytes = b"\x7fELF-quantfunc-kern-v029",
) -> dict[str, Any]:
    doc = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    doc["engine_version"] = engine_version
    doc["min_sdk_version"] = min_sdk_version
    doc["release_tag"] = f"engine-{engine_version}"
    doc["release_notes_url"] = f"{r2_base}/{engine_version}/RELEASE_NOTES.md"
    doc["status"] = status
    doc["sources"] = {
        "r2_base": r2_base,
        "cn_base": cn_base,
        "mirror_order": {"global": ["r2"], "cn": ["cn", "r2"]},
    }
    h_sha = hashlib.sha256(host_bytes).hexdigest()
    k_sha = hashlib.sha256(kern_bytes).hexdigest()
    for plat_name, plat_doc in doc["platforms"].items():
        os_dir = "linux" if plat_name == "linux" else "windows"
        for _maj, maj_doc in plat_doc["cuda_majors"].items():
            h_fn = maj_doc["host"]["filename"]
            maj_doc["host"]["rel_path"] = f"{engine_version}/{os_dir}/{h_fn}"
            maj_doc["host"]["sha256"] = h_sha
            maj_doc["host"]["size_bytes"] = len(host_bytes)
            for sm_name, k_entry in maj_doc["kernels"].items():
                k_fn = k_entry["filename"]
                k_entry["rel_path"] = f"{engine_version}/{os_dir}/{sm_name}/{k_fn}"
                k_entry["sha256"] = k_sha
                k_entry["size_bytes"] = len(kern_bytes)
    return doc


class _ScriptedResponse:
    """Controllable mock HTTP response supporting status, headers, chunked reads, and mid-stream failures."""

    def __init__(
        self,
        url: str,
        chunks: list[bytes | BaseException],
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._url = url
        self._chunks = list(chunks)
        self.status = status
        self.headers = dict(headers or {})

    def geturl(self) -> str:
        return self._url

    def read(self, _n: int = -1) -> bytes:
        if not self._chunks:
            return b""
        nxt = self._chunks.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def close(self) -> None:
        pass

    def __enter__(self) -> _ScriptedResponse:
        return self

    def __exit__(self, *_a: Any) -> None:
        self.close()


# ── #20: Manifest Schema v2 R2 Parity & Migration Tests ──────────────────────


def test_sdk_engine_manifest_schema_and_sibling_parity() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing manifest at {MANIFEST_PATH}"
    raw = MANIFEST_PATH.read_text(encoding="utf-8")
    low = raw.lower()
    assert ("api." + "github.com") not in low
    assert "modelscope.cn" not in low
    assert "r2.dev" not in low
    assert "comfyui-quantfunc" not in low
    assert ("w" + "4a4") not in low

    doc = json.loads(raw)
    assert doc["schema"] == 2
    assert doc["engine_version"] == BUNDLED_VERSION
    assert doc["status"] == "RELEASED"
    assert doc["min_comfy_version"] == "0.0.22"
    assert doc["min_sdk_version"] == "0.1.9"
    assert doc["release_notes_url"] == f"https://releases.quantfunc.com/engine/{BUNDLED_VERSION}/RELEASE_NOTES.md"
    assert doc["sources"] == {
        "r2_base": "https://releases.quantfunc.com/engine",
        "cn_base": None,
        "mirror_order": {"global": ["r2"], "cn": ["cn", "r2"]},
    }
    assert VALID_TAG_ASSET_RE.fullmatch(doc["release_tag"])
    wauth = doc["windows_authenticode"]
    assert isinstance(wauth["required"], bool) and wauth["required"] is False
    assert wauth["subject_org"] == "MYNDEER LLC"
    assert isinstance(wauth["require_chain"], bool)
    assert isinstance(wauth["require_timestamp"], bool)
    assert doc["consumer_sms"] == [75, 86, 89, 120]

    asset_count = 0
    for plat in ("linux", "win32"):
        expected_os_seg = "linux" if plat == "linux" else "windows"
        majors = doc["platforms"][plat]["cuda_majors"]
        assert {"12", "13"}.issubset(majors)
        for major, entry in majors.items():
            host_e = entry["host"]
            assert VALID_TAG_ASSET_RE.fullmatch(host_e["asset_name"])
            assert host_e["rel_path"].startswith(f"{BUNDLED_VERSION}/{expected_os_seg}/")
            assert isinstance(host_e["sha256"], str) and SHA256_HEX_RE.fullmatch(host_e["sha256"])
            assert type(host_e["size_bytes"]) is int and host_e["size_bytes"] > 0
            asset_count += 1
            assert set(entry["kernels"]) == {"sm75", "sm86", "sm89", "sm120a"}
            for sm_name, k_entry in entry["kernels"].items():
                assert VALID_TAG_ASSET_RE.fullmatch(k_entry["asset_name"]), (plat, major, sm_name)
                assert k_entry["rel_path"].startswith(f"{BUNDLED_VERSION}/{expected_os_seg}/{sm_name}/")
                assert isinstance(k_entry["sha256"], str) and SHA256_HEX_RE.fullmatch(k_entry["sha256"])
                assert type(k_entry["size_bytes"]) is int and k_entry["size_bytes"] > 0
                asset_count += 1
    assert asset_count == 20

    for sibling_dir in ("comfyui-quantfunc-v031", "comfyui-quantfunc-v030"):
        sibling_manifest = REPO_ROOT.parent / sibling_dir / "configs" / "engine_manifest.json"
        if sibling_manifest.is_file():
            sibling_raw = sibling_manifest.read_text(encoding="utf-8")
            if json.loads(sibling_raw).get("engine_version") == BUNDLED_VERSION:
                assert raw == sibling_raw
                break


def test_mirror_ordering_regex_guards_and_tamper_refusal(tmp_path: Path) -> None:
    doc = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    asset = doc["platforms"]["win32"]["cuda_majors"]["13"]["host"]

    loaded = qf_inst.load_engine_manifest(MANIFEST_PATH)
    assert loaded["release_tag"] == doc["release_tag"]

    # With cn_base=None, both global and cn mirrors cleanly route to R2
    global_urls = qf_inst.build_manifest_direct_urls(doc, asset, mirror="global")
    cn_urls = qf_inst.build_manifest_direct_urls(doc, asset, mirror="cn")
    assert global_urls == [("r2", f"https://releases.quantfunc.com/engine/{BUNDLED_VERSION}/windows/quantfunc.dll")]
    assert cn_urls == [("r2", f"https://releases.quantfunc.com/engine/{BUNDLED_VERSION}/windows/quantfunc.dll")]
    assert all(url.startswith("https://") and ("api." + "github.com") not in url.lower() for _, url in global_urls)

    # With cn_base populated, global -> [r2], cn -> [cn, r2], source="cn" -> [cn]
    cn_doc = copy.deepcopy(doc)
    cn_doc["sources"]["cn_base"] = "https://cn.releases.quantfunc.com/engine"
    assert [src for src, _ in qf_inst.build_manifest_direct_urls(cn_doc, asset, mirror="global")] == ["r2"]
    assert [src for src, _ in qf_inst.build_manifest_direct_urls(cn_doc, asset, mirror="cn")] == ["cn", "r2"]
    assert [src for src, _ in qf_inst.build_manifest_direct_urls(cn_doc, asset, mirror="global", source="cn")] == ["cn"]

    # Negative tag / asset / r2.dev allowlist rejections via real installer helpers
    bad_tag_doc = copy.deepcopy(doc)
    bad_tag_doc["release_tag"] = "v0.0.28?foo=bar"
    with pytest.raises(ValueError):
        qf_inst.build_manifest_direct_urls(bad_tag_doc, asset)

    bad_asset = dict(asset, asset_name="subdir/quantfunc.dll")
    with pytest.raises(ValueError):
        qf_inst.build_manifest_direct_urls(doc, bad_asset)

    bad_r2_dev = copy.deepcopy(doc)
    bad_r2_dev["sources"]["r2_base"] = "https://pub-deadbeef.r2.dev/engine"
    with pytest.raises(ValueError, match="r2\\.dev"):
        qf_inst.build_manifest_direct_urls(bad_r2_dev, asset)

    # Tamper & missing digest refusal (no silent pass or fallback)
    sample = tmp_path / "quantfunc.dll"
    payload = b"MZ-test-binary"
    sample.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert SHA256_HEX_RE.fullmatch(expected)

    tampered = tmp_path / "quantfunc_tampered.dll"
    tampered.write_bytes(payload[:-1] + b"Z")
    assert hashlib.sha256(tampered.read_bytes()).hexdigest() != expected
    assert isinstance(asset["sha256"], str) and SHA256_HEX_RE.fullmatch(asset["sha256"])
    assert type(asset["size_bytes"]) is int and asset["size_bytes"] > 0

    # SDK installer source resolution honors explicit private mirror & non-null R2 sources
    assert qf_inst._ENGINE_SOURCES == {"r2": "https://releases.quantfunc.com/engine"}
    assert all(isinstance(v, str) and v.startswith("https://") for v in qf_inst._ENGINE_SOURCES.values())
    sources = qf_inst._resolve_engine_sources(source="auto")
    assert sources == [("r2", "https://releases.quantfunc.com/engine", False)]
    priv = qf_inst._resolve_engine_sources(
        base_url="https://10.0.0.5:8443/qf",
        allow_private_mirror=True,
    )
    assert priv == [("custom", "https://10.0.0.5:8443/qf", True)]


def test_installer_zero_powershell_and_valid_ast() -> None:
    from tests._source_map import resolve_logical_paths

    paths = resolve_logical_paths(REPO_ROOT, "quantfunc/native/installer.py")
    assert len(paths) >= 5, f"Expected installer facade + _installer/* submodules, got {paths}"
    for inst_path in paths:
        src = inst_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(inst_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"Forbidden subprocess import in {inst_path}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", f"Forbidden subprocess import in {inst_path}"
        assert "powershell" not in src.lower(), f"Forbidden powershell token in {inst_path}"


def test_windows_winverifytrust_ctypes_mock_and_mirror_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pure-ctypes WinVerifyTrust Authenticode publisher+timestamp checks (zero fallback) & R2 mirror routing."""
    import ctypes
    from types import SimpleNamespace

    # Mirror routing: symmetric _normalize_mirror honoring QF_ENGINE_MIRROR + non-null R2 bootstrap
    monkeypatch.delenv("QF_ENGINE_MIRROR", raising=False)
    assert qf_inst._normalize_mirror(None) == "global"
    assert qf_inst._normalize_mirror("auto") == "global"
    monkeypatch.setenv("QF_ENGINE_MIRROR", "cn")
    assert qf_inst._normalize_mirror(None) == "cn"
    assert qf_inst._normalize_mirror("auto") == "cn"
    assert qf_inst._normalize_mirror("global") == "global"
    monkeypatch.delenv("QF_ENGINE_MIRROR", raising=False)

    cn_sources = qf_inst._resolve_engine_sources(source="auto", mirror="cn")
    global_sources = qf_inst._resolve_engine_sources(source="auto", mirror="global")
    assert [n for n, _u, _p in cn_sources] == ["r2"]
    assert [n for n, _u, _p in global_sources] == ["r2"]

    dll_path = tmp_path / "quantfunc.dll"
    dll_path.write_bytes(b"MZ" + b"\x00" * 64)
    monkeypatch.setattr(qf_inst, "_is_pe", lambda _p: True)

    fake_state: dict[str, Any] = {"wvt_rc": 0, "org_name": "MYNDEER LLC", "timestamp": True}

    def _fake_wvt(_hwnd: Any, _pg_action: Any, _p_data: Any) -> int:
        return int(fake_state["wvt_rc"])

    def _fake_crypt_query(_obj: Any, _path: Any, _ct: Any, _ft: Any, _flags: Any, _enc: Any, _content: Any, _fmt: Any, ph_store: Any, ph_msg: Any, _ctx: Any) -> int:
        if ph_store is not None:
            ph_store._obj.value = 0x1111
        if ph_msg is not None:
            ph_msg._obj.value = 0x2222
        return 1

    def _fake_msg_get_param(_msg: Any, param_type: Any, _idx: Any, pv_data: Any, pcb_data: Any) -> int:
        if param_type == qf_inst._CMSG_SIGNER_INFO_PARAM:
            sz = ctypes.sizeof(qf_inst._CMSG_SIGNER_INFO)
            if pv_data is None:
                pcb_data._obj.value = sz
                return 1
            si = ctypes.cast(pv_data, ctypes.POINTER(qf_inst._CMSG_SIGNER_INFO)).contents
            if fake_state["timestamp"]:
                attr = qf_inst._CRYPT_ATTRIBUTE(pszObjId=qf_inst._TIMESTAMP_OIDS[0], cValue=1, rgValue=None)
                arr = (qf_inst._CRYPT_ATTRIBUTE * 1)(attr)
                fake_state["_arr"] = arr
                si.UnauthAttrs.cAttr = 1
                si.UnauthAttrs.rgAttr = ctypes.cast(arr, ctypes.POINTER(qf_inst._CRYPT_ATTRIBUTE))
            else:
                si.UnauthAttrs.cAttr = 0
                si.UnauthAttrs.rgAttr = None
            return 1
        return 0

    def _fake_find_cert(_store: Any, _enc: Any, _flags: Any, _type: Any, _signer_ptr: Any, _prev: Any) -> int:
        return 0x3333

    def _fake_get_name(_cert: Any, _type: Any, _flags: Any, _pv_type: Any, buf: Any, _cch: Any) -> int:
        org_txt = str(fake_state["org_name"])
        if buf is None:
            return len(org_txt) + 1
        buf.value = org_txt
        return len(org_txt) + 1

    fake_wintrust = SimpleNamespace(WinVerifyTrust=_fake_wvt)
    fake_crypt32 = SimpleNamespace(
        CryptQueryObject=_fake_crypt_query,
        CryptMsgGetParam=_fake_msg_get_param,
        CertFindCertificateInStore=_fake_find_cert,
        CertGetNameStringW=_fake_get_name,
        CertFreeCertificateContext=lambda _c: 1,
        CertCloseStore=lambda _s, _f: 1,
        CryptMsgClose=lambda _m: 1,
    )
    fake_windll = SimpleNamespace(wintrust=fake_wintrust, crypt32=fake_crypt32)
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)

    # 0. Non-Windows host returns explicit (None, 'UNVERIFIED: ...')
    ok_nonwin, msg_nonwin = qf_inst.verify_windows_authenticode(dll_path, is_windows=False)
    assert ok_nonwin is None and "UNVERIFIED:" in msg_nonwin

    # 1. Valid MYNDEER LLC Authenticode with timestamp passes
    ok_valid, msg_valid = qf_inst.verify_windows_authenticode(dll_path, is_windows=True)
    assert ok_valid is True and "MYNDEER LLC" in msg_valid

    # 2. Tampered / non-zero WinVerifyTrust status fails closed
    fake_state["wvt_rc"] = 0x800B0100
    ok_tampered, msg_tampered = qf_inst.verify_windows_authenticode(dll_path, windll=fake_windll, is_windows=True)
    assert ok_tampered is False and "WinVerifyTrust" in msg_tampered

    # 3. Wrong publisher fails closed
    fake_state["wvt_rc"] = 0
    fake_state["org_name"] = "UNTRUSTED VENDOR"
    ok_org, msg_org = qf_inst.verify_windows_authenticode(dll_path, windll=fake_windll, is_windows=True)
    assert ok_org is False and "MYNDEER LLC" in msg_org

    # 4. Missing timestamp fails closed
    fake_state["org_name"] = "MYNDEER LLC"
    fake_state["timestamp"] = False
    ok_ts, msg_ts = qf_inst.verify_windows_authenticode(dll_path, windll=fake_windll, is_windows=True)
    assert ok_ts is False and "timestamp" in msg_ts

    # 5. Verify .restype / .argtypes configuration preserves full 64-bit high pointer
    assert getattr(fake_crypt32.CertFindCertificateInStore, "restype", None) is ctypes.c_void_p
    assert getattr(fake_crypt32.CertGetNameStringW, "argtypes", None) is not None
    assert fake_crypt32.CertGetNameStringW.argtypes[0] is ctypes.c_void_p
    assert fake_crypt32.CertGetNameStringW.argtypes[4] is ctypes.c_void_p
    assert getattr(fake_crypt32.CertFreeCertificateContext, "argtypes", None) == [ctypes.c_void_p]

    high64_ptr = 0x00007FF812345678
    seen_cert_ptrs: list[int] = []

    @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p)
    def _c_find_cert(_s: Any, _e: Any, _f: Any, _t: Any, _si: Any, _p: Any) -> int:
        return high64_ptr

    @ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
    def _c_get_name(cert_ptr: int, _t: Any, _f: Any, _pv: Any, buf_ptr: int | None, _cch: Any) -> int:
        seen_cert_ptrs.append(int(cert_ptr))
        txt = "MYNDEER LLC"
        if not buf_ptr:
            return len(txt) + 1
        src_buf = ctypes.create_unicode_buffer(txt)
        ctypes.memmove(buf_ptr, ctypes.addressof(src_buf), (len(txt) + 1) * ctypes.sizeof(ctypes.c_wchar))
        return len(txt) + 1

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    def _c_free_cert(cert_ptr: int) -> int:
        seen_cert_ptrs.append(int(cert_ptr))
        return 1

    fake_state["timestamp"] = True
    c_windll = SimpleNamespace(
        wintrust=SimpleNamespace(WinVerifyTrust=_fake_wvt),
        crypt32=SimpleNamespace(
            CryptQueryObject=_fake_crypt_query,
            CryptMsgGetParam=_fake_msg_get_param,
            CertFindCertificateInStore=_c_find_cert,
            CertGetNameStringW=_c_get_name,
            CertFreeCertificateContext=_c_free_cert,
            CertCloseStore=lambda _s, _f: 1,
            CryptMsgClose=lambda _m: 1,
        ),
    )
    ok_64, msg_64 = qf_inst.verify_windows_authenticode(dll_path, windll=c_windll, is_windows=True)
    assert ok_64 is True and "MYNDEER LLC" in msg_64
    assert seen_cert_ptrs == [high64_ptr, high64_ptr, high64_ptr]


def test_manifest_driven_install_check_and_pending_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify installer consumes finalized static manifest digests with tamper refusal, and falls back explicitly when pending."""
    raw_doc = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert raw_doc["status"] == "RELEASED"
    bundled_rel = qf_inst.resolve_manifest_release(raw_doc, plat_key="linux", major=12, sm=89, mirror="cn")
    assert bundled_rel is not None and bundled_rel["version"] == BUNDLED_VERSION
    assert SHA256_HEX_RE.fullmatch(bundled_rel["host"]["sha256"])
    assert bundled_rel["host"]["urls"][0][1].startswith("https://releases.quantfunc.com/engine/")

    # Synthetic PENDING_STAGE1_RELEASE copy with null digests must return None from resolve_manifest_release
    pending_doc = copy.deepcopy(raw_doc)
    pending_doc["status"] = "PENDING_STAGE1_RELEASE"
    for plat_doc in pending_doc["platforms"].values():
        for maj_doc in plat_doc["cuda_majors"].values():
            maj_doc["host"]["sha256"] = None
            maj_doc["host"]["size_bytes"] = None
            for k_entry in maj_doc["kernels"].values():
                k_entry["sha256"] = None
                k_entry["size_bytes"] = None
    pending_manifest = tmp_path / "pending_manifest.json"
    pending_manifest.write_text(json.dumps(pending_doc), encoding="utf-8")
    assert qf_inst.resolve_manifest_release(pending_doc, plat_key="linux", major=12, sm=89, mirror="cn") is None

    host_bytes = b"\x7fELF-quantfunc-host-028"
    kern_bytes = b"\x7fELF-quantfunc-kern-sm89-028"
    host_sha = hashlib.sha256(host_bytes).hexdigest()
    kern_sha = hashlib.sha256(kern_bytes).hexdigest()

    live_doc = copy.deepcopy(raw_doc)
    live_doc["status"] = "ACTIVE"
    cu12 = live_doc["platforms"]["linux"]["cuda_majors"]["12"]
    cu12["host"]["sha256"] = host_sha
    cu12["host"]["size_bytes"] = len(host_bytes)
    cu12["kernels"]["sm89"]["sha256"] = kern_sha
    cu12["kernels"]["sm89"]["size_bytes"] = len(kern_bytes)
    live_manifest = tmp_path / "live_manifest.json"
    live_manifest.write_text(json.dumps(live_doc), encoding="utf-8")

    rel = qf_inst.resolve_manifest_release(live_doc, plat_key="linux", major=12, sm=89, mirror="cn")
    assert rel is not None and rel["host"]["urls"][0][0] == "r2"
    assert rel["host"]["urls"][0][1].startswith("https://releases.quantfunc.com/engine/")

    cn_live_doc = copy.deepcopy(live_doc)
    cn_live_doc["sources"]["cn_base"] = "https://cn.releases.quantfunc.com/engine"
    rel_cn = qf_inst.resolve_manifest_release(cn_live_doc, plat_key="linux", major=12, sm=89, mirror="cn")
    assert rel_cn is not None and [n for n, _u in rel_cn["host"]["urls"]] == ["cn", "r2"]

    engine_dir = tmp_path / "eng_cache"
    monkeypatch.setattr(qf_inst, "engine_choice", lambda *_a, **_kw: (12, 89))
    monkeypatch.setattr(
        qf_inst,
        "_engine_platform",
        lambda: {
            "key": "linux",
            "arches": ("x86_64", "AMD64"),
            "kernel": True,
            "hosts": {12: "libquantfunc-12.so", 13: "libquantfunc.so"},
        },
    )
    monkeypatch.setattr(qf_inst.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(qf_inst, "_host_forbidden_cuda", lambda _p: ())
    monkeypatch.setattr(qf_inst, "elf_pair_id", lambda _p: "pair-v028-match")
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(live_manifest))
    monkeypatch.setenv("QF_ENGINE_OFFLINE_MANIFEST", "1")

    # 1. check_engine_update uses static manifest directly without HTTP fetch (even if Stage-2 pubkeys active)
    monkeypatch.setattr(qf_inst, "_engine_http_open", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected HTTP call")))
    upd = qf_inst.check_engine_update(engine_dir=engine_dir, mirror="cn")
    assert upd.update_available is True and upd.latest_version == BUNDLED_VERSION and "manifest" in upd.detail
    assert upd.status == "update_available" and upd.manifest_source == "bundled"

    # Strict offline air-gap refuses install when local cache is missing (0 HTTP calls)
    with pytest.raises(RuntimeError, match="Offline manifest mode"):
        qf_inst.install_engine(engine_dir=engine_dir, mirror="cn")

    # Online mode: tampered download against active manifest fails closed with zero fallback
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", {"qf-manifest-ed25519-2026-v1": ""})
    monkeypatch.setattr(
        qf_inst,
        "_engine_fetch_to",
        lambda _url, dst, _label, expected_size=None, **_kw: (
            Path(dst).write_bytes(b"\x7fELF-CORRUPT"),
            hashlib.sha256(b"\x7fELF-CORRUPT").hexdigest(),
        )[1],
    )
    with pytest.raises(RuntimeError, match="manifest"):
        qf_inst.install_engine(engine_dir=engine_dir, mirror="cn")

    # 3. Valid manifest install succeeds cleanly and updates check_engine_update -> up-to-date
    fetched_urls: list[str] = []

    def _valid_fetch(url: str, dst: str, _label: str, *, expected_size: int | None = None, **_kw: Any) -> str:
        fetched_urls.append(url)
        blob = kern_bytes if "kern" in Path(dst).name else host_bytes
        if expected_size is not None:
            assert expected_size == len(blob)
        Path(dst).write_bytes(blob)
        return hashlib.sha256(blob).hexdigest()

    monkeypatch.setattr(qf_inst, "_engine_fetch_to", _valid_fetch)
    installed = qf_inst.install_engine(engine_dir=engine_dir, mirror="cn")
    assert installed is not None and installed["version"] == BUNDLED_VERSION
    assert len(fetched_urls) == 2 and all(("api." + "github.com") not in u for u in fetched_urls)
    assert all("releases.quantfunc.com/engine/" in u for u in fetched_urls)
    upd_after = qf_inst.check_engine_update(engine_dir=engine_dir, mirror="cn")
    assert upd_after.update_available is False and upd_after.status == "up_to_date"

    # 4. Pre-release PENDING_STAGE1_RELEASE status with no signed endpoint fails closed (legacy endpoint retired)
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(pending_manifest))
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", {"qf-manifest-ed25519-2026-v1": ""})
    with pytest.raises(RuntimeError, match="retired"):
        qf_inst.install_engine(engine_dir=engine_dir, mirror="global")


# ── #21: Ed25519 RFC 8032 + 4-State Machine + Air-Gap + Rollback + Sources ───


def test_sdk_r2_envelope_state_machine_rollback_and_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Comprehensive verification of RFC 8032 Ed25519, rotation, 4 states, air-gap, rollback, --force downgrade, cn hot-switch, and enterprise R2 mirrors."""
    # 1. RFC 8032 §7.1 official vectors TEST 1/2/3: pubkey derivation, signing, verification
    for seed_hex, pk_hex, msg, sig_hex in _RFC8032_VECTORS:
        seed = bytes.fromhex(seed_hex)
        pk = bytes.fromhex(pk_hex)
        sig = bytes.fromhex(sig_hex)
        assert _test_ed25519_pubkey_from_seed(seed) == pk
        assert _test_ed25519_sign(seed, msg) == sig
        assert qf_inst._ed25519_verify(pk, msg, sig) is True
        # 1-byte tamper in message or signature fails
        assert qf_inst._ed25519_verify(pk, msg + b"\x00", sig) is False
        bad_sig = bytearray(sig)
        bad_sig[0] ^= 0x01
        assert qf_inst._ed25519_verify(pk, msg, bytes(bad_sig)) is False

    # 2. All 5 cryptographic boundary & malleability rejections
    _p, order_l, _b, _mul, _enc = _test_ed25519_group_ops()
    pk1 = bytes.fromhex(_RFC8032_VECTORS[0][1])
    sig1 = bytes.fromhex(_RFC8032_VECTORS[0][3])
    s1 = int.from_bytes(sig1[32:], "little")
    # (a) Non-canonical S >= L (S + L)
    assert qf_inst._ed25519_verify(pk1, b"", sig1[:32] + (s1 + order_l).to_bytes(32, "little")) is False
    # (b) Non-canonical y >= p
    raw_y_ge_p = bytes.fromhex("ed" + "ff" * 30 + "7f")
    assert qf_inst._ed25519_decode_point(raw_y_ge_p) is None
    assert qf_inst._ed25519_verify(raw_y_ge_p, b"", sig1) is False
    assert qf_inst._ed25519_verify(pk1, b"", raw_y_ge_p + sig1[32:]) is False
    # (c) Non-canonical x == 0 and sign == 1
    raw_zero_sign1 = bytes.fromhex("01" + "00" * 30 + "80")
    assert qf_inst._ed25519_decode_point(raw_zero_sign1) is None
    assert qf_inst._ed25519_verify(raw_zero_sign1, b"", sig1) is False
    # (d) 8-torsion / low-order identity A=O, R=O, S=0 forgery attempt & order-2 (0, -1)
    id_pt = b"\x01" + b"\x00" * 31
    ord2_pt = bytes.fromhex("ec" + "ff" * 30 + "7f")
    assert qf_inst._ed25519_verify(id_pt, b"forged", id_pt + b"\x00" * 32) is False
    assert qf_inst._ed25519_verify(ord2_pt, b"forged", ord2_pt + b"\x00" * 32) is False
    assert qf_inst._ed25519_verify(pk1, b"", id_pt + b"\x00" * 32) is False
    # (e) Wrong lengths
    assert qf_inst._ed25519_verify(pk1[:-1], b"", sig1) is False
    assert qf_inst._ed25519_verify(pk1, b"", sig1[:-1]) is False

    # 3. Dual key_id rotation & 7-gate envelope negative suite
    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    seed_v2 = bytes.fromhex(_RFC8032_VECTORS[1][0])
    pk_v2_hex = _RFC8032_VECTORS[1][1]
    rot_keys = {"qf-manifest-ed25519-2026-v1": pk_v1_hex, "qf-manifest-ed25519-2026-v2": pk_v2_hex}

    doc_v29 = _make_populated_r2_manifest(engine_version="0.0.29")
    env_v1 = _make_signed_envelope(doc_v29, seed_v1, key_id="qf-manifest-ed25519-2026-v1")
    env_v2 = _make_signed_envelope(doc_v29, seed_v2, key_id="qf-manifest-ed25519-2026-v2")
    assert qf_inst.verify_signed_manifest_envelope(env_v1, pubkeys=rot_keys)["engine_version"] == "0.0.29"
    assert qf_inst.verify_signed_manifest_envelope(env_v2, pubkeys=rot_keys)["engine_version"] == "0.0.29"

    # Empty pubkeys fail closed even directly
    with pytest.raises(RuntimeError, match="No active manifest verification public keys"):
        qf_inst.verify_signed_manifest_envelope(env_v1, pubkeys={"qf-manifest-ed25519-2026-v1": ""})

    # Unknown key_id, bad base64, sha256 mismatch, bad sig, oversized envelope, wrong domain, r2.dev, PENDING remote
    env_obj = json.loads(env_v1.decode("utf-8"))
    for bad_mut in (
        dict(env_obj, key_id="unknown-key-99"),
        dict(env_obj, manifest_b64="!!!not-base64!!!"),
        dict(env_obj, manifest_sha256="0" * 64),
        dict(env_obj, sig_hex=("0" if env_obj["sig_hex"][0] != "0" else "1") + env_obj["sig_hex"][1:]),
        dict(env_obj, domain="WRONG-DOMAIN"),
        dict(env_obj, extra_smuggled="evil"),
    ):
        with pytest.raises(RuntimeError):
            qf_inst.verify_signed_manifest_envelope(json.dumps(bad_mut).encode("utf-8"), pubkeys=rot_keys)

    with pytest.raises(RuntimeError, match="size"):
        qf_inst.verify_signed_manifest_envelope(b"x" * (qf_inst._REMOTE_MANIFEST_ENVELOPE_MAX_BYTES + 1), pubkeys=rot_keys)

    # Signed remote manifest containing *.r2.dev or PENDING_STAGE1_RELEASE still rejected by Gate 7
    doc_r2dev = _make_populated_r2_manifest(engine_version="0.0.29", r2_base="https://pub-abc.r2.dev/engine")
    with pytest.raises(RuntimeError, match="r2\\.dev"):
        qf_inst.verify_signed_manifest_envelope(_make_signed_envelope(doc_r2dev, seed_v1), pubkeys=rot_keys)

    doc_pending = _make_populated_r2_manifest(engine_version="0.0.29", status="PENDING_STAGE1_RELEASE")
    with pytest.raises(RuntimeError, match="PENDING_STAGE1_RELEASE"):
        qf_inst.verify_signed_manifest_envelope(_make_signed_envelope(doc_pending, seed_v1), pubkeys=rot_keys)

    # 4. Full 4-State Machine + Air-Gap + Rollback + Downgrade (--force) + CN Hot-Switch + Enterprise Mirror
    host_b29 = b"\x7fELF-host-0029"
    kern_b29 = b"\x7fELF-kern-0029"
    host_b28 = b"\x7fELF-host-0028"
    kern_b28 = b"\x7fELF-kern-0028"
    doc_29 = _make_populated_r2_manifest(engine_version="0.0.29", host_bytes=host_b29, kern_bytes=kern_b29)
    doc_28 = _make_populated_r2_manifest(engine_version="0.0.28", host_bytes=host_b28, kern_bytes=kern_b28)
    doc_27 = _make_populated_r2_manifest(engine_version="0.0.27", host_bytes=host_b28, kern_bytes=kern_b28)
    doc_35_incompat = _make_populated_r2_manifest(engine_version="0.0.35", min_sdk_version="9.9.9")
    doc_29_cn = _make_populated_r2_manifest(
        engine_version="0.0.29",
        cn_base="https://cn-edge.quantfunc.com/engine",
        host_bytes=host_b29,
        kern_bytes=kern_b29,
    )

    monkeypatch.setattr(qf_inst, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(qf_inst, "engine_choice", lambda *_a, **_kw: (13, 89))
    monkeypatch.setattr(
        qf_inst,
        "_engine_platform",
        lambda: {"key": "linux", "arches": ("x86_64", "AMD64"), "kernel": True, "hosts": {12: "libquantfunc-12.so", 13: "libquantfunc.so"}},
    )
    monkeypatch.setattr(qf_inst.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(qf_inst, "_host_forbidden_cuda", lambda _p: ())
    monkeypatch.setattr(qf_inst, "elf_pair_id", lambda _p: "0123456789abcdef0123456789abcdef")
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", dict(rot_keys))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)
    monkeypatch.delenv("QF_ENGINE_BASE_URL", raising=False)

    # 4a. Strict air-gap QF_ENGINE_OFFLINE_MANIFEST=1 negatives (0 HTTP calls, never falls back to version.json!)
    http_hits: list[str] = []

    def _forbid_http(url: str, **_kw: Any) -> Any:
        http_hits.append(url)
        raise AssertionError(f"Offline air-gap must never call HTTP: {url}")

    monkeypatch.setattr(qf_inst, "_engine_http_open", _forbid_http)
    monkeypatch.setenv("QF_ENGINE_OFFLINE_MANIFEST", "1")

    # Pending bundled manifest -> RuntimeError, 0 HTTP
    pending_28_doc = copy.deepcopy(doc_28)
    pending_28_doc["status"] = "PENDING_STAGE1_RELEASE"
    for plat_doc in pending_28_doc["platforms"].values():
        for maj_doc in plat_doc["cuda_majors"].values():
            maj_doc["host"]["sha256"] = None
            maj_doc["host"]["size_bytes"] = None
            for k_entry in maj_doc["kernels"].values():
                k_entry["sha256"] = None
                k_entry["size_bytes"] = None
    pending_28_path = tmp_path / "pending_28.json"
    pending_28_path.write_text(json.dumps(pending_28_doc), encoding="utf-8")
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(pending_28_path))
    with pytest.raises(RuntimeError, match="Offline manifest mode"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "airgap1")
    with pytest.raises(RuntimeError, match="Offline manifest mode"):
        qf_inst.install_engine(engine_dir=tmp_path / "airgap1")
    assert http_hits == []

    # Finalized bundled RELEASED manifest -> offline air-gap succeeds with 0 HTTP egress
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(MANIFEST_PATH))
    upd_airgap_ok = qf_inst.check_engine_update(engine_dir=tmp_path / "airgap_ok")
    assert upd_airgap_ok.update_available is True
    assert upd_airgap_ok.latest_version == BUNDLED_VERSION
    assert upd_airgap_ok.manifest_source == "bundled"
    assert http_hits == []

    # Missing bundled manifest -> RuntimeError, 0 HTTP
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(tmp_path / "does_not_exist.json"))
    with pytest.raises(RuntimeError, match="Offline manifest mode"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "airgap2")
    assert http_hits == []

    # Version mismatch against finalized bundled manifest -> RuntimeError, 0 HTTP
    bundled_28_path = tmp_path / "bundled_28.json"
    bundled_28_path.write_text(json.dumps(doc_28), encoding="utf-8")
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(bundled_28_path))
    with pytest.raises(RuntimeError, match="does not match bundled manifest"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "airgap3", version="0.0.99")
    assert http_hits == []
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)

    # 4b. State 3: Single GET latest_manifest.json hot-updates 0.0.29 without upgrading SDK
    r2_routes: dict[str, bytes] = {
        "https://releases.quantfunc.com/engine/latest_manifest.json": _make_signed_envelope(doc_29, seed_v1),
        "https://releases.quantfunc.com/engine/0.0.29/linux/libquantfunc.so": host_b29,
        "https://releases.quantfunc.com/engine/0.0.29/linux/sm89/libquantfunc_kernels.so": kern_b29,
        "https://releases.quantfunc.com/engine/0.0.28/signed_manifest.json": _make_signed_envelope(doc_28, seed_v2, key_id="qf-manifest-ed25519-2026-v2"),
        "https://releases.quantfunc.com/engine/0.0.28/linux/libquantfunc.so": host_b28,
        "https://releases.quantfunc.com/engine/0.0.28/linux/sm89/libquantfunc_kernels.so": kern_b28,
        "https://releases.quantfunc.com/engine/0.0.27/signed_manifest.json": _make_signed_envelope(doc_27, seed_v1),
        "https://releases.quantfunc.com/engine/0.0.27/linux/libquantfunc.so": host_b28,
        "https://releases.quantfunc.com/engine/0.0.27/linux/sm89/libquantfunc_kernels.so": kern_b28,
    }
    requested_urls: list[str] = []

    def _mock_open(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        requested_urls.append(url)
        if url not in r2_routes:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        body = r2_routes[url]
        return _ScriptedResponse(url, [body], status=200, headers={"Content-Length": str(len(body)), "ETag": '"e1"'})

    monkeypatch.setattr(qf_inst, "_engine_http_open", _mock_open)
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(pending_28_path))
    eng_dir = tmp_path / "state3_eng"

    upd29 = qf_inst.check_engine_update(engine_dir=eng_dir)
    assert upd29.update_available is True
    assert upd29.latest_version == "0.0.29"
    assert upd29.status == "update_available"
    assert upd29.manifest_source == "remote:r2"
    assert upd29.release_notes_url == "https://releases.quantfunc.com/engine/0.0.29/RELEASE_NOTES.md"
    assert requested_urls == ["https://releases.quantfunc.com/engine/latest_manifest.json"]

    inst29 = qf_inst.install_engine(engine_dir=eng_dir)
    assert inst29 is not None and inst29["version"] == "0.0.29"

    # 4c. State 4a: Strict dual-floor anti-downgrade (remote < installed AND remote < bundled) — --force NEVER waives!
    r2_routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = _make_signed_envelope(doc_28, seed_v1)
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.check_engine_update(engine_dir=eng_dir)
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.install_engine(engine_dir=eng_dir, force=True)

    # Also test remote < bundled (0.0.27 < bundled 0.0.28) on fresh dir
    r2_routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = _make_signed_envelope(doc_27, seed_v1)
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "fresh_downgrade")

    # 4d. Explicit --version rollback via <ver>/signed_manifest.json succeeds, and substitution attack fails closed!
    rb28 = qf_inst.install_engine(engine_dir=eng_dir, version="0.0.28")
    assert rb28 is not None and rb28["version"] == "0.0.28"

    # Substitution attack: 0.0.28/signed_manifest.json serves validly signed 0.0.27 manifest -> RuntimeError!
    r2_routes["https://releases.quantfunc.com/engine/0.0.28/signed_manifest.json"] = _make_signed_envelope(doc_27, seed_v1)
    with pytest.raises(RuntimeError, match="substitution"):
        qf_inst.check_engine_update(engine_dir=eng_dir, version="0.0.28")
    with pytest.raises(RuntimeError, match="substitution"):
        qf_inst.install_engine(engine_dir=eng_dir, version="0.0.28")

    # 4e. State 4b: min_sdk_version > current SDK -> sdk_update_required / EngineNotInstallable
    r2_routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = _make_signed_envelope(doc_35_incompat, seed_v1)
    upd35 = qf_inst.check_engine_update(engine_dir=eng_dir)
    assert upd35.update_available is False
    assert upd35.status == "sdk_update_required"
    assert upd35.latest_version == "0.0.35"
    assert upd35.required_sdk_version == "9.9.9"
    assert upd35.release_notes_url == "https://releases.quantfunc.com/engine/0.0.35/RELEASE_NOTES.md"
    with pytest.raises(EngineNotInstallable, match="9\\.9\\.9"):
        qf_inst.install_engine(engine_dir=eng_dir)

    # 4f. Retired sources (--source github / modelscope) & deferred --source cn hot-switch + null refusal
    for retired in ("github", "modelscope"):
        with pytest.raises(ValueError, match="retired"):
            qf_inst.check_engine_update(engine_dir=eng_dir, source=retired)
        with pytest.raises(ValueError, match="retired"):
            qf_inst.install_engine(engine_dir=eng_dir, source=retired)

    # Remote manifest with cn_base=None -> --source cn raises ValueError; --source auto --mirror cn succeeds via R2
    r2_routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = _make_signed_envelope(doc_29, seed_v1)
    with pytest.raises(ValueError, match="cn_base"):
        qf_inst.check_engine_update(engine_dir=eng_dir, source="cn")
    upd_auto_cn = qf_inst.check_engine_update(engine_dir=eng_dir, source="auto", mirror="cn")
    assert upd_auto_cn.update_available is True and upd_auto_cn.manifest_source == "remote:r2"

    # Remote manifest dynamically fills cn_base -> --source cn hot-switches with 0 client release!
    r2_routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = _make_signed_envelope(doc_29_cn, seed_v1)
    r2_routes["https://cn-edge.quantfunc.com/engine/0.0.29/linux/libquantfunc.so"] = host_b29
    r2_routes["https://cn-edge.quantfunc.com/engine/0.0.29/linux/sm89/libquantfunc_kernels.so"] = kern_b29
    requested_urls.clear()
    inst_cn = qf_inst.install_engine(engine_dir=tmp_path / "cn_hotswitch", source="cn")
    assert inst_cn is not None and inst_cn["version"] == "0.0.29"
    assert "https://cn-edge.quantfunc.com/engine/0.0.29/linux/libquantfunc.so" in requested_urls
    assert "https://cn-edge.quantfunc.com/engine/0.0.29/linux/sm89/libquantfunc_kernels.so" in requested_urls
    assert "https://releases.quantfunc.com/engine/0.0.29/linux/libquantfunc.so" not in requested_urls

    # State 1 / Bypass #5 with --source cn -> ValueError (never leaks None!)
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", {"qf-manifest-ed25519-2026-v1": ""})
    with pytest.raises(ValueError, match="cn"):
        qf_inst.check_engine_update(engine_dir=eng_dir, source="cn")

    # Bypass #3: _DEFAULT_ENGINE_BASE_URL override with pending bundled manifest fails closed (no legacy version.json)
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", dict(rot_keys))
    monkeypatch.setattr(qf_inst, "_DEFAULT_ENGINE_BASE_URL", "https://legacy-override.example/engine")
    requested_urls.clear()
    with pytest.raises(RuntimeError, match="retired"):
        qf_inst.check_engine_update(engine_dir=eng_dir)
    assert requested_urls == []
    monkeypatch.setattr(qf_inst, "_DEFAULT_ENGINE_BASE_URL", qf_inst._ENGINE_SOURCES["r2"])

    # 4g. Enterprise --base-url R2 mirror: intranet-confined downloads & tamper fails closed with zero version.json fallback
    corp_base = "https://10.0.0.50/mirror"
    r2_routes[f"{corp_base}/latest_manifest.json"] = _make_signed_envelope(doc_29, seed_v1)
    r2_routes[f"{corp_base}/0.0.29/linux/libquantfunc.so"] = host_b29
    r2_routes[f"{corp_base}/0.0.29/linux/sm89/libquantfunc_kernels.so"] = kern_b29
    requested_urls.clear()
    inst_corp = qf_inst.install_engine(
        engine_dir=tmp_path / "corp_eng",
        base_url=corp_base,
        allow_private_mirror=True,
    )
    assert inst_corp is not None and inst_corp["version"] == "0.0.29"
    assert requested_urls and all(u.startswith(corp_base) for u in requested_urls)

    # Tampered envelope on enterprise mirror fails closed with ZERO fallback to version.json!
    r2_routes[f"{corp_base}/latest_manifest.json"] = b'{"schema":1,"alg":"ed25519","bad":true}'
    requested_urls.clear()
    with pytest.raises(RuntimeError):
        qf_inst.check_engine_update(engine_dir=tmp_path / "corp_eng", base_url=corp_base, allow_private_mirror=True)
    assert f"{corp_base}/version.json" not in requested_urls

    # 404 on enterprise mirror latest_manifest.json with non-finalized bundled manifest fails closed (zero version.json)
    del r2_routes[f"{corp_base}/latest_manifest.json"]
    requested_urls.clear()
    with pytest.raises(RuntimeError, match="retired"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "corp_eng", base_url=corp_base, allow_private_mirror=True)
    assert requested_urls == [f"{corp_base}/latest_manifest.json"]


# ── #22: Hardened Range 206 Resume, _make_part_path & _private_mirror_scope ──


def test_sdk_range206_hardened_part_path_and_private_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify single-arg _engine_http_open compat, strong/weak ETag, 416, completed guard, backoff, _make_part_path & private scope."""
    payload = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    want_sha = hashlib.sha256(payload).hexdigest()
    url = "https://releases.quantfunc.com/engine/0.0.28/linux/libquantfunc.so"

    # 1. Attempt 1 (offset == 0) MUST invoke single-arg _engine_http_open(url) (zero headers kwarg!)
    def _strict_single_arg_open(u: str) -> _ScriptedResponse:
        assert u == url
        return _ScriptedResponse(u, [payload], status=200, headers={"Content-Length": str(len(payload))})

    monkeypatch.setattr(qf_inst, "_engine_http_open", _strict_single_arg_open)
    p1 = tmp_path / "single_arg.part"
    assert qf_inst._engine_fetch_to(url, str(p1), "test", expected_size=len(payload), _sleep=lambda _s: None) == want_sha
    assert p1.read_bytes() == payload

    # 2. Strong ETag + mid-stream timeout -> resumes via Range 206 & recomputes full-file SHA-256
    sleeps: list[float] = []
    seen_headers: list[dict[str, str] | None] = []
    call_n = {"n": 0}

    def _strong_etag_resume(u: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        call_n["n"] += 1
        seen_headers.append(headers)
        if call_n["n"] == 1:
            assert headers is None
            return _ScriptedResponse(
                u,
                [payload[:20], TimeoutError("mid-stream stall")],
                status=200,
                headers={"Content-Length": str(len(payload)), "ETag": '"strong-v1"'},
            )
        assert headers == {"Range": "bytes=20-"}
        return _ScriptedResponse(
            u,
            [payload[20:]],
            status=206,
            headers={
                "Content-Length": str(len(payload) - 20),
                "Content-Range": f"bytes 20-{len(payload) - 1}/{len(payload)}",
                "ETag": '"strong-v1"',
            },
        )

    monkeypatch.setattr(qf_inst, "_engine_http_open", _strong_etag_resume)
    p2 = tmp_path / "resume_ok.part"
    assert qf_inst._engine_fetch_to(url, str(p2), "test", expected_size=len(payload), _sleep=sleeps.append) == want_sha
    assert p2.read_bytes() == payload
    assert sleeps == [1.0]
    assert seen_headers == [None, {"Range": "bytes=20-"}]

    # 3. Weak ETag (W/"...") refuses Range & resets to 0 with single-arg call
    weak_calls: list[dict[str, str] | None] = []

    def _weak_etag_open(u: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        weak_calls.append(headers)
        assert headers is None  # NEVER send Range on weak ETag!
        if len(weak_calls) == 1:
            return _ScriptedResponse(
                u,
                [payload[:15], TimeoutError("drop")],
                status=200,
                headers={"Content-Length": str(len(payload)), "ETag": 'W/"weak-v1"'},
            )
        return _ScriptedResponse(u, [payload], status=200, headers={"Content-Length": str(len(payload)), "ETag": 'W/"weak-v1"'})

    monkeypatch.setattr(qf_inst, "_engine_http_open", _weak_etag_open)
    p3 = tmp_path / "weak_etag.part"
    assert qf_inst._engine_fetch_to(url, str(p3), "test", expected_size=len(payload), _sleep=lambda _s: None) == want_sha
    assert p3.read_bytes() == payload and len(weak_calls) == 2

    # 4. expected_size hard cap (both Content-Length overflow and chunked body overflow) -> immediate RuntimeError, 0 retries
    cap_sleeps: list[float] = []
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u: _ScriptedResponse(u, [payload + b"EXTRA"], status=200, headers={}),
    )
    p4 = tmp_path / "over_cap.part"
    with pytest.raises(RuntimeError, match="exceeded expected size"):
        qf_inst._engine_fetch_to(url, str(p4), "test", expected_size=len(payload), _sleep=cap_sleeps.append)
    assert not p4.exists() and cap_sleeps == []

    # 5. Priority HTTP 416: exact match completes cleanly; 4th-attempt mismatch raises IncompleteRead & deletes .part
    n416_ok = {"n": 0}

    def _open_416_exact(u: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        n416_ok["n"] += 1
        if n416_ok["n"] == 1:
            return _ScriptedResponse(
                u,
                [payload, TimeoutError("trailing EOF glitch")],
                status=200,
                headers={"Content-Length": str(len(payload)), "ETag": '"etag-416"'},
            )
        raise urllib.error.HTTPError(u, 416, "Range Not Satisfiable", {"Content-Range": f"bytes */{len(payload)}"}, None)

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open_416_exact)
    p5 = tmp_path / "ok_416.part"
    assert qf_inst._engine_fetch_to(url, str(p5), "test", expected_size=len(payload), _sleep=lambda _s: None) == want_sha

    # 4th-attempt 416 mismatch -> completed stays False -> raises IncompleteRead (NEVER falls into SHA-256!)
    n416_bad = {"n": 0}

    def _open_416_last_attempt_mismatch(u: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        n416_bad["n"] += 1
        if n416_bad["n"] < 4:
            return _ScriptedResponse(
                u,
                [payload[:10]],  # premature silent EOF
                status=200,
                headers={"Content-Length": str(len(payload)), "ETag": '"etag-short"'},
            )
        # Attempt 4 returns mismatched 416 (total != offset)
        raise urllib.error.HTTPError(u, 416, "Range Not Satisfiable", {"Content-Range": f"bytes */{len(payload)}"}, None)

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open_416_last_attempt_mismatch)
    p5b = tmp_path / "bad_416_last.part"
    with pytest.raises(http.client.IncompleteRead):
        qf_inst._engine_fetch_to(url, str(p5b), "test", expected_size=len(payload), _sleep=lambda _s: None)
    assert not p5b.exists()

    # 6. 4th-attempt 206 ETag change reset -> raises IncompleteRead & deletes .part
    n206_bad = {"n": 0}

    def _open_206_etag_change_last(u: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        n206_bad["n"] += 1
        if n206_bad["n"] < 4:
            return _ScriptedResponse(
                u,
                [payload[:10]],
                status=200,
                headers={"Content-Length": str(len(payload)), "ETag": '"etag-old"'},
            )
        return _ScriptedResponse(
            u,
            [payload[10:]],
            status=206,
            headers={"Content-Range": f"bytes 10-{len(payload) - 1}/{len(payload)}", "ETag": '"etag-CHANGED"'},
        )

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open_206_etag_change_last)
    p6 = tmp_path / "bad_206_last.part"
    with pytest.raises(http.client.IncompleteRead):
        qf_inst._engine_fetch_to(url, str(p6), "test", expected_size=len(payload), _sleep=lambda _s: None)
    assert not p6.exists()

    # 7. 4th-attempt silent premature EOF -> raises IncompleteRead & backoff is [1.0, 2.0, 4.0]
    eof_sleeps: list[float] = []
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u, headers=None: _ScriptedResponse(
            u,
            [payload[:5]],
            status=200,
            headers={"Content-Length": str(len(payload))},
        ),
    )
    p7 = tmp_path / "eof_last.part"
    with pytest.raises(http.client.IncompleteRead):
        qf_inst._engine_fetch_to(url, str(p7), "test", expected_size=len(payload), _sleep=eof_sleeps.append)
    assert not p7.exists() and eof_sleeps == [1.0, 2.0, 4.0]

    # 8. Non-retryable 404 fails immediately with 0 sleeps; retryable 503 retries 4 attempts with [1.0, 2.0, 4.0]
    s404: list[float] = []
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u: (_ for _ in ()).throw(urllib.error.HTTPError(u, 404, "Not Found", {}, None)),
    )
    with pytest.raises(urllib.error.HTTPError):
        qf_inst._engine_fetch_to(url, str(tmp_path / "e404.part"), "test", _sleep=s404.append)
    assert s404 == []

    s503: list[float] = []
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u: (_ for _ in ()).throw(urllib.error.HTTPError(u, 503, "Unavailable", {}, None)),
    )
    with pytest.raises(urllib.error.HTTPError):
        qf_inst._engine_fetch_to(url, str(tmp_path / "e503.part"), "test", _sleep=s503.append)
    assert s503 == [1.0, 2.0, 4.0]

    # 9. _make_part_path refuses path traversal & invalid separators
    for bad_name in ("", "../escape.so", "sub/file.so", "sub\\file.so", "a..b.so", "null\x00.so"):
        with pytest.raises(RuntimeError, match="unsafe engine part name"):
            qf_inst._make_part_path(str(tmp_path), bad_name)

    # 10. _install_pair_from_manifest executes inside _private_mirror_scope & fails over on IncompleteRead (never on tamper)
    observed_priv_ctx: list[bool] = []
    seen_mirror_urls: list[str] = []

    def _spy_fetch_failover(u: str, dst: str, _label: str, *, expected_size: int | None = None, **_kw: Any) -> str:
        observed_priv_ctx.append(qf_inst._ALLOW_PRIVATE_MIRROR_CTX.get())
        seen_mirror_urls.append(u)
        if "primary-dead" in u:
            raise http.client.IncompleteRead(b"", 10)
        Path(dst).write_bytes(payload)
        return want_sha

    monkeypatch.setattr(qf_inst, "_engine_fetch_to", _spy_fetch_failover)
    monkeypatch.setattr(qf_inst, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(
        qf_inst,
        "_engine_platform",
        lambda: {"key": "linux", "arches": ("x86_64", "AMD64"), "kernel": True, "hosts": {13: "libquantfunc.so"}},
    )
    monkeypatch.setattr(qf_inst, "_host_forbidden_cuda", lambda _p: ())
    monkeypatch.setattr(qf_inst, "elf_pair_id", lambda _p: "0123456789abcdef0123456789abcdef")

    eng_dir = tmp_path / "priv_scope_eng"
    bin_dir = eng_dir / "linux"
    bin_dir.mkdir(parents=True)
    m_rel = {
        "version": "0.0.28",
        "gpu_set": "sm89",
        "sms": [89],
        "cuda_major": 13,
        "allow_private_mirror": True,
        "host": {
            "filename": "libquantfunc.so",
            "sha256": want_sha,
            "size_bytes": len(payload),
            "urls": [
                ("cn", "https://primary-dead.example/0.0.28/linux/libquantfunc.so"),
                ("r2", "https://10.0.0.50/0.0.28/linux/libquantfunc.so"),
            ],
        },
        "kernel": {
            "filename": "libquantfunc_kernels.so",
            "sha256": want_sha,
            "size_bytes": len(payload),
            "urls": [("r2", "https://10.0.0.50/0.0.28/linux/sm89/libquantfunc_kernels.so")],
        },
    }
    res = qf_inst._install_pair_from_manifest(str(bin_dir), force=True, engine_dir=eng_dir, manifest_release=m_rel)
    assert res["version"] == "0.0.28"
    assert observed_priv_ctx == [True, True, True]
    assert qf_inst._ALLOW_PRIVATE_MIRROR_CTX.get() is False  # scope cleanly reset
    assert len(seen_mirror_urls) == 3  # primary IncompleteRead cleanly failed over to secondary!


# ── #23: CLI Rendering, Retired Sources & --mirror Default None / Env ────────


def test_cli_update_check_r2_retired_sources_and_sdk_update_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI sdk_update_required rendering, release_notes_url, retired sources, --dry-run cn, and QF_ENGINE_MIRROR."""
    eng_dir = tmp_path / "cli_eng"
    captured_check_kw: list[dict[str, Any]] = []

    # 1. sdk_update_required NEVER prints "up to date"; prints --upgrade-pkg + release_notes_url
    incompat_info = qf_inst.UpdateInfo(
        installed_version="0.0.28",
        latest_version="0.0.35",
        update_available=False,
        gpu_set="sm89",
        cuda_major=13,
        detail="Engine 0.0.35 requires SDK >= 0.2.0",
        status="sdk_update_required",
        release_notes_url="https://releases.quantfunc.com/engine/0.0.35/RELEASE_NOTES.md",
        required_sdk_version="0.2.0",
        manifest_source="remote:r2",
    )

    def _mock_check(**kw: Any) -> qf_inst.UpdateInfo:
        captured_check_kw.append(dict(kw))
        return incompat_info

    monkeypatch.setattr(qf_cli, "check_engine_update", _mock_check)
    for subcmd in ("update", "update-engine"):
        rc_txt = qf_cli.main([subcmd, "--check", "--engine-dir", str(eng_dir)])
        assert rc_txt == 0
        out_txt = capsys.readouterr().out
        assert "up to date" not in out_txt.lower()
        assert "SDK update required" in out_txt
        assert "0.2.0" in out_txt
        assert "quantfunc update --upgrade-pkg" in out_txt
        assert "https://releases.quantfunc.com/engine/0.0.35/RELEASE_NOTES.md" in out_txt

        rc_json = qf_cli.main([subcmd, "--check", "--json", "--engine-dir", str(eng_dir)])
        assert rc_json == 0
        parsed = json.loads(capsys.readouterr().out)
        eng_obj = parsed["engine"] if subcmd == "update" else parsed
        assert eng_obj["status"] == "sdk_update_required"
        assert eng_obj["update_available"] is False
        assert eng_obj["required_sdk_version"] == "0.2.0"
        assert eng_obj["release_notes_url"] == "https://releases.quantfunc.com/engine/0.0.35/RELEASE_NOTES.md"

    # 2. --mirror omitted (default=None) and --mirror auto BOTH honor QF_ENGINE_MIRROR=cn; --mirror global overrides
    monkeypatch.setenv("QF_ENGINE_MIRROR", "cn")
    captured_check_kw.clear()
    assert qf_cli.main(["update", "--check", "--engine-dir", str(eng_dir)]) == 0
    capsys.readouterr()
    assert captured_check_kw[-1]["mirror"] == "cn"

    assert qf_cli.main(["update", "--check", "--mirror", "auto", "--engine-dir", str(eng_dir)]) == 0
    capsys.readouterr()
    assert captured_check_kw[-1]["mirror"] == "cn"

    assert qf_cli.main(["update", "--check", "--mirror", "global", "--engine-dir", str(eng_dir)]) == 0
    capsys.readouterr()
    assert captured_check_kw[-1]["mirror"] == "global"
    monkeypatch.delenv("QF_ENGINE_MIRROR", raising=False)

    # 3. Retired --source github / modelscope fail closed via preflight with clear R2 migration guidance (not argparse swallow)
    for retired in ("github", "modelscope"):
        rc_u = qf_cli.main(["update", "--check", "--source", retired, "--engine-dir", str(eng_dir)])
        assert rc_u == 2
        err_u = capsys.readouterr().err
        assert "retired" in err_u.lower() and "releases.quantfunc.com" in err_u

        rc_ue = qf_cli.main(["update-engine", "--check", "--source", retired, "--engine-dir", str(eng_dir)])
        assert rc_ue == 1
        err_ue = capsys.readouterr().err
        assert "retired" in err_ue.lower() and "releases.quantfunc.com" in err_ue

        rc_ie = qf_cli.main(["install-engine", "--dry-run", "--source", retired, "--engine-dir", str(eng_dir)])
        assert rc_ie == 1
        err_ie = capsys.readouterr().err
        assert "retired" in err_ie.lower() and "releases.quantfunc.com" in err_ie

    # 4. --dry-run --source cn fails closed when cn_base is null in bundled manifest
    rc_cn_dry = qf_cli.main(["update", "--dry-run", "--source", "cn", "--cuda", "13", "--sm", "89", "--engine-dir", str(eng_dir)])
    assert rc_cn_dry == 2
    err_cn = capsys.readouterr().err
    assert "cn_base" in err_cn or "not currently enabled" in err_cn


# ── #24: SDK Dual Skills & Runtime Install Doc Contract ──────────────────────


def test_sdk_skills_and_runtime_doc_contract() -> None:
    """Verify SDK quantfunc_install, quantfunc_update, skills/quantfunc, docs/RUNTIME_DEPS_INSTALL, NETWORK, SECURITY & README."""
    install_skill = REPO_ROOT / "skills" / "quantfunc_install" / "SKILL.md"
    update_skill = REPO_ROOT / "skills" / "quantfunc_update" / "SKILL.md"
    main_skill = REPO_ROOT / "skills" / "quantfunc" / "SKILL.md"
    runtime_doc = REPO_ROOT / "docs" / "RUNTIME_DEPS_INSTALL.md"
    network_doc = REPO_ROOT / "docs" / "NETWORK.md"
    security_doc = REPO_ROOT / "SECURITY.md"
    pyproject_doc = REPO_ROOT / "pyproject.toml"

    for p in (install_skill, update_skill, main_skill, runtime_doc, network_doc, security_doc):
        assert p.is_file(), f"Missing required doc/skill: {p}"

    inst_txt = install_skill.read_text(encoding="utf-8")
    upd_txt = update_skill.read_text(encoding="utf-8")
    main_txt = main_skill.read_text(encoding="utf-8")
    run_txt = runtime_doc.read_text(encoding="utf-8")
    net_txt = network_doc.read_text(encoding="utf-8")
    sec_txt = security_doc.read_text(encoding="utf-8")

    # Main skill must link both dedicated skills and human runtime doc
    assert "quantfunc_install/SKILL.md" in main_txt
    assert "quantfunc_update/SKILL.md" in main_txt
    assert "RUNTIME_DEPS_INSTALL.md" in main_txt
    assert "https://releases.quantfunc.com" in main_txt

    # All 7 verified official NVIDIA wheel SHA-256 digests and exact wheel paths must appear in install/update/guide
    required_shas = (
        "7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548",
        "ee8722c1f0145ab246bccb9e452153b5e0515fd094c3678df50b2a0888b8b171",
        "adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90",
        "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142",
        "2a3b94a37def342471c59fad7856caee4926809a72dd5270155d6a31b5b277be",
        "c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8",
        "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
    )
    required_wheel_paths = (
        "nvidia/cu13/lib/libcudart.so.13",
        "nvidia/cu13/lib/libcublas.so.13",
        "nvidia/cu13/lib/libcublasLt.so.13",
        "nvidia/cuda_runtime/lib/libcudart.so.12",
        "nvidia/cublas/lib/libcublas.so.12",
        "nvidia/cublas/lib/libcublasLt.so.12",
        "nvidia/cu13/bin/x86_64/cublas64_13.dll",
        "nvidia/cu13/bin/x86_64/cublasLt64_13.dll",
        "nvidia/cuda_runtime/bin/cudart64_12.dll",
        "nvidia/cublas/bin/cublas64_12.dll",
        "nvidia/cublas/bin/cublasLt64_12.dll",
    )
    for doc_name, text in (
        ("skills/quantfunc_install/SKILL.md", inst_txt),
        ("skills/quantfunc_update/SKILL.md", upd_txt),
        ("docs/RUNTIME_DEPS_INSTALL.md", run_txt),
    ):
        assert "https://releases.quantfunc.com/engine" in text, doc_name
        assert "quantfunc doctor --json" in text, doc_name
        assert "qf_version" in text, doc_name
        assert "qf_kernel_plugin_abi_version" in text, doc_name
        assert "load_lib(so_path=str(so_path))" in text, doc_name
        assert "QF_NATIVE_SO_PATH" in text, doc_name
        assert "QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1" in text, doc_name
        assert "Microsoft Corporation" in text, doc_name
        assert "libcudart.so.*" in text and "libcublasLt.so.*" in text, doc_name
        for sha in required_shas:
            assert sha in text, f"{doc_name} missing official wheel sha256 {sha}"
        for wpath in required_wheel_paths:
            assert wpath in text, f"{doc_name} missing verified wheel path {wpath}"

    # Update skill 3-branch routing & signed rollback
    for tok in ("up_to_date", "update_available", "sdk_update_required", "--upgrade-pkg", "--engine-only", "--version", "proc.poll()"):
        assert tok in upd_txt, f"update skill missing {tok!r}"
    # Install skill standalone Branch B + serve probe + exact PID cleanup
    for tok in ("QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1", "proc.poll()", "/health", "SIGTERM", "taskkill"):
        assert tok in inst_txt, f"install skill missing {tok!r}"

    # Negative hygiene contract across all public skills & updated docs (patterns concatenated so test file stays Tier-1 clean)
    personal_re = re.compile(r"/" + r"(?:home|Users|media|mnt)/|[A-Za-z]:[\\/]+Us" + r"ers[\\/]+")
    src_ext_re = re.compile(r"\b[A-Za-z0-9_/-]+\.(?:c" + r"pp|cu|hpp)\b")
    bad_placeholder_1 = "nvidia-cuda-runtime-" + "cu13"
    bad_placeholder_2 = "nvidia-cublas-" + "cu13"
    bad_old_cublas = "12.9.3." + "13"
    bad_legacy_zip = "dep." + "zip"
    bad_prune = "prun" + "e"
    bad_ed = "ed25" + "519"
    bad_abi = "qf_abi_" + "version"

    for doc_name, text in (
        ("skills/quantfunc_install/SKILL.md", inst_txt),
        ("skills/quantfunc_update/SKILL.md", upd_txt),
        ("docs/RUNTIME_DEPS_INSTALL.md", run_txt),
        ("docs/NETWORK.md", net_txt),
        ("SECURITY.md", sec_txt),
    ):
        low = text.lower()
        assert personal_re.search(text) is None, f"personal path in {doc_name}"
        assert src_ext_re.search(text) is None, f"private src ext in {doc_name}"
        assert bad_placeholder_1 not in low, f"placeholder pkg in {doc_name}"
        assert bad_placeholder_2 not in low, f"placeholder pkg in {doc_name}"
        assert bad_old_cublas not in low, f"broken win cu12 cublas version in {doc_name}"
        assert bad_legacy_zip not in low, f"legacy archive name in {doc_name}"
        assert bad_prune not in low, f"forbidden root in {doc_name}"
        assert bad_ed not in low, f"opsec term in {doc_name}"
        assert bad_abi not in low, f"wrong ABI symbol in {doc_name}"
        assert ("api." + "github.com") not in low, f"github REST API in {doc_name}"

    # Preserve optional model weights [modelscope] extra in pyproject.toml and docs/NETWORK.md
    assert "modelscope" in pyproject_doc.read_text(encoding="utf-8")
    assert "modelscope" in net_txt
    assert "https://releases.quantfunc.com" in net_txt


# ── #25: AST-Injected 8-Arm Mutation Kills on installer.py ───────────────────


def _load_mutated_installer(
    target_func: str,
    predicate: Any,
) -> types.ModuleType:
    from tests._source_map import resolve_logical_paths

    inst_paths = [
        p
        for p in resolve_logical_paths(REPO_ROOT, "quantfunc/native/installer.py")
        if p.parent.name == "_installer"
    ]
    mutated = {"count": 0}

    class _GuardKiller(ast.NodeTransformer):
        def __init__(self) -> None:
            self._in_target = False

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            prev = self._in_target
            if node.name == target_func:
                self._in_target = True
            self.generic_visit(node)
            self._in_target = prev
            return node

        def visit_If(self, node: ast.If) -> ast.AST:
            if self._in_target and predicate(node):
                mutated["count"] += 1
                return ast.copy_location(ast.Pass(), node)
            return self.generic_visit(node)

        def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST | None:
            # Strip sibling `from . import ...` so all 4 _installer submodules share one isolated `mod`
            if node.level == 1 and node.module is None:
                return None
            return node

    trees: list[tuple[Path, ast.Module]] = []
    for p in inst_paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        new_tree = _GuardKiller().visit(tree)
        ast.fix_missing_locations(new_tree)
        trees.append((p, new_tree))
    assert mutated["count"] >= 1, f"Mutation did not match any AST guard inside {target_func}"

    mod_name = f"quantfunc.native._installer._mut_{target_func}"
    mod = types.ModuleType(mod_name)
    mod.__dict__["__name__"] = mod_name
    mod.__dict__["__package__"] = "quantfunc.native._installer"
    mod.__dict__["__file__"] = str(inst_paths[0])
    mod.__dict__["_m"] = mod
    mod.__dict__["_b"] = mod
    mod.__dict__["_a"] = mod
    mod.__dict__["_mod"] = mod
    sys.modules[mod_name] = mod
    try:
        for p, new_tree in trees:
            exec(compile(new_tree, f"<mutated:{target_func}:{p.name}>", "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def test_mutation_kills_sdk_all_8_guards(tmp_path: Path) -> None:
    """AST-inject 8 targeted mutations into in-memory copies of installer.py and prove every guard is load-bearing."""
    seed = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_hex = _RFC8032_VECTORS[0][1]
    pk = bytes.fromhex(pk_hex)
    sig = bytes.fromhex(_RFC8032_VECTORS[0][3])
    pubkeys = {"qf-manifest-ed25519-2026-v1": pk_hex}
    _p, order_l, _b, _mul, _enc = _test_ed25519_group_ops()

    doc_ok = _make_populated_r2_manifest(engine_version="0.0.29")
    good_env = json.loads(_make_signed_envelope(doc_ok, seed).decode("utf-8"))
    bad_sig_env_dict = dict(
        good_env,
        sig_hex=("0" if good_env["sig_hex"][0] != "0" else "1") + good_env["sig_hex"][1:],
    )
    bad_sig_env = json.dumps(bad_sig_env_dict).encode("utf-8")

    # (a) Deleting Ed25519 signature check in verify_signed_manifest_envelope -> tampered sig mistakenly accepted!
    with pytest.raises(RuntimeError):
        qf_inst.verify_signed_manifest_envelope(bad_sig_env, pubkeys=pubkeys)
    mut_a = _load_mutated_installer(
        "verify_signed_manifest_envelope",
        lambda n: "_ed25519_verify" in ast.unparse(n.test),
    )
    assert mut_a.verify_signed_manifest_envelope(bad_sig_env, pubkeys=pubkeys)["engine_version"] == "0.0.29"

    # (b) Deleting 0 <= s_val < order_l check -> malleable (R, S + L) mistakenly returns True!
    s_val = int.from_bytes(sig[32:], "little")
    malleable_sig = sig[:32] + (s_val + order_l).to_bytes(32, "little")
    assert qf_inst._ed25519_verify(pk, b"", malleable_sig) is False
    mut_b = _load_mutated_installer(
        "_ed25519_verify",
        lambda n: "s_val" in ast.unparse(n.test) and "order_l" in ast.unparse(n.test),
    )
    assert mut_b._ed25519_verify(pk, b"", malleable_sig) is True

    # (c) Deleting y >= p check -> non-canonical y=p mistakenly decodes to non-None!
    raw_y_eq_p = bytes.fromhex("ed" + "ff" * 30 + "7f")
    assert qf_inst._ed25519_decode_point(raw_y_eq_p) is None
    mut_c = _load_mutated_installer(
        "_ed25519_decode_point",
        lambda n: ast.unparse(n.test) == "y >= p",
    )
    assert mut_c._ed25519_decode_point(raw_y_eq_p) is not None

    # (d) Deleting x == 0 and sign == 1 check -> non-canonical (0, 1, sign=1) mistakenly decodes to non-None!
    raw_zero_sign1 = bytes.fromhex("01" + "00" * 30 + "80")
    assert qf_inst._ed25519_decode_point(raw_zero_sign1) is None
    mut_d = _load_mutated_installer(
        "_ed25519_decode_point",
        lambda n: ast.unparse(n.test) == "x == 0 and sign == 1",
    )
    assert mut_d._ed25519_decode_point(raw_zero_sign1) is not None

    # (e) Deleting 8*P == identity torsion check -> identity-point forgery mistakenly returns True!
    id_pt = b"\x01" + b"\x00" * 31
    forged_sig = id_pt + b"\x00" * 32
    assert qf_inst._ed25519_verify(id_pt, b"forged", forged_sig) is False
    mut_e = _load_mutated_installer(
        "_ed25519_verify",
        lambda n: "_pt_mul(pt_a, 8)" in ast.unparse(n.test),
    )
    assert mut_e._ed25519_verify(id_pt, b"forged", forged_sig) is True

    # (f) Deleting dual-floor anti-downgrade check -> remote 0.0.27 < installed 0.0.29 mistakenly passes!
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst._enforce_remote_version_guards(
            {"engine_version": "0.0.27"},
            target_version=None,
            bundled_ver="0.0.28",
            installed_ver="0.0.29",
        )
    mut_f = _load_mutated_installer(
        "_enforce_remote_version_guards",
        lambda n: "_version_key(remote_ver) <" in ast.unparse(n.test),
    )
    mut_f._enforce_remote_version_guards(
        {"engine_version": "0.0.27"},
        target_version=None,
        bundled_ver="0.0.28",
        installed_ver="0.0.29",
    )

    # (g) Deleting min_sdk_version gate -> incompatible 9.9.9 manifest mistakenly returns sdk_update_required=False!
    doc_incompat = _make_populated_r2_manifest(engine_version="0.0.35", min_sdk_version="9.9.9")
    base_plan = qf_inst._extract_manifest_plan(doc_incompat, plat_key="linux", major=13, sm=89)
    assert base_plan is not None and base_plan["sdk_update_required"] is True
    mut_g = _load_mutated_installer(
        "_extract_manifest_plan",
        lambda n: "_current_sdk_version()" in ast.unparse(n.test),
    )
    mut_plan = mut_g._extract_manifest_plan(doc_incompat, plat_key="linux", major=13, sm=89)
    assert mut_plan is not None and mut_plan["sdk_update_required"] is False

    # (h) Deleting `not completed` terminal guard in _engine_fetch_to -> 4th-attempt 206 ETag mismatch returns bogus SHA instead of IncompleteRead!
    body = b"0123456789abcdef" * 4
    url = "https://releases.quantfunc.com/engine/0.0.28/linux/libquantfunc.so"

    def _make_etag_mismatch_opener() -> Any:
        state = {"n": 0}

        def _open(u: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
            state["n"] += 1
            if state["n"] < 4:
                return _ScriptedResponse(
                    u,
                    [body[:8]],
                    status=200,
                    headers={"Content-Length": str(len(body)), "ETag": '"v1"'},
                )
            return _ScriptedResponse(
                u,
                [body[8:]],
                status=206,
                headers={"Content-Range": f"bytes 8-{len(body) - 1}/{len(body)}", "ETag": '"v2-CHANGED"'},
            )

        return _open

    mut_h = _load_mutated_installer(
        "_engine_fetch_to",
        lambda n: ast.unparse(n.test) == "not completed",
    )
    mut_h._engine_http_open = _make_etag_mismatch_opener()
    p_mut = tmp_path / "mut_completed.part"
    # Mutated version fails to raise IncompleteRead and silently returns SHA-256 of truncated 0-byte file!
    bogus_sha = mut_h._engine_fetch_to(url, str(p_mut), "mut", expected_size=len(body), _sleep=lambda _s: None)
    assert bogus_sha == hashlib.sha256(b"").hexdigest()


# ── #26: Anti-Downgrade, State 4b cn, DoS Caps, Gate 4, Fallback, Tamper & Branch B ──


def _setup_linux_r2_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pubkeys: dict[str, str],
    manifest_path: Path,
) -> None:
    monkeypatch.setattr(qf_inst, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(qf_inst, "engine_choice", lambda *_a, **_kw: (13, 89))
    monkeypatch.setattr(
        qf_inst,
        "_engine_platform",
        lambda: {
            "key": "linux",
            "arches": ("x86_64", "AMD64"),
            "kernel": True,
            "hosts": {12: "libquantfunc-12.so", 13: "libquantfunc.so"},
        },
    )
    monkeypatch.setattr(qf_inst.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(qf_inst, "_host_forbidden_cuda", lambda _p: ())
    monkeypatch.setattr(qf_inst, "elf_pair_id", lambda _p: "0123456789abcdef0123456789abcdef")
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", dict(pubkeys))
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(manifest_path))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)
    monkeypatch.delenv("QF_ENGINE_BASE_URL", raising=False)
    monkeypatch.delenv("QF_ENGINE_MIRROR", raising=False)
    monkeypatch.delenv("QF_ALLOW_PRIVATE_MIRROR", raising=False)


def test_state2_offline_custom_fallback_anti_downgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse silent downgrade to finalized bundled manifest across State 2, Bypass #5, air-gap, and custom fallback."""
    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    pubkeys = {"qf-manifest-ed25519-2026-v1": pk_v1_hex}

    host_b28 = b"\x7fELF-host-0028"
    kern_b28 = b"\x7fELF-kern-0028"
    host_b29 = b"\x7fELF-host-0029"
    kern_b29 = b"\x7fELF-kern-0029"
    doc_28 = _make_populated_r2_manifest(engine_version="0.0.28", host_bytes=host_b28, kern_bytes=kern_b28)
    doc_29 = _make_populated_r2_manifest(engine_version="0.0.29", host_bytes=host_b29, kern_bytes=kern_b29)
    bundled_28_path = tmp_path / "bundled_28.json"
    bundled_28_path.write_text(json.dumps(doc_28), encoding="utf-8")

    _setup_linux_r2_env(monkeypatch, pubkeys=pubkeys, manifest_path=bundled_28_path)
    eng_dir = tmp_path / "eng"
    corp_base = "https://10.0.0.50/mirror"

    routes: dict[str, bytes | BaseException] = {
        "https://releases.quantfunc.com/engine/latest_manifest.json": _make_signed_envelope(doc_29, seed_v1),
        "https://releases.quantfunc.com/engine/0.0.29/linux/libquantfunc.so": host_b29,
        "https://releases.quantfunc.com/engine/0.0.29/linux/sm89/libquantfunc_kernels.so": kern_b29,
        "https://releases.quantfunc.com/engine/0.0.28/linux/libquantfunc.so": host_b28,
        "https://releases.quantfunc.com/engine/0.0.28/linux/sm89/libquantfunc_kernels.so": kern_b28,
        f"{corp_base}/0.0.28/linux/libquantfunc.so": host_b28,
        f"{corp_base}/0.0.28/linux/sm89/libquantfunc_kernels.so": kern_b28,
    }
    hits: list[str] = []

    def _open(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        hits.append(url)
        val = routes.get(url)
        if val is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if isinstance(val, BaseException):
            raise val
        return _ScriptedResponse(url, [val], status=200, headers={"Content-Length": str(len(val)), "ETag": '"e1"'})

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open)

    # First install intact 0.0.29
    inst29 = qf_inst.install_engine(engine_dir=eng_dir)
    assert inst29 is not None and inst29["version"] == "0.0.29"
    host29_disk = eng_dir / "linux" / "0.0.29-sm89-cu13" / "libquantfunc.so"
    assert host29_disk.read_bytes() == host_b29

    # 1. State 2 remote 503 / TimeoutError / 404 -> refuse silent downgrade to bundled 0.0.28 (even with force=True)
    for fault in (
        urllib.error.HTTPError("https://releases.quantfunc.com/engine/latest_manifest.json", 503, "Unavailable", {}, None),
        TimeoutError("selective drop"),
        urllib.error.HTTPError("https://releases.quantfunc.com/engine/latest_manifest.json", 404, "Not Found", {}, None),
    ):
        routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = fault
        with pytest.raises(RuntimeError, match="downgrade"):
            qf_inst.check_engine_update(engine_dir=eng_dir)
        with pytest.raises(RuntimeError, match="downgrade"):
            qf_inst.install_engine(engine_dir=eng_dir, force=True)
        assert host29_disk.read_bytes() == host_b29

    # 2. Bypass #5 (empty pubkeys) -> State 2 bundled fallback refuses downgrade
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", {"qf-manifest-ed25519-2026-v1": ""})
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.check_engine_update(engine_dir=eng_dir)
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.install_engine(engine_dir=eng_dir, force=True)
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", dict(pubkeys))

    # 3. Strict air-gap (QF_ENGINE_OFFLINE_MANIFEST=1) -> refuses downgrade with 0 HTTP calls
    hits.clear()
    monkeypatch.setenv("QF_ENGINE_OFFLINE_MANIFEST", "1")
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.check_engine_update(engine_dir=eng_dir)
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.install_engine(engine_dir=eng_dir, force=True)
    assert hits == []

    # 4. Corrupted 0.0.29 on disk (intact_installed_ver is None) permits offline repair
    host29_disk.write_bytes(b"\x7fELF-CORRUPTED")
    upd_repair = qf_inst.check_engine_update(engine_dir=eng_dir)
    assert upd_repair.update_available is True and upd_repair.latest_version == "0.0.28"
    host29_disk.write_bytes(host_b29)
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)

    # 5. Custom mirror _try_bundled_custom_fallback (both latest_manifest.json and version.json 404) refuses downgrade
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.check_engine_update(engine_dir=eng_dir, base_url=corp_base, allow_private_mirror=True)
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.install_engine(engine_dir=eng_dir, base_url=corp_base, allow_private_mirror=True, force=True)
    assert host29_disk.read_bytes() == host_b29

    # 6. Explicit --version 0.0.28 cleanly rolls back intact 0.0.29 -> 0.0.28
    rb_custom = qf_inst.install_engine(
        engine_dir=eng_dir,
        base_url=corp_base,
        allow_private_mirror=True,
        version="0.0.28",
    )
    assert rb_custom is not None and rb_custom["version"] == "0.0.28"

    # 7. AST mutation kill proves _assert_no_bundled_downgrade is load-bearing
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst._assert_no_bundled_downgrade("0.0.28", "0.0.29", None)
    mut_bd = _load_mutated_installer(
        "_assert_no_bundled_downgrade",
        lambda n: "_version_key(bundled_ver)" in ast.unparse(n.test),
    )
    mut_bd._assert_no_bundled_downgrade("0.0.28", "0.0.29", None)


def test_state4b_source_cn_null_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """State 4b (min_sdk_version > current SDK) with sources.cn_base=None must fail closed on --source cn."""
    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    pubkeys = {"qf-manifest-ed25519-2026-v1": pk_v1_hex}

    doc_35_no_cn = _make_populated_r2_manifest(engine_version="0.0.35", min_sdk_version="9.9.9", cn_base=None)
    doc_35_with_cn = _make_populated_r2_manifest(
        engine_version="0.0.35",
        min_sdk_version="9.9.9",
        cn_base="https://cn-edge.quantfunc.com/engine",
    )
    bundled_35_path = tmp_path / "bundled_35.json"
    bundled_35_path.write_text(json.dumps(doc_35_no_cn), encoding="utf-8")

    _setup_linux_r2_env(monkeypatch, pubkeys=pubkeys, manifest_path=bundled_35_path)
    eng_dir = tmp_path / "eng_s4b"

    # Direct resolve_manifest_release with explicit and bundled incompatible manifest rejects --source cn
    with pytest.raises(ValueError, match="cn_base"):
        qf_inst.resolve_manifest_release(doc_35_no_cn, plat_key="linux", major=13, sm=89, source="cn")
    with pytest.raises(ValueError, match="cn_base"):
        qf_inst.resolve_manifest_release(plat_key="linux", major=13, sm=89, source="cn")

    # Offline bundled State 4b with cn_base=None rejects --source cn
    monkeypatch.setenv("QF_ENGINE_OFFLINE_MANIFEST", "1")
    with pytest.raises(ValueError, match="cn_base"):
        qf_inst.check_engine_update(engine_dir=eng_dir, source="cn")
    with pytest.raises(ValueError, match="cn_base"):
        qf_inst.install_engine(engine_dir=eng_dir, source="cn")
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)

    # Remote signed State 4b with cn_base=None rejects --source cn and never fakes manifest_source='remote:cn'
    env_no_cn = _make_signed_envelope(doc_35_no_cn, seed_v1)
    env_with_cn = _make_signed_envelope(doc_35_with_cn, seed_v1)
    active_env = {"body": env_no_cn}

    def _open(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        b = active_env["body"]
        return _ScriptedResponse(url, [b], status=200, headers={"Content-Length": str(len(b))})

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open)

    with pytest.raises(ValueError, match="cn_base"):
        qf_inst.check_engine_update(engine_dir=eng_dir, source="cn")
    with pytest.raises(ValueError, match="cn_base"):
        qf_inst.install_engine(engine_dir=eng_dir, source="cn")

    # --source auto --mirror cn with cn_base=None succeeds as sdk_update_required with manifest_source='remote:r2'
    upd_auto = qf_inst.check_engine_update(engine_dir=eng_dir, source="auto", mirror="cn")
    assert upd_auto.status == "sdk_update_required"
    assert upd_auto.required_sdk_version == "9.9.9"
    assert upd_auto.manifest_source == "remote:r2"

    # Positive control: when cn_base IS enabled, --source cn reports sdk_update_required with manifest_source='remote:cn'
    active_env["body"] = env_with_cn
    upd_cn = qf_inst.check_engine_update(engine_dir=eng_dir, source="cn")
    assert upd_cn.status == "sdk_update_required"
    assert upd_cn.required_sdk_version == "9.9.9"
    assert upd_cn.manifest_source == "remote:cn"


def test_engine_http_get_limited_dos_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _engine_http_get_limited enforces Content-Length and streaming byte caps against memory DoS."""
    url = "https://releases.quantfunc.com/engine/latest_manifest.json"

    # 1. Content-Length > max_bytes rejects immediately before reading body
    resp_cl = _ScriptedResponse(url, [b"x" * 2048], status=200, headers={"Content-Length": "1025"})
    monkeypatch.setattr(qf_inst, "_engine_http_open", lambda _u: resp_cl)
    with pytest.raises(RuntimeError, match="Content-Length"):
        qf_inst._engine_http_get_limited(url, max_bytes=1024)
    assert len(resp_cl._chunks) == 1

    # 2. Missing Content-Length: streaming chunk accumulation aborts as soon as len(buf) > max_bytes
    resp_stream = _ScriptedResponse(
        url,
        [b"a" * 512, b"b" * 512, b"c" * 10, b"d" * 512],
        status=200,
        headers={},
    )
    monkeypatch.setattr(qf_inst, "_engine_http_open", lambda _u: resp_stream)
    with pytest.raises(RuntimeError, match="exceeded maximum"):
        qf_inst._engine_http_get_limited(url, max_bytes=1024)
    assert len(resp_stream._chunks) == 1  # 4th chunk never read

    # 3. Exact max_bytes boundary without Content-Length succeeds cleanly
    resp_exact = _ScriptedResponse(url, [b"a" * 512, b"b" * 512], status=200, headers={})
    monkeypatch.setattr(qf_inst, "_engine_http_open", lambda _u: resp_exact)
    got = qf_inst._engine_http_get_limited(url, max_bytes=1024)
    assert got == b"a" * 512 + b"b" * 512


def test_gate4_inner_size_cap_and_invalid_pubkey_hex() -> None:
    """Verify Gate 4 256 KiB decoded manifest cap (within 384 KiB envelope) and malformed pubkey rejection."""
    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    pubkeys = {"qf-manifest-ed25519-2026-v1": pk_v1_hex}

    # Gate 4: decoded payload = 256 KiB + 1 byte, outer envelope still <= 384 KiB
    raw_oversize = b" " * (qf_inst._REMOTE_MANIFEST_MAX_BYTES + 1)
    sig_oversize = _test_ed25519_sign(seed_v1, qf_inst._MANIFEST_SIGNING_DOMAIN + raw_oversize)
    env_oversize = json.dumps(
        {
            "schema": 1,
            "alg": "ed25519",
            "key_id": "qf-manifest-ed25519-2026-v1",
            "domain": qf_inst._MANIFEST_SIGNING_DOMAIN_STR,
            "signed_at_utc": "2026-04-20T00:00:00Z",
            "manifest_sha256": hashlib.sha256(raw_oversize).hexdigest(),
            "manifest_b64": base64.b64encode(raw_oversize).decode("ascii"),
            "sig_hex": sig_oversize.hex(),
        }
    ).encode("utf-8")
    assert len(env_oversize) <= qf_inst._REMOTE_MANIFEST_ENVELOPE_MAX_BYTES
    with pytest.raises(RuntimeError, match="Decoded manifest size"):
        qf_inst.verify_signed_manifest_envelope(env_oversize, pubkeys=pubkeys)

    # _active_manifest_verify_pubkeys: invalid hex fails closed; invalid key_id & empty values skipped
    for bad_hex in ("z" * 64, "abcd", "0" * 62, "0" * 66):
        with pytest.raises(RuntimeError, match="Malformed manifest verification public key"):
            qf_inst._active_manifest_verify_pubkeys({"qf-manifest-ed25519-2026-v1": bad_hex})

    parsed = qf_inst._active_manifest_verify_pubkeys(
        {
            "../evil": pk_v1_hex,
            "qf-empty-key": "",
            "qf-manifest-ed25519-2026-v1": pk_v1_hex.upper(),
        }
    )
    assert list(parsed.keys()) == ["qf-manifest-ed25519-2026-v1"]
    assert parsed["qf-manifest-ed25519-2026-v1"] == bytes.fromhex(pk_v1_hex)


def test_custom_mirror_bundled_fallback_positive_and_sdk_update_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom mirror where both latest_manifest.json and version.json 404 falls back to finalized bundled manifest."""
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    pubkeys = {"qf-manifest-ed25519-2026-v1": pk_v1_hex}
    host_b28 = b"\x7fELF-custom-host-28"
    kern_b28 = b"\x7fELF-custom-kern-28"
    doc_28 = _make_populated_r2_manifest(engine_version="0.0.28", host_bytes=host_b28, kern_bytes=kern_b28)
    doc_35 = _make_populated_r2_manifest(engine_version="0.0.35", min_sdk_version="9.9.9")

    bundled_28_path = tmp_path / "bundled_28.json"
    bundled_28_path.write_text(json.dumps(doc_28), encoding="utf-8")
    _setup_linux_r2_env(monkeypatch, pubkeys=pubkeys, manifest_path=bundled_28_path)

    corp_base = "https://10.0.0.50/mirror"
    artifact_routes = {
        f"{corp_base}/0.0.28/linux/libquantfunc.so": host_b28,
        f"{corp_base}/0.0.28/linux/sm89/libquantfunc_kernels.so": kern_b28,
    }
    requested: list[str] = []

    def _open(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        requested.append(url)
        if url not in artifact_routes:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        body = artifact_routes[url]
        return _ScriptedResponse(url, [body], status=200, headers={"Content-Length": str(len(body)), "ETag": '"c1"'})

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open)

    # 1. Finalized compatible bundled manifest falls back and installs from custom mirror
    eng_dir = tmp_path / "custom_fb_eng"
    upd = qf_inst.check_engine_update(engine_dir=eng_dir, base_url=corp_base, allow_private_mirror=True)
    assert upd.update_available is True
    assert upd.latest_version == "0.0.28"
    assert upd.manifest_source == "bundled"
    assert requested == [f"{corp_base}/latest_manifest.json"]

    requested.clear()
    inst = qf_inst.install_engine(engine_dir=eng_dir, base_url=corp_base, allow_private_mirror=True)
    assert inst is not None and inst["version"] == "0.0.28"
    assert f"{corp_base}/0.0.28/linux/libquantfunc.so" in requested
    assert f"{corp_base}/0.0.28/linux/sm89/libquantfunc_kernels.so" in requested

    # 2. Finalized bundled manifest requiring newer SDK returns sdk_update_required / EngineNotInstallable
    bundled_35_path = tmp_path / "bundled_35.json"
    bundled_35_path.write_text(json.dumps(doc_35), encoding="utf-8")
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(bundled_35_path))

    upd35 = qf_inst.check_engine_update(engine_dir=tmp_path / "custom_fb_35", base_url=corp_base, allow_private_mirror=True)
    assert upd35.update_available is False
    assert upd35.status == "sdk_update_required"
    assert upd35.required_sdk_version == "9.9.9"
    assert upd35.manifest_source == "bundled"

    with pytest.raises(EngineNotInstallable, match="9\\.9\\.9"):
        qf_inst.install_engine(engine_dir=tmp_path / "custom_fb_35", base_url=corp_base, allow_private_mirror=True)


def test_finalized_bundled_explicit_missing_version_remote_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finalized bundled manifest + explicit --version <missing> getting HTTP 404 raises EngineNotInstallable."""
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    pubkeys = {"qf-manifest-ed25519-2026-v1": pk_v1_hex}
    doc_28 = _make_populated_r2_manifest(engine_version="0.0.28")
    bundled_28_path = tmp_path / "bundled_28.json"
    bundled_28_path.write_text(json.dumps(doc_28), encoding="utf-8")
    _setup_linux_r2_env(monkeypatch, pubkeys=pubkeys, manifest_path=bundled_28_path)

    def _always_404(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(qf_inst, "_engine_http_open", _always_404)

    with pytest.raises(EngineNotInstallable, match="404"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "miss404", version="0.0.99")
    with pytest.raises(EngineNotInstallable, match="404"):
        qf_inst.install_engine(engine_dir=tmp_path / "miss404", version="0.0.99")


def test_dual_mirror_cn_r2_tamper_zero_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When primary mirror 'cn' serves tampered bytes (SHA-256 or oversize), fail closed with 0 hits to secondary 'r2'."""
    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    pubkeys = {"qf-manifest-ed25519-2026-v1": pk_v1_hex}
    host_b29 = b"\x7fELF-valid-host-0029"
    kern_b29 = b"\x7fELF-valid-kern-0029"
    doc_cn_r2 = _make_populated_r2_manifest(
        engine_version=BUNDLED_VERSION,
        cn_base="https://cn-edge.quantfunc.com/engine",
        host_bytes=host_b29,
        kern_bytes=kern_b29,
    )
    _setup_linux_r2_env(monkeypatch, pubkeys=pubkeys, manifest_path=MANIFEST_PATH)

    # 1. Same-size SHA-256 tamper on primary 'cn' -> RuntimeError, 0 artifact hits on 'r2'
    tampered_same_len = b"\x7fELF-BADXX-host-0029"
    assert len(tampered_same_len) == len(host_b29)
    env_bytes = _make_signed_envelope(doc_cn_r2, seed_v1)
    routes: dict[str, bytes] = {
        "https://releases.quantfunc.com/engine/latest_manifest.json": env_bytes,
        f"https://cn-edge.quantfunc.com/engine/{BUNDLED_VERSION}/linux/libquantfunc.so": tampered_same_len,
        f"https://releases.quantfunc.com/engine/{BUNDLED_VERSION}/linux/libquantfunc.so": host_b29,
    }
    hits: list[str] = []

    def _open(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        hits.append(url)
        body = routes[url]
        return _ScriptedResponse(url, [body], status=200, headers={"Content-Length": str(len(body)), "ETag": '"t1"'})

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open)

    with pytest.raises(RuntimeError, match="SHA-256"):
        qf_inst.install_engine(engine_dir=tmp_path / "tamper_sha", mirror="cn", source="auto")
    assert f"https://cn-edge.quantfunc.com/engine/{BUNDLED_VERSION}/linux/libquantfunc.so" in hits
    assert [u for u in hits if u.startswith(f"https://releases.quantfunc.com/engine/{BUNDLED_VERSION}/")] == []

    # 2. Oversize tamper on primary 'cn' -> RuntimeError, 0 artifact hits on 'r2'
    hits.clear()
    routes[f"https://cn-edge.quantfunc.com/engine/{BUNDLED_VERSION}/linux/libquantfunc.so"] = host_b29 + b"EXTRA"
    with pytest.raises(RuntimeError, match="exceeded expected size"):
        qf_inst.install_engine(engine_dir=tmp_path / "tamper_size", mirror="cn", source="auto")
    assert f"https://cn-edge.quantfunc.com/engine/{BUNDLED_VERSION}/linux/libquantfunc.so" in hits
    assert [u for u in hits if u.startswith(f"https://releases.quantfunc.com/engine/{BUNDLED_VERSION}/")] == []


def test_branch_b_resolve_so_path_without_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Branch B (no CUDA PyTorch): QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1 + QF_NATIVE_SO_PATH resolves target library."""
    monkeypatch.setattr(qf_inst, "_torch_cuda_major", lambda: None)
    monkeypatch.setattr(qf_inst, "_gpu_sm", lambda _dev=0: None)
    monkeypatch.setattr(qf_inst, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(
        qf_inst,
        "_engine_platform",
        lambda: {
            "key": "linux",
            "arches": ("x86_64", "AMD64"),
            "kernel": True,
            "hosts": {12: "libquantfunc-12.so", 13: "libquantfunc.so"},
        },
    )
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.setenv("QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN", "1")

    eng_dir = tmp_path / "branch_b_eng"
    pair_dir = eng_dir / "linux" / "0.0.28-sm89-cu13"
    pair_dir.mkdir(parents=True)
    target_so = pair_dir / "libquantfunc.so"
    target_so.write_bytes(b"\x7fELF")

    # Without QF_NATIVE_SO_PATH, resolve_so_path cannot auto-select without PyTorch CUDA
    with pytest.raises(RuntimeError):
        qf_inst.resolve_so_path(engine_dir=eng_dir)

    # With QF_NATIVE_SO_PATH + QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1, resolve_so_path & has_ready_so succeed
    monkeypatch.setenv("QF_NATIVE_SO_PATH", str(target_so))
    assert qf_inst.resolve_so_path(engine_dir=eng_dir) == str(target_so.resolve())
    assert qf_inst.has_ready_so(engine_dir=eng_dir) is True


# ── #27: Stage-2A Pinned Production Pubkey & Signed-Manifest Windows Authenticode Policy ──


def test_stage2a_pinned_pubkey_and_manifest_windows_authenticode_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify real pinned production key and fail-closed signed-manifest windows_authenticode enforcement."""
    expected_prod_hex = "2fe961c957bfbedb431f111b20c706d1156db7d95a0606e7b9cebafc4f7ea42b"
    assert qf_inst._MANIFEST_VERIFY_PUBKEYS["qf-manifest-ed25519-2026-v1"] == expected_prod_hex
    active_prod = qf_inst._active_manifest_verify_pubkeys()
    assert active_prod["qf-manifest-ed25519-2026-v1"] == bytes.fromhex(expected_prod_hex)

    # 1. _resolve_windows_authenticode_policy fail-closed unit matrix
    assert qf_inst._resolve_windows_authenticode_policy(None) == (True, "MYNDEER LLC")
    assert qf_inst._resolve_windows_authenticode_policy("bad") == (True, "MYNDEER LLC")
    assert qf_inst._resolve_windows_authenticode_policy({}) == (True, "MYNDEER LLC")
    for falsy_non_bool in (0, "", None, "false"):
        assert qf_inst._resolve_windows_authenticode_policy({"required": falsy_non_bool}) == (True, "MYNDEER LLC")
    assert qf_inst._resolve_windows_authenticode_policy({"required": True, "subject_org": "myndeer LLC"}) == (
        True,
        "myndeer LLC",
    )
    assert qf_inst._resolve_windows_authenticode_policy({"required": False, "subject_org": "myndeer LLC"}) == (
        False,
        "myndeer LLC",
    )
    for bad_org in ("", " MYNDEER LLC ", "MYNDEER\nLLC", "MYNDEER\x7fLLC", "MYNDEER\u2122", "A" * 129, 42):
        assert qf_inst._resolve_windows_authenticode_policy({"required": True, "subject_org": bad_org}) == (
            True,
            "MYNDEER LLC",
        )

    # 2. validate_engine_manifest fail-closed windows_authenticode validation
    base_doc = _make_populated_r2_manifest(engine_version="0.0.29")
    for bad_wa in (
        [],
        "true",
        {"required": 0},
        {"required": "false"},
        {"required": None},
        {"required": True, "require_chain": 0},
        {"required": True, "require_timestamp": "yes"},
        {"required": True, "require_chain": False},
        {"required": True, "require_timestamp": False},
        {"require_chain": False},  # omitted required defaults to True -> must reject
        {"require_timestamp": False},
        {"required": True, "subject_org": ""},
        {"required": True, "subject_org": " MYNDEER LLC "},
        {"required": True, "subject_org": "MYNDEER\nLLC"},
        {"required": True, "subject_org": "MYNDEER\u2122"},
        {"required": True, "subject_org": "A" * 129},
        {"required": True, "subject_org": 123},
    ):
        mut_doc = copy.deepcopy(base_doc)
        mut_doc["windows_authenticode"] = bad_wa
        with pytest.raises(ValueError, match="windows_authenticode"):
            qf_inst.validate_engine_manifest(mut_doc, require_hashes=True)

    # Valid required=False policy (allows require_chain/require_timestamp booleans) and omitted policy both validate
    doc_wa_false = copy.deepcopy(base_doc)
    doc_wa_false["windows_authenticode"] = {
        "required": False,
        "subject_org": "MYNDEER LLC",
        "require_chain": False,
        "require_timestamp": False,
    }
    qf_inst.validate_engine_manifest(doc_wa_false, require_hashes=True)

    doc_wa_omitted = copy.deepcopy(base_doc)
    doc_wa_omitted.pop("windows_authenticode", None)
    qf_inst.validate_engine_manifest(doc_wa_omitted, require_hashes=True)

    # 3. End-to-end Windows install enforcement (required=False skip, required=True + custom org, omitted fail-closed, legacy verify.json)
    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    test_pubkeys = {"qf-manifest-ed25519-2026-v1": pk_v1_hex}

    host_win = b"MZ-WIN-HOST-0029"
    kern_win = b"MZ-WIN-KERN-0029"
    monkeypatch.setattr(qf_inst, "_BIN_SUBDIR", "windows")
    monkeypatch.setattr(qf_inst, "_IS_WINDOWS", True)
    monkeypatch.setattr(qf_inst, "_install_lock", lambda _p: qf_inst.contextlib.nullcontext())
    monkeypatch.setattr(qf_inst, "engine_choice", lambda *_a, **_kw: (13, 89))
    monkeypatch.setattr(
        qf_inst,
        "_engine_platform",
        lambda: {
            "key": "win32",
            "arches": ("AMD64",),
            "kernel": True,
            "hosts": {12: "quantfunc-12.dll", 13: "quantfunc.dll"},
        },
    )
    monkeypatch.setattr(qf_inst.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", dict(test_pubkeys))
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(MANIFEST_PATH))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)
    monkeypatch.delenv("QF_ENGINE_BASE_URL", raising=False)

    host_cuda_leaks: list[str] = []
    monkeypatch.setattr(qf_inst, "_host_forbidden_cuda_pe", lambda _p: list(host_cuda_leaks))

    auth_calls: list[tuple[str, str]] = []
    auth_result: list[tuple[bool | None, str]] = [(True, "verified")]

    def _spy_win_auth(path: Any, *, expected_org: str = "MYNDEER LLC", **_kw: Any) -> tuple[bool | None, str]:
        auth_calls.append((Path(path).name, expected_org))
        return auth_result[0]

    monkeypatch.setattr(qf_inst, "verify_windows_authenticode", _spy_win_auth)

    active_routes: dict[str, bytes] = {
        f"https://releases.quantfunc.com/engine/{BUNDLED_VERSION}/windows/quantfunc.dll": host_win,
        f"https://releases.quantfunc.com/engine/{BUNDLED_VERSION}/windows/sm89/libquantfunc_kernels.dll": kern_win,
    }

    def _open_win(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        if url not in active_routes:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        body = active_routes[url]
        return _ScriptedResponse(url, [body], status=200, headers={"Content-Length": str(len(body)), "ETag": '"w1"'})

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open_win)

    # (a) Positive: signed manifest with windows_authenticode.required=False skips WinVerifyTrust
    doc_skip = _make_populated_r2_manifest(engine_version=BUNDLED_VERSION, host_bytes=host_win, kern_bytes=kern_win)
    doc_skip["windows_authenticode"] = {
        "required": False,
        "subject_org": "MYNDEER LLC",
        "require_chain": True,
        "require_timestamp": True,
    }
    active_routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = _make_signed_envelope(doc_skip, seed_v1)
    auth_calls.clear()
    res_skip = qf_inst.install_engine(engine_dir=tmp_path / "win_skip_ok")
    assert res_skip is not None and res_skip["version"] == BUNDLED_VERSION
    assert auth_calls == []

    # Even when required=False, PE zero-CUDA host import guard STILL enforces fail-closed!
    host_cuda_leaks[:] = ["cudart64_13.dll"]
    with pytest.raises(RuntimeError, match="zero CUDA PE imports"):
        qf_inst.install_engine(engine_dir=tmp_path / "win_skip_cuda_leak")
    host_cuda_leaks.clear()

    # (b) Negative & positive: signed manifest with required=True + custom org casing 'myndeer LLC'
    doc_req_custom = _make_populated_r2_manifest(engine_version=BUNDLED_VERSION, host_bytes=host_win, kern_bytes=kern_win)
    doc_req_custom["windows_authenticode"] = {
        "required": True,
        "subject_org": "myndeer LLC",
        "require_chain": True,
        "require_timestamp": True,
    }
    active_routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = _make_signed_envelope(
        doc_req_custom, seed_v1
    )
    auth_calls.clear()
    auth_result[0] = (True, "ok")
    res_custom = qf_inst.install_engine(engine_dir=tmp_path / "win_req_ok")
    assert res_custom is not None and res_custom["version"] == BUNDLED_VERSION
    assert len(auth_calls) == 2 and all(org == "myndeer LLC" for _n, org in auth_calls)

    # Rejects BOTH ok_auth is False AND ok_auth is None (fail-closed!)
    for bad_res in ((False, "bad signature"), (None, "UNVERIFIED: unavailable")):
        auth_calls.clear()
        auth_result[0] = bad_res
        with pytest.raises(RuntimeError, match="Windows Authenticode verification failed"):
            qf_inst.install_engine(engine_dir=tmp_path / f"win_req_fail_{bad_res[0]}")
        assert len(auth_calls) == 1 and auth_calls[0][1] == "myndeer LLC"

    # (c) Missing windows_authenticode in signed manifest defaults fail-closed to (True, 'MYNDEER LLC')
    doc_missing_wa = _make_populated_r2_manifest(engine_version=BUNDLED_VERSION, host_bytes=host_win, kern_bytes=kern_win)
    doc_missing_wa.pop("windows_authenticode", None)
    active_routes["https://releases.quantfunc.com/engine/latest_manifest.json"] = _make_signed_envelope(
        doc_missing_wa, seed_v1
    )
    auth_calls.clear()
    auth_result[0] = (False, "unsigned")
    with pytest.raises(RuntimeError, match="Windows Authenticode verification failed"):
        qf_inst.install_engine(engine_dir=tmp_path / "win_omitted_fail")
    assert len(auth_calls) == 1 and auth_calls[0][1] == "MYNDEER LLC"

    # (d) Host-only Windows path (kernel=None) in _verify_and_commit_installed_pair still enforces Authenticode
    ho_bin = tmp_path / "win_host_only_bin"
    ho_pair = ho_bin / "0.0.29-sm89-cu13"
    ho_pair.mkdir(parents=True)
    ho_part = ho_pair / ".quantfunc.dll.part-test"
    ho_part.write_bytes(host_win)
    auth_calls.clear()
    auth_result[0] = (False, "unsigned host-only")
    with pytest.raises(RuntimeError, match="Windows Authenticode verification failed"):
        qf_inst._verify_and_commit_installed_pair(
            bin_dir=str(ho_bin),
            pair=str(ho_pair),
            marker=str(ho_bin / ".engine-sm89-cu13.json"),
            m={"version": "0.0.29", "set": "sm89", "cuda": 13, "sms": [89], "host": "quantfunc.dll", "kernel": None, "sha256": {}},
            order=["quantfunc.dll"],
            part_by_name={"quantfunc.dll": str(ho_part)},
            have=None,
            known_bad=None,
            engine_dir=tmp_path / "win_host_only_eng",
            host="quantfunc.dll",
            kernel=None,
            version="0.0.29",
            gpu_set="sm89",
            major=13,
            sms=[89],
            authenticode_policy=None,
        )
    assert len(auth_calls) == 1 and auth_calls[0][1] == "MYNDEER LLC"

    # (e) Retired legacy unsigned version.json/verify.json server fails closed with zero legacy hits
    legacy_base = "https://10.0.0.60/legacy"
    legacy_hits: list[str] = []

    def _open_legacy_only(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        legacy_hits.append(url)
        if url.endswith(("/version.json", "/verify.json", "/sets.json")):
            body = b'{"schema": 1}'
            return _ScriptedResponse(url, [body], status=200, headers={"Content-Length": str(len(body)), "ETag": '"l1"'})
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open_legacy_only)
    pending_win_mf = tmp_path / "pending_win.json"
    pending_win_doc = copy.deepcopy(doc_skip)
    pending_win_doc["status"] = "PENDING_STAGE1_RELEASE"
    pending_win_mf.write_text(json.dumps(pending_win_doc), encoding="utf-8")
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(pending_win_mf))
    with pytest.raises(RuntimeError, match="retired"):
        qf_inst.install_engine(engine_dir=tmp_path / "win_legacy_fail", base_url=legacy_base, allow_private_mirror=True)
    assert legacy_hits == [f"{legacy_base}/latest_manifest.json"]
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(MANIFEST_PATH))
    monkeypatch.setattr(qf_inst, "_engine_http_open", _open_win)

    # (f) AST mutation kill: deleting `ok_auth is not True` guard in _verify_and_commit_installed_pair breaks enforcement
    mut_wa = _load_mutated_installer(
        "_verify_and_commit_installed_pair",
        lambda n: ast.unparse(n.test) == "ok_auth is not True",
    )
    mut_wa._BIN_SUBDIR = "windows"
    mut_wa._IS_WINDOWS = True
    mut_wa._host_forbidden_cuda_pe = lambda _p: []
    mut_wa.verify_windows_authenticode = lambda _p, expected_org="MYNDEER LLC": (False, "forged")
    mut_eng = tmp_path / "mut_wa_eng"
    mut_bin = mut_eng / "windows"
    mut_pair = mut_bin / "0.0.29-sm89-cu13"
    mut_pair.mkdir(parents=True)
    mut_h = mut_pair / ".quantfunc.dll.part-m"
    mut_k = mut_pair / ".libquantfunc_kernels.dll.part-m"
    mut_h.write_bytes(host_win)
    mut_k.write_bytes(kern_win)
    mut_m = {
        "version": "0.0.29",
        "set": "sm89",
        "cuda": 13,
        "sms": [89],
        "host": "quantfunc.dll",
        "kernel": "libquantfunc_kernels.dll",
        "sha256": {
            "quantfunc.dll": hashlib.sha256(host_win).hexdigest(),
            "libquantfunc_kernels.dll": hashlib.sha256(kern_win).hexdigest(),
        },
    }
    res_mut_wa = mut_wa._verify_and_commit_installed_pair(
        bin_dir=str(mut_bin),
        pair=str(mut_pair),
        marker=str(mut_bin / ".engine-sm89-cu13.json"),
        m=mut_m,
        order=["libquantfunc_kernels.dll", "quantfunc.dll"],
        part_by_name={"quantfunc.dll": str(mut_h), "libquantfunc_kernels.dll": str(mut_k)},
        have=None,
        known_bad=None,
        engine_dir=mut_eng,
        host="quantfunc.dll",
        kernel="libquantfunc_kernels.dll",
        version="0.0.29",
        gpu_set="sm89",
        major=13,
        sms=[89],
        authenticode_policy={"required": True, "subject_org": "MYNDEER LLC"},
    )
    assert res_mut_wa["version"] == "0.0.29"


# ── Track 5a: ModelScope plugin / verify.json Sunset & Hardening ─────────────


def test_sdk_real_package_bundled_manifest_and_downgrade_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5a-02 & M-5a-1: Do NOT monkeypatch _ENGINE_MANIFEST_PATH — verify real packaged path & 0.0.30 floor."""
    from quantfunc.native._installer import manifest as m_mod

    expected_path = (REPO_ROOT / "quantfunc" / "native" / "engine_manifest.json").resolve()
    assert Path(qf_inst._ENGINE_MANIFEST_PATH).resolve() == expected_path
    assert expected_path.is_file()

    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    monkeypatch.setattr(qf_inst, "_BIN_SUBDIR", "linux")
    monkeypatch.setattr(qf_inst, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(qf_inst, "_driver_cuda_major", lambda: 13)
    monkeypatch.setattr(qf_inst, "_gpu_sm", lambda idx=0: 89)
    monkeypatch.setattr(qf_inst.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(qf_inst, "engine_choice", lambda *_a, **_kw: (13, 89))
    monkeypatch.setattr(qf_inst, "_MANIFEST_VERIFY_PUBKEYS", {"qf-manifest-ed25519-2026-v1": pk_v1_hex})
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.delenv("QF_ENGINE_BASE_URL", raising=False)

    # 1. Offline mode loads real bundled manifest (not ABSENT) with 0 HTTP calls
    monkeypatch.setenv("QF_ENGINE_OFFLINE_MANIFEST", "1")
    http_hits: list[str] = []
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u, **_kw: (http_hits.append(u), (_ for _ in ()).throw(AssertionError(u)))[1],
    )
    upd_off = qf_inst.check_engine_update(engine_dir=tmp_path / "real_off")
    assert upd_off.manifest_source == "bundled" and upd_off.latest_version == BUNDLED_VERSION
    assert http_hits == []
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)

    # 2. Enterprise 404 falls back to real bundled manifest (non-None, 0 version.json requests)
    corp_base = "https://10.0.0.77/corp"
    corp_hits: list[str] = []

    def _corp_404(url: str, **_kw: Any) -> Any:
        corp_hits.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(qf_inst, "_engine_http_open", _corp_404)
    upd_corp = qf_inst.check_engine_update(
        engine_dir=tmp_path / "real_corp", base_url=corp_base, allow_private_mirror=True
    )
    assert upd_corp.manifest_source == "bundled" and upd_corp.latest_version == BUNDLED_VERSION
    assert corp_hits == [f"{corp_base}/latest_manifest.json"]

    # 3. Fresh install rejects validly signed 0.0.29 envelope against real bundled 0.0.30 floor
    doc_29 = _make_populated_r2_manifest(engine_version="0.0.29")
    env_29 = _make_signed_envelope(doc_29, seed_v1)
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u, **_kw: _ScriptedResponse(u, [env_29], status=200, headers={"Content-Length": str(len(env_29))}),
    )
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst.install_engine(engine_dir=tmp_path / "real_floor")

    # 4. Mutation M-5a-1: reverting _ENGINE_MANIFEST_PATH to parents[0] breaks offline & bypasses 0.0.30 floor
    broken_path = str(Path(m_mod.__file__).resolve().parent / "engine_manifest.json")
    assert not Path(broken_path).exists()
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", broken_path)
    monkeypatch.setenv("QF_ENGINE_OFFLINE_MANIFEST", "1")
    with pytest.raises(RuntimeError, match="ABSENT"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "mut_m5a1")
    monkeypatch.delenv("QF_ENGINE_OFFLINE_MANIFEST", raising=False)
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u, **_kw: _ScriptedResponse(u, [env_29], status=200, headers={"Content-Length": str(len(env_29))}),
    )
    upd_mut = qf_inst.check_engine_update(engine_dir=tmp_path / "mut_m5a1_floor")
    assert upd_mut.latest_version == "0.0.29"


def test_offline_strict_zero_outbound_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5a-03 & M-5a-2: Complete cache succeeds offline; missing/corrupt/force fail closed with 0 HTTP & byte-identical assets."""
    host_b = b"\x7fELF-offline-host-0030"
    kern_b = b"\x7fELF-offline-kern-0030"
    doc_30 = _make_populated_r2_manifest(engine_version="0.0.30", host_bytes=host_b, kern_bytes=kern_b)
    mf_path = tmp_path / "mf30.json"
    mf_path.write_text(json.dumps(doc_30), encoding="utf-8")
    _setup_linux_r2_env(monkeypatch, pubkeys={"qf-manifest-ed25519-2026-v1": _RFC8032_VECTORS[0][1]}, manifest_path=mf_path)

    routes = {
        "https://releases.quantfunc.com/engine/0.0.30/linux/libquantfunc.so": host_b,
        "https://releases.quantfunc.com/engine/0.0.30/linux/sm89/libquantfunc_kernels.so": kern_b,
    }
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u, **_kw: _ScriptedResponse(u, [routes[u]], status=200, headers={"Content-Length": str(len(routes[u]))}),
    )
    eng_ok = tmp_path / "off_ok"
    installed = qf_inst.install_engine(engine_dir=eng_ok, version="0.0.30")
    assert installed is not None and installed["version"] == "0.0.30"

    http_calls: list[str] = []
    monkeypatch.setattr(
        qf_inst,
        "_engine_http_open",
        lambda u, **_kw: (http_calls.append(u), (_ for _ in ()).throw(AssertionError(f"HTTP prohibited: {u}")))[1],
    )
    monkeypatch.setenv("QF_ENGINE_OFFLINE_MANIFEST", "1")

    # 1. Complete matching local cache succeeds offline with 0 HTTP calls
    marker_ok = eng_ok / "linux" / ".engine-sm89-cu13.json"
    host_ok = eng_ok / "linux" / "0.0.30-sm89-cu13" / "libquantfunc.so"
    kern_ok = eng_ok / "linux" / "0.0.30-sm89-cu13" / "libquantfunc_kernels.so"
    marker_bytes_before = marker_ok.read_bytes()
    host_bytes_before = host_ok.read_bytes()
    kern_bytes_before = kern_ok.read_bytes()

    reused = qf_inst.install_engine(engine_dir=eng_ok)
    assert reused is not None and reused["version"] == "0.0.30"
    assert http_calls == []
    assert marker_ok.read_bytes() == marker_bytes_before

    # 2. force=True fails closed with 0 HTTP, 0 .part files, byte-identical assets & marker
    with pytest.raises(RuntimeError, match="Offline manifest mode"):
        qf_inst.install_engine(engine_dir=eng_ok, force=True)
    assert http_calls == []
    assert host_ok.read_bytes() == host_bytes_before
    assert kern_ok.read_bytes() == kern_bytes_before
    assert marker_ok.read_bytes() == marker_bytes_before
    assert not list(eng_ok.rglob("*.part-*"))

    # 3. Missing local cache fails closed with 0 HTTP and 0 .so/.dll/.part artifacts (only .lock allowed)
    eng_empty = tmp_path / "off_empty"
    with pytest.raises(RuntimeError, match="Offline manifest mode"):
        qf_inst.install_engine(engine_dir=eng_empty)
    assert http_calls == []
    artifacts = [
        p for p in eng_empty.rglob("*") if p.is_file() and p.name != ".engine-install.lock"
    ]
    assert artifacts == []

    # 4. Corrupt cached file fails closed with 0 HTTP, 0 .part files, byte-identical corrupt file & marker
    corrupt_bytes = b"\x7fELF-CORRUPTED-OFFLINE"
    kern_ok.write_bytes(corrupt_bytes)
    with pytest.raises(RuntimeError, match="Offline manifest mode"):
        qf_inst.install_engine(engine_dir=eng_ok)
    assert http_calls == []
    assert kern_ok.read_bytes() == corrupt_bytes
    assert host_ok.read_bytes() == host_bytes_before
    assert marker_ok.read_bytes() == marker_bytes_before
    assert not list(eng_ok.rglob("*.part-*"))

    # 5. Mutation M-5a-2: removing `if eff_offline:` gate in _install_pair_from_manifest attempts outbound HTTP
    mut_dl = _load_mutated_installer(
        "_install_pair_from_manifest",
        lambda n: ast.unparse(n.test) == "eff_offline",
    )
    mut_hits: list[str] = []
    mut_dl._engine_fetch_to = lambda u, *_a, **_kw: (mut_hits.append(u), (_ for _ in ()).throw(RuntimeError("hit net")))[1]
    plan = qf_inst.resolve_manifest_release(doc_30, plat_key="linux", major=13, sm=89)
    assert plan is not None
    with pytest.raises(RuntimeError, match="hit net"):
        mut_dl._install_pair_from_manifest(
            str(eng_empty / "linux"),
            force=False,
            engine_dir=eng_empty,
            manifest_release=plan,
            offline=True,
        )
    assert len(mut_hits) == 1


def test_cn_download_order_and_r2_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5a-04: Track envelope_reqs vs asset_reqs, verify forced CN actual fetch success & CN->R2 failover."""
    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    host_b = b"\x7fELF-cn-host-0031"
    kern_b = b"\x7fELF-cn-kern-0031"
    cn_base = "https://cn-edge.quantfunc.com/engine"
    r2_base = "https://releases.quantfunc.com/engine"
    doc_cn = _make_populated_r2_manifest(engine_version="0.0.31", cn_base=cn_base, host_bytes=host_b, kern_bytes=kern_b)
    env_cn = _make_signed_envelope(doc_cn, seed_v1)

    pending_mf = tmp_path / "pending.json"
    pend_doc = copy.deepcopy(doc_cn)
    pend_doc["status"] = "PENDING_STAGE1_RELEASE"
    pending_mf.write_text(json.dumps(pend_doc), encoding="utf-8")
    _setup_linux_r2_env(monkeypatch, pubkeys={"qf-manifest-ed25519-2026-v1": pk_v1_hex}, manifest_path=pending_mf)

    envelope_reqs: list[str] = []
    asset_reqs: list[str] = []
    cn_fail = {"on": False}

    def _open(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        if url.endswith(("/latest_manifest.json", "/signed_manifest.json")):
            envelope_reqs.append(url)
            if url == f"{r2_base}/latest_manifest.json":
                return _ScriptedResponse(url, [env_cn], status=200, headers={"Content-Length": str(len(env_cn))})
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        asset_reqs.append(url)
        if cn_fail["on"] and url.startswith(cn_base):
            raise urllib.error.HTTPError(url, 503, "CN down", {}, None)
        if url.endswith("/libquantfunc.so"):
            return _ScriptedResponse(url, [host_b], status=200, headers={"Content-Length": str(len(host_b))})
        if url.endswith("/libquantfunc_kernels.so"):
            return _ScriptedResponse(url, [kern_b], status=200, headers={"Content-Length": str(len(kern_b))})
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open)

    # 1. Forced --source cn actually fetches both assets from cn_base and succeeds (0 asset hits to r2)
    eng_cn = tmp_path / "cn_direct"
    res_cn = qf_inst.install_engine(engine_dir=eng_cn, source="cn")
    assert res_cn is not None and res_cn["version"] == "0.0.31"
    assert envelope_reqs == [f"{r2_base}/latest_manifest.json"]
    assert asset_reqs == [
        f"{cn_base}/0.0.31/linux/libquantfunc.so",
        f"{cn_base}/0.0.31/linux/sm89/libquantfunc_kernels.so",
    ]
    assert (eng_cn / "linux" / "0.0.31-sm89-cu13" / "libquantfunc.so").read_bytes() == host_b

    # 2. --source auto --mirror cn tries CN first then fails over cleanly to R2
    envelope_reqs.clear()
    asset_reqs.clear()
    cn_fail["on"] = True
    monkeypatch.setattr("time.sleep", lambda _s: None)
    eng_fo = tmp_path / "cn_failover"
    res_fo = qf_inst.install_engine(engine_dir=eng_fo, source="auto", mirror="cn")
    assert res_fo is not None and res_fo["version"] == "0.0.31"
    assert envelope_reqs == [f"{r2_base}/latest_manifest.json"]
    assert asset_reqs[0] == f"{cn_base}/0.0.31/linux/libquantfunc.so"
    assert f"{r2_base}/0.0.31/linux/libquantfunc.so" in asset_reqs
    assert f"{r2_base}/0.0.31/linux/sm89/libquantfunc_kernels.so" in asset_reqs


def test_custom_404_ver_match_private_env_and_resolve_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5a-05/06/M-5a-3/M-5a-4: Exact 3 URL trajectories, non-404 fail-closed, env priority & resolve_manifest_release conflict."""
    seed_v1 = bytes.fromhex(_RFC8032_VECTORS[0][0])
    pk_v1_hex = _RFC8032_VECTORS[0][1]
    host_b = b"\x7fELF-corp-host-0030"
    kern_b = b"\x7fELF-corp-kern-0030"
    doc_30 = _make_populated_r2_manifest(engine_version="0.0.30", host_bytes=host_b, kern_bytes=kern_b)
    mf_30 = tmp_path / "bundled30.json"
    mf_30.write_text(json.dumps(doc_30), encoding="utf-8")
    _setup_linux_r2_env(monkeypatch, pubkeys={"qf-manifest-ed25519-2026-v1": pk_v1_hex}, manifest_path=mf_30)

    corp_base = "https://10.0.0.88/corp"
    requested: list[str] = []
    fault_mode: dict[str, Any] = {"exc": None}

    def _open(url: str, headers: dict[str, str] | None = None) -> _ScriptedResponse:
        requested.append(url)
        if fault_mode["exc"] is not None:
            raise fault_mode["exc"]
        if url.endswith(("/latest_manifest.json", "/signed_manifest.json")):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if url == f"{corp_base}/0.0.30/linux/libquantfunc.so":
            return _ScriptedResponse(url, [host_b], status=200, headers={"Content-Length": str(len(host_b))})
        if url == f"{corp_base}/0.0.30/linux/sm89/libquantfunc_kernels.so":
            return _ScriptedResponse(url, [kern_b], status=200, headers={"Content-Length": str(len(kern_b))})
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(qf_inst, "_engine_http_open", _open)

    # Trajectory 1: omitted target_version -> first request /latest_manifest.json -> 404 -> bundled 0.0.30
    requested.clear()
    chk1 = qf_inst.check_engine_update(engine_dir=tmp_path / "t1", base_url=corp_base, allow_private_mirror=True)
    assert requested == [f"{corp_base}/latest_manifest.json"]
    assert chk1.manifest_source == "bundled" and chk1.latest_version == "0.0.30"

    # Trajectory 2: explicit matching version="0.0.30" -> first request /0.0.30/signed_manifest.json -> 404 -> bundled 0.0.30
    requested.clear()
    inst2 = qf_inst.install_engine(
        engine_dir=tmp_path / "t2", base_url=corp_base, allow_private_mirror=True, version="0.0.30"
    )
    assert requested[0] == f"{corp_base}/0.0.30/signed_manifest.json"
    assert inst2 is not None and inst2["version"] == "0.0.30"
    assert f"{corp_base}/0.0.30/linux/libquantfunc.so" in requested

    # Trajectory 3: explicit mismatching version="0.0.18" -> first request /0.0.18/signed_manifest.json -> 404 -> fail closed!
    requested.clear()
    eng3 = tmp_path / "t3"
    with pytest.raises(EngineNotInstallable, match="0\\.0\\.18"):
        qf_inst.install_engine(engine_dir=eng3, base_url=corp_base, allow_private_mirror=True, version="0.0.18")
    assert requested == [f"{corp_base}/0.0.18/signed_manifest.json"]
    assert not list(eng3.rglob("*.so")) and not list(eng3.rglob("*.part-*"))

    # Non-404 custom mirror faults (IncompleteRead(404), URLError("port 4040"), 500, 503, TimeoutError) -> fail closed with fetch error (NOT "retired")
    for non404 in (
        http.client.IncompleteRead(b"x" * 404, 1000),
        urllib.error.URLError("timeout on port 4040"),
        urllib.error.HTTPError(f"{corp_base}/latest_manifest.json", 500, "Internal Server Error", {}, None),
        urllib.error.HTTPError(f"{corp_base}/latest_manifest.json", 503, "Unavailable", {}, None),
        TimeoutError("timed out"),
    ):
        fault_mode["exc"] = non404
        eng_nf = tmp_path / f"nf_{type(non404).__name__}_{getattr(non404, 'code', 'err')}"
        with pytest.raises(
            RuntimeError, match=r"Failed to fetch signed engine manifest from custom mirror"
        ) as exc_nf:
            qf_inst.install_engine(engine_dir=eng_nf, base_url=corp_base, allow_private_mirror=True)
        assert "retired" not in str(exc_nf.value).lower()
        assert not list(eng_nf.rglob("*.so")) and not list(eng_nf.rglob("*.part-*"))
    fault_mode["exc"] = None

    # Env priority chain: QF_ENGINE_BASE_URL + QF_ALLOW_PRIVATE_MIRROR, overridden by explicit base_url
    monkeypatch.setenv("QF_ENGINE_BASE_URL", "https://10.0.0.99/env-corp")
    monkeypatch.setenv("QF_ALLOW_PRIVATE_MIRROR", "1")
    monkeypatch.setenv("QF_ENGINE_MIRROR", "cn")
    requested.clear()
    qf_inst.check_engine_update(engine_dir=tmp_path / "env_prio1")
    assert requested == ["https://10.0.0.99/env-corp/latest_manifest.json"]
    requested.clear()
    qf_inst.check_engine_update(engine_dir=tmp_path / "env_prio2", base_url=corp_base)
    assert requested == [f"{corp_base}/latest_manifest.json"]
    monkeypatch.delenv("QF_ENGINE_BASE_URL", raising=False)
    monkeypatch.delenv("QF_ALLOW_PRIVATE_MIRROR", raising=False)
    monkeypatch.delenv("QF_ENGINE_MIRROR", raising=False)

    # SDK resolve_manifest_release(manifest=..., target_version=...) mismatch returns None (no breaking signature change)
    assert qf_inst.resolve_manifest_release(doc_30, plat_key="linux", major=13, sm=89, target_version="0.0.18") is None
    assert qf_inst.resolve_manifest_release(doc_30, plat_key="linux", major=13, sm=89, target_version="0.0.30") is not None

    # Official R2 latest (version=None) 503/timeout STILL falls back to bundled 0.0.30 (anti-downgrade protected)
    fault_mode["exc"] = urllib.error.HTTPError("https://releases.quantfunc.com/engine/latest_manifest.json", 503, "Down", {}, None)
    chk_off_503 = qf_inst.check_engine_update(engine_dir=tmp_path / "r2_503")
    assert chk_off_503.manifest_source == "bundled" and chk_off_503.latest_version == "0.0.30"
    fault_mode["exc"] = TimeoutError("r2 timeout")
    chk_off_to = qf_inst.check_engine_update(engine_dir=tmp_path / "r2_to")
    assert chk_off_to.manifest_source == "bundled" and chk_off_to.latest_version == "0.0.30"

    # Official R2 explicit target_version 503/timeout fails closed with fetch error (NOT "retired")
    fault_mode["exc"] = urllib.error.HTTPError("https://releases.quantfunc.com/engine/0.0.99/signed_manifest.json", 503, "Down", {}, None)
    with pytest.raises(RuntimeError, match=r"Failed to fetch signed engine manifest for requested version 0\.0\.99"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "r2_ver_503", version="0.0.99")
    fault_mode["exc"] = TimeoutError("r2 timeout")
    with pytest.raises(RuntimeError, match=r"Failed to fetch signed engine manifest for requested version 0\.0\.99"):
        qf_inst.check_engine_update(engine_dir=tmp_path / "r2_ver_to", version="0.0.99")
    fault_mode["exc"] = None

    # Truncated marker sha256 dict (missing kernel entry) MUST NOT pass offline cache reuse
    trunc_dir = tmp_path / "trunc_marker_offline"
    bin_dir = trunc_dir / "bin" / "linux"
    bin_dir.mkdir(parents=True, exist_ok=True)
    host_name = "libquantfunc_linux_x86_64.so"
    kern_name = "libquantfunc_kernels_sm89.so"
    host_bytes = b"HOST"
    kern_bytes = b"KERN"
    (bin_dir / host_name).write_bytes(host_bytes)
    (bin_dir / kern_name).write_bytes(kern_bytes)
    marker = bin_dir / ".engine-all-cu13.json"
    marker.write_text(
        json.dumps(
            {
                "version": "0.0.30",
                "sha256": {host_name: hashlib.sha256(host_bytes).hexdigest()},
                "sms": [89],
            }
        ),
        encoding="utf-8",
    )
    fake_release = {
        "version": "0.0.30",
        "gpu_set": "all",
        "cuda_major": 13,
        "sms": [89],
        "host": {"filename": host_name, "sha256": hashlib.sha256(host_bytes).hexdigest(), "url": "https://x/h"},
        "kernel": {"filename": kern_name, "sha256": hashlib.sha256(kern_bytes).hexdigest(), "url": "https://x/k"},
    }
    from quantfunc.native._installer import download as d_mod

    with pytest.raises(RuntimeError, match=r"(?i)offline"):
        d_mod._install_pair_from_manifest(
            str(bin_dir),
            manifest_release=fake_release,
            engine_dir=str(trunc_dir),
            force=False,
            offline=True,
        )

    # Mutation M-5a-4: removing _assert_no_bundled_downgrade from _try_bundled_custom_fallback allows 0.0.32 -> 0.0.30
    with pytest.raises(RuntimeError, match="downgrade"):
        qf_inst._try_bundled_custom_fallback(
            plat_key="linux", major=13, sm=89, mirror="global", source="auto",
            custom_base=corp_base, allow_private_mirror=True, target_version=None, installed_ver="0.0.32",
        )
    from quantfunc.native._installer import manifest as m_mod
    src_m = Path(m_mod.__file__).read_text(encoding="utf-8")
    tree_m = ast.parse(src_m)
    mut_count = 0
    for node in ast.walk(tree_m):
        if isinstance(node, ast.FunctionDef) and node.name == "_try_bundled_custom_fallback":
            for sub in ast.walk(node):
                if isinstance(sub, ast.If) and ast.unparse(sub.test) == "plan is not None":
                    sub.body = [ast.Pass()]
                    mut_count += 1
    assert mut_count == 1
    ast.fix_missing_locations(tree_m)
    ns_m = dict(m_mod.__dict__)
    exec(compile(tree_m, m_mod.__file__, "exec"), ns_m)
    ns_m["_ENGINE_MANIFEST_PATH"] = str(mf_30)
    res_mut = ns_m["_try_bundled_custom_fallback"](
        plat_key="linux", major=13, sm=89, mirror="global", source="auto",
        custom_base=corp_base, allow_private_mirror=True, target_version=None, installed_ver="0.0.32",
    )
    assert res_mut is not None and res_mut["version"] == "0.0.30"


def test_sunset_zero_legacy_symbols_and_sources() -> None:
    """5a-08: Verify deleted legacy symbols are absent, retained symbols exist, and prod .py has zero legacy literals."""
    from quantfunc.native._installer import download as d_mod
    from quantfunc.native._installer import manifest as m_mod

    deleted = (
        "_engine_http_get",
        "_engine_pick_version",
        "_manifest_key",
        "_resolve_kernel_for_set",
        "_engine_sets",
        "_install_addons",
        "_validate_release_version",
        "_check_engine_update_from_source",
        "_install_pair",
        "_ENGINE_ADDON_RE",
        "_ENGINE_VERIFY_SCHEMA_MAX",
    )
    for mod in (qf_inst, m_mod, d_mod):
        for sym in deleted:
            assert not hasattr(mod, sym), f"{mod.__name__} must not define {sym}"
    for retained in ("_cleanup_stale", "start_engine_install", "_engine_compat_version"):
        assert hasattr(qf_inst, retained), f"retained symbol missing: {retained}"

    forbidden = ("verify.json", "QuantFunc/plugin", "QuantFunc/Plugin", "sets.json", "legacy_fallback", "CUSTOM_LEGACY_")
    for py_path in (REPO_ROOT / "quantfunc").rglob("*.py"):
        text = py_path.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in text, f"forbidden legacy literal {tok!r} found in {py_path}"


def test_resolve_effective_manifest_no_pubkeys_explicit_version_no_unbound_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CR R2: empty _active_manifest_verify_pubkeys with target_version fails closed without UnboundLocalError."""
    from quantfunc.native._installer import manifest as m_mod

    monkeypatch.setattr(m_mod, "_active_manifest_verify_pubkeys", lambda: {})
    with pytest.raises(RuntimeError, match="retired"):
        m_mod._resolve_effective_manifest(
            plat_key="linux",
            major=13,
            sm=89,
            mirror="global",
            source="auto",
            base_url=None,
            allow_private_mirror=False,
            target_version="0.0.99",
            installed_ver=None,
        )


def test_r2_dynamic_bundled_version_bump_to_0031_zero_hardcoded_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 #5: Simulating a bundled engine_manifest.json bump to '0.0.31' stays 100% green without SDK code edits."""
    doc_31 = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    old_ver = str(doc_31["engine_version"])
    raw_31 = json.dumps(doc_31).replace(old_ver, "0.0.31")
    mf_31 = tmp_path / "engine_manifest_0031.json"
    mf_31.write_text(raw_31, encoding="utf-8")

    loaded_31 = qf_inst.load_engine_manifest(mf_31)
    assert loaded_31["engine_version"] == "0.0.31"

    # Real dual-mirror tamper + no-pubkeys tests remain green when MANIFEST_PATH & BUNDLED_VERSION switch to 0.0.31
    with monkeypatch.context() as mp:
        mp.setattr(sys.modules[__name__], "MANIFEST_PATH", mf_31)
        mp.setattr(sys.modules[__name__], "BUNDLED_VERSION", "0.0.31")
        test_dual_mirror_cn_r2_tamper_zero_fallback(tmp_path / "sim31_tamper", mp)
        test_resolve_effective_manifest_no_pubkeys_explicit_version_no_unbound_local(mp)
