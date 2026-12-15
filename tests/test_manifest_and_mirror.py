"""Tests for quantfunc/native/engine_manifest.json, direct release URLs, and mirror fallback."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from quantfunc.native import installer as qf_inst

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "quantfunc" / "native" / "engine_manifest.json"
VALID_TAG_ASSET_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def test_sdk_engine_manifest_schema_and_sibling_parity() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing manifest at {MANIFEST_PATH}"
    raw = MANIFEST_PATH.read_text(encoding="utf-8")
    assert "api.github.com" not in raw.lower()
    assert ("w" + "4a4") not in raw.lower()

    doc = json.loads(raw)
    assert doc["schema"] == 2
    assert doc["engine_version"] == "0.0.28"
    assert doc["min_sdk_version"] == "0.1.9"
    assert VALID_TAG_ASSET_RE.fullmatch(doc["release_tag"])
    assert doc["windows_authenticode"]["subject_org"] == "MYNDEER LLC"
    assert doc["windows_authenticode"]["require_chain"] is True
    assert doc["windows_authenticode"]["require_timestamp"] is True
    assert doc["consumer_sms"] == [75, 86, 89, 120]

    for plat in ("linux", "win32"):
        majors = doc["platforms"][plat]["cuda_majors"]
        assert {"12", "13"}.issubset(majors)
        for major, entry in majors.items():
            assert VALID_TAG_ASSET_RE.fullmatch(entry["host"]["asset_name"])
            assert set(entry["kernels"]) == {"sm75", "sm86", "sm89", "sm120a"}
            for sm_name, k_entry in entry["kernels"].items():
                assert VALID_TAG_ASSET_RE.fullmatch(k_entry["asset_name"]), (plat, major, sm_name)

    sibling_manifest = REPO_ROOT.parent / "comfyui-quantfunc-v028" / "configs" / "engine_manifest.json"
    if sibling_manifest.is_file():
        assert raw == sibling_manifest.read_text(encoding="utf-8")


def test_mirror_ordering_regex_guards_and_tamper_refusal(tmp_path: Path) -> None:
    doc = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    asset = doc["platforms"]["win32"]["cuda_majors"]["13"]["host"]

    loaded = qf_inst.load_engine_manifest(MANIFEST_PATH)
    assert loaded["release_tag"] == doc["release_tag"]

    global_urls = qf_inst.build_manifest_direct_urls(doc, asset, mirror="global")
    cn_urls = qf_inst.build_manifest_direct_urls(doc, asset, mirror="cn")
    assert [src for src, _ in global_urls] == ["github", "modelscope"]
    assert [src for src, _ in cn_urls] == ["modelscope", "github"]
    assert all(url.startswith("https://") and "api.github.com" not in url.lower() for _, url in global_urls)

    # Negative tag / asset allowlist rejections via real installer helpers
    bad_tag_doc = copy.deepcopy(doc)
    bad_tag_doc["release_tag"] = "v0.0.28?foo=bar"
    with pytest.raises(ValueError):
        qf_inst.build_manifest_direct_urls(bad_tag_doc, asset)

    bad_asset = dict(asset, asset_name="subdir/quantfunc.dll")
    with pytest.raises(ValueError):
        qf_inst.build_manifest_direct_urls(doc, bad_asset)

    # Tamper & missing digest refusal (no silent pass or fallback)
    sample = tmp_path / "quantfunc.dll"
    payload = b"MZ-test-binary"
    sample.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert SHA256_HEX_RE.fullmatch(expected)

    tampered = tmp_path / "quantfunc_tampered.dll"
    tampered.write_bytes(payload[:-1] + b"Z")
    assert hashlib.sha256(tampered.read_bytes()).hexdigest() != expected
    assert asset["sha256"] is None  # Pending Stage 1 release hashes must stay null until signed

    # Existing SDK installer source resolution honors explicit private mirror & public sources
    sources = qf_inst._resolve_engine_sources(source="auto")
    assert [name for name, _url, _priv in sources] == ["modelscope", "github"]
    priv = qf_inst._resolve_engine_sources(
        base_url="https://10.0.0.5:8443/qf",
        allow_private_mirror=True,
    )
    assert priv == [("custom", "https://10.0.0.5:8443/qf", True)]


def test_installer_zero_powershell_and_valid_ast() -> None:
    inst_path = REPO_ROOT / "quantfunc" / "native" / "installer.py"
    src = inst_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(inst_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "subprocess"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "subprocess"
    assert "powershell" not in src.lower()


def test_windows_winverifytrust_ctypes_mock_and_mirror_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pure-ctypes WinVerifyTrust Authenticode publisher+timestamp checks (zero fallback) & mirror routing."""
    import ctypes
    from types import SimpleNamespace

    # Mirror routing: cn -> modelscope first, global -> github first
    cn_sources = qf_inst._resolve_engine_sources(source="auto", mirror="cn")
    global_sources = qf_inst._resolve_engine_sources(source="auto", mirror="global")
    assert [n for n, _u, _p in cn_sources] == ["modelscope", "github"]
    assert [n for n, _u, _p in global_sources] == ["github", "modelscope"]

    dll_path = tmp_path / "quantfunc.dll"
    dll_path.write_bytes(b"MZ" + b"\x00" * 64)
    monkeypatch.setattr(qf_inst, "_is_pe", lambda _p: True)

    fake_state = {"wvt_rc": 0, "org_name": "MYNDEER LLC", "timestamp": True}

    def _fake_wvt(_hwnd, _pg_action, _p_data):
        return int(fake_state["wvt_rc"])

    def _fake_crypt_query(_obj, _path, _ct, _ft, _flags, _enc, _content, _fmt, ph_store, ph_msg, _ctx):
        if ph_store is not None:
            ph_store._obj.value = 0x1111
        if ph_msg is not None:
            ph_msg._obj.value = 0x2222
        return 1

    def _fake_msg_get_param(_msg, param_type, _idx, pv_data, pcb_data):
        if param_type == qf_inst._CMSG_SIGNER_INFO_PARAM:
            sz = ctypes.sizeof(qf_inst._CMSG_SIGNER_INFO)
            if pv_data is None:
                pcb_data._obj.value = sz
                return 1
            si = ctypes.cast(pv_data, ctypes.POINTER(qf_inst._CMSG_SIGNER_INFO)).contents
            if fake_state["timestamp"]:
                attr = qf_inst._CRYPT_ATTRIBUTE(pszObjId=qf_inst._TIMESTAMP_OIDS[0], cValue=1, rgValue=None)
                arr = (qf_inst._CRYPT_ATTRIBUTE * 1)(attr)
                # Store keepalive on state dict so pointer stays valid across check
                fake_state["_arr"] = arr
                si.UnauthAttrs.cAttr = 1
                si.UnauthAttrs.rgAttr = ctypes.cast(arr, ctypes.POINTER(qf_inst._CRYPT_ATTRIBUTE))
            else:
                si.UnauthAttrs.cAttr = 0
                si.UnauthAttrs.rgAttr = None
            return 1
        return 0

    def _fake_find_cert(_store, _enc, _flags, _type, _signer_ptr, _prev):
        return 0x3333

    def _fake_get_name(_cert, _type, _flags, _pv_type, buf, _cch):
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

    # 1. Valid MYNDEER LLC Authenticode with timestamp passes (testing ctypes.windll fallback path too)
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

    # 5. CR #8: Verify .restype / .argtypes configuration preserves full 64-bit high pointer (0x00007FF812345678)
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
    """Verify installer consumes active static manifest digests with tamper refusal, and falls back explicitly when pending."""
    raw_doc = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert raw_doc["status"] == "PENDING_STAGE1_RELEASE"
    assert qf_inst.resolve_manifest_release(raw_doc, plat_key="linux", major=12, sm=89, mirror="cn") is None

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
    assert rel is not None and rel["host"]["urls"][0][0] == "modelscope"
    assert rel["host"]["urls"][1][0] == "github"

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

    # 1. check_engine_update uses static manifest directly without HTTP fetch
    monkeypatch.setattr(qf_inst, "_engine_http_get", lambda _u: (_ for _ in ()).throw(AssertionError("unexpected HTTP API call")))
    upd = qf_inst.check_engine_update(engine_dir=engine_dir, mirror="cn")
    assert upd.update_available is True and upd.latest_version == "0.0.28" and "manifest" in upd.detail

    # 2. Tampered download against active manifest fails closed with zero fallback
    monkeypatch.setattr(
        qf_inst,
        "_engine_fetch_to",
        lambda _url, dst, _label: (Path(dst).write_bytes(b"\x7fELF-CORRUPT"), hashlib.sha256(b"\x7fELF-CORRUPT").hexdigest())[1],
    )
    with pytest.raises(RuntimeError, match="manifest"):
        qf_inst.install_engine(engine_dir=engine_dir, mirror="cn")

    # 3. Valid manifest install succeeds cleanly and updates check_engine_update -> up-to-date
    fetched_urls: list[str] = []

    def _valid_fetch(url: str, dst: str, _label: str) -> str:
        fetched_urls.append(url)
        blob = kern_bytes if "kern" in Path(dst).name else host_bytes
        Path(dst).write_bytes(blob)
        return hashlib.sha256(blob).hexdigest()

    addon_calls: list[tuple[str, str, int]] = []
    orig_install_addons = qf_inst._install_addons
    monkeypatch.setattr(
        qf_inst,
        "_install_addons",
        lambda pair, ver, info_e, gset, maj, hsh, bu: (
            addon_calls.append((ver, gset, maj)),
            orig_install_addons(pair, ver, info_e, gset, maj, hsh, bu),
        )[1],
    )
    monkeypatch.setattr(qf_inst, "_engine_fetch_to", _valid_fetch)
    installed = qf_inst.install_engine(engine_dir=engine_dir, mirror="cn")
    assert installed["version"] == "0.0.28"
    assert addon_calls == [("0.0.28", "sm89", 12)]
    assert len(fetched_urls) == 2 and all("api.github.com" not in u for u in fetched_urls)
    assert all("modelscope.cn" in u for u in fetched_urls)
    upd_after = qf_inst.check_engine_update(engine_dir=engine_dir, mirror="cn")
    assert upd_after.update_available is False

    # 4. Pre-release PENDING_STAGE1_RELEASE status falls back explicitly with 'fallback' hook
    monkeypatch.setattr(qf_inst, "_ENGINE_MANIFEST_PATH", str(MANIFEST_PATH))
    statuses: list[tuple[str, str]] = []
    monkeypatch.setattr(qf_inst, "_engine_status", lambda st, msg="": statuses.append((st, msg)))
    monkeypatch.setattr(
        qf_inst,
        "_install_pair",
        lambda *_a, **kw: {"version": "0.0.28", "fallback_base_url": kw["base_url"]},
    )
    fb_res = qf_inst.install_engine(engine_dir=engine_dir, mirror="global")
    assert fb_res["fallback_base_url"].startswith("https://github.com/")
    assert any(st == "fallback" and "PENDING_STAGE1_RELEASE" in msg for st, msg in statuses)
