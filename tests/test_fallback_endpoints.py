"""Tests for transparent config-driven ``fallback_endpoints`` and QFAuthConfig V3 (56B) ABI."""

from __future__ import annotations

import ctypes
import gc
import inspect
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

import pytest

from quantfunc import cli as qf_cli
from quantfunc.core import config as qf_cfg
from quantfunc.native import capi
from quantfunc.native import handle as qf_handle
from quantfunc.native._handle import wire_transport as qf_wt

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG_PATH = REPO_ROOT / "quantfunc" / "config.default.json"
EXPECTED_RELAY = "https://service.quantfunc.cn"


def _reset_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.delenv("QF_FALLBACK_ENDPOINTS", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QF_NATIVE_KEYFILE", raising=False)
    cfg_file = tmp_path / "home" / ".config" / "quantfunc" / "config.json"
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_file))
    qf_cfg.clear_config_json_cache()
    return cfg_file


class _V3CDLL(ctypes.CDLL):
    """ctypes.CDLL test double capturing struct_size and raw C-string fields."""

    def __init__(self, version_bytes: bytes | None) -> None:
        self._version_bytes = version_bytes
        self.captured: list[dict[str, Any]] = []

    def qf_version(self) -> bytes:
        if self._version_bytes is None:
            raise AttributeError("qf_version missing")
        return self._version_bytes

    def qf_last_error(self) -> bytes:
        return b""

    def qf_auth_configure(self, cfg_ptr: Any) -> int:
        cfg = cfg_ptr._obj
        self.captured.append(
            {
                "struct_size": int(cfg.struct_size),
                "server_url": cfg.server_url,
                "api_key": cfg.api_key,
                "cache_dir": cfg.cache_dir,
                "device_id": int(cfg.device_id),
                "plugin_promo_code": cfg.plugin_promo_code,
                "fallback_endpoints": cfg.fallback_endpoints,
            }
        )
        return capi.QF_OK


def test_bundled_default_config_and_package_data() -> None:
    assert DEFAULT_CFG_PATH.is_file()
    data = json.loads(DEFAULT_CFG_PATH.read_text(encoding="utf-8"))
    assert data["server_url"] == "https://service.quantfunc.com"
    assert data["fallback_endpoints"] == [EXPECTED_RELAY]
    assert data["api_key"] == ""
    comment = data["_comment"]
    assert "AWS US server" in comment
    assert "AWS 美国服务器" in comment
    assert "TLS certificate pinning and cryptographic signature verification" in comment
    assert "TLS 证书钉扎与加密签名校验" in comment
    assert '"fallback_endpoints": []' in comment

    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"config.default.json"' in pyproj
    assert "native/engine_manifest.json" in pyproj


def test_resolve_auth_precedence_and_explicit_disable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = _reset_env(monkeypatch, tmp_path)

    # Default AuthConfig dataclass field is empty tuple for backward compatibility
    assert qf_cfg.AuthConfig().fallback_endpoints == ()
    assert "fallback_endpoints=()" in repr(qf_cfg.AuthConfig())

    # 4. Bundled default config.default.json loaded when no override exists
    auth_default = qf_cfg.resolve_auth()
    assert auth_default.fallback_endpoints == (EXPECTED_RELAY,)

    # Missing key in user config.json still falls back to bundled default
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps({"server_url": "https://service.quantfunc.com"}), encoding="utf-8")
    assert qf_cfg.resolve_auth().fallback_endpoints == (EXPECTED_RELAY,)

    # 3. User config.json key present with [] disables fallback AND never opens config.default.json
    cfg_file.write_text(json.dumps({"fallback_endpoints": []}), encoding="utf-8")
    qf_cfg.clear_config_json_cache()
    orig_read = qf_cfg._read_config_json

    def _forbid_bundled_read(path: str) -> dict[str, Any]:
        if os.path.abspath(path) == os.path.abspath(qf_cfg._BUNDLED_DEFAULT_CONFIG_PATH):
            raise AssertionError("bundled config.default.json must not be read when user config sets fallback_endpoints")
        return orig_read(path)

    with monkeypatch.context() as mp:
        mp.setattr(qf_cfg, "_read_config_json", _forbid_bundled_read)
        assert qf_cfg.resolve_auth().fallback_endpoints == ()

    # User config.json custom list + dedup (case-insensitive & trailing slash normalized) + whitespace strip
    cfg_file.write_text(
        json.dumps(
            {
                "fallback_endpoints": [
                    " https://relay1.example.com/ ",
                    "https://relay2.example.com",
                    "https://RELAY1.EXAMPLE.COM",
                ]
            }
        ),
        encoding="utf-8",
    )
    assert qf_cfg.resolve_auth().fallback_endpoints == (
        "https://relay1.example.com",
        "https://relay2.example.com",
    )

    # User config.json key present with null disables fallback
    cfg_file.write_text(json.dumps({"fallback_endpoints": None}), encoding="utf-8")
    assert qf_cfg.resolve_auth().fallback_endpoints == ()

    # Restore custom list in config.json for env/explicit override tests
    cfg_file.write_text(json.dumps({"fallback_endpoints": ["https://file.example.com"]}), encoding="utf-8")

    # 2. QF_FALLBACK_ENDPOINTS overrides config.json (including empty / [] / none / commas)
    for disable_val in ("", "   ", "[]", "none", "NONE", ", ,"):
        monkeypatch.setenv("QF_FALLBACK_ENDPOINTS", disable_val)
        assert qf_cfg.resolve_auth().fallback_endpoints == (), disable_val

    monkeypatch.setenv("QF_FALLBACK_ENDPOINTS", '["https://env1.example.com","https://env2.example.com","https://env1.example.com"]')
    assert qf_cfg.resolve_auth().fallback_endpoints == (
        "https://env1.example.com",
        "https://env2.example.com",
    )

    monkeypatch.setenv("QF_FALLBACK_ENDPOINTS", "https://csv1.example.com, https://csv2.example.com")
    assert qf_cfg.resolve_auth().fallback_endpoints == (
        "https://csv1.example.com",
        "https://csv2.example.com",
    )

    # 1. Explicit argument overrides env, config.json, and default
    assert qf_cfg.resolve_auth(fallback_endpoints=[]).fallback_endpoints == ()
    assert qf_cfg.resolve_auth(fallback_endpoints=()).fallback_endpoints == ()
    assert qf_cfg.resolve_auth(fallback_endpoints=["https://exp.example.com"]).fallback_endpoints == (
        "https://exp.example.com",
    )

    # Explicit keyfile without fallback_endpoints must not fall back to QF_CONFIG_PATH's config.json
    monkeypatch.delenv("QF_FALLBACK_ENDPOINTS", raising=False)
    cfg_file.write_text(json.dumps({"fallback_endpoints": []}), encoding="utf-8")
    other_cfg = tmp_path / "other_config.json"
    other_cfg.write_text(json.dumps({"server_url": "https://service.quantfunc.com"}), encoding="utf-8")
    assert qf_cfg.resolve_auth(keyfile=other_cfg).fallback_endpoints == (EXPECTED_RELAY,)

    # QF_NATIVE_KEYFILE and ~/.config/quantfunc/config.json path resolution
    monkeypatch.delenv("QF_CONFIG_PATH", raising=False)
    legacy_file = tmp_path / "legacy.json"
    legacy_file.write_text(json.dumps({"fallback_endpoints": []}), encoding="utf-8")
    monkeypatch.setenv("QF_NATIVE_KEYFILE", str(legacy_file))
    assert qf_cfg.resolve_auth().fallback_endpoints == ()

    monkeypatch.delenv("QF_NATIVE_KEYFILE", raising=False)
    fake_home = tmp_path / "fake_home"
    home_cfg = fake_home / ".config" / "quantfunc" / "config.json"
    home_cfg.parent.mkdir(parents=True, exist_ok=True)
    home_cfg.write_text(json.dumps({"fallback_endpoints": ["https://home.example.com"]}), encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    assert qf_cfg.resolve_auth().fallback_endpoints == ("https://home.example.com",)


def test_fallback_endpoints_missing_default_and_invalid_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reset_env(monkeypatch, tmp_path)

    # 5. Missing bundled default file or missing key falls back to () — zero hidden .cn default in code
    missing_bundled = tmp_path / "missing.default.json"
    with monkeypatch.context() as mp:
        mp.setattr(qf_cfg, "_BUNDLED_DEFAULT_CONFIG_PATH", str(missing_bundled))
        mp.setattr(qf_wt, "_BUNDLED_DEFAULT_CONFIG_PATH", str(missing_bundled))
        assert qf_cfg.resolve_auth().fallback_endpoints == ()
        assert qf_wt._resolve_fallback_endpoints(None) == ()

    no_key_bundled = tmp_path / "nokey.default.json"
    no_key_bundled.write_text(json.dumps({"server_url": "https://service.quantfunc.com"}), encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(qf_cfg, "_BUNDLED_DEFAULT_CONFIG_PATH", str(no_key_bundled))
        mp.setattr(qf_wt, "_BUNDLED_DEFAULT_CONFIG_PATH", str(no_key_bundled))
        assert qf_cfg.resolve_auth().fallback_endpoints == ()
        assert qf_wt._resolve_fallback_endpoints(None) == ()

    # Fail-closed validation on invalid URLs and malformed shapes
    bad_env_values = [
        "http://insecure.example.com",
        "https://user:pass@relay.example.com",
        "https://relay.example.com?token=1",
        "https://relay.example.com/api",
        "https://relay.example.com/v1/",
        "https:///",
        "https://10.0.0.5",
        "[not-json",
        '{"url":"https://relay.example.com"}',
        '["https://ok.example.com", 123]',
        '[""]',
    ]
    for bad in bad_env_values:
        monkeypatch.setenv("QF_FALLBACK_ENDPOINTS", bad)
        with pytest.raises(ValueError):
            qf_cfg.resolve_auth()

    monkeypatch.delenv("QF_FALLBACK_ENDPOINTS", raising=False)
    for bad_arg in (
        ["http://insecure.example.com"],
        ["https://relay.example.com/v1"],
        ["https://relay.example.com/v1/"],
        ["https:///"],
        "https://not-a-list.example.com",
        [42],
        [""],
    ):
        with pytest.raises(ValueError):
            qf_cfg.resolve_auth(fallback_endpoints=bad_arg)  # type: ignore[arg-type]

    # Trailing slash origin normalizes and deduplicates case-insensitively
    assert qf_cfg.resolve_auth(
        fallback_endpoints=["https://relay.example.com/", "https://RELAY.EXAMPLE.COM"]
    ).fallback_endpoints == ("https://relay.example.com",)

    # (c) _read_fallback_from_json_path rejects >1 MiB files and non-object JSON roots
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * (qf_wt._MAX_FALLBACK_JSON_BYTES + 1))
    with pytest.raises(ValueError, match="maximum size"):
        qf_wt._read_fallback_from_json_path(str(oversized))

    for bad_root in ("[]", '"x"'):
        non_obj = tmp_path / "non_obj.json"
        non_obj.write_text(bad_root, encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            qf_wt._read_fallback_from_json_path(str(non_obj))


def test_save_and_clear_api_key_preserve_fallback_and_comment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_file = _reset_env(monkeypatch, tmp_path)
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    comment = "keep-this-comment 保留注释"
    cfg_file.write_text(
        json.dumps(
            {
                "_comment": comment,
                "server_url": "https://service.quantfunc.com",
                "fallback_endpoints": [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    k1 = "qf_" + "a" * 64
    qf_cfg.save_api_key(k1, keyfile=cfg_file)
    saved = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved["api_key"] == k1
    assert saved["fallback_endpoints"] == []
    assert saved["_comment"] == comment

    # Clear API key via CLI preserves empty fallback_endpoints and comment
    assert qf_cli.main(["auth", "clear-key", "--keyfile", str(cfg_file)]) == 0
    _ = capsys.readouterr()
    cleared = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert "api_key" not in cleared
    assert cleared["fallback_endpoints"] == []
    assert cleared["_comment"] == comment

    # Saving to a brand new config file must not silently inject .cn
    new_cfg = tmp_path / "brand_new.json"
    qf_cfg.save_api_key(k1, keyfile=new_cfg)
    brand_new_data = json.loads(new_cfg.read_text(encoding="utf-8"))
    assert "fallback_endpoints" not in brand_new_data


def test_qf_auth_config_v1_v2_v3_and_sync_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = _reset_env(monkeypatch, tmp_path)
    v1_size = capi._QF_AUTH_CONFIG_V1_SIZE
    v2_size = capi._QF_AUTH_CONFIG_V2_SIZE
    v3_size = ctypes.sizeof(capi.QFAuthConfig)
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert (v1_size, v2_size, v3_size) == (40, 48, 56)

    # Engine < 0.0.29 / unknown -> V1 (40B), promo & fallback NULL
    for ver in (b"0.0.28", None):
        lib_v1 = _V3CDLL(ver)
        assert qf_handle.configure_native_auth(lib_v1, plugin_promo_code="ABCD2345", fallback_endpoints=[]) is True
        assert lib_v1.captured[-1]["struct_size"] == v1_size
        assert lib_v1.captured[-1]["plugin_promo_code"] is None
        assert lib_v1.captured[-1]["fallback_endpoints"] is None

    # Engine 0.0.29 -> V2 (48B), promo set, fallback NULL
    lib_v2 = _V3CDLL(b"0.0.29")
    assert qf_handle.configure_native_auth(lib_v2, plugin_promo_code=" abcd2345 ", fallback_endpoints=[]) is True
    assert lib_v2.captured[-1]["struct_size"] == v2_size
    assert lib_v2.captured[-1]["plugin_promo_code"] == b"ABCD2345"
    assert lib_v2.captured[-1]["fallback_endpoints"] is None

    # Explicit invalid URL fails closed even on legacy V2 engine
    with pytest.raises(ValueError):
        qf_handle.configure_native_auth(lib_v2, fallback_endpoints=["http://bad.example.com"])

    # Engine >= 0.0.30 -> V3 (56B), sends JSON array bytes, b"[]" when empty
    lib_v3 = _V3CDLL(b"0.0.30")
    assert qf_handle.configure_native_auth(lib_v3, server_url="https://service.quantfunc.com") is True
    assert lib_v3.captured[-1]["struct_size"] == v3_size
    assert lib_v3.captured[-1]["fallback_endpoints"] == json.dumps([EXPECTED_RELAY], separators=(",", ":")).encode()

    # Identical call hits auth sync cache (no second qf_auth_configure)
    assert qf_handle.configure_native_auth(lib_v3, server_url="https://service.quantfunc.com") is True
    assert len(lib_v3.captured) == 1

    # Changing fallback_endpoints to [] busts cache and explicitly sends b"[]"
    assert (
        qf_handle.configure_native_auth(
            lib_v3,
            server_url="https://service.quantfunc.com",
            fallback_endpoints=[],
        )
        is True
    )
    assert len(lib_v3.captured) == 2
    assert lib_v3.captured[-1]["fallback_endpoints"] == b"[]"

    # Changing order or relay list busts cache again
    assert (
        qf_handle.configure_native_auth(
            lib_v3,
            server_url="https://service.quantfunc.com",
            fallback_endpoints=["https://r1.example.com", "https://r2.example.com"],
        )
        is True
    )
    assert len(lib_v3.captured) == 3
    assert lib_v3.captured[-1]["fallback_endpoints"] == b'["https://r1.example.com","https://r2.example.com"]'

    # sync_native_auth_config: None resolves from config.json; explicit AuthConfig respects its own ()
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps({"fallback_endpoints": ["https://cfg.example.com"]}), encoding="utf-8")
    qf_cfg.sync_native_auth_config(lib_v3, None)
    assert lib_v3.captured[-1]["fallback_endpoints"] == b'["https://cfg.example.com"]'

    qf_cfg.sync_native_auth_config(lib_v3, qf_cfg.AuthConfig(server_url="https://service.quantfunc.com"))
    assert lib_v3.captured[-1]["fallback_endpoints"] == b"[]"

    qf_cfg.sync_native_auth_config(
        lib_v3,
        qf_cfg.AuthConfig(server_url="https://service.quantfunc.com"),
        fallback_endpoints=["https://override.example.com"],
    )
    assert lib_v3.captured[-1]["fallback_endpoints"] == b'["https://override.example.com"]'

    # (a) Direct configure_native_auth(lib_v3) with user_cfg=None hits found_user short-circuit on real config.json []
    cfg_file.write_text(json.dumps({"fallback_endpoints": []}), encoding="utf-8")
    qf_handle.clear_auth_sync_cache(lib_v3)
    assert qf_handle.configure_native_auth(lib_v3, server_url="https://service.quantfunc.com") is True
    assert lib_v3.captured[-1]["fallback_endpoints"] == b"[]"

    # (b) Direct wire_transport._resolve_fallback_endpoints(None) follows QF_NATIVE_KEYFILE and ~/.config/quantfunc/config.json
    monkeypatch.delenv("QF_CONFIG_PATH", raising=False)
    legacy_file = tmp_path / "wt_legacy.json"
    legacy_file.write_text(json.dumps({"fallback_endpoints": []}), encoding="utf-8")
    monkeypatch.setenv("QF_NATIVE_KEYFILE", str(legacy_file))
    assert qf_wt._resolve_fallback_endpoints(None) == ()

    monkeypatch.delenv("QF_NATIVE_KEYFILE", raising=False)
    fake_home = tmp_path / "wt_fake_home"
    home_cfg = fake_home / ".config" / "quantfunc" / "config.json"
    home_cfg.parent.mkdir(parents=True, exist_ok=True)
    home_cfg.write_text(json.dumps({"fallback_endpoints": ["https://wt-home.example.com"]}), encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    assert qf_wt._resolve_fallback_endpoints(None) == ("https://wt-home.example.com",)

    # (e) Real ctypes.CFUNCTYPE (_CFuncPtr) trampoline reading offset-48 fallback_endpoints on 0.0.30 (+ gc.collect())
    class _TrampolineV3CDLL(ctypes.CDLL):
        def __init__(self, version_bytes: bytes) -> None:
            self._ver_buf = ctypes.create_string_buffer(version_bytes)
            self.captured_raw: list[tuple[int, bytes | None, bytes | None]] = []

            class _UnboundFuncPtr(ctypes._CFuncPtr):
                _flags_ = ctypes._FUNCFLAG_CDECL
                _restype_ = ctypes.c_int

            ver_addr = ctypes.addressof(self._ver_buf)
            self._ver_tramp = ctypes.CFUNCTYPE(ctypes.c_void_p)(lambda: ver_addr)
            ver_cb = _UnboundFuncPtr(ctypes.cast(self._ver_tramp, ctypes.c_void_p).value)
            ver_cb.restype = ctypes.c_void_p
            self.qf_version = ver_cb

            def _auth_impl(cfg_ptr: Any) -> int:
                raw_addr = ctypes.cast(cfg_ptr, ctypes.c_void_p).value
                assert raw_addr is not None
                sz = ctypes.c_size_t.from_address(raw_addr).value
                promo_ptr = ctypes.c_char_p.from_address(raw_addr + capi.QFAuthConfig.plugin_promo_code.offset).value
                fb_ptr = ctypes.c_char_p.from_address(raw_addr + capi.QFAuthConfig.fallback_endpoints.offset).value
                gc.collect()
                # Re-read after gc.collect() to confirm ctypes buffer keep-alive
                fb_ptr_after = ctypes.c_char_p.from_address(
                    raw_addr + capi.QFAuthConfig.fallback_endpoints.offset
                ).value
                assert fb_ptr_after == fb_ptr
                self.captured_raw.append((int(sz), promo_ptr, fb_ptr_after))
                return capi.QF_OK

            self._auth_impl = _auth_impl
            self._auth_tramp = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(capi.QFAuthConfig))(_auth_impl)
            auth_cb = _UnboundFuncPtr(ctypes.cast(self._auth_tramp, ctypes.c_void_p).value)
            auth_cb.restype = ctypes.c_void_p
            self.qf_auth_configure = auth_cb

        def __getattr__(self, name: str) -> Any:
            raise AttributeError(name)

        def qf_last_error(self) -> bytes:
            return b""

    assert capi.QFAuthConfig.fallback_endpoints.offset == 48 or ctypes.sizeof(ctypes.c_void_p) != 8
    tramp_lib = _TrampolineV3CDLL(b"0.0.30")
    assert (
        qf_handle.configure_native_auth(
            tramp_lib,
            server_url="https://service.quantfunc.com",
            plugin_promo_code="abcd2345",
            fallback_endpoints=[EXPECTED_RELAY],
        )
        is True
    )
    assert tramp_lib.captured_raw[-1] == (
        v3_size,
        b"ABCD2345",
        json.dumps([EXPECTED_RELAY], separators=(",", ":")).encode(),
    )
    assert (
        qf_handle.configure_native_auth(
            tramp_lib,
            server_url="https://service.quantfunc.com",
            plugin_promo_code="abcd2345",
            fallback_endpoints=[],
        )
        is True
    )
    assert tramp_lib.captured_raw[-1] == (v3_size, b"ABCD2345", b"[]")


def test_vsr_transformer_and_pipeline_preserve_auth_fallback_and_promo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(d) QuantFuncSeedVR2Transformer + QuantFuncSeedVR2Pipeline preserve AuthConfig(fallback_endpoints=(), promo)."""
    from quantfunc.models import vsr as qf_mvsr
    from quantfunc.pipelines import vsr as qf_pvsr

    _reset_env(monkeypatch, tmp_path)
    dit_file = tmp_path / "seedvr2_3b.safetensors"
    vae_file = tmp_path / "seedvr2_vae.safetensors"
    empty_st = struct.pack("<Q", 2) + b"{}"
    dit_file.write_bytes(empty_st)
    vae_file.write_bytes(empty_st)

    exp_key = "qf_" + "b" * 64
    base_auth = qf_cfg.AuthConfig(
        api_key=exp_key,
        server_url="https://auth.example.com",
        cache_dir=str(tmp_path / "c1"),
        source="explicit",
        plugin_promo_code="ABCD2345",
        fallback_endpoints=(),
    )
    new_cache = tmp_path / "c2"

    xfm = qf_mvsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=base_auth,
        cache_dir=new_cache,
        _auto_load_lib=False,
    )
    assert xfm._auth is not None
    assert xfm._auth.server_url == "https://auth.example.com"
    assert xfm._auth.plugin_promo_code == "ABCD2345"
    assert xfm._auth.fallback_endpoints == ()
    assert xfm._auth.cache_dir == str(new_cache.resolve())

    pipe_cache = tmp_path / "c3"
    pipe = qf_pvsr.QuantFuncSeedVR2Pipeline(
        xfm,
        cache_dir=pipe_cache,
        runner=lambda **_kw: None,
    )
    assert pipe._auth.server_url == "https://auth.example.com"
    assert pipe._auth.plugin_promo_code == "ABCD2345"
    assert pipe._auth.fallback_endpoints == ()
    assert pipe._auth.cache_dir == str(pipe_cache.resolve())

    pipe_key = "qf_" + "c" * 64
    pipe2 = qf_pvsr.QuantFuncSeedVR2Pipeline(
        xfm,
        api_key=pipe_key,
        runner=lambda **_kw: None,
    )
    assert pipe2._auth.api_key == pipe_key
    assert pipe2._auth.server_url == "https://auth.example.com"
    assert pipe2._auth.plugin_promo_code == "ABCD2345"
    assert pipe2._auth.fallback_endpoints == ()

    # Mutation kills for models/vsr.py and pipelines/vsr.py auth inheritance
    m_src = inspect.getsource(qf_mvsr.QuantFuncVsrTransformerBase.__init__)
    assert "fallback_endpoints=auth.fallback_endpoints" in m_src
    assert "plugin_promo_code=auth.plugin_promo_code or None" in m_src

    p_src = inspect.getsource(qf_pvsr._BaseQuantFuncVsrPipeline.__init__)
    assert "fallback_endpoints=xfm_auth.fallback_endpoints" in p_src
    assert "plugin_promo_code=xfm_auth.plugin_promo_code or None" in p_src

    p_mut_src = p_src.replace(
        "fallback_endpoints=xfm_auth.fallback_endpoints,",
        "",
    )
    assert p_mut_src != p_src
    p_ns = dict(qf_pvsr.__dict__)
    exec(compile("class _MutPipe:\n" + p_mut_src, "<mut_pvsr>", "exec"), p_ns)  # noqa: S102
    mut_pipe = p_ns["_MutPipe"](xfm, cache_dir=pipe_cache, runner=lambda **_kw: None)
    assert mut_pipe._auth.fallback_endpoints != ()

    m_mut_src = m_src.replace(
        "fallback_endpoints=auth.fallback_endpoints,",
        "",
    )
    assert m_mut_src != m_src
    m_ns = dict(qf_mvsr.__dict__)
    exec(compile("class _MutXfm:\n    arch = 'seedvr2'\n" + m_mut_src, "<mut_mvsr>", "exec"), m_ns)  # noqa: S102
    mut_xfm = m_ns["_MutXfm"](
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=base_auth,
        cache_dir=new_cache,
        _auto_load_lib=False,
    )
    assert mut_xfm._auth.fallback_endpoints != ()


def test_source_hygiene_docs_and_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = _reset_env(monkeypatch, tmp_path)

    # 1. Zero hardcoded .cn relay domain anywhere in quantfunc/**/*.py
    cn_host = "service.quantfunc" + ".cn"
    for py_file in (REPO_ROOT / "quantfunc").rglob("*.py"):
        assert cn_host not in py_file.read_text(encoding="utf-8"), f"Hardcoded relay host in {py_file}"

    # 2. OpSec: zero AWS region name or API Gateway host fragment across quantfunc/, README.md, tests/
    banned_re = re.compile(r"(?:" + "us" + "-east-2|" + "execute" + "-api)", re.IGNORECASE)
    for target in (REPO_ROOT / "quantfunc", REPO_ROOT / "tests"):
        for fpath in target.rglob("*"):
            if fpath.is_file() and fpath.suffix in {".py", ".json", ".md", ".txt", ".toml"}:
                assert not banned_re.search(fpath.read_text(encoding="utf-8")), f"OpSec hit in {fpath}"
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh_text = (REPO_ROOT / "README_zh.md").read_text(encoding="utf-8")
    network_doc_text = (REPO_ROOT / "docs" / "NETWORK.md").read_text(encoding="utf-8")
    assert not banned_re.search(readme_text)
    public_algo_re = re.compile(r"(?:" + "ed" + "25519|" + "sp" + "ki)", re.IGNORECASE)
    for pub_text in (DEFAULT_CFG_PATH.read_text(encoding="utf-8"), readme_text, readme_zh_text, network_doc_text):
        assert not public_algo_re.search(pub_text)
        assert not banned_re.search(pub_text)

    # 3. README.md / README_zh.md / docs/NETWORK.md transparent disclosure checks
    for needle in (
        "Network Endpoints & Regional Fallback",
        "quantfunc/config.default.json",
        "~/.config/quantfunc/config.json",
        '"fallback_endpoints": []',
        'QF_FALLBACK_ENDPOINTS=""',
        "AWS US server",
        "AWS 美国服务器",
        "TLS certificate pinning and cryptographic signature verification",
        "TLS 证书钉扎与加密签名校验",
    ):
        assert needle in readme_text, needle
    for zh_needle in ("quantfunc/config.default.json", '"fallback_endpoints": []', 'QF_FALLBACK_ENDPOINTS=""', "AWS 美国服务器"):
        assert zh_needle in readme_zh_text, zh_needle
        assert zh_needle in network_doc_text, zh_needle
    for en_needle in ("quantfunc/config.default.json", '"fallback_endpoints": []', 'QF_FALLBACK_ENDPOINTS=""', "AWS US server"):
        assert en_needle in network_doc_text, en_needle

    # 4. Mutations: disabling key-presence short-circuit, env-presence short-circuit, found_user, b"[]", fp, or V2 downgrade turns RED
    res_src = inspect.getsource(qf_wt._resolve_fallback_endpoints)
    assert "if found_user:" in res_src
    mut_found_user_src = res_src.replace("if found_user:", "if False:")
    assert mut_found_user_src != res_src
    ns_found = dict(qf_wt.__dict__)
    exec(compile(mut_found_user_src, "<mut_found_user>", "exec"), ns_found)  # noqa: S102
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps({"fallback_endpoints": []}), encoding="utf-8")
    assert ns_found["_resolve_fallback_endpoints"](None) != ()
    assert 'if "fallback_endpoints" in user_cfg:' in res_src
    mut_user_src = res_src.replace(
        'if "fallback_endpoints" in user_cfg:',
        'if user_cfg.get("fallback_endpoints"):',
    )
    ns_user = dict(qf_wt.__dict__)
    exec(compile(mut_user_src, "<mut_user>", "exec"), ns_user)  # noqa: S102
    assert ns_user["_resolve_fallback_endpoints"](None, user_cfg={"fallback_endpoints": []}) != ()

    assert "if _ENV_FALLBACK_ENDPOINTS in os.environ:" in res_src
    mut_env_src = res_src.replace(
        "if _ENV_FALLBACK_ENDPOINTS in os.environ:",
        'if os.environ.get(_ENV_FALLBACK_ENDPOINTS, "").strip():',
    )
    monkeypatch.setenv("QF_FALLBACK_ENDPOINTS", "")
    ns_env = dict(qf_wt.__dict__)
    exec(compile(mut_env_src, "<mut_env>", "exec"), ns_env)  # noqa: S102
    assert ns_env["_resolve_fallback_endpoints"](None, user_cfg={"fallback_endpoints": ["https://leak.example.com"]}) != ()
    monkeypatch.delenv("QF_FALLBACK_ENDPOINTS", raising=False)

    cfg_src = inspect.getsource(qf_wt.configure_native_auth)
    assert 's_fallbacks = json.dumps(list(eff_fallbacks), separators=(",", ":"))' in cfg_src
    mut_null_src = cfg_src.replace(
        "cfg.fallback_endpoints = b_fallbacks",
        "cfg.fallback_endpoints = b_fallbacks if eff_fallbacks else None",
    )
    ns_null = dict(qf_wt.__dict__)
    exec(compile(mut_null_src, "<mut_null>", "exec"), ns_null)  # noqa: S102
    lib_mut_null = _V3CDLL(b"0.0.30")
    ns_null["configure_native_auth"](lib_mut_null, fallback_endpoints=[])
    assert lib_mut_null.captured[-1]["fallback_endpoints"] != b"[]"

    mut_fp_src = cfg_src.replace("            s_fallbacks,\n", "")
    assert mut_fp_src != cfg_src
    ns_fp = dict(qf_wt.__dict__)
    exec(compile(mut_fp_src, "<mut_fp>", "exec"), ns_fp)  # noqa: S102
    lib_mut_fp = _V3CDLL(b"0.0.30")
    ns_fp["configure_native_auth"](lib_mut_fp, fallback_endpoints=[EXPECTED_RELAY])
    ns_fp["configure_native_auth"](lib_mut_fp, fallback_endpoints=[])
    assert len(lib_mut_fp.captured) == 1  # stale cache hit when s_fallbacks removed from fingerprint

    mut_v2_src = cfg_src.replace(
        "    use_v2_size = (\n"
        "        is_real_cdll\n"
        "        and not use_v1_size\n"
        "        and (eff_ver is None or eff_ver < MIN_ENGINE_VERSION_FOR_V030_FEATURES)\n"
        "    )",
        "    use_v2_size = False",
    )
    assert mut_v2_src != cfg_src
    ns_v2 = dict(qf_wt.__dict__)
    exec(compile(mut_v2_src, "<mut_v2>", "exec"), ns_v2)  # noqa: S102
    lib_mut_v2 = _V3CDLL(b"0.0.29")
    ns_v2["configure_native_auth"](lib_mut_v2, fallback_endpoints=[])
    assert lib_mut_v2.captured[-1]["struct_size"] != capi._QF_AUTH_CONFIG_V2_SIZE

    _ = cfg_file
