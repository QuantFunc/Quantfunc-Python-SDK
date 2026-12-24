"""Pure-stdlib unit, concurrency, ABI compatibility, and mutation tests for plugin code propagation."""

from __future__ import annotations

import ctypes
import inspect
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import pytest

from quantfunc.core import config as qf_cfg
from quantfunc.native import capi
from quantfunc.native import handle as qf_handle
from quantfunc.native import loader as qf_loader

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clear_plugin_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUANTFUNC_PLUGIN_CODE", raising=False)
    monkeypatch.delenv("QF_PLUGIN_CODE", raising=False)
    qf_cfg.set_plugin_code(None)


def test_set_get_and_authconfig_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    """S01: Positive/negative/boundary matrix for set_plugin_code/get_plugin_code, AuthConfig.__repr__, and zero-torch."""
    import quantfunc

    _clear_plugin_state(monkeypatch)
    try:
        # Export parity
        assert "set_plugin_code" in qf_cfg.__all__
        assert "get_plugin_code" in qf_cfg.__all__
        assert "set_plugin_code" in quantfunc.__all__
        assert "get_plugin_code" in quantfunc.__all__
        assert quantfunc.set_plugin_code is qf_cfg.set_plugin_code
        assert quantfunc.get_plugin_code is qf_cfg.get_plugin_code
        assert quantfunc.get_plugin_code() is None

        # Positive matrix covering all 32 alphabet chars (including 'L') + whitespace/case normalization
        positive_cases = [
            ("abcdefgh", "ABCDEFGH"),
            ("jklmnpqr", "JKLMNPQR"),
            ("stuvwxyz", "STUVWXYZ"),
            ("23456789", "23456789"),
            (" al234567\t", "AL234567"),
            (" abcd2345 ", "ABCD2345"),
            ("\tHjKmNp29\t", "HJKMNP29"),
            ("   z9y8x7w6   ", "Z9Y8X7W6"),
        ]
        for raw, expected in positive_cases:
            assert quantfunc.set_plugin_code(raw) == expected
            assert quantfunc.get_plugin_code() == expected

        # Negative / boundary / injection / non-string matrix: silent None, clears prior value, never raises
        invalid_cases: list[Any] = [
            None,
            "",
            "   \t  ",
            "ABCD234",  # len 7
            "ABCD23456",  # len 9
            " " * 129 + "ABCD2345",  # > 128 raw len cap
            "A" * 4096,
            "0BCD2345",  # excluded '0'
            "1BCD2345",  # excluded '1'
            "IBCD2345",  # excluded 'I'
            "iBCD2345",  # excluded 'i'
            "OBCD2345",  # excluded 'O'
            "oBCD2345",  # excluded 'o'
            "ABCD2345\r\nX-Injected: 1",
            "\r\nABCD2345",
            "ABCD2345\n",
            "ABCD2345\r",
            "ABCD2345\x00EVIL",
            "\x00ABCD2345",
            "ABCD2345\x0b",
            "ABCD2345\x0c",
            "ABCD2345\x7f",
            "ABCD:234",
            "ABCD 234",
            "ABCD\t234",
            "\u0410BCD2345",  # Cyrillic 'А'
            "ABCD234\u0131",  # Turkish dotless 'ı'
            "\u00a0ABCD2345",  # Unicode NBSP
            123,
            object(),
            b"ABCD2345",
        ]
        for bad in invalid_cases:
            assert quantfunc.set_plugin_code("ABCD2345") == "ABCD2345"
            assert quantfunc.set_plugin_code(bad) is None
            assert quantfunc.get_plugin_code() is None

        # Clearing explicit code via None or invalid falls back to env
        monkeypatch.setenv("QUANTFUNC_PLUGIN_CODE", "hjkm2345")
        assert quantfunc.set_plugin_code("ABCD2345") == "ABCD2345"
        assert quantfunc.get_plugin_code() == "ABCD2345"
        assert quantfunc.set_plugin_code(None) is None
        assert quantfunc.get_plugin_code() == "HJKM2345"
        assert quantfunc.set_plugin_code("ABCD2345") == "ABCD2345"
        assert quantfunc.set_plugin_code("BAD!") is None
        assert quantfunc.get_plugin_code() == "HJKM2345"

        # AuthConfig.__repr__ redacts api_key and never leaks raw invalid/CRLF plugin_promo_code
        secret_key = "qf_secret_12345678"
        cfg_bad = qf_cfg.AuthConfig(api_key=secret_key, plugin_promo_code="BAD!\r\nX-Evil: 1")
        rendered_bad = repr(cfg_bad)
        assert secret_key not in rendered_bad
        assert "BAD!" not in rendered_bad
        assert "\r" not in rendered_bad
        assert "\n" not in rendered_bad
        assert "plugin_promo_code=''" in rendered_bad

        cfg_ok = qf_cfg.AuthConfig(api_key=secret_key, plugin_promo_code=" al234567\t")
        rendered_ok = repr(cfg_ok)
        assert secret_key not in rendered_ok
        assert "plugin_promo_code='AL234567'" in rendered_ok

        # Zero-torch isolated subprocess verification
        script = textwrap.dedent(
            """
            import sys
            for mod in ("torch", "diffusers", "transformers", "numpy", "safetensors"):
                sys.modules[mod] = None
            import quantfunc
            assert quantfunc.set_plugin_code(" al234567 ") == "AL234567"
            assert quantfunc.get_plugin_code() == "AL234567"
            assert quantfunc.set_plugin_code(None) is None
            assert sys.modules.get("torch") is None
            """
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.pop("QUANTFUNC_PLUGIN_CODE", None)
        env.pop("QF_PLUGIN_CODE", None)
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    finally:
        qf_cfg.set_plugin_code(None)


def test_plugin_code_precedence_and_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_qf_lib: Any,
) -> None:
    """S02: 4-level precedence, config.json isolation, and FakeQFLib sync_native_auth_config propagation."""
    _clear_plugin_state(monkeypatch)
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    try:
        # config.json containing plugin_promo_code must be strictly ignored
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps({"plugin_promo_code": "ZZZZ9999"}), encoding="utf-8")
        monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_file))

        auth_empty = qf_cfg.resolve_auth(keyfile=cfg_file)
        assert auth_empty.plugin_promo_code == ""
        qf_cfg.sync_native_auth_config(fake_qf_lib, auth_empty)
        assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == ""

        # Level 4: QF_PLUGIN_CODE
        monkeypatch.setenv("QF_PLUGIN_CODE", "qfp23456")
        assert qf_cfg.get_plugin_code() == "QFP23456"
        assert qf_cfg.resolve_auth(keyfile=cfg_file).plugin_promo_code == "QFP23456"
        qf_cfg.sync_native_auth_config(fake_qf_lib, None)
        assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "QFP23456"

        # Invalid QUANTFUNC_PLUGIN_CODE falls through to valid QF_PLUGIN_CODE
        monkeypatch.setenv("QUANTFUNC_PLUGIN_CODE", "BAD!\r\n")
        assert qf_cfg.get_plugin_code() == "QFP23456"

        # Level 3: QUANTFUNC_PLUGIN_CODE > QF_PLUGIN_CODE
        monkeypatch.setenv("QUANTFUNC_PLUGIN_CODE", " qfp34567 ")
        assert qf_cfg.get_plugin_code() == "QFP34567"
        assert qf_cfg.resolve_auth(keyfile=cfg_file).plugin_promo_code == "QFP34567"
        qf_cfg.sync_native_auth_config(fake_qf_lib, None)
        assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "QFP34567"

        # Level 2: set_plugin_code() > QUANTFUNC_PLUGIN_CODE
        assert qf_cfg.set_plugin_code("prkc4567") == "PRKC4567"
        assert qf_cfg.get_plugin_code() == "PRKC4567"
        assert qf_cfg.resolve_auth(keyfile=cfg_file).plugin_promo_code == "PRKC4567"
        qf_cfg.sync_native_auth_config(fake_qf_lib, None)
        assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "PRKC4567"

        # Level 1: explicit resolve_auth / AuthConfig.plugin_promo_code > set_plugin_code()
        auth_exp = qf_cfg.resolve_auth(keyfile=cfg_file, plugin_promo_code=" exp56789 ")
        assert auth_exp.plugin_promo_code == "EXP56789"
        qf_cfg.sync_native_auth_config(fake_qf_lib, auth_exp)
        assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "EXP56789"

        # Invalid explicit resolve_auth arg falls back to set_plugin_code()
        auth_bad_exp = qf_cfg.resolve_auth(keyfile=cfg_file, plugin_promo_code="00000000")
        assert auth_bad_exp.plugin_promo_code == "PRKC4567"

        # Explicit AuthConfig with empty or invalid plugin_promo_code still falls back to get_plugin_code() in sync
        auth_empty_promo = qf_cfg.AuthConfig(api_key="", server_url=qf_cfg.DEFAULT_SERVER_URL, plugin_promo_code="")
        qf_cfg.sync_native_auth_config(fake_qf_lib, auth_empty_promo)
        assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "PRKC4567"

        auth_invalid_promo = qf_cfg.AuthConfig(
            api_key="",
            server_url=qf_cfg.DEFAULT_SERVER_URL,
            plugin_promo_code="BAD!\r\n",
        )
        qf_cfg.sync_native_auth_config(fake_qf_lib, auth_invalid_promo)
        assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "PRKC4567"
    finally:
        qf_cfg.set_plugin_code(None)


class _DummyBoundMethodCDLL(ctypes.CDLL):
    """ctypes.CDLL subclass exposing Python bound methods (NOT ctypes._CFuncPtr)."""

    def __init__(self, version_bytes: bytes | None, *, marker_ver: tuple[int, int, int] | None = None) -> None:
        self._version_bytes = version_bytes
        if marker_ver is not None:
            self._qf_engine_version = marker_ver
        self.captured: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)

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
                "device_id": int(cfg.device_id),
                "plugin_promo_code": cfg.plugin_promo_code,
            }
        )
        return capi.QF_OK


class _RealCFuncPtrCDLL(ctypes.CDLL):
    """ctypes.CDLL subclass exposing real unbound ctypes._CFuncPtr callbacks."""

    def __init__(self, version_bytes: bytes | None, *, marker_ver: tuple[int, int, int] | None = None) -> None:
        self._ver_buf = ctypes.create_string_buffer(version_bytes) if version_bytes is not None else None
        self.captured: list[dict[str, Any]] = []
        if marker_ver is not None:
            self._qf_engine_version = marker_ver

        class _UnboundFuncPtr(ctypes._CFuncPtr):
            _flags_ = ctypes._FUNCFLAG_CDECL
            _restype_ = ctypes.c_int

        if self._ver_buf is not None:
            ver_addr = ctypes.addressof(self._ver_buf)
            self._ver_tramp = ctypes.CFUNCTYPE(ctypes.c_void_p)(lambda: ver_addr)
            ver_cb = _UnboundFuncPtr(ctypes.cast(self._ver_tramp, ctypes.c_void_p).value)
            ver_cb.restype = ctypes.c_void_p
            assert isinstance(ver_cb, ctypes._CFuncPtr)
            assert ver_cb.restype is ctypes.c_void_p
            self.qf_version = ver_cb

        def _auth_impl(cfg_ptr: Any) -> int:
            cfg = cfg_ptr.contents
            self.captured.append(
                {
                    "struct_size": int(cfg.struct_size),
                    "device_id": int(cfg.device_id),
                    "plugin_promo_code": cfg.plugin_promo_code,
                }
            )
            return capi.QF_OK

        self._auth_impl = _auth_impl
        self._auth_tramp = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(capi.QFAuthConfig))(_auth_impl)
        auth_cb = _UnboundFuncPtr(ctypes.cast(self._auth_tramp, ctypes.c_void_p).value)
        auth_cb.restype = ctypes.c_void_p
        assert isinstance(auth_cb, ctypes._CFuncPtr)
        assert auth_cb.argtypes is None
        self.qf_auth_configure = auth_cb

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)

    def qf_last_error(self) -> bytes:
        return b""


def test_unbound_cdll_and_v1_v2_struct_size(fake_qf_lib: Any) -> None:
    """S03: Real ctypes._CFuncPtr lazy binding, _DummyCDLL bound-method safety, and 40B/48B/56B fail-safe sizing."""
    v1_size = capi._QF_AUTH_CONFIG_V1_SIZE
    v2_size = capi._QF_AUTH_CONFIG_V2_SIZE
    v3_size = ctypes.sizeof(capi.QFAuthConfig)
    assert v1_size == capi.QFAuthConfig.plugin_promo_code.offset
    assert v2_size == capi.QFAuthConfig.fallback_endpoints.offset
    assert v1_size < v2_size < v3_size
    assert "_QF_AUTH_CONFIG_V1_SIZE" not in capi.__all__
    assert "_QF_AUTH_CONFIG_V2_SIZE" not in capi.__all__
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert v1_size == 40
        assert v2_size == 48
        assert v3_size == 56

    # 1. Real unbound ctypes._CFuncPtr on 0.0.29 CDLL -> binds restype/argtypes and sends 48B + promo code
    lib29 = _RealCFuncPtrCDLL(b"0.0.29")
    assert qf_handle.configure_native_auth(lib29, plugin_promo_code=" abcd2345 ") is True
    assert lib29.qf_version.restype is ctypes.c_char_p
    assert list(lib29.qf_version.argtypes) == []
    assert lib29.qf_auth_configure.restype is ctypes.c_int
    assert list(lib29.qf_auth_configure.argtypes) == [ctypes.POINTER(capi.QFAuthConfig)]
    assert lib29.captured[-1] == {
        "struct_size": v2_size,
        "device_id": 0,
        "plugin_promo_code": b"ABCD2345",
    }

    # 0.0.29 CDLL with invalid promo code -> 48B and plugin_promo_code=None
    assert qf_handle.configure_native_auth(lib29, plugin_promo_code="BAD!\r\n") is True
    assert lib29.captured[-1] == {
        "struct_size": v2_size,
        "device_id": 0,
        "plugin_promo_code": None,
    }

    # 2. Real unbound ctypes._CFuncPtr on 0.0.28 / legacy -pc / unknown-version / clamped CDLL -> fail-safe 40B + None
    for ver_bytes, marker_ver in (
        (b"0.0.28", None),
        (b"1.0.0-pc", None),
        (None, None),
        (b"unparseable", None),
        (b"0.0.29", (0, 0, 28)),
    ):
        legacy_cdll = _RealCFuncPtrCDLL(ver_bytes, marker_ver=marker_ver)
        assert qf_handle.configure_native_auth(legacy_cdll, plugin_promo_code="ABCD2345") is True
        assert legacy_cdll.captured[-1] == {
            "struct_size": v1_size,
            "device_id": 0,
            "plugin_promo_code": None,
        }

    # 3. _DummyBoundMethodCDLL(ctypes.CDLL) with Python bound methods -> zero AttributeError on both 0.0.28 & 0.0.29
    dummy_old = _DummyBoundMethodCDLL(b"0.0.28")
    assert qf_loader._read_runtime_version_string(dummy_old) == "0.0.28"
    assert qf_handle.configure_native_auth(dummy_old, plugin_promo_code="ABCD2345") is True
    assert dummy_old.captured[-1] == {
        "struct_size": v1_size,
        "device_id": 0,
        "plugin_promo_code": None,
    }

    dummy_unknown = _DummyBoundMethodCDLL(None)
    assert qf_loader._read_runtime_version_string(dummy_unknown) is None
    assert qf_handle.configure_native_auth(dummy_unknown, plugin_promo_code="ABCD2345") is True
    assert dummy_unknown.captured[-1] == {
        "struct_size": v1_size,
        "device_id": 0,
        "plugin_promo_code": None,
    }

    dummy_new = _DummyBoundMethodCDLL(b"0.0.29")
    assert qf_loader._read_runtime_version_string(dummy_new) == "0.0.29"
    assert qf_handle.configure_native_auth(dummy_new, plugin_promo_code=" al234567 ") is True
    assert dummy_new.captured[-1] == {
        "struct_size": v2_size,
        "device_id": 0,
        "plugin_promo_code": b"AL234567",
    }

    # 4. Non-CDLL Python mock (FakeQFLib) receives full 48B struct and normalized promo code
    assert qf_handle.configure_native_auth(fake_qf_lib, plugin_promo_code=" hjkm2345 ") is True
    assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "HJKM2345"
    assert qf_handle.configure_native_auth(fake_qf_lib, plugin_promo_code="INVALID!") is True
    assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == ""


def test_plugin_code_thread_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """S04: 8 threads x 500 concurrent set_plugin_code / get_plugin_code stress test."""
    _clear_plugin_state(monkeypatch)
    valid_pool = ("ABCD2345", "HJKMNP29", "AL234567", "Z9Y8X7W6")
    inputs: list[Any] = [*valid_pool, " abcd2345 ", None, "", "BAD!\r\n", "00000000", 42]
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def _worker(tid: int) -> None:
        try:
            barrier.wait()
            for i in range(500):
                val = inputs[(tid + i) % len(inputs)]
                res = qf_cfg.set_plugin_code(val)
                if res is not None:
                    assert len(res) == 8 and res in valid_pool
                seen = qf_cfg.get_plugin_code()
                if seen is not None:
                    assert len(seen) == 8 and seen in valid_pool
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_worker, args=(tid,)) for tid in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
    finally:
        qf_cfg.set_plugin_code(None)


def test_mutation_m5_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """S06 (Mutation M5): Removing 40B downgrade, _CFuncPtr guard, env precedence, or CRLF filter turns RED."""
    _clear_plugin_state(monkeypatch)
    v1_size = capi._QF_AUTH_CONFIG_V1_SIZE

    try:
        # M5(a): Disabling 40B v1 downgrade breaks old 0.0.28 CDLL compatibility assertion
        with monkeypatch.context() as mp:
            mp.setattr(qf_handle, "_MIN_ENGINE_VERSION_PLUGIN_PROMO", (0, 0, 0))
            lib28 = _RealCFuncPtrCDLL(b"0.0.28")
            qf_handle.configure_native_auth(lib28, plugin_promo_code="ABCD2345")
            assert lib28.captured[-1]["struct_size"] != v1_size

        # Also verify removing `eff_ver is None` check turns unknown-version CDLL RED
        handle_src = inspect.getsource(qf_handle.configure_native_auth)
        assert "eff_ver is None or eff_ver < _MIN_ENGINE_VERSION_PLUGIN_PROMO" in handle_src
        mut_v1_src = handle_src.replace(
            "use_v1_size = is_real_cdll and (eff_ver is None or eff_ver < _MIN_ENGINE_VERSION_PLUGIN_PROMO)",
            "use_v1_size = False",
        )
        assert mut_v1_src != handle_src
        ns_v1 = dict(qf_handle.__dict__)
        exec(compile(mut_v1_src, "<m5a>", "exec"), ns_v1)  # noqa: S102
        lib_unknown = _RealCFuncPtrCDLL(None)
        ns_v1["configure_native_auth"](lib_unknown, plugin_promo_code="ABCD2345")
        assert lib_unknown.captured[-1]["struct_size"] != v1_size

        # M5(b): Removing isinstance(fn, ctypes._CFuncPtr) guard crashes _DummyBoundMethodCDLL with AttributeError
        assert "isinstance(fn, ctypes._CFuncPtr)" in handle_src
        mut_guard_src = handle_src.replace("isinstance(fn, ctypes._CFuncPtr) and ", "")
        assert mut_guard_src != handle_src
        ns_guard = dict(qf_handle.__dict__)
        exec(compile(mut_guard_src, "<m5b_handle>", "exec"), ns_guard)  # noqa: S102
        with pytest.raises(AttributeError):
            ns_guard["configure_native_auth"](_DummyBoundMethodCDLL(b"0.0.29"), plugin_promo_code="ABCD2345")

        loader_src = inspect.getsource(qf_loader._read_runtime_version_string)
        assert "isinstance(fn, ctypes._CFuncPtr)" in loader_src
        mut_loader_src = loader_src.replace("if isinstance(fn, ctypes._CFuncPtr):", "if True:")
        assert mut_loader_src != loader_src
        ns_loader = dict(qf_loader.__dict__)
        exec(compile(mut_loader_src, "<m5b_loader>", "exec"), ns_loader)  # noqa: S102
        with pytest.raises(AttributeError):
            ns_loader["_read_runtime_version_string"](_DummyBoundMethodCDLL(b"0.0.29"))

        # M5(c): Reversing QUANTFUNC_PLUGIN_CODE > QF_PLUGIN_CODE precedence breaks precedence assertion
        monkeypatch.setenv("QUANTFUNC_PLUGIN_CODE", "ABCD2345")
        monkeypatch.setenv("QF_PLUGIN_CODE", "HJKMNP29")
        assert qf_cfg.get_plugin_code() == "ABCD2345"
        with monkeypatch.context() as mp:
            mp.setattr(qf_cfg, "_ENV_PLUGIN_CODE", "QF_PLUGIN_CODE")
            mp.setattr(qf_cfg, "_ENV_PLUGIN_CODE_ALT", "QUANTFUNC_PLUGIN_CODE")
            assert qf_cfg.get_plugin_code() != "ABCD2345"

        # M5(d): Removing control-char rejection before strip lets leading CRLF slip through -> RED
        norm_src = inspect.getsource(qf_handle._normalize_plugin_promo_code)
        mut_crlf_src = norm_src.replace('trimmed = raw.strip(" \\t")', "trimmed = raw.strip()").replace(
            'if (code < 0x20 or code == 0x7F) and ch != "\\t":',
            "if False:",
        )
        assert mut_crlf_src != norm_src
        ns_crlf = dict(qf_handle.__dict__)
        exec(compile(mut_crlf_src, "<m5d>", "exec"), ns_crlf)  # noqa: S102
        assert qf_handle._normalize_plugin_promo_code("\r\nABCD2345") == ""
        assert ns_crlf["_normalize_plugin_promo_code"]("\r\nABCD2345") == "ABCD2345"
    finally:
        qf_cfg.set_plugin_code(None)


def test_dit_base_transformer_calls_sync_native_auth_config_source_contract() -> None:
    """Zero-torch AST contract: QuantFuncBaseTransformer syncs qf_auth_configure before xfm create/recreate/estimate."""
    import ast

    base_src = (REPO_ROOT / "quantfunc" / "models" / "base.py").read_text(encoding="utf-8")
    tree = ast.parse(base_src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QuantFuncBaseTransformer"
    )
    methods = {n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef)}
    for mname in ("from_pretrained", "_recreate_handle_on_device", "estimate_vram"):
        fn_node = methods[mname]
        sync_lines = [
            node.lineno
            for node in ast.walk(fn_node)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sync_native_auth_config"
        ]
        assert sync_lines, f"QuantFuncBaseTransformer.{mname} must call sync_native_auth_config"


def test_cli_license_http_forwards_plugin_promo_code_and_omits_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI license activate (trial & bind) and refresh forward sanitized X-QF-Plugin-Code only when valid."""
    import argparse
    import json
    import urllib.request

    from quantfunc import cli as qf_cli

    _clear_plugin_state(monkeypatch)
    seen_headers: list[dict[str, str]] = []

    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "license": {
                        "payload": {
                            "tier": "trial",
                            "mode": "online",
                            "license_id": "lic-1",
                            "machine_gpu_uuid": "11111111-2222-3333-4444-555555555555",
                            "binding_epoch": 1,
                            "lease_seq": 1,
                            "gpu_count_bound": 1,
                            "hard_expire_at": "2026-12-31T00:00:00Z",
                        },
                        "sig_ed25519": "sig-demo",
                    }
                }
            ).encode("utf-8")

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 30) -> _FakeResp:
        _ = timeout
        seen_headers.append({k.lower(): v for k, v in req.header_items()})
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    lic_file = tmp_path / ".qf_license"

    # 1a. Valid promo code via env -> X-QF-Plugin-Code attached on activate (--trial), activate (bind with api_key), and refresh
    monkeypatch.setenv("QUANTFUNC_PLUGIN_CODE", " abcd2345 ")
    rc_act = qf_cli._cmd_license_activate(
        argparse.Namespace(
            trial=True,
            license_path=str(lic_file),
            keyfile=str(tmp_path / "missing_cfg.json"),
            server_url="https://service.quantfunc.com",
            machine_gpu_uuid="11111111-2222-3333-4444-555555555555",
            gpu_label=None,
            json=True,
        )
    )
    assert rc_act == 0
    assert seen_headers[-1].get("x-qf-plugin-code") == "ABCD2345"

    # 1b. Non-trial bind path (trial=False with api_key): sends both Authorization Bearer and X-QF-Plugin-Code
    fake_api_key = "qf_" + ("a1b2c3d4" * 8)
    monkeypatch.setenv("QUANTFUNC_API_KEY", fake_api_key)
    rc_bind = qf_cli._cmd_license_activate(
        argparse.Namespace(
            trial=False,
            license_path=str(lic_file),
            keyfile=str(tmp_path / "missing_cfg.json"),
            server_url="https://service.quantfunc.com",
            machine_gpu_uuid="11111111-2222-3333-4444-555555555555",
            gpu_label=None,
            json=True,
        )
    )
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    assert rc_bind == 0
    assert seen_headers[-1].get("authorization") == f"Bearer {fake_api_key}"
    assert seen_headers[-1].get("x-qf-plugin-code") == "ABCD2345"

    rc_ref = qf_cli._cmd_license_refresh(
        argparse.Namespace(
            license_path=str(lic_file),
            keyfile=str(tmp_path / "missing_cfg.json"),
            server_url="https://service.quantfunc.com",
            json=True,
        )
    )
    assert rc_ref == 0
    assert seen_headers[-1].get("x-qf-plugin-code") == "ABCD2345"

    # 2. Malformed / CRLF promo code -> silently omitted (no header injection)
    monkeypatch.setenv("QUANTFUNC_PLUGIN_CODE", "BAD!\r\nX-Injected: 1")
    rc_ref2 = qf_cli._cmd_license_refresh(
        argparse.Namespace(
            license_path=str(lic_file),
            keyfile=str(tmp_path / "missing_cfg.json"),
            server_url="https://service.quantfunc.com",
            json=True,
        )
    )
    assert rc_ref2 == 0
    assert "x-qf-plugin-code" not in seen_headers[-1]
    assert "x-injected" not in seen_headers[-1]


def test_parse_auth_guidance_pro_card_and_plan_codes() -> None:
    """PRO_CARD_NOT_ALLOWED and Plan A guidance codes resolve exact action/urls/default messages."""
    from quantfunc.native.errors import parse_auth_guidance

    g_pro = parse_auth_guidance(
        "[QF_GUIDANCE:PRO_CARD_NOT_ALLOWED] "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )
    assert g_pro is not None
    assert g_pro.error_code == "PRO_CARD_NOT_ALLOWED"
    assert g_pro.action == "upgrade"
    assert g_pro.requires_api_key is False
    assert "Studio" in g_pro.message

    g_gpu = parse_auth_guidance(
        "[QF_GUIDANCE:GPU_COUNT_LIMIT_EXCEEDED] Too many GPUs "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )
    assert g_gpu is not None and g_gpu.action == "upgrade"

    g_lock = parse_auth_guidance(
        "[QF_GUIDANCE:BINDING_OFFLINE_LOCKED] Locked "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )
    assert g_lock is not None and g_lock.action == "manage_devices"

    g_nvfp4 = parse_auth_guidance(
        "[QF_GUIDANCE:K_SM120_USE_NVFP4] Use NVFP4 "
        "(pricing: https://www.quantfunc.com/install | account: https://www.quantfunc.com/account)"
    )
    assert g_nvfp4 is not None and g_nvfp4.action == "use_nvfp4"


