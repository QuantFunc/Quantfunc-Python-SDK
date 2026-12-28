"""Unit and mutation tests for QuantFuncVAE live auth reload and per-field explicit overrides (U30 / M09)."""

from __future__ import annotations

import json
import os
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch

from quantfunc.core import config as qf_cfg
from quantfunc.core.config import AuthConfig, clear_api_key, save_api_key
from quantfunc.models import vae as vae_mod
from quantfunc.models.vae import (
    LazyNativeFastVaeHandle,
    NativeFastVaeHandle,
    QuantFuncVAE,
)
from quantfunc.native import capi
from quantfunc.native.errors import AuthError
from test_fast_vae_sdk import FakeV027VaeLib

_KEY_A = "qf_" + ("a" * 64)
_KEY_B = "qf_" + ("b" * 64)
_KEY_X = "qf_" + ("c" * 64)
_KEY_ENV = "qf_" + ("d" * 64)
_URL_1 = "https://one.quantfunc.example"
_URL_2 = "https://two.quantfunc.example"
_URL_EXPLICIT = "https://explicit.quantfunc.example"


def _write_min_flux1_vae(path: Path) -> Path:
    tensors: dict[str, tuple[str, list[int]]] = {
        "decoder.conv_in.weight": ("F32", [8, 16, 3, 3]),
        "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
        "decoder.up.0.block.0.conv1.weight": ("F32", [4, 4, 3, 3]),
        "decoder.up.1.upsample.conv.weight": ("F32", [4, 8, 3, 3]),
        "decoder.up.2.upsample.conv.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up.3.upsample.conv.weight": ("F32", [8, 8, 3, 3]),
        "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
    }
    hdr: dict[str, Any] = {}
    blob = bytearray()
    for name, (dt, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        raw = b"\x00" * (n * 4)
        start = len(blob)
        blob.extend(raw)
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [start, len(blob)]}
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(raw_hdr).to_bytes(8, "little") + raw_hdr + bytes(blob))
    return path


class _SpyVaeAuthLib(FakeV027VaeLib):
    """FakeV027VaeLib tracking exact ordering of auth configure vs native VAE calls."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.call_order: list[str] = []

    def _qf_auth_configure(self, cfg_ptr: Any) -> int:
        rc = super()._qf_auth_configure(cfg_ptr)
        self.call_order.append("qf_auth_configure")
        return rc

    def _impl_estimate(self, p_ptr: Any, est_ptr: Any) -> int:
        self.call_order.append("qf_vae_estimate_vram")
        return super()._impl_estimate(p_ptr, est_ptr)

    def _impl_create(self, p_ptr: Any, out_ptr: Any) -> int:
        self.call_order.append("qf_vae_create")
        return super()._impl_create(p_ptr, out_ptr)

    def reset_spy(self) -> None:
        self.call_order.clear()
        self.auth_configs.clear()
        self.created_records.clear()


@pytest.fixture()
def auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    cfg_path = tmp_path / "cfg" / "config.json"
    cache_default = tmp_path / "default_cache"
    cache_explicit = tmp_path / "explicit_cache"
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("QF_CACHE_DIR", str(cache_default))
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)
    monkeypatch.delenv("QF_NATIVE_KEYFILE", raising=False)
    qf_cfg.clear_config_json_cache()
    ckpt = _write_min_flux1_vae(tmp_path / "flux1_vae.safetensors")
    return {
        "cfg_path": cfg_path,
        "cache_default": cache_default,
        "cache_explicit": cache_explicit,
        "ckpt": ckpt,
    }


def _install_spies(
    monkeypatch: pytest.MonkeyPatch,
    lib: _SpyVaeAuthLib,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    resolve_calls: list[dict[str, Any]] = []
    sync_calls: list[dict[str, Any]] = []
    orig_resolve = vae_mod.resolve_auth
    orig_sync = vae_mod.sync_native_auth_config

    def _spy_resolve(*args: Any, **kwargs: Any) -> AuthConfig:
        resolve_calls.append({"args": args, "kwargs": dict(kwargs)})
        return orig_resolve(*args, **kwargs)

    def _spy_sync(target_lib: Any, auth_cfg: AuthConfig | None = None, **kwargs: Any) -> AuthConfig:
        sync_calls.append({"auth_cfg": auth_cfg, "kwargs": dict(kwargs)})
        return orig_sync(target_lib, auth_cfg, **kwargs)

    monkeypatch.setattr(vae_mod, "_acquire_native_lib_for_vae", lambda *_a, **_kw: lib)
    monkeypatch.setattr(vae_mod, "resolve_auth", _spy_resolve)
    monkeypatch.setattr(vae_mod, "sync_native_auth_config", _spy_sync)
    return resolve_calls, sync_calls


@pytest.mark.parametrize(
    ("case_name", "pass_kwargs", "expect_key", "expect_url", "expect_cache_key", "expect_explicit"),
    [
        (
            "none",
            {},
            _KEY_B,
            _URL_2,
            "cache_default",
            (None, None, None),
        ),
        (
            "cache_dir_only",
            {"cache_dir": "explicit"},
            _KEY_B,
            _URL_2,
            "cache_explicit",
            (None, None, "explicit"),
        ),
        (
            "server_url_only",
            {"server_url": _URL_EXPLICIT},
            _KEY_B,
            _URL_EXPLICIT,
            "cache_default",
            (None, _URL_EXPLICIT, None),
        ),
        (
            "explicit_api_key",
            {"api_key": _KEY_X},
            _KEY_X,
            _URL_2,
            "cache_default",
            (_KEY_X, None, None),
        ),
    ],
)
def test_lazy_vae_per_field_overrides_pick_up_key_b_without_freezing_key_a(
    auth_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    pass_kwargs: dict[str, Any],
    expect_key: str,
    expect_url: str,
    expect_cache_key: str,
    expect_explicit: tuple[str | None, str | None, str | None],
) -> None:
    save_api_key(_KEY_A, server_url=_URL_1)
    lib = _SpyVaeAuthLib()
    resolve_calls, sync_calls = _install_spies(monkeypatch, lib)

    kwargs = dict(pass_kwargs)
    if kwargs.get("cache_dir") == "explicit":
        kwargs["cache_dir"] = auth_env["cache_explicit"]

    vae = QuantFuncVAE.from_pretrained(auth_env["ckpt"], device="cuda:0", lazy=True, **kwargs)
    try:
        # Lazy construction must not freeze AuthConfig or eagerly resolve/sync auth.
        assert vae._auth_config is None, case_name
        exp_k, exp_u, exp_c = expect_explicit
        exp_c_abs = os.path.abspath(auth_env["cache_explicit"]) if exp_c == "explicit" else None
        assert (vae._explicit_api_key, vae._explicit_server_url, vae._explicit_cache_dir) == (
            exp_k,
            exp_u,
            exp_c_abs,
        )
        assert resolve_calls == []
        assert sync_calls == []
        assert lib.call_order == []

        # Rotate config.json to key B and server_url 2 BEFORE first materialization.
        save_api_key(_KEY_B, server_url=_URL_2)

        vae.ensure()
        assert len(resolve_calls) == 1, f"{case_name}: expected single resolve_auth"
        assert len(sync_calls) == 1, f"{case_name}: expected single sync_native_auth_config"
        assert lib.call_order == ["qf_auth_configure", "qf_vae_create"]
        assert len(lib.auth_configs) == 1
        got = lib.auth_configs[-1]
        assert got["api_key"] == expect_key
        assert got["server_url"] == expect_url
        assert got["cache_dir"] == os.path.abspath(auth_env[expect_cache_key])

        # Second ensure() on already-materialized handle performs zero extra sync/resolve.
        vae.ensure()
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert len(lib.auth_configs) == 1
    finally:
        vae.close()


@pytest.mark.parametrize(
    "override_kind",
    ["none", "cache_dir_only", "server_url_only", "explicit_api_key"],
)
def test_lazy_vae_clear_api_key_fallback_and_env_precedence(
    auth_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    override_kind: str,
) -> None:
    save_api_key(_KEY_A, server_url=_URL_1)
    lib = _SpyVaeAuthLib()
    resolve_calls, sync_calls = _install_spies(monkeypatch, lib)

    kwargs: dict[str, Any] = {}
    if override_kind == "cache_dir_only":
        kwargs["cache_dir"] = auth_env["cache_explicit"]
    elif override_kind == "server_url_only":
        kwargs["server_url"] = _URL_EXPLICIT
    elif override_kind == "explicit_api_key":
        kwargs["api_key"] = _KEY_X

    vae = QuantFuncVAE.from_pretrained(auth_env["ckpt"], device="cuda:0", lazy=True, **kwargs)
    try:
        assert clear_api_key() is True

        # No env var: non-explicit api_key falls back to empty key; explicit api_key stays X.
        est_empty = vae.estimate_vram()
        assert est_empty.bytes is not None
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.call_order == ["qf_auth_configure", "qf_vae_estimate_vram"]
        assert lib.auth_configs[-1]["api_key"] == (_KEY_X if override_kind == "explicit_api_key" else "")

        # With env var set: env beats empty config file, explicit api_key still beats env.
        monkeypatch.setenv("QUANTFUNC_API_KEY", _KEY_ENV)
        resolve_calls.clear()
        sync_calls.clear()
        lib.reset_spy()

        vae.ensure()
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.call_order == ["qf_auth_configure", "qf_vae_create"]
        assert lib.auth_configs[-1]["api_key"] == (_KEY_X if override_kind == "explicit_api_key" else _KEY_ENV)
    finally:
        vae.close()


def test_lifecycle_single_sync_estimate_migrate_retry_and_eager_reload(
    auth_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_api_key(_KEY_A, server_url=_URL_1)
    lib = _SpyVaeAuthLib(create_rc=capi.QF_ERR_AUTH)
    resolve_calls, sync_calls = _install_spies(monkeypatch, lib)

    # Lazy VAE: failed ensure() with key A, rotate to key B, retry succeeds with single sync each.
    vae = QuantFuncVAE.from_pretrained(
        auth_env["ckpt"],
        device="cuda:0",
        lazy=True,
        cache_dir=auth_env["cache_explicit"],
    )
    try:
        # Unmaterialized .to("cuda:1") performs zero auth resolution or sync.
        vae.to("cuda:1")
        assert resolve_calls == []
        assert sync_calls == []
        assert lib.call_order == []

        with pytest.raises(AuthError):
            vae.ensure()
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.call_order == ["qf_auth_configure", "qf_vae_create"]
        assert lib.auth_configs[-1]["api_key"] == _KEY_A
        assert lib.auth_configs[-1]["device_id"] == 1

        # Rotate key and succeed on retry.
        save_api_key(_KEY_B, server_url=_URL_2)
        lib.create_rc = capi.QF_OK
        resolve_calls.clear()
        sync_calls.clear()
        lib.reset_spy()

        vae.ensure()
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.call_order == ["qf_auth_configure", "qf_vae_create"]
        assert lib.auth_configs[-1]["api_key"] == _KEY_B
        assert lib.auth_configs[-1]["server_url"] == _URL_2
        assert lib.auth_configs[-1]["cache_dir"] == os.path.abspath(auth_env["cache_explicit"])
        assert lib.auth_configs[-1]["device_id"] == 1

        # Rotate back to key A and migrate device on materialized handle: single sync with device_id=0.
        save_api_key(_KEY_A, server_url=_URL_1)
        resolve_calls.clear()
        sync_calls.clear()
        lib.reset_spy()

        vae.to("cuda:0")
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.call_order == ["qf_auth_configure", "qf_vae_create"]
        assert lib.auth_configs[-1]["api_key"] == _KEY_A
        assert lib.auth_configs[-1]["device_id"] == 0

        # Same-device .to("cuda:0") is a no-op.
        resolve_calls.clear()
        sync_calls.clear()
        lib.reset_spy()
        vae.to("cuda:0")
        assert resolve_calls == []
        assert sync_calls == []
        assert lib.call_order == []
    finally:
        vae.close()

    # Eager from_pretrained(..., cache_dir=..., lazy=False): single sync at create, live reload afterwards.
    save_api_key(_KEY_A, server_url=_URL_1)
    resolve_calls.clear()
    sync_calls.clear()
    lib.reset_spy()
    eager = QuantFuncVAE.from_pretrained(
        auth_env["ckpt"],
        device="cuda:0",
        lazy=False,
        cache_dir=auth_env["cache_explicit"],
    )
    try:
        assert eager._auth_config is None
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.call_order == ["qf_auth_configure", "qf_vae_create"]
        assert lib.auth_configs[-1]["api_key"] == _KEY_A

        save_api_key(_KEY_B, server_url=_URL_2)
        resolve_calls.clear()
        sync_calls.clear()
        lib.reset_spy()
        _ = eager.estimate_vram()
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.call_order == ["qf_auth_configure", "qf_vae_estimate_vram"]
        assert lib.auth_configs[-1]["api_key"] == _KEY_B
        assert lib.auth_configs[-1]["server_url"] == _URL_2
        assert lib.auth_configs[-1]["cache_dir"] == os.path.abspath(auth_env["cache_explicit"])
    finally:
        eager.close()


def test_direct_handle_materialize_weakref_cycle_freedom_and_validation(
    auth_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_api_key(_KEY_A, server_url=_URL_1)
    lib = _SpyVaeAuthLib()
    resolve_calls, sync_calls = _install_spies(monkeypatch, lib)

    # Whitespace-only overrides normalize to None (no fake override recorded).
    vae_ws = QuantFuncVAE.from_pretrained(
        auth_env["ckpt"],
        device="cuda:0",
        lazy=True,
        api_key="   ",
        server_url="   ",
        cache_dir="   ",
    )
    try:
        assert (vae_ws._explicit_api_key, vae_ws._explicit_server_url, vae_ws._explicit_cache_dir) == (
            None,
            None,
            None,
        )
        # Calling handle.materialize() directly (bypassing vae.ensure()) still reloads key B once.
        save_api_key(_KEY_B, server_url=_URL_2)
        assert isinstance(vae_ws._native_handle, LazyNativeFastVaeHandle)
        vae_ws._native_handle.materialize()
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.auth_configs[-1]["api_key"] == _KEY_B
    finally:
        vae_ws.close()

    # Relative cache_dir resolves to abspath at construction; invalid explicit values fail fast.
    monkeypatch.chdir(auth_env["cfg_path"].parent)
    vae_rel = QuantFuncVAE.from_pretrained(
        auth_env["ckpt"],
        device="cuda:0",
        lazy=True,
        cache_dir=Path("rel_cache"),
    )
    try:
        assert vae_rel._explicit_cache_dir == os.path.abspath("rel_cache")
    finally:
        vae_rel.close()

    with pytest.raises(ValueError, match="API key"):
        QuantFuncVAE.from_pretrained(auth_env["ckpt"], device="cuda:0", lazy=True, api_key="not-a-valid-key")
    with pytest.raises(ValueError):
        QuantFuncVAE.from_pretrained(
            auth_env["ckpt"], device="cuda:0", lazy=True, server_url="http://insecure.example"
        )

    # Zero reference cycle between QuantFuncVAE and LazyNativeFastVaeHandle, and detached handle survives.
    save_api_key(_KEY_A, server_url=_URL_1)
    resolve_calls.clear()
    sync_calls.clear()
    lib.reset_spy()
    vae_det = QuantFuncVAE.from_pretrained(
        auth_env["ckpt"],
        device="cuda:0",
        lazy=True,
        server_url=_URL_EXPLICIT,
    )
    vae_ref = weakref.ref(vae_det)
    detached_handle = vae_det._native_handle
    assert isinstance(detached_handle, LazyNativeFastVaeHandle)
    detached_hook = detached_handle._on_before_create
    assert callable(detached_hook)
    del vae_det
    assert vae_ref() is None, "reference cycle kept QuantFuncVAE alive"

    # QuantFuncVAE.__del__ closed the lazy handle; the fallback hook still resolves live auth safely.
    with pytest.raises(RuntimeError, match="already closed"):
        detached_handle.materialize()
    save_api_key(_KEY_B, server_url=_URL_2)
    detached_hook(lib, device_id=0)
    assert len(resolve_calls) == 1
    assert len(sync_calls) == 1
    assert lib.auth_configs[-1]["api_key"] == _KEY_B
    assert lib.auth_configs[-1]["server_url"] == _URL_EXPLICIT


def test_direct_handle_without_hook_and_mutation_m09_red_arms(
    auth_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_api_key(_KEY_A, server_url=_URL_1)
    lib = _SpyVaeAuthLib()
    resolve_calls, sync_calls = _install_spies(monkeypatch, lib)

    # Direct LazyNativeFastVaeHandle constructed without on_before_create: ensure/estimate/to still sync once.
    raw_lazy = LazyNativeFastVaeHandle(lib, weights_path=auth_env["ckpt"], device_id=0)
    probe = QuantFuncVAE.from_pretrained(auth_env["ckpt"], device="cuda:0", lazy=True)
    info = probe.info
    probe.close()

    explicit_auth = AuthConfig(api_key=_KEY_X, server_url=_URL_EXPLICIT)
    vae_raw_lazy = QuantFuncVAE(
        info,
        native_handle=raw_lazy,
        compute_dtype=torch.float32,
        device=torch.device("cuda", 0),
        auth_config=explicit_auth,
    )
    try:
        _ = vae_raw_lazy.estimate_vram()
        assert len(resolve_calls) == 0
        assert len(sync_calls) == 1
        assert lib.auth_configs[-1]["api_key"] == _KEY_X

        sync_calls.clear()
        lib.reset_spy()
        vae_raw_lazy.ensure()
        assert len(sync_calls) == 1
        assert lib.auth_configs[-1]["api_key"] == _KEY_X

        sync_calls.clear()
        lib.reset_spy()
        vae_raw_lazy.to("cuda:1")
        assert len(sync_calls) == 1
        assert lib.auth_configs[-1]["api_key"] == _KEY_X
        assert lib.auth_configs[-1]["device_id"] == 1

        # Clearing _auth_config switches back to live resolve_auth() dynamically.
        save_api_key(_KEY_B, server_url=_URL_2)
        vae_raw_lazy._auth_config = None
        resolve_calls.clear()
        sync_calls.clear()
        lib.reset_spy()
        _ = vae_raw_lazy.estimate_vram()
        assert len(resolve_calls) == 1
        assert len(sync_calls) == 1
        assert lib.auth_configs[-1]["api_key"] == _KEY_B
    finally:
        vae_raw_lazy.close()

    # Direct non-lazy NativeFastVaeHandle without on_before_create: estimate_vram and .to() sync once.
    raw_real = NativeFastVaeHandle.create(lib, weights_path=auth_env["ckpt"], device_id=0)
    vae_raw_real = QuantFuncVAE(
        info,
        native_handle=raw_real,
        compute_dtype=torch.float32,
        device=torch.device("cuda", 0),
        auth_config=explicit_auth,
    )
    try:
        sync_calls.clear()
        lib.reset_spy()
        _ = vae_raw_real.estimate_vram()
        assert len(sync_calls) == 1
        assert lib.auth_configs[-1]["api_key"] == _KEY_X

        sync_calls.clear()
        lib.reset_spy()
        vae_raw_real.to("cuda:1")
        assert len(sync_calls) == 1
        assert lib.auth_configs[-1]["api_key"] == _KEY_X
        assert lib.auth_configs[-1]["device_id"] == 1
    finally:
        vae_raw_real.close()

    # Mutation M09 arm: freezing AuthConfig(keyA) at construction (pre-fix bug) MUST fail key B contract.
    save_api_key(_KEY_A, server_url=_URL_1)
    vae_mut = QuantFuncVAE.from_pretrained(
        auth_env["ckpt"],
        device="cuda:0",
        lazy=True,
        cache_dir=auth_env["cache_explicit"],
    )
    try:
        vae_mut._auth_config = qf_cfg.resolve_auth(cache_dir=auth_env["cache_explicit"], required=False)
        save_api_key(_KEY_B, server_url=_URL_2)
        lib.reset_spy()
        vae_mut.ensure()
        assert lib.auth_configs[-1]["api_key"] == _KEY_A
        assert lib.auth_configs[-1]["api_key"] != _KEY_B
    finally:
        vae_mut.close()

    # Mutation arm (duplicate sync guard): without the _on_before_create check, sync fires twice.
    save_api_key(_KEY_B, server_url=_URL_2)
    vae_dup = QuantFuncVAE.from_pretrained(auth_env["ckpt"], device="cuda:0", lazy=True)
    try:
        sync_calls.clear()
        lib.reset_spy()
        assert isinstance(vae_dup._native_handle, LazyNativeFastVaeHandle)
        assert callable(vae_dup._native_handle._on_before_create)
        vae_dup._sync_live_auth(lib, device_id=0)
        vae_dup.ensure()
        assert len(sync_calls) == 2
        assert len(sync_calls) != 1
    finally:
        vae_dup.close()


def test_default_key_rotation_preserves_per_lib_device_url_cache_and_fallbacks(
    auth_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rotating default API key must preserve per-lib device_id, explicit server_url, cache_dir, and fallback_endpoints."""
    from quantfunc.native import loader as _loader

    save_api_key(_KEY_A, server_url=_URL_1)
    lib = _SpyVaeAuthLib()
    monkeypatch.setattr(vae_mod, "_acquire_native_lib_for_vae", lambda *_a, **_kw: lib)
    monkeypatch.setattr(_loader, "_LIB", lib)

    vae1 = QuantFuncVAE.from_pretrained(
        auth_env["ckpt"],
        device="cuda:1",
        lazy=True,
        server_url=_URL_EXPLICIT,
        cache_dir=auth_env["cache_explicit"],
    )
    vae2 = QuantFuncVAE.from_pretrained(
        auth_env["ckpt"],
        device="cuda:1",
        lazy=True,
        server_url=_URL_EXPLICIT,
        cache_dir=auth_env["cache_explicit"],
    )
    try:
        vae1.ensure()
        rec0 = lib.auth_configs[-1]
        assert rec0["api_key"] == _KEY_A
        assert rec0["server_url"] == _URL_EXPLICIT
        assert rec0["cache_dir"] == str(auth_env["cache_explicit"])
        assert rec0["device_id"] == 1

        # Rotate default key A -> B with a new default server_url
        lib.reset_spy()
        save_api_key(_KEY_B, server_url=_URL_2)
        rec_refresh_b = lib.auth_configs[-1]
        assert rec_refresh_b["api_key"] == _KEY_B
        assert rec_refresh_b["server_url"] == _URL_EXPLICIT
        assert rec_refresh_b["cache_dir"] == str(auth_env["cache_explicit"])
        assert rec_refresh_b["device_id"] == 1

        # Subsequent estimate_vram() on materialized vae1 and ensure() on lazy vae2 keep explicit settings
        lib.reset_spy()
        _ = vae1.estimate_vram()
        rec_est = lib.auth_configs[-1]
        assert rec_est["api_key"] == _KEY_B
        assert rec_est["server_url"] == _URL_EXPLICIT
        assert rec_est["cache_dir"] == str(auth_env["cache_explicit"])
        assert rec_est["device_id"] == 1

        lib.reset_spy()
        vae2.ensure()
        rec_ens2 = lib.auth_configs[-1]
        assert rec_ens2["api_key"] == _KEY_B
        assert rec_ens2["server_url"] == _URL_EXPLICIT
        assert rec_ens2["cache_dir"] == str(auth_env["cache_explicit"])
        assert rec_ens2["device_id"] == 1

        # Clear default key B -> "" while keeping explicit url/cache/device_id=1
        lib.reset_spy()
        assert clear_api_key() is True
        rec_clear = lib.auth_configs[-1]
        assert rec_clear["api_key"] == ""
        assert rec_clear["server_url"] == _URL_EXPLICIT
        assert rec_clear["cache_dir"] == str(auth_env["cache_explicit"])
        assert rec_clear["device_id"] == 1

        lib.reset_spy()
        _ = vae1.estimate_vram()
        rec_est_clr = lib.auth_configs[-1]
        assert rec_est_clr["api_key"] == ""
        assert rec_est_clr["server_url"] == _URL_EXPLICIT
        assert rec_est_clr["cache_dir"] == str(auth_env["cache_explicit"])
        assert rec_est_clr["device_id"] == 1
    finally:
        vae1.close()
        vae2.close()

    # Fallback endpoints (both explicit non-empty and explicit empty tuple) & non-explicit lib device_id=2
    save_api_key(_KEY_A, server_url=_URL_1)
    lib_fb = _SpyVaeAuthLib()
    lib_empty_fb = _SpyVaeAuthLib()
    lib_def_d2 = _SpyVaeAuthLib()
    monkeypatch.setattr(_loader, "_LIB", lib_fb)
    qf_cfg.sync_native_auth_config(
        lib_fb,
        qf_cfg.resolve_auth(server_url=_URL_EXPLICIT, cache_dir=auth_env["cache_explicit"], required=False),
        device_id=1,
        fallback_endpoints=("https://fb-custom.quantfunc.example",),
    )
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib_fb, lib_empty_fb, lib_def_d2])
    qf_cfg.sync_native_auth_config(
        lib_empty_fb,
        qf_cfg.resolve_auth(required=False),
        device_id=3,
        fallback_endpoints=(),
    )
    qf_cfg.sync_native_auth_config(lib_def_d2, qf_cfg.resolve_auth(required=False), device_id=2)

    save_api_key(_KEY_B, server_url=_URL_2)
    assert lib_fb.auth_configs[-1]["api_key"] == _KEY_B
    assert lib_fb.auth_configs[-1]["device_id"] == 1
    assert lib_fb.auth_configs[-1]["server_url"] == _URL_EXPLICIT
    assert lib_fb.auth_configs[-1]["cache_dir"] == str(auth_env["cache_explicit"])
    assert json.loads(lib_fb.auth_configs[-1]["fallback_endpoints"]) == ["https://fb-custom.quantfunc.example"]

    assert lib_empty_fb.auth_configs[-1]["api_key"] == _KEY_B
    assert lib_empty_fb.auth_configs[-1]["device_id"] == 3
    assert json.loads(lib_empty_fb.auth_configs[-1]["fallback_endpoints"]) == []

    # Non-explicit lib rotates server_url with config.json while preserving device_id=2
    assert lib_def_d2.auth_configs[-1]["api_key"] == _KEY_B
    assert lib_def_d2.auth_configs[-1]["server_url"] == _URL_2
    assert lib_def_d2.auth_configs[-1]["device_id"] == 2


def test_direct_auth_config_explicit_fields_preserved_across_rotation_and_clear(
    auth_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directly constructed AuthConfig retains server_url, cache_dir, and fallback_endpoints across save/rotate/clear."""
    from quantfunc.native import loader as _loader

    save_api_key(_KEY_A, server_url=_URL_1)
    lib = _SpyVaeAuthLib()
    monkeypatch.setattr(_loader, "_LIB", lib)
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib])

    direct_auth = AuthConfig(
        server_url=_URL_EXPLICIT,
        cache_dir=str(auth_env["cache_explicit"]),
        fallback_endpoints=("https://fb-direct.quantfunc.example",),
    )
    qf_cfg.sync_native_auth_config(lib, direct_auth, device_id=3)

    save_api_key(_KEY_B, server_url=_URL_2)
    rec_b = lib.auth_configs[-1]
    assert rec_b["api_key"] == _KEY_B
    assert rec_b["device_id"] == 3
    assert rec_b["server_url"] == _URL_EXPLICIT
    assert rec_b["cache_dir"] == str(auth_env["cache_explicit"])
    assert json.loads(rec_b["fallback_endpoints"]) == ["https://fb-direct.quantfunc.example"]

    assert clear_api_key() is True
    rec_clr = lib.auth_configs[-1]
    assert rec_clr["api_key"] == ""
    assert rec_clr["device_id"] == 3
    assert rec_clr["server_url"] == _URL_EXPLICIT
    assert rec_clr["cache_dir"] == str(auth_env["cache_explicit"])
    assert json.loads(rec_clr["fallback_endpoints"]) == ["https://fb-direct.quantfunc.example"]


def test_explicit_plugin_promo_code_preserved_across_rotation_and_clear(
    auth_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_auth(plugin_promo_code=...) keeps explicit promo code while global-inherited lib tracks global code."""
    from quantfunc.native import loader as _loader

    monkeypatch.delenv("QUANTFUNC_PLUGIN_CODE", raising=False)
    monkeypatch.delenv("QF_PLUGIN_CODE", raising=False)
    save_api_key(_KEY_A, server_url=_URL_1)
    lib_exp = _SpyVaeAuthLib()
    lib_def = _SpyVaeAuthLib()
    monkeypatch.setattr(_loader, "_LIB", lib_exp)
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib_exp, lib_def])
    try:
        assert qf_cfg.set_plugin_code("PRKC4567") == "PRKC4567"
        qf_cfg.sync_native_auth_config(lib_exp, qf_cfg.resolve_auth(plugin_promo_code="EXP56789", required=False), device_id=1)
        qf_cfg.sync_native_auth_config(lib_def, qf_cfg.resolve_auth(required=False), device_id=2)

        assert qf_cfg.set_plugin_code("ALT23456") == "ALT23456"
        save_api_key(_KEY_B, server_url=_URL_2)
        assert lib_exp.auth_configs[-1]["api_key"] == _KEY_B
        assert lib_exp.auth_configs[-1]["plugin_promo_code"] == "EXP56789"
        assert lib_def.auth_configs[-1]["api_key"] == _KEY_B
        assert lib_def.auth_configs[-1]["plugin_promo_code"] == "ALT23456"

        assert clear_api_key() is True
        assert lib_exp.auth_configs[-1]["api_key"] == ""
        assert lib_exp.auth_configs[-1]["plugin_promo_code"] == "EXP56789"
        assert lib_def.auth_configs[-1]["api_key"] == ""
        assert lib_def.auth_configs[-1]["plugin_promo_code"] == "ALT23456"
    finally:
        qf_cfg.set_plugin_code(None)


def test_vsr_cache_dir_override_does_not_freeze_inherited_defaults(
    auth_env: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing auth=resolve_auth() and overriding only cache_dir keeps server_url/fallback_endpoints rotating."""
    import struct

    from quantfunc.models import vsr as m_vsr
    from quantfunc.native import loader as _loader

    monkeypatch.delenv("QF_FALLBACK_ENDPOINTS", raising=False)
    cfg_path = auth_env["cfg_path"]
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(
            {
                "api_key": _KEY_A,
                "server_url": _URL_1,
                "fallback_endpoints": ["https://fb1.quantfunc.example"],
            }
        ),
        encoding="utf-8",
    )
    qf_cfg.clear_config_json_cache()

    empty_st = struct.pack("<Q", 2) + b"{}"
    dit_file = tmp_path / "seedvr2_3b.safetensors"
    vae_file = tmp_path / "seedvr2_vae.safetensors"
    dit_file.write_bytes(empty_st)
    vae_file.write_bytes(empty_st)
    vsr_cache = tmp_path / "vsr_explicit_cache"

    base_auth = qf_cfg.resolve_auth(required=False)
    xfm = m_vsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=base_auth,
        cache_dir=vsr_cache,
        _auto_load_lib=False,
    )
    assert xfm._auth is not None
    assert xfm._auth._from_resolve_auth is True
    assert xfm._auth._explicit_cache_dir == str(vsr_cache.resolve())
    assert xfm._auth._explicit_server_url is None
    assert xfm._auth._explicit_fallback_endpoints is None
    assert xfm._auth._explicit_plugin_promo_code is None

    lib = _SpyVaeAuthLib()
    monkeypatch.setattr(_loader, "_LIB", lib)
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib])
    qf_cfg.sync_native_auth_config(lib, xfm._auth, device_id=0)

    cfg_path.write_text(
        json.dumps(
            {
                "api_key": _KEY_A,
                "server_url": _URL_1,
                "fallback_endpoints": ["https://fb2.quantfunc.example"],
            }
        ),
        encoding="utf-8",
    )
    qf_cfg.clear_config_json_cache()
    save_api_key(_KEY_B, server_url=_URL_2)

    rec = lib.auth_configs[-1]
    assert rec["api_key"] == _KEY_B
    assert rec["server_url"] == _URL_2
    assert json.loads(rec["fallback_endpoints"]) == ["https://fb2.quantfunc.example"]
    assert rec["cache_dir"] == str(vsr_cache.resolve())

    assert clear_api_key() is True
    rec_clr = lib.auth_configs[-1]
    assert rec_clr["api_key"] == ""
    assert rec_clr["server_url"] == _URL_2
    assert json.loads(rec_clr["fallback_endpoints"]) == ["https://fb2.quantfunc.example"]
    assert rec_clr["cache_dir"] == str(vsr_cache.resolve())

    # Same contract when _BaseQuantFuncVsrPipeline overrides cache_dir on a resolve_auth() transformer
    from quantfunc.pipelines import vsr as p_vsr

    pipe_cache = tmp_path / "vsr_pipe_explicit_cache"
    xfm_default = m_vsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=qf_cfg.resolve_auth(required=False),
        _auto_load_lib=False,
    )
    pipe = p_vsr.QuantFuncSeedVR2Pipeline(
        xfm_default,
        cache_dir=pipe_cache,
        runner=lambda **_kw: None,
    )
    assert pipe._auth._from_resolve_auth is True
    assert pipe._auth._explicit_cache_dir == str(pipe_cache.resolve())
    assert pipe._auth._explicit_server_url is None
    assert pipe._auth._explicit_fallback_endpoints is None
    assert pipe._auth._explicit_plugin_promo_code is None


@pytest.mark.parametrize("target", ("transformer", "pipeline"))
@pytest.mark.parametrize(
    ("server_arg", "expect_explicit_url"),
    (
        ("omit", None),
        ("", None),
        (_URL_EXPLICIT, _URL_EXPLICIT),
    ),
)
def test_vsr_direct_auth_config_cache_dir_override_preserves_rotation(
    auth_env: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    server_arg: str,
    expect_explicit_url: str | None,
) -> None:
    """Direct AuthConfig(), AuthConfig(server_url=''), and explicit server_url rotate non-explicit fields."""
    import struct

    from quantfunc.models import vsr as m_vsr
    from quantfunc.native import loader as _loader
    from quantfunc.pipelines import vsr as p_vsr

    monkeypatch.delenv("QF_FALLBACK_ENDPOINTS", raising=False)
    cfg_path = auth_env["cfg_path"]
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(
            {
                "api_key": _KEY_A,
                "server_url": _URL_1,
                "fallback_endpoints": ["https://fb1.quantfunc.example"],
            }
        ),
        encoding="utf-8",
    )
    qf_cfg.clear_config_json_cache()

    empty_st = struct.pack("<Q", 2) + b"{}"
    dit_file = tmp_path / "seedvr2_3b.safetensors"
    vae_file = tmp_path / "seedvr2_vae.safetensors"
    dit_file.write_bytes(empty_st)
    vae_file.write_bytes(empty_st)
    override_cache = tmp_path / f"cache_{target}_{'omit' if server_arg == 'omit' else ('empty' if server_arg == '' else 'exp')}"

    direct_auth = AuthConfig() if server_arg == "omit" else AuthConfig(server_url=server_arg)
    assert direct_auth._from_resolve_auth is False

    qf_cfg.set_plugin_code("PRKC4567")
    try:
        if target == "transformer":
            xfm = m_vsr.QuantFuncSeedVR2Transformer(
                dit_path=str(dit_file),
                vae_path=str(vae_file),
                auth=direct_auth,
                cache_dir=override_cache,
                _auto_load_lib=False,
            )
            eff_auth = xfm._auth
        else:
            xfm = m_vsr.QuantFuncSeedVR2Transformer(
                dit_path=str(dit_file),
                vae_path=str(vae_file),
                auth=direct_auth,
                _auto_load_lib=False,
            )
            pipe = p_vsr.QuantFuncSeedVR2Pipeline(
                xfm,
                cache_dir=override_cache,
                runner=lambda **_kw: None,
            )
            eff_auth = pipe._auth

        assert eff_auth is not None
        assert eff_auth._from_resolve_auth is True
        assert eff_auth._explicit_cache_dir == str(override_cache.resolve())
        assert eff_auth._explicit_server_url == expect_explicit_url
        assert eff_auth._explicit_fallback_endpoints is None
        assert eff_auth._explicit_plugin_promo_code is None
        assert eff_auth.plugin_promo_code == "PRKC4567"

        lib = _SpyVaeAuthLib(version=b"0.0.31", include_vae=False)
        lib.qf_xfm_create = None  # type: ignore[assignment]
        monkeypatch.setattr(_loader, "_LIB", lib)
        monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib])
        qf_cfg.sync_native_auth_config(lib, eff_auth, device_id=0)
        assert lib.auth_configs[-1]["plugin_promo_code"] == "PRKC4567"
        assert lib.auth_configs[-1]["cache_dir"] == str(override_cache.resolve())
        if expect_explicit_url is not None:
            assert lib.auth_configs[-1]["server_url"] == expect_explicit_url

        cfg_path.write_text(
            json.dumps(
                {
                    "api_key": _KEY_A,
                    "server_url": _URL_1,
                    "fallback_endpoints": ["https://fb2.quantfunc.example"],
                }
            ),
            encoding="utf-8",
        )
        qf_cfg.clear_config_json_cache()
        qf_cfg.set_plugin_code("ALT23456")
        save_api_key(_KEY_B, server_url=_URL_2)

        rec_b = lib.auth_configs[-1]
        expected_url = expect_explicit_url if expect_explicit_url is not None else _URL_2
        assert rec_b["api_key"] == _KEY_B
        assert rec_b["plugin_promo_code"] == "ALT23456"
        assert rec_b["server_url"] == expected_url
        assert json.loads(rec_b["fallback_endpoints"]) == ["https://fb2.quantfunc.example"]
        assert rec_b["cache_dir"] == str(override_cache.resolve())

        assert clear_api_key() is True
        rec_clr = lib.auth_configs[-1]
        assert rec_clr["api_key"] == ""
        assert rec_clr["plugin_promo_code"] == "ALT23456"
        assert rec_clr["server_url"] == expected_url
        assert json.loads(rec_clr["fallback_endpoints"]) == ["https://fb2.quantfunc.example"]
        assert rec_clr["cache_dir"] == str(override_cache.resolve())
    finally:
        qf_cfg.set_plugin_code(None)


def test_vsr_pipeline_syncs_auth_override_when_reusing_preloaded_lib(
    auth_env: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reusing a preloaded 0.0.31 lib syncs pipeline cache_dir/api_key overrides and preserves custom keyfile isolation."""
    import struct

    from quantfunc.models import vsr as m_vsr
    from quantfunc.native import loader as _loader
    from quantfunc.pipelines import vsr as p_vsr

    monkeypatch.delenv("QF_FALLBACK_ENDPOINTS", raising=False)
    cfg_path = auth_env["cfg_path"]
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps({"api_key": _KEY_A, "server_url": _URL_1}), encoding="utf-8")
    qf_cfg.clear_config_json_cache()

    empty_st = struct.pack("<Q", 2) + b"{}"
    dit_file = tmp_path / "seedvr2_3b.safetensors"
    vae_file = tmp_path / "seedvr2_vae.safetensors"
    dit_file.write_bytes(empty_st)
    vae_file.write_bytes(empty_st)

    def _new_v031_lib() -> _SpyVaeAuthLib:
        lib = _SpyVaeAuthLib(version=b"0.0.31", include_vae=False)
        lib.qf_xfm_create = None  # type: ignore[assignment]
        for sym_name, _, _ in capi._OPTIONAL_VSR_CAPI_SIGNATURES:
            setattr(lib, sym_name, lambda *_a, **_kw: 0)
        return lib

    # (a) Default key A + default cache -> Pipeline overrides cache_dir only
    lib_a = _new_v031_lib()
    monkeypatch.setattr(_loader, "_LIB", lib_a)
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib_a])
    override_cache = tmp_path / "pipe_override_cache"
    xfm_a = m_vsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=qf_cfg.resolve_auth(required=False),
        lib=lib_a,
        _auto_load_lib=False,
    )
    assert len(lib_a.auth_configs) == 1
    pipe_a = p_vsr.QuantFuncSeedVR2Pipeline(xfm_a, cache_dir=override_cache)
    # Synced immediately BEFORE first inference call
    assert len(lib_a.auth_configs) == 2
    assert lib_a.auth_configs[-1]["api_key"] == _KEY_A
    assert lib_a.auth_configs[-1]["cache_dir"] == str(override_cache.resolve())

    # Rotating default key B keeps override_cache and updates api_key
    save_api_key(_KEY_B, server_url=_URL_2)
    assert len(lib_a.auth_configs) == 3
    assert lib_a.auth_configs[-1]["api_key"] == _KEY_B
    assert lib_a.auth_configs[-1]["cache_dir"] == str(override_cache.resolve())

    # ensure_lib() is idempotent and must NOT revert key B back to stale key A
    assert pipe_a._runtime.ensure_lib() is lib_a
    assert len(lib_a.auth_configs) == 3
    assert lib_a.auth_configs[-1]["api_key"] == _KEY_B

    # Clearing default key keeps override_cache and clears api_key
    assert clear_api_key() is True
    assert len(lib_a.auth_configs) == 4
    assert lib_a.auth_configs[-1]["api_key"] == ""
    assert lib_a.auth_configs[-1]["cache_dir"] == str(override_cache.resolve())

    # Reassigning pipe._lib triggers a single sync on ensure_lib()
    lib_a2 = _new_v031_lib()
    pipe_a._lib = lib_a2
    assert len(lib_a2.auth_configs) == 0
    assert pipe_a._runtime.ensure_lib() is lib_a2
    assert len(lib_a2.auth_configs) == 1
    assert lib_a2.auth_configs[-1]["cache_dir"] == str(override_cache.resolve())
    assert pipe_a._runtime.ensure_lib() is lib_a2
    assert len(lib_a2.auth_configs) == 1

    # (b) Preloaded lib + Pipeline overrides api_key=_KEY_X -> stays isolated across default rotations
    cfg_path.write_text(json.dumps({"api_key": _KEY_A, "server_url": _URL_1}), encoding="utf-8")
    qf_cfg.clear_config_json_cache()
    lib_b = _new_v031_lib()
    monkeypatch.setattr(_loader, "_LIB", lib_b)
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib_b])
    xfm_b = m_vsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=qf_cfg.resolve_auth(required=False),
        lib=lib_b,
        _auto_load_lib=False,
    )
    pipe_b = p_vsr.QuantFuncSeedVR2Pipeline(xfm_b, api_key=_KEY_X)
    assert lib_b.auth_configs[-1]["api_key"] == _KEY_X
    count_b_init = len(lib_b.auth_configs)
    save_api_key(_KEY_B, server_url=_URL_2)
    assert pipe_b._runtime.ensure_lib() is lib_b
    assert len(lib_b.auth_configs) == count_b_init
    assert lib_b.auth_configs[-1]["api_key"] == _KEY_X
    assert clear_api_key() is True
    assert len(lib_b.auth_configs) == count_b_init
    assert lib_b.auth_configs[-1]["api_key"] == _KEY_X

    # (c) Custom keyfile (_custom_keyfile=True) Transformer + Pipeline overriding only cache_dir keeps isolation
    custom_keyfile = tmp_path / "custom_keys.json"
    custom_keyfile.write_text(json.dumps({"api_key": _KEY_ENV, "server_url": _URL_EXPLICIT}), encoding="utf-8")
    custom_auth = qf_cfg.resolve_auth(keyfile=custom_keyfile, required=False)
    assert custom_auth._custom_keyfile is True
    custom_cache = tmp_path / "custom_pipe_cache"
    lib_c = _new_v031_lib()
    monkeypatch.setattr(_loader, "_LIB", lib_c)
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib_c])
    xfm_c = m_vsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=custom_auth,
        lib=lib_c,
        _auto_load_lib=False,
    )
    pipe_c = p_vsr.QuantFuncSeedVR2Pipeline(xfm_c, cache_dir=custom_cache)
    assert pipe_c._auth._custom_keyfile is True
    assert lib_c.auth_configs[-1]["api_key"] == _KEY_ENV
    assert lib_c.auth_configs[-1]["server_url"] == _URL_EXPLICIT
    assert lib_c.auth_configs[-1]["cache_dir"] == str(custom_cache.resolve())
    count_c_init = len(lib_c.auth_configs)
    save_api_key(_KEY_B, server_url=_URL_2)
    assert len(lib_c.auth_configs) == count_c_init
    assert lib_c.auth_configs[-1]["api_key"] == _KEY_ENV
    assert lib_c.auth_configs[-1]["cache_dir"] == str(custom_cache.resolve())
    assert clear_api_key() is True
    assert len(lib_c.auth_configs) == count_c_init
    assert lib_c.auth_configs[-1]["api_key"] == _KEY_ENV

    # Empty custom keyfile keeps _custom_keyfile=True isolation as well
    empty_custom_keyfile = tmp_path / "empty_custom_keys.json"
    empty_custom_keyfile.write_text(json.dumps({"server_url": _URL_EXPLICIT}), encoding="utf-8")
    empty_custom_auth = qf_cfg.resolve_auth(keyfile=empty_custom_keyfile, required=False)
    assert empty_custom_auth._custom_keyfile is True
    assert empty_custom_auth.api_key == ""
    lib_c2 = _new_v031_lib()
    monkeypatch.setattr(_loader, "_LIB", lib_c2)
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib_c2])
    xfm_c2 = m_vsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=empty_custom_auth,
        lib=lib_c2,
        _auto_load_lib=False,
    )
    pipe_c2 = p_vsr.QuantFuncSeedVR2Pipeline(xfm_c2, cache_dir=custom_cache)
    assert pipe_c2._auth._custom_keyfile is True
    assert lib_c2.auth_configs[-1]["api_key"] == ""
    assert lib_c2.auth_configs[-1]["cache_dir"] == str(custom_cache.resolve())
    count_c2_init = len(lib_c2.auth_configs)
    save_api_key(_KEY_B, server_url=_URL_2)
    assert len(lib_c2.auth_configs) == count_c2_init
    assert lib_c2.auth_configs[-1]["api_key"] == ""

    # skip_autoload=True with no lib never loads native library or triggers auth sync
    def _boom_load(**_kw: Any) -> Any:
        raise AssertionError("try_load_lib must not be called when skip_autoload=True")

    monkeypatch.setattr(_loader, "try_load_lib", _boom_load)
    xfm_no_lib = m_vsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=qf_cfg.resolve_auth(required=False),
        _auto_load_lib=False,
    )
    pipe_no_lib = p_vsr.QuantFuncSeedVR2Pipeline(
        xfm_no_lib,
        cache_dir=override_cache,
        runner=lambda **_kw: None,
    )
    assert pipe_no_lib._lib is None

