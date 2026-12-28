"""Phase 2 integration, negative, boundary, OpSec, and mutation tests for v0.0.31 SDK merge.

Covers:
  - License tier ABI layout & feature_mask (0x10 free_wm) + one-time non-blocking load notice
  - QFEngineHandle.set_api_key cache clear + save_api_key / clear_api_key live native lib refresh + guidance metadata
  - scail2 wire_transport allowlists/caps, av_conds isolation (preserving minimax_h3_image >= 17 refs),
    ref_mask_flag strict bool & version gate, scoped rope scale > 0
  - step_cache_diff_beta (50/26 locks, 0.0 strip on <0.0.31, 0.25/1.0 pass on >=0.0.31,
    rejection on old engine & create config & invalid/overflow values, CacheConfig wire entry point)
"""

from __future__ import annotations

import ctypes
import inspect
import json
import logging
import re
import textwrap
from pathlib import Path
from typing import Any

import pytest

import quantfunc
from quantfunc._cli import serve_cmds
from quantfunc.accelerate.hooks import apply_cache_on_pipe
from quantfunc.accelerate.serving import request_scope, snapshot_cache
from quantfunc.core import config as qf_cfg
from quantfunc.core.config import CacheConfig, EngineConfig, ParallelConfig, clear_api_key, save_api_key
from quantfunc.models import base as base_mod
from quantfunc.models import minimax_h3_vae as h3_vae_mod
from quantfunc.models import vsr as vsr_mod
from quantfunc.models import wan as wan_mod
from quantfunc.native import capi, errors, handle, loader
from quantfunc.native._handle import wire_transport as _wt
from quantfunc.native._handle import xfm_handle as _xh
from quantfunc.native._installer import manifest as _manifest_mod
from test_layering_and_hygiene import (
    scan_public_output_opsec,
    scan_test_source_opsec_self_leak,
)

_KEY_A = "qf_" + ("1" * 64)
_KEY_B = "qf_" + ("2" * 64)
_KEY_X = "qf_" + ("3" * 64)
_URL_1 = "https://one.quantfunc.example"
_URL_2 = "https://two.quantfunc.example"


class _VersionedLib:
    def __init__(self, version: tuple[int, int, int]) -> None:
        self._ver_str = ".".join(str(x) for x in version)
        self._qf_marker_version = self._ver_str
        self.configured: list[dict[str, Any]] = []
        self._qf_has_commercial_trust_api = True
        self._qf_has_hardware_ids_api = True
        self._qf_has_license_tier_api = True
        self._tier_info: capi.QFLicenseTierInfo | None = None
        self.created_xfm = ctypes.c_void_p(0xCAFE)
        self.set_api_key_calls: list[str] = []

    def qf_version(self) -> bytes:
        return self._ver_str.encode("utf-8")

    def qf_last_error(self) -> bytes:
        return b""

    def qf_auth_configure(self, cfg_ptr: Any) -> int:
        cfg = cfg_ptr._obj
        self.configured.append(
            {
                "api_key": cfg.api_key.decode("utf-8") if cfg.api_key else "",
                "server_url": cfg.server_url.decode("utf-8") if cfg.server_url else "",
                "cache_dir": cfg.cache_dir.decode("utf-8") if cfg.cache_dir else "",
                "device_id": int(cfg.device_id),
            }
        )
        return capi.QF_OK

    def qf_auth_set_api_key(self, _xfm: Any, key_bytes: bytes) -> int:
        self.set_api_key_calls.append(key_bytes.decode("utf-8"))
        return capi.QF_OK

    def qf_xfm_create(self, _params_ptr: Any, out_ptr: Any) -> int:
        out_ptr._obj.value = self.created_xfm.value
        return capi.QF_OK

    def qf_xfm_destroy(self, _xfm: Any) -> int:
        return capi.QF_OK

    def qf_get_license_tier_info(self, _dev: int, _lic: Any, out_ptr: Any) -> int:
        if self._tier_info is None:
            return capi.QF_ERR_INTERNAL
        ctypes.memmove(out_ptr, ctypes.byref(self._tier_info), ctypes.sizeof(capi.QFLicenseTierInfo))
        return capi.QF_OK


# ── 1. Track 1: QFLicenseTierInfo ABI & feature_mask=0x10 notice ───────────


def test_track1_license_tier_info_abi_and_free_wm_load_notice(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify frozen QFLicenseTierInfo field layout (feature_mask uint64 + tier char[16])
    fields = dict(capi.QFLicenseTierInfo._fields_)
    assert fields["feature_mask"] is ctypes.c_uint64
    assert fields["tier"] is (ctypes.c_char * 16)
    assert fields["mode"] is (ctypes.c_char * 24)
    assert fields["status_code"] is (ctypes.c_char * 48)
    assert capi.QFLicenseTierInfo.feature_mask.offset < capi.QFLicenseTierInfo.tier.offset
    assert capi.QFLicenseTierInfo.tier.offset + 16 <= ctypes.sizeof(capi.QFLicenseTierInfo)

    _xh._reset_free_wm_notice_state()
    monkeypatch.setattr(loader, "bind_optional_commercial_trust", lambda _lib: True)
    monkeypatch.setattr(loader, "has_native_license_tier_api", lambda lib: bool(getattr(lib, "_qf_has_license_tier_api", False)))
    monkeypatch.setattr(_wt, "bind_optional_commercial_trust", lambda _lib: True)
    monkeypatch.setattr(_wt, "has_native_license_tier_api", lambda lib: bool(getattr(lib, "_qf_has_license_tier_api", False)))

    lib = _VersionedLib((0, 0, 31))
    dummy_w = tmp_path / "dummy.safetensors"
    dummy_w.write_bytes(b"\x00")

    # (a) valid=0 with tier=free_wm and mask=0x10 MUST emit ZERO notice (negative)
    bad_info = capi.QFLicenseTierInfo(valid=0, feature_mask=0x10, tier=b"free_wm", status_code=b"EXPIRED")
    lib._tier_info = bad_info
    with caplog.at_level(logging.INFO, logger="quantfunc"):
        _xh.create_transformer(lib, weights_path=dummy_w)
    assert caplog.records == []
    assert _xh._FREE_WM_NOTICE_EMITTED is False

    # (b) valid=1, paid tier (vip, mask=0x0F) MUST emit ZERO notice
    lib._tier_info = capi.QFLicenseTierInfo(valid=1, feature_mask=0x0F, tier=b"vip", status_code=b"OK")
    with caplog.at_level(logging.INFO, logger="quantfunc"):
        _xh.create_transformer(lib, weights_path=dummy_w)
    assert caplog.records == []

    # (c) valid=1, feature_mask=0x10 even with empty tier emits notice ONCE and is OpSec-clean
    lib._tier_info = capi.QFLicenseTierInfo(valid=1, feature_mask=0x10, tier=b"", status_code=b"OK")
    with caplog.at_level(logging.INFO, logger="quantfunc"):
        _xh.create_transformer(lib, weights_path=dummy_w)
        _xh.create_transformer(lib, weights_path=dummy_w)
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "Perpetual Free (Watermarked)" in msg
    assert "upgrade" not in msg.lower()
    assert "#pricing" not in msg.lower()
    assert scan_public_output_opsec(msg) == []

    # Verify this test source file itself leaks zero plaintext internal terms under hygiene scanner.
    self_src = Path(__file__).resolve().read_text(encoding="utf-8")
    assert scan_test_source_opsec_self_leak(self_src) == []

    # Mutation: removing `valid` guard would leak notice for expired free_wm
    src = textwrap.dedent(inspect.getsource(_xh._maybe_emit_free_wm_notice))
    mut_src = src.replace(
        '    if not bool(getattr(info, "valid", False)):\n        return False\n',
        "",
        1,
    )
    assert mut_src != src
    ns: dict[str, Any] = {}
    exec(mut_src, _wt.__dict__, ns)
    _xh._reset_free_wm_notice_state()
    lib._tier_info = bad_info
    with caplog.at_level(logging.INFO, logger="quantfunc"):
        assert ns["_maybe_emit_free_wm_notice"](lib) is True


# ── 2. Track 2: set_api_key + save_api_key / clear_api_key dynamic reload ──


def test_track2_cross_account_key_reload_and_guidance_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "cfg" / "config.json"
    other_cfg = tmp_path / "other" / "custom.json"
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("QF_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)
    monkeypatch.delenv("QF_NATIVE_KEYFILE", raising=False)
    qf_cfg.clear_config_json_cache()

    lib = _VersionedLib((0, 0, 31))
    broken_lib = object()  # lacks qf_auth_configure -> must never break save/clear
    monkeypatch.setattr(loader, "_LIB", lib)
    h = _xh.QFEngineHandle(broken_lib, ctypes.c_void_p(0x1234))
    h_real = _xh.QFEngineHandle(lib, ctypes.c_void_p(0x5678))
    try:
        # Track 2a: QFEngineHandle.set_api_key clears _AUTH_SYNC_CACHE for self.lib
        cleared_libs: list[Any] = []
        orig_clear = _wt.clear_auth_sync_cache
        monkeypatch.setattr(_wt, "clear_auth_sync_cache", lambda target=None: (cleared_libs.append(target), orig_clear(target)))
        h_real.set_api_key(_KEY_A)
        assert lib.set_api_key_calls == [_KEY_A]
        assert cleared_libs == [lib]
        monkeypatch.setattr(_wt, "clear_auth_sync_cache", orig_clear)

        # Save key A to default config -> pushes key A to live native lib immediately
        save_api_key(_KEY_A, server_url=_URL_1)
        assert lib.configured[-1]["api_key"] == _KEY_A
        assert lib.configured[-1]["server_url"] == _URL_1

        # Cross-account switch to key B -> refreshes live native lib to key B
        save_api_key(_KEY_B, server_url=_URL_2)
        assert lib.configured[-1]["api_key"] == _KEY_B
        assert lib.configured[-1]["server_url"] == _URL_2

        # Saving to a non-default custom keyfile MUST NOT overwrite live native lib auth
        # OR evict warmed _CONFIG_JSON_CACHE / _AUTH_SYNC_CACHE entries.
        import weakref

        class _WeakLib(_VersionedLib):
            pass

        weak_lib = _WeakLib((0, 0, 31))
        qf_cfg._read_config_json(str(cfg_path))
        with _wt._AUTH_SYNC_LOCK:
            _wt._AUTH_SYNC_CACHE[id(weak_lib)] = (weakref.ref(weak_lib), ("fp",))
        try:
            with qf_cfg._CONFIG_JSON_CACHE_LOCK:
                cfg_keys_before = set(qf_cfg._CONFIG_JSON_CACHE.keys())
                cfg_cache_before = len(cfg_keys_before)
            with _wt._AUTH_SYNC_LOCK:
                auth_cache_before = len(_wt._AUTH_SYNC_CACHE)
            assert cfg_cache_before >= 1 and auth_cache_before >= 1

            n_before = len(lib.configured)
            save_api_key(_KEY_A, keyfile=other_cfg, server_url=_URL_1)
            assert len(lib.configured) == n_before
            with qf_cfg._CONFIG_JSON_CACHE_LOCK:
                assert len(qf_cfg._CONFIG_JSON_CACHE) == cfg_cache_before
                assert cfg_keys_before.issubset(qf_cfg._CONFIG_JSON_CACHE.keys())
            with _wt._AUTH_SYNC_LOCK:
                assert len(_wt._AUTH_SYNC_CACHE) == auth_cache_before

            # Clearing custom keyfile does NOT touch live native lib or evict warmed global cache entries
            # (reading other_cfg itself adds only other_cfg's own entry, preserving all prior entries).
            n_before_clear = len(lib.configured)
            assert clear_api_key(keyfile=other_cfg) is True
            assert len(lib.configured) == n_before_clear
            with qf_cfg._CONFIG_JSON_CACHE_LOCK:
                assert cfg_keys_before.issubset(qf_cfg._CONFIG_JSON_CACHE.keys())
            with _wt._AUTH_SYNC_LOCK:
                assert len(_wt._AUTH_SYNC_CACHE) == auth_cache_before

            # Also verify Track 2 snapshot_auth_synced_libs includes _AUTH_SYNC_CACHE refs
            snapped = _wt.snapshot_auth_synced_libs()
            assert weak_lib in snapped
            assert lib in snapped
        finally:
            _wt.clear_auth_sync_cache(weak_lib)

        # Clearing default config key pushes empty api_key="" to clear native globalAuth()
        assert clear_api_key() is True
        assert lib.configured[-1]["api_key"] == ""
    finally:
        # Clean up mock handles cleanly without hitting broken destroy
        h.xfm = None
        h_real.xfm = None
        _wt.discard_live_handle(h)
        _wt.discard_live_handle(h_real)

    # Verify Track 2 structured guidance metadata codes parse cleanly
    for code in (
        "TRIAL_ACCOUNT_LOGIN_REQUIRED",
        "EMAIL_VERIFICATION_REQUIRED",
        "DISPOSABLE_EMAIL_NOT_ALLOWED",
        "LICENSE_USER_MISMATCH",
        "MACHINE_MISMATCH",
    ):
        g = errors.parse_auth_guidance(
            f"[QF_GUIDANCE:{code}] Notice. (pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        )
        assert g is not None and g.error_code == code and g.action


# ── 3. Track 4: scail2 av_conds isolation, h3_image >= 17 refs, rope > 0 ──


def test_track4_scail2_av_conds_and_h3_image_regression_and_rope() -> None:
    assert "scail2" in _wt.VALID_MODEL_ARCHES
    assert len(_wt.VALID_MODEL_ARCHES - {"auto"}) == 20

    # Positive: all 5 scail2 motion-conditioning kinds accepted without duplicates
    ok_conds = [
        {"kind": k}
        for k in ("ref_latent", "ref_mask", "pose_latent", "driving_mask", "clip_vision_fea")
    ]
    raw = _wt.validate_session_options(
        {"av_conds": ok_conds, "ref_mask_flag": False, "rope_options": {"scale_t": 1.0, "scale_x": 2.0, "scale_y": 0.5}},
        model_arch="scail2",
        engine_version=(0, 0, 31),
    )
    assert raw is not None and json.loads(raw)["ref_mask_flag"] is False

    # Negative: scail2 rejects unknown kind, duplicates, >16 count, audio_latent_ptr, masks
    with pytest.raises(errors.InvalidArgError, match="CA_AVC_KBAD"):
        _wt.validate_session_options({"av_conds": [{"kind": "image"}]}, model_arch="scail2", engine_version=(0, 0, 31))
    with pytest.raises(errors.InvalidArgError, match="CA_AVC_DUP"):
        _wt.validate_session_options(
            {"av_conds": [{"kind": "ref_latent"}, {"kind": "ref_latent"}]},
            model_arch="scail2",
            engine_version=(0, 0, 31),
        )
    with pytest.raises(errors.InvalidArgError, match="CA_AVC_CNT"):
        _wt.validate_session_options(
            {"av_conds": [{"kind": "ref_latent"}] * 17},
            model_arch="scail2",
            engine_version=(0, 0, 31),
        )
    for bad_key, match in (
        ("audio_latent_ptr", "CA_AVC_AD_CAP"),
        ("audio_latent_dims", "CA_AVC_AD_CAP"),
        ("audio_latent_dtype", "CA_AVC_AD_CAP"),
        ("keep_mask_b64", "CA_AVC_KM_ARCH"),
        ("audio_keep_mask_b64", "CA_AVC_AKM_ARCH"),
    ):
        with pytest.raises(errors.InvalidArgError, match=match):
            _wt.validate_session_options(
                {"av_conds": [{"kind": "ref_latent", bad_key: "AQ=="}]},
                model_arch="scail2",
                engine_version=(0, 0, 31),
            )
    # Orphaned latent_dims / latent_dtype without latent_ptr and unknown keys rejected fail-closed
    for orphan_key in ("latent_dims", "latent_dtype"):
        with pytest.raises(errors.InvalidArgError, match="CA_AVC_ORPHAN"):
            _wt.validate_session_options(
                {"av_conds": [{"kind": "ref_latent", orphan_key: [1, 20, 1, 8, 8]}]},
                model_arch="scail2",
                engine_version=(0, 0, 31),
            )
    with pytest.raises(errors.InvalidArgError, match="CA_AVC_KBAD"):
        _wt.validate_session_options(
            {"av_conds": [{"kind": "ref_latent", "unexpected_extra": 1}]},
            model_arch="scail2",
            engine_version=(0, 0, 31),
        )
    # Complete pointer entry remains accepted
    full_entry = {
        "kind": "ref_latent",
        "latent_ptr": "0x1000",
        "latent_dims": [1, 20, 1, 8, 8],
        "latent_dtype": 2,
    }
    assert _wt.validate_session_options({"av_conds": [full_entry]}, model_arch="scail2", engine_version=(0, 0, 31)) is not None
    # Declarative capability fields eliminate arch-name hardcoding
    assert _wt._ARCH_SESSION_CAPS["scail2"].allow_zero_rope_scale is False
    assert _wt._ARCH_SESSION_CAPS["wan"].allow_zero_rope_scale is True
    assert _wt._ARCH_SESSION_CAPS["scail2"].av_cond_kinds == tuple(sorted(_wt.SCAIL2_AV_COND_KINDS))
    assert _wt._ARCH_SESSION_CAPS["minimax_h3_image"].av_cond_kinds is None

    # Zero regression: minimax_h3_image STILL accepts >= 17 "image" refs!
    h3_img_conds = [{"kind": "image"} for _ in range(18)]
    enc_h3 = _wt.validate_session_options(
        {"av_conds": h3_img_conds},
        model_arch="minimax_h3_image",
        engine_version=(0, 0, 31),
    )
    assert enc_h3 is not None and len(json.loads(enc_h3)["av_conds"]) == 18

    # ref_mask_flag: strict bool, rejected on < 0.0.31 and on non-scail2 arches
    for bad_rmf in (0, 1, "false", None):
        with pytest.raises(errors.InvalidArgError, match="CA_OPT_RMF_T"):
            _wt.validate_session_options({"ref_mask_flag": bad_rmf}, model_arch="scail2", engine_version=(0, 0, 31))
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.31"):
        _wt.validate_session_options({"ref_mask_flag": False}, model_arch="scail2", engine_version=(0, 0, 30))
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.31"):
        _wt.validate_session_options({"ref_mask_flag": False}, model_arch="scail2", _lib=_VersionedLib((0, 0, 30)))
    with pytest.raises(errors.InvalidArgError, match="ref_mask_flag"):
        _wt.validate_session_options({"ref_mask_flag": False}, model_arch="wan", engine_version=(0, 0, 31))

    # Scoped rope scale > 0: scail2 rejects 0.0 while legacy wan/flux2/moss_image/fibo2 keep 0.0 allowed
    for rk in ("scale_t", "scale_x", "scale_y"):
        with pytest.raises(errors.InvalidArgError, match="scail2"):
            _wt.validate_session_options({"rope_options": {rk: 0.0}}, model_arch="scail2", engine_version=(0, 0, 31))
    assert _wt.validate_session_options({"rope_options": {"scale_t": 0.0}}, model_arch="wan", engine_version=(0, 0, 31)) is not None
    assert _wt.validate_session_options({"rope_options": {"scale_x": 0.0}}, model_arch="flux2", engine_version=(0, 0, 31)) is not None


# ── 4. step_cache_diff_beta allowlist, gating, bounds, overflow, mutation ──


def test_step_cache_diff_beta_positive_negative_and_mutations() -> None:
    assert len(handle.SESSION_OPTIONS_ALLOWLIST) == 50
    assert len(handle.FORBIDDEN_CREATE_KEYS) == 26
    assert "step_cache_diff_beta" in handle.SESSION_OPTIONS_ALLOWLIST
    assert "step_cache_diff_beta" in handle.FORBIDDEN_CREATE_KEYS
    assert "step_cache_diff_beta" in handle.V031_SESSION_KEYS

    # Huge JSON integer must raise InvalidArgError (not raw OverflowError)
    for huge in (10**309, -(10**309)):
        with pytest.raises(errors.InvalidArgError, match="CA_OPT_SCB"):
            _wt.validate_session_options({"step_cache_diff_beta": huge}, engine_version=(0, 0, 31))

    # Forbidden in create config (top-level & nested)
    with pytest.raises(errors.InvalidArgError):
        _wt.validate_create_config({"step_cache_diff_beta": 0.25})
    with pytest.raises(errors.InvalidArgError):
        _wt.validate_create_config({"model_arch": [{"nested": {"step_cache_diff_beta": 0.0}}]})

    # Positive on >= 0.0.31: 0.0, 0.25, boundary 1.0
    for val in (0, 0.0, 0.25, 1.0):
        enc = _wt.validate_session_options({"step_cache_diff_beta": val}, engine_version=(0, 0, 31))
        assert enc is not None and json.loads(enc)["step_cache_diff_beta"] == val

    # Legacy engine < 0.0.31: 0.0 / 0 safely stripped; nonzero rejected with UnsupportedError
    lib30 = _VersionedLib((0, 0, 30))
    for zero_val in (0, 0.0):
        enc_ver = _wt.validate_session_options({"step_cache_diff_beta": zero_val}, engine_version=(0, 0, 30))
        enc_lib = _wt.validate_session_options({"step_cache_diff_beta": zero_val}, _lib=lib30)
        assert enc_ver == b"{}" and enc_lib == b"{}"

    for nz in (0.01, 0.25, 1.0):
        with pytest.raises(errors.UnsupportedError, match=r"0\.0\.31"):
            _wt.validate_session_options({"step_cache_diff_beta": nz}, engine_version=(0, 0, 30))
        with pytest.raises(errors.UnsupportedError, match=r"0\.0\.31"):
            _wt.validate_session_options({"step_cache_diff_beta": nz}, _lib=lib30)

    # Invalid types / out-of-range rejected EVEN on < 0.0.31
    for bad in (-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.25", None):
        with pytest.raises(errors.InvalidArgError):
            _wt.validate_session_options({"step_cache_diff_beta": bad}, engine_version=(0, 0, 31))
        with pytest.raises(errors.InvalidArgError):
            _wt.validate_session_options({"step_cache_diff_beta": bad}, engine_version=(0, 0, 30))

    # CacheConfig public entry point: conservative default 0.0 omits wire key; explicit 0.25 / 1.0 emits it
    # ONLY when step_cache > 0.0 (parity with base.py:2267, preventing useless v0.0.31 errors on <0.0.31).
    assert CacheConfig().step_cache_diff_beta == 0.0
    assert CacheConfig(step_cache=0.0, step_cache_diff_beta=0.25).to_session_options() == {}
    assert CacheConfig(step_cache=0.2).to_session_options() == {"step_cache_thresh": 0.2}
    assert CacheConfig(step_cache=0.2, step_cache_diff_beta=0.25).to_session_options() == {
        "step_cache_thresh": 0.2,
        "step_cache_diff_beta": 0.25,
    }
    assert CacheConfig(step_cache=0.2, step_cache_diff_beta=1.0).to_session_options()["step_cache_diff_beta"] == 1.0
    for bad_cfg in (-0.1, 1.1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            CacheConfig(step_cache_diff_beta=bad_cfg)  # type: ignore[arg-type]

    # Mutation: removing step_cache_diff_beta == 0.0 strip breaks old-engine compatibility
    src = textwrap.dedent(inspect.getsource(_wt.validate_session_options))
    mut_src = src.replace('parsed.pop("step_cache_diff_beta", None)', "pass", 1)
    assert mut_src != src
    ns: dict[str, Any] = {}
    exec(mut_src, _wt.__dict__, ns)
    with pytest.raises(errors.UnsupportedError, match=r"0\.0\.31"):
        ns["validate_session_options"]({"step_cache_diff_beta": 0.0}, engine_version=(0, 0, 30))


# ── 5. R1 Closures: Cache diff_beta e2e, .to() EngineConfig, Track 2 & CLI ─


def test_r1_step_cache_diff_beta_e2e_request_scope_wan_router_and_device_migration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 #1: step_cache_diff_beta flows through all public APIs -> qf_xfm_session_begin; .to() preserves EngineConfig."""
    import torch
    from conftest import FakeQFLib

    weights = tmp_path / "dummy_krea2.safetensors"
    weights.write_bytes(b"\x00" * 16)
    cfg = {"model_arch": "krea2", "in_channels": 16, "out_channels": 16, "patch_size": 2}

    def _make_model(ver: tuple[int, int, int]) -> tuple[base_mod.QuantFuncBaseTransformer, FakeQFLib]:
        fake_lib = FakeQFLib(engine_version=ver)
        eng_cfg = EngineConfig(
            model_arch="krea2",
            keep_host_backup="on",
            parallel=ParallelConfig(devices=(0, 1), strategy="cfg_parallel"),
            license_path=str(tmp_path / "entitlement.lic"),
            weight_bit_mode="w4",
            device_id=0,
        )
        h = _xh.QFEngineHandle.create(
            fake_lib,
            weights_path=weights,
            device_id=0,
            config_json=eng_cfg.to_create_dict(),
        )
        m = base_mod.QuantFuncBaseTransformer(
            handle=h,
            config=cfg,
            weights_path=weights,
            engine_config=eng_cfg,
            lib=fake_lib,
            device_id=0,
        )
        return m, fake_lib

    # 1. Consumer e2e: enable_cache(CacheConfig(step_cache=0.2, step_cache_diff_beta=0.25)) -> qf_xfm_session_begin
    m31, lib31 = _make_model((0, 0, 31))
    m30, lib30 = _make_model((0, 0, 30))
    try:
        m31.enable_cache(CacheConfig(step_cache=0.2, step_cache_diff_beta=0.25))
        assert m31.step_cache == pytest.approx(0.2)
        assert m31.step_cache_diff_beta == pytest.approx(0.25)
        # Updating block_cache without passing step_cache_diff_beta MUST preserve 0.25 (not reset to 0.0)
        m31.set_cache(block_cache=0.05)
        assert m31.block_cache == pytest.approx(0.05)
        assert m31.step_cache == pytest.approx(0.2)
        assert m31.step_cache_diff_beta == pytest.approx(0.25)

        opts31 = m31._build_base_session_options()
        assert opts31["step_cache_thresh"] == pytest.approx(0.2)
        assert opts31["step_cache_diff_beta"] == pytest.approx(0.25)
        m31._handle.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16, opts31)
        assert lib31.sessions[-1]["options"]["step_cache_diff_beta"] == pytest.approx(0.25)
        m31._handle.session_end()

        # On Engine 0.0.30, nonzero step_cache_diff_beta is rejected fail-closed at qf_xfm_session_begin
        m30.enable_cache(CacheConfig(step_cache=0.2, step_cache_diff_beta=0.25))
        opts30 = m30._build_base_session_options()
        with pytest.raises(errors.UnsupportedError, match=r"0\.0\.31"):
            m30._handle.session_begin(512, 512, 4, (1, 16, 64), capi.QF_DTYPE_BF16, opts30)

        # 2. apply_cache_on_pipe + snapshot_cache + request_scope lossless preservation & rollback
        class _DummyPipe:
            def __init__(self, transformer: Any) -> None:
                self.transformer = transformer

        pipe = _DummyPipe(m31)
        apply_cache_on_pipe(pipe, step_cache=0.18, step_cache_diff_beta=0.3)
        assert m31.step_cache == pytest.approx(0.18)
        assert m31.step_cache_diff_beta == pytest.approx(0.3)
        snap_step, snap_block = snapshot_cache(m31)
        assert (snap_step, snap_block) == (pytest.approx(0.18), pytest.approx(0.05))
        assert len(snapshot_cache(m31)) == 2

        # Overriding only step_cache inside request_scope preserves step_cache_diff_beta & restores on exit
        with request_scope(pipe, overrides={"step_cache": 0.1}):
            assert m31.step_cache == pytest.approx(0.1)
            assert m31.step_cache_diff_beta == pytest.approx(0.3)
        assert m31.step_cache == pytest.approx(0.18)
        assert m31.step_cache_diff_beta == pytest.approx(0.3)

        # Overriding step_cache_diff_beta inside request_scope restores on both normal exit & exception
        with request_scope(pipe, overrides={"step_cache": 0.15, "step_cache_diff_beta": 0.55}):
            assert m31.step_cache_diff_beta == pytest.approx(0.55)
        assert m31.step_cache == pytest.approx(0.18)
        assert m31.step_cache_diff_beta == pytest.approx(0.3)

        with pytest.raises(RuntimeError, match="boom"):
            with request_scope(pipe, overrides={"step_cache_diff_beta": 0.75}):
                assert m31.step_cache_diff_beta == pytest.approx(0.75)
                raise RuntimeError("boom")
        assert m31.step_cache_diff_beta == pytest.approx(0.3)

        # 3. Wan22DualExpertRouter.set_cache forwards & atomically rolls back step_cache_diff_beta
        hi, _ = _make_model((0, 0, 31))
        lo, _ = _make_model((0, 0, 31))
        try:
            router = wan_mod.Wan22DualExpertRouter(hi, lo, boundary_ratio=0.875)
            router.set_cache(step_cache=0.2, block_cache=0.04, step_cache_diff_beta=0.35)
            assert hi.step_cache_diff_beta == pytest.approx(0.35)
            assert lo.step_cache_diff_beta == pytest.approx(0.35)
            router.set_cache(block_cache=0.08)
            assert hi.step_cache_diff_beta == pytest.approx(0.35)
            assert lo.step_cache_diff_beta == pytest.approx(0.35)

            # Atomic rollback if low_noise_transformer fails
            with monkeypatch.context() as mp:
                mp.setattr(lo, "set_cache", lambda **_kw: (_ for _ in ()).throw(ValueError("low failed")))
                with pytest.raises(ValueError, match="low failed"):
                    router.set_cache(step_cache=0.1, step_cache_diff_beta=0.9)
            assert hi.step_cache == pytest.approx(0.2)
            assert hi.step_cache_diff_beta == pytest.approx(0.35)
        finally:
            hi.close()
            lo.close()

        # 4. .to("cuda:1") preserves keep_host_backup, parallel, license_path, weight_bit_mode
        m31._recreate_handle_on_device(1)
        assert m31._engine_config.device_id == 1
        assert m31._engine_config.keep_host_backup == "on"
        assert m31._engine_config.parallel is not None
        assert m31._engine_config.parallel.devices == (0, 1)
        assert m31._engine_config.license_path == str(tmp_path / "entitlement.lic")
        assert m31._engine_config.weight_bit_mode == "w4"
        recreated_cfg = lib31.created_configs[-1]["config"]
        assert recreated_cfg["keep_host_backup"] == "on"
        assert recreated_cfg["parallel"]["devices"] == [0, 1]
        assert recreated_cfg["license_path"] == str(tmp_path / "entitlement.lic")
        assert recreated_cfg["weight_bit_mode"] == "w4"

        # Mutation arm: naive set_cache rebuilding CacheConfig without step_cache_diff_beta drops 0.3 -> RED!
        with monkeypatch.context() as mp:
            def _naive_set_cache(self: Any, block_cache: Any = None, step_cache: Any = None) -> None:
                self._cache_config = CacheConfig(
                    block_cache=self._cache_config.block_cache if block_cache is None else block_cache,
                    step_cache=self._cache_config.step_cache if step_cache is None else step_cache,
                )

            mp.setattr(base_mod.QuantFuncBaseTransformer, "set_cache", _naive_set_cache)
            m31.set_cache(block_cache=0.06)
            assert m31.step_cache_diff_beta == 0.0  # proves old bug would zero beta
    finally:
        m31.close()
        m30.close()


def test_r1_track2_dit_h3_lazy_vae_vsr_explicit_isolation_and_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 #2: Live auth reload & revocation on DiT, H3 Lazy VAE, RelayVSR explicit isolation, and symlink target."""
    from conftest import FakeQFLib
    from test_minimax_h3_vae_native import _H3EncodeMockVaeLib, _build_sealed_h3_video_vae_ckpt

    real_dir = tmp_path / "real_cfg_dir"
    real_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = real_dir / "config.json"
    sym_dir = tmp_path / "sym_cfg_dir"
    sym_dir.symlink_to(real_dir)
    sym_file = tmp_path / "sym_config.json"
    sym_file.symlink_to(cfg_path)
    cache_dir = tmp_path / "cache"

    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("QF_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)
    monkeypatch.delenv("QF_NATIVE_KEYFILE", raising=False)
    qf_cfg.clear_config_json_cache()

    save_api_key(_KEY_A, server_url=_URL_1)

    # 1. DiT QuantFuncBaseTransformer: default from_pretrained must NOT freeze Account A
    weights = tmp_path / "krea2_dummy.safetensors"
    weights.write_bytes(b"\x00" * 16)
    dit_lib = FakeQFLib(engine_version=(0, 0, 31))
    monkeypatch.setattr(loader, "_LIB", dit_lib)
    dit_default = base_mod.QuantFuncBaseTransformer.from_pretrained(
        weights,
        config={"model_arch": "krea2", "in_channels": 16, "out_channels": 16, "patch_size": 2},
        lib=dit_lib,
        device_id=0,
    )
    try:
        assert dit_default._auth_config is None
        assert dit_lib.auth_configs[-1]["api_key"] == _KEY_A

        # Rotate to Account B -> estimate_vram() and .to("cuda:1") dynamically resolve Key B
        save_api_key(_KEY_B, server_url=_URL_2)
        assert dit_lib.auth_configs[-1]["api_key"] == _KEY_B
        dit_default.estimate_vram()
        assert dit_lib.auth_configs[-1]["api_key"] == _KEY_B
        assert dit_lib.auth_configs[-1]["server_url"] == _URL_2
        dit_default._recreate_handle_on_device(1)
        assert dit_lib.auth_configs[-1]["api_key"] == _KEY_B
        assert dit_lib.created_configs[-1]["config"]["api_key"] == _KEY_B

        # Revoke via clear_api_key() -> neither estimate_vram() nor .to("cuda:0") resurrects Key A or B!
        assert clear_api_key() is True
        assert dit_lib.auth_configs[-1]["api_key"] == ""
        dit_default.estimate_vram()
        assert dit_lib.auth_configs[-1]["api_key"] == ""
        dit_default._recreate_handle_on_device(0)
        assert dit_lib.auth_configs[-1]["api_key"] == ""
        assert "api_key" not in dit_lib.created_configs[-1]["config"]
    finally:
        dit_default.close()

    # 2. H3 Lazy VAE: default lazy=True does NOT bake Account A; explicit api_key=KEY_X stays isolated
    save_api_key(_KEY_A, server_url=_URL_1)
    sealed_ckpt = _build_sealed_h3_video_vae_ckpt(tmp_path / "sealed_h3_24L.safetensors")

    h3_lib_def = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(h3_lib_def)
    with monkeypatch.context() as mp:
        mp.delenv("QF_VAE_BACKEND", raising=False)
        mp.setattr(h3_vae_mod, "load_lib", lambda **_kw: h3_lib_def)
        h3_lazy = h3_vae_mod.QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sealed_ckpt, device="cuda:0", dtype="fp16", lazy=True
        )
        try:
            assert h3_lazy._native_handle is not None
            assert "api_key" not in h3_lazy._native_handle.create_cfg
            assert h3_lazy._native_handle._secret_api_key is None
            assert h3_lib_def.auth_configs == []

            # Rotate to Key B before first materialize()
            save_api_key(_KEY_B, server_url=_URL_2)
            h3_lazy._native_handle.ensure()
            assert h3_lib_def.auth_configs[-1]["api_key"] == _KEY_B
            assert h3_lib_def.vae_created[-1]["config"]["api_key"] == _KEY_B

            # Revoke key and migrate device -> pushes empty key, never resurrects Account A
            assert clear_api_key() is True
            h3_lazy.to("cuda:1")
            assert h3_lib_def.auth_configs[-1]["api_key"] == ""
            assert "api_key" not in h3_lib_def.vae_created[-1]["config"]
        finally:
            h3_lazy.close()

    # Explicit api_key=KEY_X on H3 Lazy VAE must NOT be overwritten with default config during ensure() or save_api_key()
    save_api_key(_KEY_A, server_url=_URL_1)
    h3_lib_exp = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(h3_lib_exp)
    with monkeypatch.context() as mp:
        mp.delenv("QF_VAE_BACKEND", raising=False)
        mp.setattr(h3_vae_mod, "load_lib", lambda **_kw: h3_lib_exp)
        h3_exp = h3_vae_mod.QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sealed_ckpt, device="cuda:0", dtype="fp16", lazy=True, api_key=_KEY_X
        )
        try:
            save_api_key(_KEY_B, server_url=_URL_2)
            h3_exp._native_handle.ensure()
            assert h3_lib_exp.auth_configs[-1]["api_key"] == _KEY_X
            assert h3_lib_exp.vae_created[-1]["config"]["api_key"] == _KEY_X
            # Subsequent default key change MUST NOT overwrite explicit-key lib
            n_exp_before = len(h3_lib_exp.auth_configs)
            save_api_key(_KEY_A, server_url=_URL_1)
            assert len(h3_lib_exp.auth_configs) == n_exp_before
            assert h3_lib_exp.auth_configs[-1]["api_key"] == _KEY_X
        finally:
            h3_exp.close()

    # 3. RelayVSR with explicit api_key=KEY_X stays isolated while default lib refreshes + Symlink bypass closed
    lib_vsr_exp = FakeQFLib(engine_version=(0, 0, 31))
    lib_default = FakeQFLib(engine_version=(0, 0, 31))
    monkeypatch.setattr(loader, "_LIB", lib_default)
    qf_cfg.sync_native_auth_config(lib_default, None)
    assert lib_default.auth_configs[-1]["api_key"] == _KEY_A

    vsr_dit = tmp_path / "relayvsr_dit.safetensors"
    vsr_vae = tmp_path / "relayvsr_vae.safetensors"
    empty_st = (2).to_bytes(8, "little") + b"{}"
    vsr_dit.write_bytes(empty_st)
    vsr_vae.write_bytes(empty_st)
    monkeypatch.setattr(vsr_mod, "bind_vsr_capi", lambda _lib: True)
    relay = vsr_mod.QuantFuncRelayVSRTransformer(
        dit_path=vsr_dit,
        vae_path=vsr_vae,
        api_key=_KEY_X,
        lib=lib_vsr_exp,
    )
    try:
        assert lib_vsr_exp.auth_configs[-1]["api_key"] == _KEY_X
        exp_calls_before = len(lib_vsr_exp.auth_configs)

        # Save default key via directory symlink -> refreshes lib_default, NEVER overwrites lib_vsr_exp!
        save_api_key(_KEY_B, keyfile=sym_dir / "config.json", server_url=_URL_2)
        assert lib_default.auth_configs[-1]["api_key"] == _KEY_B
        assert len(lib_vsr_exp.auth_configs) == exp_calls_before
        assert lib_vsr_exp.auth_configs[-1]["api_key"] == _KEY_X

        # Also test QF_CONFIG_PATH pointing via file symlink -> saving real path refreshes lib_default!
        monkeypatch.setenv("QF_CONFIG_PATH", str(sym_file))
        save_api_key(_KEY_A, keyfile=cfg_path, server_url=_URL_1)
        assert lib_default.auth_configs[-1]["api_key"] == _KEY_A
        assert clear_api_key(keyfile=cfg_path) is True
        assert lib_default.auth_configs[-1]["api_key"] == ""
        assert len(lib_vsr_exp.auth_configs) == exp_calls_before
    finally:
        relay.close()


def test_r1_notice_level_gate_no_handle_leak_manifest_version_and_cli_scail2_hint(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 #4: free_wm notice level gate + logging error safety, _current_sdk_version path, CLI hint intersection."""
    _xh._reset_free_wm_notice_state()
    monkeypatch.setattr(loader, "bind_optional_commercial_trust", lambda _lib: True)
    monkeypatch.setattr(loader, "has_native_license_tier_api", lambda _lib: True)
    monkeypatch.setattr(_wt, "bind_optional_commercial_trust", lambda _lib: True)
    monkeypatch.setattr(_wt, "has_native_license_tier_api", lambda _lib: True)

    lib = _VersionedLib((0, 0, 31))
    lib._tier_info = capi.QFLicenseTierInfo(valid=1, feature_mask=0x10, tier=b"free_wm", status_code=b"OK")
    dummy_w = tmp_path / "w.safetensors"
    dummy_w.write_bytes(b"\x00")

    # (a) When logger INFO is disabled, one-time flag must NOT be consumed!
    qf_logger = logging.getLogger("quantfunc")
    prev_level = qf_logger.level
    try:
        qf_logger.setLevel(logging.WARNING)
        h1 = _xh.create_transformer(lib, weights_path=dummy_w)
        assert h1.value == lib.created_xfm.value
        assert _xh._FREE_WM_NOTICE_EMITTED is False

        # Once INFO is enabled, notice emits cleanly once
        with caplog.at_level(logging.INFO, logger="quantfunc"):
            h2 = _xh.create_transformer(lib, weights_path=dummy_w)
            assert h2.value == lib.created_xfm.value
        assert _xh._FREE_WM_NOTICE_EMITTED is True
        assert len(caplog.records) == 1
    finally:
        qf_logger.setLevel(prev_level)

    # (b) Broken logger handler raising inside logger.info MUST NOT leak created native handle
    _xh._reset_free_wm_notice_state()
    with monkeypatch.context() as mp:
        mp.setattr(qf_logger, "isEnabledFor", lambda _lvl: True)
        mp.setattr(qf_logger, "info", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("log sink broken")))
        h3 = _xh.create_transformer(lib, weights_path=dummy_w)
        assert h3.value == lib.created_xfm.value

    # (c) _current_sdk_version() reads quantfunc/__init__.py (NOT quantfunc/native/__init__.py)
    assert _manifest_mod._current_sdk_version() == quantfunc.__version__
    src_ver = inspect.getsource(_manifest_mod._current_sdk_version)
    assert src_ver.count("os.path.dirname") == 3

    # (d) CLI _validate_cli_model_options error hints must NEVER recommend scail2 (not in _SUPPORTED_CLI_MODELS)
    assert "scail2" not in serve_cmds._SUPPORTED_CLI_MODELS
    with pytest.raises(ValueError) as ei_vae:
        serve_cmds._validate_cli_model_options("krea2", vae_path="vae.safetensors")
    assert "scail2" not in str(ei_vae.value)
    with pytest.raises(ValueError) as ei_rope:
        serve_cmds._validate_cli_model_options("pssr", rope_scale_x=1.5)
    assert "scail2" not in str(ei_rope.value)


def test_r2_relayvsr_explicit_keyfile_auth_with_cache_dir_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 #1: RelayVSR with explicit auth=resolve_auth(keyfile=other) + cache_dir keeps X's key/URL & resists default B."""
    import struct
    from quantfunc.models import vsr as vsr_mod

    default_cfg = tmp_path / "default_cfg" / "config.json"
    other_cfg = tmp_path / "other_cfg" / "config.json"
    monkeypatch.setenv("QF_CONFIG_PATH", str(default_cfg))
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QUANTFUNC_SERVER_URL", raising=False)
    qf_cfg.clear_config_json_cache()
    qf_cfg.clear_auth_sync_cache()

    save_api_key(_KEY_A, server_url=_URL_1)
    key_x = "qf_" + ("9" * 64)
    url_x = "https://tenant-x.quantfunc.example"
    save_api_key(key_x, keyfile=other_cfg, server_url=url_x)
    other_auth = qf_cfg.resolve_auth(keyfile=other_cfg)
    assert other_auth.api_key == key_x and other_auth.source == "config_file"

    empty_st = struct.pack("<Q", 2) + b"{}"
    dit_file = tmp_path / "relay_dit.safetensors"
    vae_file = tmp_path / "relay_vae.safetensors"
    dit_file.write_bytes(empty_st)
    vae_file.write_bytes(empty_st)
    custom_cache = tmp_path / "relay_cache_override"

    lib_explicit = _VersionedLib((0, 0, 31))
    lib_default = _VersionedLib((0, 0, 31))
    monkeypatch.setattr(vsr_mod, "bind_vsr_capi", lambda _lib: True)

    # Positive: explicit auth from custom keyfile + cache_dir MUST keep key_x & url_x (NEVER Account A)
    relay_exp = vsr_mod.QuantFuncRelayVSRTransformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=other_auth,
        cache_dir=custom_cache,
        lib=lib_explicit,
        _auto_load_lib=False,
    )
    assert relay_exp._auth is not None
    assert relay_exp._auth.api_key == key_x
    assert relay_exp._auth.server_url == url_x
    assert relay_exp._auth.cache_dir == str(custom_cache.resolve())
    assert lib_explicit.configured[-1]["api_key"] == key_x
    assert lib_explicit.configured[-1]["server_url"] == url_x

    # Control: auth=None + cache_dir uses default Account A and tracks default config updates
    relay_def = vsr_mod.QuantFuncRelayVSRTransformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=None,
        cache_dir=custom_cache,
        lib=lib_default,
        _auto_load_lib=False,
    )
    assert relay_def._auth is not None
    assert lib_default.configured[-1]["api_key"] == _KEY_A
    assert lib_default.configured[-1]["server_url"] == _URL_1

    # Saving default Account B MUST refresh default lib, but NEVER overwrite explicit keyfile lib!
    save_api_key(_KEY_B, server_url=_URL_2)
    assert lib_default.configured[-1]["api_key"] == _KEY_B
    assert lib_default.configured[-1]["server_url"] == _URL_2
    assert lib_explicit.configured[-1]["api_key"] == key_x
    assert lib_explicit.configured[-1]["server_url"] == url_x

    # R3b #1: Cleared custom keyfile (clear_api_key(keyfile=other)) + cache_dir MUST keep empty key & url_x,
    # NEVER leaking default Account B's key into Tenant X's URL!
    assert clear_api_key(keyfile=other_cfg) is True
    other_cleared = qf_cfg.resolve_auth(keyfile=other_cfg)
    assert other_cleared.api_key == ""
    assert other_cleared.server_url == url_x
    assert getattr(other_cleared, "_custom_keyfile", False) is True
    lib_cleared = _VersionedLib((0, 0, 31))
    cleared_cache = tmp_path / "relay_cleared_cache"
    relay_cleared = vsr_mod.QuantFuncRelayVSRTransformer(
        dit_path=str(dit_file),
        vae_path=str(vae_file),
        auth=other_cleared,
        cache_dir=cleared_cache,
        lib=lib_cleared,
        _auto_load_lib=False,
    )
    assert relay_cleared._auth is not None
    assert relay_cleared._auth.api_key == ""
    assert relay_cleared._auth.server_url == url_x
    assert relay_cleared._auth.cache_dir == str(cleared_cache.resolve())
    assert lib_cleared.configured[-1]["api_key"] == ""
    assert lib_cleared.configured[-1]["server_url"] == url_x

    # Further default key rotation MUST NOT overwrite the cleared custom-keyfile lib either
    save_api_key(_KEY_A, server_url=_URL_1)
    assert lib_cleared.configured[-1]["api_key"] == ""
    assert lib_cleared.configured[-1]["server_url"] == url_x


def test_r2_overrides_positional_compat_pipe_rollback_router_discovery_and_parallel_to_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 #2/#7: RuntimeOverrides positional compat, snapshot_cache 2-tuple, apply_cache rollback, router discovery, .to(cuda:0)."""
    from types import SimpleNamespace
    from quantfunc.accelerate.serving import restore_runtime_overrides
    from quantfunc.core._pipe_hooks import apply_cache_on_pipe, discover_transformers
    from quantfunc.core.overrides import UNSET, RuntimeOverrides

    # 1. RuntimeOverrides positional backward compatibility (step_cache_diff_beta at end)
    ov_pos = RuntimeOverrides(False, 0.1, 0.2, None, True)
    assert ov_pos.quality_enhance is False
    assert ov_pos.block_cache == pytest.approx(0.1)
    assert ov_pos.step_cache == pytest.approx(0.2)
    assert ov_pos.sol is None
    assert ov_pos.refs_speedup is True
    assert ov_pos.step_cache_diff_beta is UNSET

    # Helper model builder
    cfg_path = tmp_path / "r2_cfg.json"
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_path))
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    save_api_key(_KEY_A, server_url=_URL_1)
    dummy_w = tmp_path / "r2_w.safetensors"
    dummy_w.write_bytes(b"\x00")

    def _mk(parallel: ParallelConfig | None = None) -> tuple[Any, _VersionedLib]:
        lib = _VersionedLib((0, 0, 31))
        h = _xh.QFEngineHandle.create(lib, weights_path=dummy_w)
        eng_cfg = EngineConfig(model_arch="krea2", parallel=parallel)
        m = base_mod.QuantFuncBaseTransformer(
            handle=h,
            lib=lib,
            config={},
            weights_path=str(dummy_w),
            engine_config=eng_cfg,
            device_id=eng_cfg.device_id,
        )
        return m, lib

    hi, _ = _mk()
    lo, _ = _mk()
    par_m, _ = _mk(parallel=ParallelConfig(devices=(1, 0), strategy="cfg_parallel"))
    try:
        # 2. restore_runtime_overrides accepts legacy 2-tuple AND 3-tuple cache records
        hi.set_cache(step_cache=0.25, block_cache=0.06, step_cache_diff_beta=0.4)
        s2, b2 = snapshot_cache(hi)
        assert (s2, b2) == (pytest.approx(0.25), pytest.approx(0.06))
        hi.set_cache(step_cache=0.1, block_cache=0.02)
        restore_runtime_overrides([(hi, [("__cache__", (s2, b2))])])
        assert hi.step_cache == pytest.approx(0.25)
        assert hi.block_cache == pytest.approx(0.06)
        assert hi.step_cache_diff_beta == pytest.approx(0.4)

        # 3. Pipeline exposing ONLY pipe.transformer = Wan22DualExpertRouter discovers, applies, and rolls back BOTH experts
        hi.set_cache(step_cache=0.11, block_cache=0.03, step_cache_diff_beta=0.2)
        lo.set_cache(step_cache=0.12, block_cache=0.04, step_cache_diff_beta=0.25)
        router = wan_mod.Wan22DualExpertRouter(hi, lo, boundary_ratio=0.875)
        router_pipe = SimpleNamespace(transformer=router)
        discovered = discover_transformers(router_pipe)
        assert discovered == [hi, lo]

        apply_cache_on_pipe(router_pipe, step_cache=0.22, block_cache=0.07, step_cache_diff_beta=0.5)
        assert hi.step_cache == pytest.approx(0.22) and lo.step_cache == pytest.approx(0.22)
        assert hi.step_cache_diff_beta == pytest.approx(0.5) and lo.step_cache_diff_beta == pytest.approx(0.5)

        with request_scope(router_pipe, overrides={"step_cache": 0.09, "step_cache_diff_beta": 0.7}):
            assert hi.step_cache == pytest.approx(0.09) and lo.step_cache == pytest.approx(0.09)
            assert hi.step_cache_diff_beta == pytest.approx(0.7) and lo.step_cache_diff_beta == pytest.approx(0.7)
        assert hi.step_cache == pytest.approx(0.22) and lo.step_cache == pytest.approx(0.22)
        assert hi.step_cache_diff_beta == pytest.approx(0.5) and lo.step_cache_diff_beta == pytest.approx(0.5)

        # 4. apply_cache_on_pipe atomic rollback when 2nd component fails mid-apply
        with monkeypatch.context() as mp:
            mp.setattr(lo, "set_cache", lambda **_kw: (_ for _ in ()).throw(RuntimeError("lo boom")))
            with pytest.raises(RuntimeError, match="lo boom"):
                apply_cache_on_pipe(router_pipe, step_cache=0.33, block_cache=0.09, step_cache_diff_beta=0.8)
        assert hi.step_cache == pytest.approx(0.22)
        assert hi.block_cache == pytest.approx(0.07)
        assert hi.step_cache_diff_beta == pytest.approx(0.5)

        # 4b. R3b #4: apply_cache_on_pipe empty update (all None) skips set_cache & rollback failure preserves primary error
        hi_calls: list[dict[str, Any]] = []
        orig_hi_set = hi.set_cache
        with monkeypatch.context() as mp:
            mp.setattr(hi, "set_cache", lambda **kw: hi_calls.append(kw))
            ret = apply_cache_on_pipe(router_pipe)
            assert ret is router_pipe
            assert hi_calls == []

        rollback_attempts = 0

        def _hi_set_then_fail_on_rollback(**kw: Any) -> Any:
            nonlocal rollback_attempts
            if kw.get("step_cache") == pytest.approx(0.33):
                return orig_hi_set(**kw)
            rollback_attempts += 1
            raise RuntimeError("rollback boom")

        with monkeypatch.context() as mp:
            mp.setattr(hi, "set_cache", _hi_set_then_fail_on_rollback)
            mp.setattr(lo, "set_cache", lambda **_kw: (_ for _ in ()).throw(RuntimeError("primary lo boom")))
            with pytest.raises(RuntimeError, match="primary lo boom"):
                apply_cache_on_pipe(router_pipe, step_cache=0.33, block_cache=0.09, step_cache_diff_beta=0.8)
        assert rollback_attempts == 1
        # Restore hi to clean state
        orig_hi_set(step_cache=0.22, block_cache=0.07, step_cache_diff_beta=0.5)

        # 5. Parallel devices=(1, 0) + .to("cuda:0") keeps _engine_config.device_id == 0 (not reverted to 1!)
        assert par_m._device_id == 1
        assert par_m._engine_config.device_id == 1
        par_m.to("cuda:0")
        assert par_m._device_id == 0
        assert par_m._engine_config.device_id == 0
        assert par_m._engine_config.parallel is not None
        assert par_m._engine_config.parallel.devices == (1, 0)
    finally:
        hi.close()
        lo.close()
        par_m.close()


def test_request_scope_compat_step_cache_diff_beta_missing_and_none_restore() -> None:
    """CR R1 #8: Compat transformer without set_cache cleanly delattrs absent attrs and restores None on exit."""
    from types import SimpleNamespace

    # 1. Absent step_cache_diff_beta -> set inside scope, deleted on BOTH normal and exception exit
    compat_missing = SimpleNamespace(_is_quantfunc_transformer=True, step_cache=0.1, block_cache=0.2)
    pipe_missing = SimpleNamespace(transformer=compat_missing)
    assert not hasattr(compat_missing, "step_cache_diff_beta")
    with request_scope(pipe_missing, overrides={"step_cache_diff_beta": 0.7}):
        assert compat_missing.step_cache_diff_beta == pytest.approx(0.7)
    assert not hasattr(compat_missing, "step_cache_diff_beta")
    assert compat_missing.step_cache == pytest.approx(0.1)
    assert compat_missing.block_cache == pytest.approx(0.2)

    with pytest.raises(RuntimeError, match="body boom"):
        with request_scope(pipe_missing, overrides={"step_cache": 0.3, "step_cache_diff_beta": 0.8}):
            assert compat_missing.step_cache_diff_beta == pytest.approx(0.8)
            raise RuntimeError("body boom")
    assert not hasattr(compat_missing, "step_cache_diff_beta")
    assert compat_missing.step_cache == pytest.approx(0.1)

    # 2. Explicit original None value -> set inside scope, restored to None on BOTH normal and exception exit
    compat_none = SimpleNamespace(
        _is_quantfunc_transformer=True, step_cache=0.1, block_cache=0.2, step_cache_diff_beta=None
    )
    pipe_none = SimpleNamespace(transformer=compat_none)
    with request_scope(pipe_none, overrides={"step_cache_diff_beta": 0.6}):
        assert compat_none.step_cache_diff_beta == pytest.approx(0.6)
    assert hasattr(compat_none, "step_cache_diff_beta")
    assert compat_none.step_cache_diff_beta is None

    with pytest.raises(RuntimeError, match="body boom 2"):
        with request_scope(pipe_none, overrides={"step_cache_diff_beta": 0.9}):
            assert compat_none.step_cache_diff_beta == pytest.approx(0.9)
            raise RuntimeError("body boom 2")
    assert hasattr(compat_none, "step_cache_diff_beta")
    assert compat_none.step_cache_diff_beta is None

    # 3. Compat without set_cache having read-only @property block_cache: untouched read-only prop must NOT crash restore,
    #    and a legacy 3-tuple restore encountering a read-only prop still restores subsequent writable fields.
    from quantfunc.accelerate.serving import restore_runtime_overrides

    class _CompatReadOnlyProp:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.step_cache = 0.1

        @property
        def block_cache(self) -> float:
            return 0.2

    ro_xfm = _CompatReadOnlyProp()
    ro_pipe = SimpleNamespace(transformer=ro_xfm)
    with request_scope(ro_pipe, overrides={"step_cache_diff_beta": 0.55}):
        assert ro_xfm.step_cache_diff_beta == pytest.approx(0.55)
    assert not hasattr(ro_xfm, "step_cache_diff_beta")
    assert ro_xfm.block_cache == pytest.approx(0.2)

    # Legacy 3-tuple restore with read-only block_cache still restores writable step_cache_diff_beta
    ro_xfm.step_cache = 0.9
    ro_xfm.step_cache_diff_beta = 0.8
    restore_runtime_overrides([(ro_xfm, [("__cache__", (0.1, 0.2, None))])])
    assert ro_xfm.step_cache == pytest.approx(0.1)
    assert ro_xfm.step_cache_diff_beta is None

    # 4. Compat WITH set_cache(**kwargs) when step_cache_diff_beta is originally missing or None (normal & exception exit)
    class _CompatWithSetCache:
        _is_quantfunc_transformer = True

        def __init__(self, *, init_beta_none: bool) -> None:
            self.step_cache = 0.1
            self.block_cache = 0.2
            self.calls: list[dict[str, Any]] = []
            self.state: dict[str, Any] = {}
            if init_beta_none:
                self.step_cache_diff_beta: float | None = None

        def set_cache(self, **kwargs: Any) -> None:
            self.calls.append(dict(kwargs))
            for k, v in kwargs.items():
                self.state[k] = v
                if k != "step_cache_diff_beta" or v is not None:
                    setattr(self, k, v)
                else:
                    self.step_cache_diff_beta = None

    # (4a) Originally absent attr
    sc_missing = _CompatWithSetCache(init_beta_none=False)
    pipe_sc_m = SimpleNamespace(transformer=sc_missing)
    with request_scope(pipe_sc_m, overrides={"step_cache_diff_beta": 0.75}):
        assert sc_missing.state["step_cache_diff_beta"] == pytest.approx(0.75)
    assert sc_missing.state["step_cache_diff_beta"] is None
    assert sc_missing.calls[-1] == {"step_cache_diff_beta": None}
    assert not hasattr(sc_missing, "step_cache_diff_beta")

    with pytest.raises(RuntimeError, match="sc boom 1"):
        with request_scope(pipe_sc_m, overrides={"step_cache_diff_beta": 0.65}):
            assert sc_missing.state["step_cache_diff_beta"] == pytest.approx(0.65)
            raise RuntimeError("sc boom 1")
    assert sc_missing.state["step_cache_diff_beta"] is None
    assert not hasattr(sc_missing, "step_cache_diff_beta")

    # (4b) Originally None attr
    sc_none = _CompatWithSetCache(init_beta_none=True)
    pipe_sc_n = SimpleNamespace(transformer=sc_none)
    with request_scope(pipe_sc_n, overrides={"step_cache_diff_beta": 0.45}):
        assert sc_none.step_cache_diff_beta == pytest.approx(0.45)
    assert sc_none.step_cache_diff_beta is None
    assert sc_none.calls[-1] == {"step_cache_diff_beta": None}

    with pytest.raises(RuntimeError, match="sc boom 2"):
        with request_scope(pipe_sc_n, overrides={"step_cache_diff_beta": 0.85}):
            assert sc_none.step_cache_diff_beta == pytest.approx(0.85)
            raise RuntimeError("sc boom 2")
    assert sc_none.step_cache_diff_beta is None
    assert sc_none.calls[-1] == {"step_cache_diff_beta": None}
