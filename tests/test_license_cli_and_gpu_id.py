"""Tests for QF-LIC-V2.1 Golden Vectors, machine_gpu_uuid aggregation, and portable CLI quoting."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quantfunc.native import handle as qf_handle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _normalize_gpu_uuid(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned.startswith("gpu-"):
        cleaned = cleaned[4:]
    return cleaned


def compute_machine_gpu_uuid(raw_uuids: list[str]) -> tuple[str, str, list[str]]:
    """Reference implementation of QF-MACHINE-GPU-V1 whole-machine UUIDv5 aggregation."""
    normalized = sorted({_normalize_gpu_uuid(u) for u in raw_uuids if u.strip()})
    buf = bytearray(b"QF-MACHINE-GPU-V1\x00")
    buf.extend(struct.pack("<I", len(normalized)))
    for u in normalized:
        ub = u.encode("ascii")
        buf.extend(struct.pack("<I", len(ub)))
        buf.extend(ub)
    digest = hashlib.sha256(buf).digest()
    b = bytearray(digest[:16])
    b[6] = (b[6] & 0x0F) | 0x50
    b[8] = (b[8] & 0x3F) | 0x80
    hx = b.hex()
    uuid_str = f"{hx[0:8]}-{hx[8:12]}-{hx[12:16]}-{hx[16:20]}-{hx[20:32]}"
    return uuid_str, digest.hex(), normalized


def _len_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def build_license_preimage_m(doc: dict) -> bytes:
    """Reference encoder of canonical binary preimage M (QF-LIC-V2\\0)."""
    p = doc["payload"]
    return b"".join(
        [
            b"QF-LIC-V2\x00",
            struct.pack("<I", int(doc["version"])),
            _len_str(doc["key_id"]),
            _len_str(p["license_id"]),
            _len_str(p["user_id_hash"]),
            _len_str(p["mode"]),
            _len_str(p["tier"]),
            _len_str(p["machine_gpu_uuid"]),
            struct.pack("<I", int(p["gpu_count_bound"])),
            struct.pack("<B", 1 if p["allow_pro_cards"] else 0),
            struct.pack("<Q", int(p["binding_epoch"])),
            struct.pack("<Q", int(p["lease_seq"])),
            struct.pack("<q", int(p["issued_at"])),
            struct.pack("<q", int(p["last_verified_at"])),
            struct.pack("<I", int(p["refresh_interval_sec"])),
            struct.pack("<I", int(p["hard_offline_ttl_sec"])),
            struct.pack("<q", int(p["soft_refresh_at"])),
            struct.pack("<q", int(p["hard_expire_at"])),
            struct.pack("<q", int(p["entitlement_end_at"])),
            struct.pack("<Q", int(p["feature_mask"])),
            struct.pack("<Q", int(p["model_allow_mask"])),
            bytes.fromhex(p["wrapped_seed"]),
        ]
    )


def build_revocation_preimage_r(doc: dict) -> bytes:
    """Reference encoder of canonical 403 revocation preimage R (QF-REV-V2\\0)."""
    return b"".join(
        [
            b"QF-REV-V2\x00",
            struct.pack("<I", int(doc["version"])),
            _len_str(doc["key_id"]),
            _len_str(doc["status"]),
            _len_str(doc["reason"]),
            _len_str(doc["license_id"]),
            _len_str(doc["machine_gpu_uuid"]),
            struct.pack("<Q", int(doc["min_binding_epoch"])),
            struct.pack("<q", int(doc["server_now_utc"])),
        ]
    )


def compute_mask32(machine_gpu_uuid: str, key_id: str, binding_epoch: int, lease_seq: int) -> bytes:
    pre = (
        b"QF-BIND-V2\x00"
        + machine_gpu_uuid.encode("ascii")
        + key_id.encode("ascii")
        + struct.pack("<QQ", int(binding_epoch), int(lease_seq))
    )
    return hashlib.sha256(pre).digest()


def format_portable_command(argv: list[str], *, windows: bool = False) -> str:
    """Quote command tokens safely across POSIX bash and Windows cmd/PowerShell paths."""
    if windows:
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def test_golden_machine_gpu_uuid_vectors_g1_g2() -> None:
    g1_uuid, g1_sha, g1_sorted = compute_machine_gpu_uuid(
        [
            "GPU-9F8E7D6C-5B4A-3210-FEDC-BA9876543210",
            "11223344-5566-7788-99aa-bbccddeeff00",
            "gpu-9f8e7d6c-5b4a-3210-fedc-ba9876543210",
        ]
    )
    assert g1_sorted == [
        "11223344-5566-7788-99aa-bbccddeeff00",
        "9f8e7d6c-5b4a-3210-fedc-ba9876543210",
    ]
    assert g1_uuid == "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
    assert g1_sha == "3a0e12957e34ecb3344a2f1e391e5be14214d82cb5494f1b90b646eecc5777c5"

    g2_uuid, g2_sha, g2_sorted = compute_machine_gpu_uuid(["01234567-89ab-cdef-0123-456789abcdef"])
    assert g2_sorted == ["01234567-89ab-cdef-0123-456789abcdef"]
    assert g2_uuid == "9a6c01e9-a43f-5a24-b81c-f83e09777484"
    assert g2_sha == "9a6c01e9a43f9a24b81cf83e097774843061ee3970110f62b99e73e7e3d47b0b"

    # Negative mutation check: unordered UUIDs would yield a different hash
    assert g1_uuid != g2_uuid


def test_golden_license_preimages_and_seed_unwrap() -> None:
    key_id = "qf-ed25519-2026-v1"
    uid_hash = "f478c7245e1151f14aec68a835669ee56617fc1cf9602c2f32f7e9f8dbf41758"
    expected_seed = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")

    vectors = [
        (
            {
                "version": 2,
                "key_id": key_id,
                "payload": {
                    "license_id": "lic_2026_golden_vip_001",
                    "user_id_hash": uid_hash,
                    "mode": "offline_file",
                    "tier": "vip",
                    "machine_gpu_uuid": "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1",
                    "gpu_count_bound": 2,
                    "allow_pro_cards": True,
                    "binding_epoch": 1,
                    "lease_seq": 1,
                    "issued_at": 1797160000,
                    "last_verified_at": 1797160000,
                    "refresh_interval_sec": 1296000,
                    "hard_offline_ttl_sec": 2592000,
                    "soft_refresh_at": 1798456000,
                    "hard_expire_at": 1799752000,
                    "entitlement_end_at": 1799752000,
                    "feature_mask": 15,
                    "model_allow_mask": 511,
                    "wrapped_seed": "3eaf052123df8addf5c1a0de9573779ac42a97b183eb63848cb8d592e8705b31",
                },
            },
            311,
            "249265a9f35a51e2a3c0cf042b1dd3562fb2e8978d21caeb9821590475e04679",
        ),
        (
            {
                "version": 2,
                "key_id": key_id,
                "payload": {
                    "license_id": "lic_2026_golden_trial_001",
                    "user_id_hash": uid_hash,
                    "mode": "offline_file",
                    "tier": "trial",
                    "machine_gpu_uuid": "9a6c01e9-a43f-5a24-b81c-f83e09777484",
                    "gpu_count_bound": 1,
                    "allow_pro_cards": True,
                    "binding_epoch": 1,
                    "lease_seq": 1,
                    "issued_at": 1797160000,
                    "last_verified_at": 1797160000,
                    "refresh_interval_sec": 1296000,
                    "hard_offline_ttl_sec": 2592000,
                    "soft_refresh_at": 1797764800,
                    "hard_expire_at": 1797764800,
                    "entitlement_end_at": 1797764800,
                    "feature_mask": 15,
                    "model_allow_mask": 511,
                    "wrapped_seed": "d79e8feb9de5b63492da44052a27f70faf78c24036bf810eb5408a2baa3e10a0",
                },
            },
            315,
            "0bcf560fad544eae72acc28d0c3212cc105ea9928183817b59e35440b2e12937",
        ),
        (
            {
                "version": 2,
                "key_id": key_id,
                "payload": {
                    "license_id": "lic_2026_golden_lease_001",
                    "user_id_hash": uid_hash,
                    "mode": "cloud_lease",
                    "tier": "vip",
                    "machine_gpu_uuid": "9a6c01e9-a43f-5a24-b81c-f83e09777484",
                    "gpu_count_bound": 1,
                    "allow_pro_cards": True,
                    "binding_epoch": 2,
                    "lease_seq": 1,
                    "issued_at": 1797160000,
                    "last_verified_at": 1797160000,
                    "refresh_interval_sec": 3600,
                    "hard_offline_ttl_sec": 3600,
                    "soft_refresh_at": 1797163600,
                    "hard_expire_at": 1797163600,
                    "entitlement_end_at": 1799752000,
                    "feature_mask": 15,
                    "model_allow_mask": 511,
                    "wrapped_seed": "0438fc66eec2def7202fc7e16bfbf57b1c1dfa8e49de967e7494e157be9ca0e6",
                },
            },
            312,
            "8b4837d2df02a9739e2f4fdff4729580154e65b7e713727dafdb72416fca5926",
        ),
    ]

    for doc, exp_len, exp_sha in vectors:
        pre_m = build_license_preimage_m(doc)
        assert len(pre_m) == exp_len
        assert hashlib.sha256(pre_m).hexdigest() == exp_sha
        p = doc["payload"]
        mask = compute_mask32(p["machine_gpu_uuid"], doc["key_id"], p["binding_epoch"], p["lease_seq"])
        unwrapped = bytes(a ^ b for a, b in zip(bytes.fromhex(p["wrapped_seed"]), mask, strict=True))
        assert unwrapped == expected_seed

    rev_v6 = {
        "version": 2,
        "key_id": key_id,
        "status": "revoked",
        "reason": "REVOKED_UNBOUND",
        "license_id": "lic_2026_golden_vip_001",
        "machine_gpu_uuid": "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1",
        "min_binding_epoch": 2,
        "server_now_utc": 1798500000,
    }
    pre_r6 = build_revocation_preimage_r(rev_v6)
    assert len(pre_r6) == 149
    assert hashlib.sha256(pre_r6).hexdigest() == "d1be64fb3f2acef54d97995fdd7a44bf077665cd9a19dba3d639e5c1c085859a"

    rev_v7 = {
        "version": 2,
        "key_id": key_id,
        "status": "revoked",
        "reason": "EXPIRED_TRIAL",
        "license_id": "lic_2026_golden_trial_001",
        "machine_gpu_uuid": "9a6c01e9-a43f-5a24-b81c-f83e09777484",
        "min_binding_epoch": 1,
        "server_now_utc": 1797764801,
    }
    pre_r7 = build_revocation_preimage_r(rev_v7)
    assert len(pre_r7) == 149
    assert hashlib.sha256(pre_r7).hexdigest() == "57669713d091ead75ba2b07ae0261235bc11d8f070d1db28554cddff3426d3ad"

    # Optional external golden vectors verification if env var points to file
    ext_json = os.environ.get("QF_GOLDEN_VECTORS_JSON", "").strip()
    if ext_json and Path(ext_json).is_file():
        loaded = json.loads(Path(ext_json).read_text(encoding="utf-8"))
        for lv in loaded["license_vectors"]:
            assert hashlib.sha256(build_license_preimage_m(lv["license_json"])).hexdigest() == lv["preimage_m_sha256"]
        for rv in loaded["revocation_vectors"]:
            assert hashlib.sha256(build_revocation_preimage_r(rv["revocation_json"])).hexdigest() == rv["preimage_r_sha256"]


def test_portable_command_quoting_and_phase2_allowlist_bridge() -> None:
    win_cmd = format_portable_command(
        [r"C:\Comfy O'Connor 张三\python.exe", "-m", "quantfunc.cli", "doctor", "--print-gpu-id", "--json"],
        windows=True,
    )
    assert "O'Connor" in win_cmd
    assert "张三" in win_cmd

    posix_cmd = format_portable_command(
        ["/opt/My Env/O'Connor 张三/bin/python3", "-m", "quantfunc.cli", "install-engine"],
        windows=False,
    )
    assert shlex.split(posix_cmd)[0] == "/opt/My Env/O'Connor 张三/bin/python3"
    assert shlex.split(posix_cmd)[1:] == ["-m", "quantfunc.cli", "install-engine"]

    # Phase 1 baseline (13/33) or Phase 2/v0.0.30..v0.0.31 unlocked (22..23 / 43..50) allowlists must stay consistent
    create_n = len(qf_handle.CREATE_CONFIG_ALLOWLIST)
    session_n = len(qf_handle.SESSION_OPTIONS_ALLOWLIST)
    assert create_n in (13, 22, 23), f"unexpected CREATE_CONFIG_ALLOWLIST count {create_n}"
    assert session_n in (33, 43, 44, 48, 50), f"unexpected SESSION_OPTIONS_ALLOWLIST count {session_n}"
    if create_n >= 22:
        assert "license_path" in qf_handle.CREATE_CONFIG_ALLOWLIST
    if create_n >= 23:
        assert "weight_bit_mode" in qf_handle.CREATE_CONFIG_ALLOWLIST
    if session_n >= 43:
        assert {"refine_step_pct", "refine_algo", "refine_step_anchor"}.issubset(qf_handle.SESSION_OPTIONS_ALLOWLIST)
    if session_n >= 44:
        assert "cfg_context_pairs" in qf_handle.SESSION_OPTIONS_ALLOWLIST
    if session_n >= 48:
        assert {"refine_steps", "prefix_2x", "cuda_graph_mode", "allow_empty_ref_step"}.issubset(
            qf_handle.SESSION_OPTIONS_ALLOWLIST
        )
    if session_n >= 50:
        assert {"ref_mask_flag", "step_cache_diff_beta"}.issubset(qf_handle.SESSION_OPTIONS_ALLOWLIST)


def test_cli_doctor_print_gpu_id_license_lifecycle_and_409_dynamic_slots(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    """Verify doctor --print-gpu-id (G1/G2 parity), license status|activate|refresh (uid-only), and dynamic 409 slots."""
    import io
    import urllib.error
    import urllib.request

    import quantfunc.cli as cli

    monkeypatch.setenv("QF_ENGINE_DIR", str(tmp_path / "empty_engine_dir"))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    # 1. SDK compute_machine_gpu_uuid reproduces G1 & G2 golden vectors byte-for-byte
    g1_uuid, g1_sha, _ = cli.compute_machine_gpu_uuid(
        [
            "GPU-9F8E7D6C-5B4A-3210-FEDC-BA9876543210",
            "11223344-5566-7788-99aa-bbccddeeff00",
            "gpu-9f8e7d6c-5b4a-3210-fedc-ba9876543210",
        ]
    )
    assert g1_uuid == "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
    assert g1_sha == "3a0e12957e34ecb3344a2f1e391e5be14214d82cb5494f1b90b646eecc5777c5"

    # doctor --print-gpu-id --json surfaces probed hardware UUID
    monkeypatch.setattr(
        cli,
        "_probe_machine_gpu_uuid",
        lambda device_id=0: {
            "machine_gpu_uuid": g1_uuid,
            "machine_fingerprint_sha256": g1_sha,
            "physical_gpu_count": 2,
            "visible_gpu_count": 2,
            "used_nvml": True,
            "source": "mock",
        },
    )
    assert cli.main(["doctor", "--print-gpu-id", "--json"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["machine_gpu_uuid"] == g1_uuid
    assert doc_out["hardware_id"]["physical_gpu_count"] == 2

    # 2. License activate (--trial & bind), keyless refresh, status, and 409 dynamic slots
    lic_file = tmp_path / ".qf_license"
    cfg_file = tmp_path / "config.json"
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_file))
    test_key = "qf_" + ("a" * 64)
    cfg_file.write_text(json.dumps({"api_key": test_key, "server_url": "https://service.quantfunc.com"}), encoding="utf-8")

    requests_seen: list[tuple[str, dict[str, Any], dict[str, str]]] = []
    mock_plan = {"status": 200, "body": {}}

    class _FakeResp:
        def __init__(self, st: int, body: dict[str, Any]) -> None:
            self.status = st
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 30) -> _FakeResp:
        _ = timeout
        body = json.loads((req.data or b"{}").decode("utf-8"))
        hdrs = {k.lower(): v for k, v in req.header_items()}
        requests_seen.append((req.full_url, body, hdrs))
        st = int(mock_plan["status"])
        resp_body = dict(mock_plan["body"])
        if st >= 400:
            raise urllib.error.HTTPError(
                req.full_url,
                st,
                "error",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(json.dumps(resp_body).encode("utf-8")),
            )
        return _FakeResp(st, resp_body)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    mock_plan["status"] = 200
    mock_plan["body"] = {
        "version": 2,
        "key_id": "qf-ed25519-2026-v1",
        "payload": {
            "license_id": "lic_vip_001",
            "mode": "offline_file",
            "tier": "vip",
            "machine_gpu_uuid": g1_uuid,
            "gpu_count_bound": 2,
            "binding_epoch": 1,
            "lease_seq": 1,
        },
        "sig_ed25519": "deadbeef" * 16,
    }
    assert cli.main(["license", "activate", "--license-path", str(lic_file), "--keyfile", str(cfg_file), "--json"]) == 0
    act_out = json.loads(capsys.readouterr().out)
    assert act_out["binding_scope"] == "uid"
    assert requests_seen[-1][0].endswith("/api/v1/license/bind")
    assert lic_file.is_file()
    if os.name == "posix":
        assert (lic_file.stat().st_mode & 0o777) == 0o600

    # Keyless desktop refresh (remove api_key from config and confirm /checkin works without Authorization)
    cfg_file.write_text(json.dumps({"server_url": "https://service.quantfunc.com"}), encoding="utf-8")
    mock_plan["body"]["payload"]["lease_seq"] = 2
    assert cli.main(["license", "refresh", "--license-path", str(lic_file), "--keyfile", str(cfg_file), "--json"]) == 0
    ref_out = json.loads(capsys.readouterr().out)
    assert ref_out["lease_seq"] == 2
    assert requests_seen[-1][0].endswith("/api/v1/license/checkin")
    assert "authorization" not in requests_seen[-1][2]
    assert requests_seen[-1][1]["current_sig_ed25519"] == "deadbeef" * 16

    # Status checks local file without network
    assert cli.main(["license", "status", "--license-path", str(lic_file), "--json"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["present"] is True and st_out["lease_seq"] == 2 and st_out["binding_scope"] == "uid"

    # 409 MACHINE_LIMIT_REACHED must dynamically display server slots_used/slots_limit (never hardcode "1 machine")
    cfg_file.write_text(json.dumps({"api_key": test_key, "server_url": "https://service.quantfunc.com"}), encoding="utf-8")
    for tier_name, used, limit in (("vip", 2, 2), ("studio", 15, 15), ("team", 30, 30)):
        mock_plan["status"] = 409
        mock_plan["body"] = {
            "code": "MACHINE_LIMIT_REACHED",
            "tier": tier_name,
            "slots_used": used,
            "slots_limit": limit,
        }
        assert cli.main(["license", "activate", "--license-path", str(lic_file), "--keyfile", str(cfg_file)]) == 1
        err_msg = capsys.readouterr().err
        assert f"{used}/{limit}" in err_msg
        assert tier_name in err_msg
        assert "account" in err_msg
        assert "uid" not in err_msg.lower()

    # Non-HTTPS server_url fails closed before network
    assert (
        cli.main(
            ["license", "activate", "--trial", "--server-url", "http://service.quantfunc.com", "--license-path", str(lic_file)]
        )
        == 1
    )
    capsys.readouterr()


def test_auth_error_7_codes_unknown_and_handle_integration() -> None:
    """S01: QuantFuncAuthError / AuthError inheritance, all 7 codes, unknown fallback & QFEngineHandle."""
    from conftest import FakeQFLib

    import quantfunc
    import quantfunc.native as qf_native
    from quantfunc.native import capi, errors

    assert errors.QuantFuncAuthError is errors.AuthError
    assert issubclass(errors.AuthError, errors.QuantFuncError)
    assert errors.AuthError.default_status_code == capi.QF_ERR_AUTH
    assert quantfunc.QuantFuncAuthError is errors.AuthError
    assert qf_native.QuantFuncAuthError is errors.AuthError
    assert quantfunc.AuthGuidance is errors.AuthGuidance

    legacy = errors.AuthError("legacy auth failure")
    assert str(legacy) == "legacy auth failure"
    assert legacy.guidance is None
    assert legacy.error_code == ""
    assert legacy.requires_api_key is False

    expected_7 = (
        ("TRIAL_EXPIRED_SUBSCRIBE_REQUIRED", True, "subscribe_and_set_api_key", "https://www.quantfunc.com/#pricing", "https://www.quantfunc.com/account"),
        ("API_KEY_REQUIRED", True, "set_api_key", "https://www.quantfunc.com/#pricing", "https://www.quantfunc.com/account"),
        ("INVALID_API_KEY", True, "check_api_key", "https://www.quantfunc.com/#pricing", "https://www.quantfunc.com/account"),
        ("SUBSCRIPTION_REQUIRED", False, "subscribe", "https://www.quantfunc.com/#pricing", "https://www.quantfunc.com/account"),
        ("SUBSCRIPTION_PAST_DUE", False, "update_payment_method", "https://www.quantfunc.com/#pricing", "https://www.quantfunc.com/account?tab=billing"),
        ("MACHINE_LIMIT_REACHED", False, "unbind_or_upgrade", "https://www.quantfunc.com/#pricing", "https://www.quantfunc.com/account"),
        ("UPGRADE_REQUIRED", False, "upgrade_client", "https://www.quantfunc.com/install", "https://www.quantfunc.com/account"),
    )
    for code, req_key, action, up_url, acc_url in expected_7:
        detail = f"[QF_GUIDANCE:{code}] Action needed for {code}. (pricing: {up_url} | account: {acc_url})"
        exc = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=detail)
        assert isinstance(exc, errors.AuthError)
        assert exc.error_code == code
        assert exc.requires_api_key is req_key
        assert exc.action == action
        assert exc.upgrade_url == up_url
        assert exc.account_url == acc_url
        assert exc.guidance is not None
        assert exc.guidance.error_code == code

        # Native QFEngineHandle.create integration surfaces identical structured AuthError
        detail_bytes = detail.encode("utf-8")
        lib = FakeQFLib(engine_version=(0, 0, 28))
        lib.qf_last_error = lambda d=detail_bytes: d  # type: ignore[method-assign]
        lib.qf_xfm_create = lambda _p, _o, st=capi.QF_ERR_AUTH: st  # type: ignore[method-assign]
        with pytest.raises(errors.AuthError) as handle_exc:
            qf_handle.QFEngineHandle.create(
                lib,
                weights_path="dummy.safetensors",
                device_id=0,
                create_cfg={"model_arch": "minimax_h3"},
            )
        assert handle_exc.value.error_code == code
        assert handle_exc.value.requires_api_key is req_key
        assert handle_exc.value.action == action

    # Unknown future code degrades gracefully without raising
    unk_detail = (
        "[QF_GUIDANCE:FUTURE_PLAN_HOLD] Future account state noticed. "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )
    unk_exc = errors.status_to_exception(capi.QF_ERR_AUTH, context="open", detail=unk_detail)
    assert isinstance(unk_exc, errors.AuthError)
    assert unk_exc.error_code == "FUTURE_PLAN_HOLD"
    assert unk_exc.requires_api_key is False
    assert unk_exc.action == ""
    assert unk_exc.upgrade_url == "https://www.quantfunc.com/#pricing"
    assert unk_exc.account_url == "https://www.quantfunc.com/account"


def test_invalid_api_key_and_auth_fallback_guidance_wording(monkeypatch: pytest.MonkeyPatch) -> None:
    """INVALID_API_KEY single-source metadata, guidance/CLI parity, idempotency, isolation, and mutations."""
    import inspect
    import textwrap

    from quantfunc._cli import diag_cmds
    from quantfunc.native import capi, errors

    account_url = "https://www.quantfunc.com/account"
    pricing_url = "https://www.quantfunc.com/#pricing"
    expected_msg = errors._INVALID_API_KEY_DEFAULT_MSG
    purchase_phrase = errors._INVALID_API_KEY_PURCHASE_PHRASE

    # 1) Blank INVALID_API_KEY message uses single-source default with no duplicate URLs
    blank_detail = f"[QF_GUIDANCE:INVALID_API_KEY]   (pricing: {pricing_url} | account: {account_url})"
    exc_meta = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=blank_detail)
    assert isinstance(exc_meta, errors.AuthError)
    assert exc_meta.error_code == "INVALID_API_KEY"
    assert exc_meta.requires_api_key is True
    assert exc_meta.action == "check_api_key"
    assert exc_meta.guidance is not None
    assert exc_meta.guidance.message == expected_msg
    assert account_url not in exc_meta.guidance.message
    assert pricing_url not in exc_meta.guidance.message
    for needle in ("Your QuantFunc API key is invalid or expired.", purchase_phrase, "update your API key"):
        assert needle in exc_meta.guidance.message
        assert needle in str(exc_meta)
    assert str(exc_meta).count(account_url) == 1
    assert str(exc_meta).count(pricing_url) == 1

    # 2) Real server INVALID_API_KEY text: parse_auth_guidance() stays untouched, while
    #    status_to_exception() updates exc.guidance.message, exc.detail, str(exc), and CLI formatter in lockstep.
    server_msg = (
        "The configured API key is invalid or revoked. "
        "Please check or regenerate your API key in your QuantFunc account."
    )
    server_detail = (
        f"[QF_GUIDANCE:INVALID_API_KEY] {server_msg} "
        f"(pricing: {pricing_url} | account: {account_url})"
    )
    raw_parsed = errors.parse_auth_guidance(server_detail)
    assert raw_parsed is not None and raw_parsed.message == server_msg

    exc_srv = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=server_detail)
    assert isinstance(exc_srv, errors.AuthError)
    assert exc_srv.error_code == "INVALID_API_KEY"
    assert exc_srv.guidance is not None
    assert exc_srv.guidance.message == f"{expected_msg} ({server_msg})"
    assert exc_srv.detail.startswith("[QF_GUIDANCE:INVALID_API_KEY] ")
    assert f"{expected_msg} ({server_msg})" in exc_srv.detail
    assert f"{expected_msg} ({server_msg})" in str(exc_srv)
    assert "Your QuantFunc API key is invalid or expired" in str(exc_srv)
    assert purchase_phrase in str(exc_srv)
    assert server_msg in str(exc_srv)
    assert str(exc_srv).count(account_url) == 1
    assert str(exc_srv).count(pricing_url) == 1

    cli_msg = diag_cmds._format_cli_auth_error(exc_srv)
    for needle in ("Your QuantFunc API key is invalid or expired", purchase_phrase, account_url, server_msg):
        assert needle in cli_msg

    # Re-feeding exc_srv.detail into status_to_exception is strictly idempotent
    exc_srv_re = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=exc_srv.detail)
    assert isinstance(exc_srv_re, errors.AuthError)
    assert exc_srv_re.detail == exc_srv.detail
    assert exc_srv_re.guidance is not None and exc_srv_re.guidance.message == exc_srv.guidance.message

    # 2b) Already containing "purchase a valid license" (case-insensitive) is NOT double-wrapped
    already_msg = "Key rejected. Please Purchase a Valid License to continue."
    already_detail = (
        f"[QF_GUIDANCE:INVALID_API_KEY] {already_msg} "
        f"(pricing: {pricing_url} | account: {account_url})"
    )
    exc_dedup = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=already_detail)
    assert isinstance(exc_dedup, errors.AuthError)
    assert exc_dedup.guidance is not None and exc_dedup.guidance.message == already_msg
    assert exc_dedup.detail == f"[QF_GUIDANCE:INVALID_API_KEY] {already_msg} (pricing: {pricing_url} | account: {account_url})"
    assert expected_msg not in str(exc_dedup)

    # 2c) Non-empty custom INVALID_API_KEY message keeps custom whitelisted URLs & original hint inside enriched text
    custom_pricing = "https://www.quantfunc.com/custom-pricing"
    custom_account = "https://quantfunc.com/custom-account"
    custom_text = "Key revoked by workspace admin."
    custom_detail = (
        f"[QF_GUIDANCE:INVALID_API_KEY] {custom_text} "
        f"(pricing: {custom_pricing} | account: {custom_account})"
    )
    exc_custom = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=custom_detail)
    assert isinstance(exc_custom, errors.AuthError)
    assert exc_custom.guidance is not None
    assert exc_custom.guidance.message == f"{expected_msg} ({custom_text})"
    assert f"{expected_msg} ({custom_text})" in exc_custom.detail
    assert f"{expected_msg} ({custom_text})" in str(exc_custom)
    assert exc_custom.upgrade_url == custom_pricing
    assert exc_custom.account_url == custom_account
    assert str(exc_custom).count(custom_pricing) == 1
    assert str(exc_custom).count(custom_account) == 1
    assert pricing_url not in str(exc_custom)
    assert account_url not in str(exc_custom)

    # 2d) Negative: non-INVALID_API_KEY codes are NEVER rewritten (exception, detail, guidance, or CLI formatter)
    for other_code, other_msg in (
        ("TRIAL_EXPIRED_SUBSCRIBE_REQUIRED", "Trial ended on this host."),
        ("RATE_LIMITED", "Too many requests; retry later."),
        ("MACHINE_LIMIT_REACHED", "Device slots full."),
    ):
        other_detail = (
            f"[QF_GUIDANCE:{other_code}] {other_msg} "
            f"(pricing: {pricing_url} | account: {account_url})"
        )
        exc_other = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=other_detail)
        assert isinstance(exc_other, errors.AuthError)
        assert exc_other.guidance is not None and exc_other.guidance.message == other_msg
        assert exc_other.detail == f"[QF_GUIDANCE:{other_code}] {other_msg} (pricing: {pricing_url} | account: {account_url})"
        assert expected_msg not in str(exc_other)
        assert expected_msg not in exc_other.detail
        assert purchase_phrase not in str(exc_other).lower()
        cli_other = diag_cmds._format_cli_auth_error(exc_other)
        assert other_msg in cli_other
        assert expected_msg not in cli_other
        assert purchase_phrase not in cli_other.lower()

    # 3) Unprefixed QF_ERR_AUTH fallback (e.g. QF:KM_ENV_HTTP) reuses default guidance, prints URLs once, preserves detail
    exc_fb = errors.status_to_exception(capi.QF_ERR_AUTH, context="load", detail="QF:KM_ENV_HTTP")
    assert isinstance(exc_fb, errors.AuthError)
    assert exc_fb.status_code == capi.QF_ERR_AUTH
    assert exc_fb.detail == "QF:KM_ENV_HTTP"
    assert exc_fb.guidance is None
    assert expected_msg in str(exc_fb)
    assert "(QF:KM_ENV_HTTP)" in str(exc_fb)
    assert str(exc_fb).count(account_url) == 1
    assert str(exc_fb).count(pricing_url) == 1

    # 4) Empty / whitespace / ANSI-only and non-key unprefixed QF_ERR_AUTH details stay honest (never claim invalid key)
    for empty_raw in ("", "   ", "\x1b[31m\x1b[0m"):
        exc_empty = errors.status_to_exception(capi.QF_ERR_AUTH, context="load", detail=empty_raw)
        assert isinstance(exc_empty, errors.AuthError)
        assert exc_empty.detail == "(none)"
        assert "QuantFunc authorization failed." in str(exc_empty)
        assert expected_msg not in str(exc_empty)
        assert purchase_phrase not in str(exc_empty).lower()
        assert "((none))" not in str(exc_empty)
        assert "(none)" not in str(exc_empty)
        assert str(exc_empty).count(account_url) == 1
        assert str(exc_empty).count(pricing_url) == 1

    for non_key_detail in (
        "License server timed out",
        "QF:KM_NEED_KEY",
        "QF:LIC_FILE_SECURITY",
        "QF:LIC_FILE_SECURITY: invalid file permissions",
        "after 401 ms",
        "Connection timed out while checking API key",
        "Trial expired",
        "Invalid license file",
    ):
        exc_non_key = errors.status_to_exception(capi.QF_ERR_AUTH, context="load", detail=non_key_detail)
        assert isinstance(exc_non_key, errors.AuthError)
        assert "QuantFunc authorization failed." in str(exc_non_key)
        assert non_key_detail in str(exc_non_key)
        assert expected_msg not in str(exc_non_key)
        assert purchase_phrase not in str(exc_non_key).lower()
        assert str(exc_non_key).count(account_url) == 1
        assert str(exc_non_key).count(pricing_url) == 1

    for key_detail in (
        "QF:KM_ENV_HTTP 401",
        "HTTP 401",
        "status=401",
        "unauthorized",
        "invalid api key",
        "expired api key",
        "revoked api key",
        "API key is invalid",
        "The API key has expired.",
        "API key was revoked.",
        "INVALID_API_KEY: Please replace the license file.",
    ):
        exc_key_fb = errors.status_to_exception(capi.QF_ERR_AUTH, context="load", detail=key_detail)
        assert isinstance(exc_key_fb, errors.AuthError)
        assert expected_msg in str(exc_key_fb)
        assert purchase_phrase in str(exc_key_fb).lower()
        assert key_detail in str(exc_key_fb)

    # CLI HTTP formatter: 401, INVALID_API_KEY, and nested {"error": {"code": ..., "message": ...}}
    # always attach invalid-key + purchase guidance while preserving custom whitelisted URLs.
    custom_cli_acc = "https://www.quantfunc.com/custom-cli-account"
    custom_cli_upg = "https://www.quantfunc.com/custom-cli-pricing"
    cli_401 = diag_cmds._format_license_http_error(
        401,
        {
            "error_code": "AUTH_REJECTED",
            "message": "Token signature mismatch.",
            "account_url": custom_cli_acc,
            "upgrade_url": custom_cli_upg,
        },
    )
    for needle in (expected_msg, purchase_phrase, "Token signature mismatch.", custom_cli_acc, custom_cli_upg):
        assert needle.lower() in cli_401.lower()
    cli_inv = diag_cmds._format_license_http_error(
        403,
        {
            "error_code": "INVALID_API_KEY",
            "user_message": "Key was revoked.",
            "account_url": custom_cli_acc,
            "upgrade_url": custom_cli_upg,
        },
    )
    for needle in (expected_msg, purchase_phrase, "Key was revoked.", custom_cli_acc, custom_cli_upg):
        assert needle.lower() in cli_inv.lower()
    cli_nested = diag_cmds._format_license_http_error(
        403,
        {"error": {"code": "INVALID_API_KEY", "message": "Key revoked."}},
    )
    for needle in ("[INVALID_API_KEY]", expected_msg, purchase_phrase, "Key revoked."):
        assert needle.lower() in cli_nested.lower()
    cli_num_mask = diag_cmds._format_license_http_error(
        403,
        {"code": 403, "error": {"code": "INVALID_API_KEY", "message": "Key revoked."}},
    )
    for needle in ("[INVALID_API_KEY]", expected_msg, purchase_phrase, "Key revoked."):
        assert needle.lower() in cli_num_mask.lower()

    # 5) Secret redaction still holds on unprefixed QF_ERR_AUTH fallback
    raw_secret = "qf_" + ("c" * 64)
    exc_sec = errors.status_to_exception(capi.QF_ERR_AUTH, context="load", detail=f"QF:KM_ENV_HTTP {raw_secret}")
    assert isinstance(exc_sec, errors.AuthError)
    assert raw_secret not in str(exc_sec)
    assert raw_secret not in exc_sec.detail
    assert "qf_cccc...cccc" in str(exc_sec)
    assert expected_msg in str(exc_sec)

    # 6) Inline mutations: metadata msg, fallback/enrichment constant, guidance replace, error-code guard, and dedup guard
    old_tuple = errors._CODE_METADATA["INVALID_API_KEY"]
    with monkeypatch.context() as mp:
        mp.setitem(errors._CODE_METADATA, "INVALID_API_KEY", (*old_tuple[:4], "legacy generic error"))
        mut_meta = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=blank_detail)
        assert mut_meta is not None and mut_meta.guidance is not None
        with pytest.raises(AssertionError):
            assert mut_meta.guidance.message == expected_msg

    with monkeypatch.context() as mp:
        mp.setattr(errors, "_INVALID_API_KEY_DEFAULT_MSG", "removed")
        mut_fb = errors.status_to_exception(capi.QF_ERR_AUTH, context="load", detail="QF:KM_ENV_HTTP")
        with pytest.raises(AssertionError):
            assert purchase_phrase in str(mut_fb)
        mut_srv = errors.status_to_exception(capi.QF_ERR_AUTH, context="create", detail=server_detail)
        with pytest.raises(AssertionError):
            assert purchase_phrase in str(mut_srv)

    st_src = textwrap.dedent(inspect.getsource(errors.status_to_exception))
    assert 'guidance.error_code == "INVALID_API_KEY"' in st_src
    assert "_INVALID_API_KEY_PURCHASE_PHRASE not in display_msg.lower()" in st_src
    assert "replace(guidance, message=display_msg)" in st_src

    ns_no_replace = dict(errors.status_to_exception.__globals__)
    exec(
        compile(st_src.replace("replace(guidance, message=display_msg)", "guidance", 1), "<mut:no_replace>", "exec"),
        ns_no_replace,
    )
    mut_no_replace = ns_no_replace["status_to_exception"](capi.QF_ERR_AUTH, context="create", detail=server_detail)
    with pytest.raises(AssertionError):
        assert purchase_phrase in diag_cmds._format_cli_auth_error(mut_no_replace)

    ns_no_code_guard = dict(errors.status_to_exception.__globals__)
    exec(
        compile(st_src.replace('guidance.error_code == "INVALID_API_KEY"', "True", 1), "<mut:no_code_guard>", "exec"),
        ns_no_code_guard,
    )
    mut_other = ns_no_code_guard["status_to_exception"](
        capi.QF_ERR_AUTH,
        context="create",
        detail=f"[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED] Trial ended. (pricing: {pricing_url} | account: {account_url})",
    )
    with pytest.raises(AssertionError):
        assert expected_msg not in str(mut_other)

    ns_no_dedup = dict(errors.status_to_exception.__globals__)
    exec(
        compile(
            st_src.replace("and _INVALID_API_KEY_PURCHASE_PHRASE not in display_msg.lower()", "", 1),
            "<mut:no_dedup>",
            "exec",
        ),
        ns_no_dedup,
    )
    mut_dedup = ns_no_dedup["status_to_exception"](capi.QF_ERR_AUTH, context="create", detail=already_detail)
    with pytest.raises(AssertionError):
        assert expected_msg not in str(mut_dedup)


def test_auth_error_url_strict_charset_anchor_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """S02 & M-S1: Strict ASCII URL whitelist (rejects all % bypasses), head anchor, and secret redaction."""
    from quantfunc.native import capi, errors

    for ok_url in (
        "https://www.quantfunc.com/#pricing",
        "https://quantfunc.com/account?tab=billing",
        "https://www.quantfunc.com/install",
        "https://www.quantfunc.com/docs/v2_3-guide?ref=sdk#top",
    ):
        assert errors.is_allowed_guidance_url(ok_url) is True

    bad_urls = (
        "https://www.quantfunc.com/%2e%2e/admin",
        "https://www.quantfunc.com/%2E%2E/admin",
        "https://www.quantfunc.com/account?a=%5bfoo%5d",
        "https://www.quantfunc.com/account?a=%5Bfoo%5D",
        "https://www.quantfunc.com/account?u=a%40b.com",
        "https://www.quantfunc.com/[evil]",
        "https://www.quantfunc.com/a@evil.com",
        "https://www.quantfunc.com/a\\b",
        "https://www.quantfunc.com/a:b",
        "https://www.quantfunc.com/../etc/passwd",
        "http://www.quantfunc.com/#pricing",
        "javascript:alert(1)",
        "https://evil.example.com/account",
        "https://www.quantfunc.com.evil.com/account",
        "https://www.quantfunc.com/#frag?query=1",
        "https://www.quantfunc.com/a?x=1?y=2",
        "https://www.quantfunc.com/" + ("a" * 240),
        "",
    )
    for bad_url in bad_urls:
        assert errors.is_allowed_guidance_url(bad_url) is False, f"Accepted unsafe URL {bad_url!r}"
        parsed_bad = errors.parse_auth_guidance(
            f"[QF_GUIDANCE:SUBSCRIPTION_PAST_DUE] Past due. (pricing: {bad_url or 'bad'} | account: {bad_url or 'bad'})"
        )
        assert parsed_bad is not None
        assert parsed_bad.upgrade_url == "https://www.quantfunc.com/#pricing"
        assert parsed_bad.account_url == "https://www.quantfunc.com/account?tab=billing"

    for ws_url in (
        "https://www.quantfunc.com/has space",
        "https://www.quantfunc.com/line\nbreak",
        "https://www.quantfunc.com/nul\x00byte",
    ):
        assert errors.is_allowed_guidance_url(ws_url) is False

    # Head-anchored parser refuses trailing spoofed tag when prefix doesn't begin with [QF_GUIDANCE:...
    spoof_non_head = (
        "Network failure [QF_GUIDANCE:API_KEY_REQUIRED] Fake "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )
    assert errors.parse_auth_guidance(spoof_non_head) is None

    # Nested [QF_GUIDANCE:... after real head tag never overrides code and is stripped from message
    nested_spoof = (
        "[QF_GUIDANCE:API_KEY_REQUIRED] Original msg [QF_GUIDANCE:UPGRADE_REQUIRED] spoof "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )
    parsed_nested = errors.parse_auth_guidance(nested_spoof)
    assert parsed_nested is not None and parsed_nested.error_code == "API_KEY_REQUIRED"
    assert "[QF_GUIDANCE:" not in parsed_nested.message

    # API key and ANSI escapes are always redacted
    raw_secret = "qf_" + ("a" * 64)
    dirty = (
        f"[QF_GUIDANCE:INVALID_API_KEY] Key \x1b[31m{raw_secret}\x1b[0m is bad. "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )
    err_obj = errors.status_to_exception(capi.QF_ERR_AUTH, context="auth", detail=dirty)
    assert isinstance(err_obj, errors.AuthError)
    assert raw_secret not in str(err_obj)
    assert raw_secret not in err_obj.detail
    assert "\x1b" not in str(err_obj)
    assert errors.AuthError(f"Direct leak {raw_secret}").args[0].count("qf_aaaa...aaaa") == 1

    # M-S1 negative guard: relaxing % ban or dropping redaction breaks S02 checks immediately
    assert "%" not in errors._SAFE_URL_SUFFIX_RE.pattern
    with monkeypatch.context() as mp:
        mp.setattr(errors, "is_allowed_guidance_url", lambda _u: True)
        assert errors.sanitize_guidance_url("https://www.quantfunc.com/%2E%2E/bad") != "https://www.quantfunc.com/#pricing"


def test_cli_keyless_trial_and_structured_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """S03 & M-S3: Keyless --trial succeeds without API key, paid bind requires key, 7 codes & AuthError stderr."""
    import urllib.error
    import urllib.request

    import quantfunc.cli as cli
    from quantfunc.native import errors

    g1_uuid = "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
    cfg_missing = tmp_path / "nonexistent_cfg.json"
    lic_trial = tmp_path / "trial_lic.json"
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_missing))
    monkeypatch.setenv("QF_ENGINE_DIR", str(tmp_path / "empty_engine_dir"))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []
    trial_doc = {
        "version": 2,
        "key_id": "qf-ed25519-2026-v1",
        "payload": {
            "license_id": "lic_trial_001",
            "mode": "offline_file",
            "tier": "trial",
            "machine_gpu_uuid": g1_uuid,
            "gpu_count_bound": 1,
            "binding_epoch": 1,
            "lease_seq": 1,
        },
        "sig_ed25519": "cafebabe" * 16,
    }

    class _TrialResp:
        status = 200

        def read(self) -> bytes:
            return json.dumps(trial_doc).encode("utf-8")

        def __enter__(self) -> _TrialResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 30) -> _TrialResp:
        _ = timeout
        body = json.loads((req.data or b"{}").decode("utf-8"))
        hdrs = {k.lower(): v for k, v in req.header_items()}
        calls.append((req.full_url, body, hdrs))
        return _TrialResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # Paid bind without API key fails closed before any network call
    assert (
        cli.main(
            ["license", "activate", "--license-path", str(lic_trial), "--keyfile", str(cfg_missing), "--machine-gpu-uuid", g1_uuid]
        )
        == 1
    )
    capsys.readouterr()
    assert calls == []

    # Keyless --trial succeeds and atomically writes 0600 license file without Authorization header
    assert (
        cli.main(
            [
                "license",
                "activate",
                "--trial",
                "--license-path",
                str(lic_trial),
                "--keyfile",
                str(cfg_missing),
                "--machine-gpu-uuid",
                g1_uuid,
            ]
        )
        == 0
    )
    out_trial = capsys.readouterr().out
    assert "Activated trial license lic_trial_001" in out_trial
    assert calls[-1][0].endswith("/api/v1/license/trial/activate")
    assert "authorization" not in calls[-1][2]
    assert lic_trial.is_file()
    if os.name == "posix":
        assert (lic_trial.stat().st_mode & 0o777) == 0o600

    # _format_license_http_error reuses errors.is_allowed_guidance_url across all 7 codes + data mirror + unknown + redaction
    assert cli.is_allowed_guidance_url is errors.is_allowed_guidance_url
    raw_secret = "qf_" + ("b" * 64)
    for st_code, err_code, exp_url in (
        (403, "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED", "https://www.quantfunc.com/#pricing"),
        (401, "API_KEY_REQUIRED", "https://www.quantfunc.com/account"),
        (401, "INVALID_API_KEY", "https://www.quantfunc.com/account"),
        (403, "SUBSCRIPTION_REQUIRED", "https://www.quantfunc.com/#pricing"),
        (403, "SUBSCRIPTION_PAST_DUE", "https://www.quantfunc.com/account?tab=billing"),
        (409, "MACHINE_LIMIT_REACHED", "https://www.quantfunc.com/#pricing"),
        (426, "UPGRADE_REQUIRED", "https://www.quantfunc.com/install"),
        (418, "FUTURE_PLAN_CODE", "https://www.quantfunc.com/#pricing"),
    ):
        formatted = cli._format_license_http_error(
            st_code,
            {
                "data": {
                    "error_code": err_code,
                    "user_message": f"Problem for {raw_secret}",
                    "upgrade_url": "https://evil.example/%5Bbad",
                    "tier": "studio",
                    "slots_used": 15,
                    "slots_limit": 15,
                }
            },
        )
        assert "evil.example" not in formatted
        assert raw_secret not in formatted
        assert exp_url in formatted
        if st_code == 409:
            assert "15/15" in formatted

    # Top-level main() catches AuthError from render/serve and writes redacted guidance to stderr returning 1
    auth_detail = (
        f"[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED] Trial ended for {raw_secret}. "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )
    auth_err = errors.status_to_exception(7, context="render", detail=auth_detail)
    assert isinstance(auth_err, errors.AuthError)

    with monkeypatch.context() as mp:
        mp.setattr(cli, "_normalize_cli_model", lambda _m: (_ for _ in ()).throw(auth_err))
        rc = cli.main(["render", "--model", "minimax_h3", "--model-id", "dummy", "--prompt", "hi"])
    err_render = capsys.readouterr().err
    assert rc == 1
    assert "[TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]" in err_render
    assert "https://www.quantfunc.com/#pricing" in err_render
    assert raw_secret not in err_render

    with monkeypatch.context() as mp:
        mp.setattr(cli, "_build_serving_pipeline_from_args", lambda _a: (_ for _ in ()).throw(auth_err))
        rc_serve = cli.main(["serve", "--model", "minimax_h3", "--model-id", "dummy"])
    err_serve = capsys.readouterr().err
    assert rc_serve == 1
    assert "[TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]" in err_serve
    assert raw_secret not in err_serve


def test_sdk_all_non_xfm_auth_sync_vsr_pssr_order_and_multigpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S04 & M-S2: Single-channel qf_auth_configure across VSR/PSSR/VAE/AudioVAE/H3VAE/Upscaler/CLIP/OpenH3Regen/MultiGPU."""
    import torch
    from conftest import FakeQFLib, _deref, _FakeSym
    from test_minimax_h3_vae import _build_synthetic_vae_checkpoint

    from quantfunc.core.config import (
        AuthConfig,
        enforce_multigpu_entitlement,
        sync_native_auth_config,
    )
    from quantfunc.models import clip as mclip
    from quantfunc.models import minimax_h3_vae as mh3_vae
    from quantfunc.models import vae as mvae
    from quantfunc.models import vsr as mvsr
    from quantfunc.native import capi, errors, loader
    from quantfunc.pipelines import h3_upscaler as h3_up
    from quantfunc.pipelines import openh3_regenerate as ohr
    from quantfunc.pipelines import pssr as ppssr
    from quantfunc.pipelines import vsr as pvsr

    def _write_st(path: Path, tensors: dict[str, tuple[str, list[int]]], extra_bytes: dict[str, bytes] | None = None) -> Path:
        extra_bytes = extra_bytes or {}
        hdr: dict[str, Any] = {}
        blob = bytearray()
        for k, (dt, sh) in tensors.items():
            if k in extra_bytes:
                raw = extra_bytes[k]
            else:
                n = 1
                for d in sh:
                    n *= d
                isz = 4 if dt == "F32" else (2 if dt in ("F16", "BF16") else 1)
                raw = b"\x00" * (n * isz)
            s = len(blob)
            blob.extend(raw)
            hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [s, len(blob)]}
        raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(len(raw_hdr).to_bytes(8, "little") + raw_hdr + bytes(blob))
        return path

    cfg_key = "qf_" + ("d" * 64)
    explicit_key = "qf_" + ("e" * 64)
    cfg_dir = tmp_path / "cfg_home"
    cfg_cache = tmp_path / "cfg_cache"
    explicit_cache = tmp_path / "explicit_cache"
    cfg_file = cfg_dir / "config.json"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps({"api_key": cfg_key, "server_url": "https://service.quantfunc.com", "cache_dir": str(cfg_cache)}),
        encoding="utf-8",
    )
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_file))

    class _AuthOrderMockLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(engine_version=(0, 0, 28))
            self.call_order: list[str] = []
            self.fail_auth_symbol: str | None = None
            self.vae_create_cfgs: list[dict[str, Any]] = []
            self.audio_vae_create_cfgs: list[dict[str, Any]] = []
            self.tile_plan_records: list[dict[str, Any]] = []
            self.auth_detail_bytes = (
                b"[QF_GUIDANCE:SUBSCRIPTION_REQUIRED] Active plan required. "
                b"(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
            )
            self._next_vae_id = 0x5100
            self._next_aud_id = 0x6100
            self._next_up_id = 0x7100
            self._next_clip_id = 0x8100

            # Wrap core auth + xfm_create
            orig_auth = self._qf_auth_configure
            orig_xfm = self._qf_xfm_create

            def _wrap_auth(p: Any) -> int:
                self.call_order.append("qf_auth_configure")
                return orig_auth(p)

            def _wrap_xfm(p: Any, o: Any) -> int:
                self.call_order.append("qf_xfm_create")
                if self.fail_auth_symbol == "qf_xfm_create":
                    self._last_error = self.auth_detail_bytes
                    return capi.QF_ERR_AUTH
                return orig_xfm(p, o)

            self.qf_auth_configure = _FakeSym(_wrap_auth)
            self.qf_xfm_create = _FakeSym(_wrap_xfm)

            # VAE 11 symbols
            self.qf_default_vae_create_params = _FakeSym(
                lambda: capi.QFVaeCreateParams(struct_size=ctypes.sizeof(capi.QFVaeCreateParams))
            )
            self.qf_vae_estimate_vram = _FakeSym(self._mock_vae_est)
            self.qf_vae_create = _FakeSym(self._mock_vae_create)
            self.qf_vae_destroy = _FakeSym(lambda _v: capi.QF_OK)
            self.qf_default_vae_decode_params = _FakeSym(
                lambda: capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams))
            )
            self.qf_default_vae_decode_batch_params = _FakeSym(
                lambda: capi.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams))
            )
            self.qf_vae_query_output_shape = _FakeSym(self._mock_vae_query_out)
            self.qf_vae_decode = _FakeSym(self._mock_vae_decode)
            self.qf_vae_decode_batch = _FakeSym(lambda _v, _p: capi.QF_OK)
            self.qf_vae_unload_vram = _FakeSym(lambda _v, _t, _f: capi.QF_OK)
            self.qf_vae_resident_vram_bytes = _FakeSym(lambda _v, o: (setattr(_deref(o), "value", 0), capi.QF_OK)[1])

            # Audio VAE base + EX symbols
            self.qf_default_audio_vae_create_params = _FakeSym(
                lambda: capi.QFAudioVaeCreateParams(struct_size=ctypes.sizeof(capi.QFAudioVaeCreateParams))
            )
            self.qf_default_audio_vae_encode_params = _FakeSym(
                lambda: capi.QFAudioVaeEncodeParams(struct_size=ctypes.sizeof(capi.QFAudioVaeEncodeParams))
            )
            self.qf_default_audio_vae_decode_params = _FakeSym(
                lambda: capi.QFAudioVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFAudioVaeDecodeParams))
            )
            self.qf_audio_vae_estimate_vram = _FakeSym(lambda _p, _e: capi.QF_OK)
            self.qf_audio_vae_create = _FakeSym(self._mock_audio_vae_create)
            self.qf_audio_vae_destroy = _FakeSym(lambda _h: capi.QF_OK)
            self.qf_audio_vae_encode = _FakeSym(lambda _h, _p: capi.QF_OK)
            self.qf_audio_vae_decode = _FakeSym(lambda _h, _p: capi.QF_OK)
            self.qf_audio_vae_unload_vram = _FakeSym(lambda _h, _t, _f: capi.QF_OK)
            self.qf_audio_vae_resident_vram_bytes = _FakeSym(lambda _h, _o: capi.QF_OK)
            self.qf_default_audio_vae_decode_ex_params = _FakeSym(
                lambda: capi.QFAudioVaeDecodeExParams(struct_size=ctypes.sizeof(capi.QFAudioVaeDecodeExParams))
            )
            self.qf_default_audio_vae_encode_ex_params = _FakeSym(
                lambda: capi.QFAudioVaeEncodeExParams(struct_size=ctypes.sizeof(capi.QFAudioVaeEncodeExParams))
            )
            self.qf_audio_vae_query_info = _FakeSym(self._mock_aud_info)
            self.qf_audio_vae_query_output_shape = _FakeSym(lambda *_a: capi.QF_OK)
            self.qf_audio_vae_decode_ex = _FakeSym(lambda _h, _p: capi.QF_OK)
            self.qf_audio_vae_encode_ex = _FakeSym(lambda _h, _p: capi.QF_OK)

            # Upscaler + OpenH3 Regen + VSR + PSSR symbols
            self.qf_default_upscaler_create_params = _FakeSym(
                lambda: capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(capi.QFUpscalerCreateParams))
            )
            self.qf_default_upscaler_run_params = _FakeSym(
                lambda: capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(capi.QFUpscalerRunParams))
            )
            self.qf_upscaler_estimate_vram = _FakeSym(lambda _p, _e: capi.QF_OK)
            self.qf_upscaler_create = _FakeSym(self._mock_upscaler_create)
            self.qf_upscaler_destroy = _FakeSym(lambda _u: capi.QF_OK)
            self.qf_upscaler_run = _FakeSym(self._mock_upscaler_run)
            self.qf_upscaler_unload_vram = _FakeSym(lambda _u, _t, _f: capi.QF_OK)
            self.qf_upscaler_resident_vram_bytes = _FakeSym(lambda _u, _o: capi.QF_OK)
            self.qf_xfm_set_step_roi = _FakeSym(lambda _x, _r: capi.QF_OK)
            self.qf_xfm_set_sharp_branches = _FakeSym(lambda *_a: capi.QF_OK)
            self.qf_default_enhance_vsr_postprocess_params = _FakeSym(
                lambda: capi.QFEnhanceVsrPostprocessParams(struct_size=ctypes.sizeof(capi.QFEnhanceVsrPostprocessParams))
            )
            self.qf_enhance_vsr_postprocess = _FakeSym(self._mock_postprocess)
            self.qf_default_step_vsr_params = _FakeSym(
                lambda: capi.QFStepVsrParams(struct_size=ctypes.sizeof(capi.QFStepVsrParams))
            )
            self.qf_xfm_step_vsr = _FakeSym(lambda _s, _p: capi.QF_OK)
            self.qf_default_vae_decode_cond_params = _FakeSym(
                lambda: capi.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeCondParams))
            )
            self.qf_vae_decode_cond = _FakeSym(lambda _v, _p: capi.QF_OK)
            self.qf_default_vsr_color_fix_params = _FakeSym(
                lambda: capi.QFVsrColorFixParams(struct_size=ctypes.sizeof(capi.QFVsrColorFixParams))
            )
            self.qf_vsr_color_fix = _FakeSym(lambda _p: capi.QF_OK)
            self.qf_default_upscale_tile_plan_params = _FakeSym(
                lambda: capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(capi.QFUpscaleTilePlanParams))
            )
            self.qf_upscale_plan_tiles = _FakeSym(self._mock_plan_tiles)

            # CLIP 9 symbols
            self.qf_clip_probe = _FakeSym(self._mock_clip_probe)
            self.qf_clip_create = _FakeSym(self._mock_clip_create)
            self.qf_clip_destroy = _FakeSym(lambda _c: None)
            self.qf_clip_get_info = _FakeSym(self._mock_clip_info)
            self.qf_clip_encode = _FakeSym(lambda _c, _p: capi.QF_OK)
            self.qf_clip_set_runtime_options = _FakeSym(lambda *_a: capi.QF_OK)
            self.qf_clip_unload_vram = _FakeSym(lambda _c, _o: capi.QF_OK)
            self.qf_clip_resident_vram_bytes = _FakeSym(lambda _c, _o: capi.QF_OK)
            self.qf_clip_get_stats = _FakeSym(lambda *_a: capi.QF_OK)

        def _mock_vae_est(self, _p: Any, out_ptr: Any) -> int:
            self.call_order.append("qf_vae_estimate_vram")
            est = _deref(out_ptr)
            est.resident_weight_bytes = 64 << 20
            est.working_set_floor_bytes = 128 << 20
            return capi.QF_OK

        def _mock_vae_create(self, p_ptr: Any, out_ptr: Any) -> int:
            self.call_order.append("qf_vae_create")
            if self.fail_auth_symbol == "qf_vae_create":
                self._last_error = self.auth_detail_bytes
                return capi.QF_ERR_AUTH
            p = _deref(p_ptr)
            if p.config_json:
                self.vae_create_cfgs.append(json.loads(p.config_json.decode("utf-8")))
            self._next_vae_id += 1
            _deref(out_ptr).value = self._next_vae_id
            return capi.QF_OK

        def _mock_vae_query_out(self, _v: Any, p_ptr: Any, out_dims: Any, out_bytes: Any) -> int:
            p = _deref(p_ptr)
            b, _c, t, h, w = (int(p.dims[i]) for i in range(5))
            od = [b, 3, 1 if t <= 1 else (t - 1) * 4 + 1, max(1, h * 8), max(1, w * 8)]
            for i, v in enumerate(od):
                out_dims[i] = v
            _deref(out_bytes).value = od[0] * od[1] * od[2] * od[3] * od[4] * 4
            return capi.QF_OK

        def _mock_vae_decode(self, _v: Any, p_ptr: Any) -> int:
            p = _deref(p_ptr)
            if p.pixels_out and p.pixels_out_capacity:
                ctypes.memset(int(p.pixels_out), 0, int(p.pixels_out_capacity))
            return capi.QF_OK

        def _qf_vae_encode(self, vae: Any, params_ptr: Any) -> int:
            st = super()._qf_vae_encode(vae, params_ptr)
            if st != capi.QF_OK:
                return st
            p = _deref(params_ptr)
            if p.latent_out and p.latent_out_capacity:
                ctypes.memset(int(p.latent_out), 0, int(p.latent_out_capacity))
            return capi.QF_OK

        def _mock_aud_info(self, _h: Any, info_ptr: Any) -> int:
            inf = _deref(info_ptr)
            inf.input_sample_rate = 16000
            inf.output_sample_rate = 24000
            inf.latent_channels = 8
            inf.latent_freq_bins = 16
            inf.mel_hop_length = 160
            inf.latent_downsample_factor = 4
            return capi.QF_OK

        def _mock_audio_vae_create(self, p_ptr: Any, out_ptr: Any) -> int:
            self.call_order.append("qf_audio_vae_create")
            p = _deref(p_ptr)
            if p.config_json:
                self.audio_vae_create_cfgs.append(json.loads(p.config_json.decode("utf-8")))
            self._next_aud_id += 1
            _deref(out_ptr).value = self._next_aud_id
            return capi.QF_OK

        def _mock_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            self.call_order.append("qf_upscaler_create")
            if self.fail_auth_symbol == "qf_upscaler_create":
                self._last_error = self.auth_detail_bytes
                return capi.QF_ERR_AUTH
            self._next_up_id += 1
            _deref(out_ptr).value = self._next_up_id
            return capi.QF_OK

        def _mock_upscaler_run(self, _u: Any, rp_ptr: Any) -> int:
            rp = _deref(rp_ptr)
            if rp.latent_out and rp.latent_out_capacity:
                ctypes.memset(int(rp.latent_out), 0, int(rp.latent_out_capacity))
            return capi.QF_OK

        def _mock_postprocess(self, p_ptr: Any) -> int:
            p = _deref(p_ptr)
            if p.dst and p.dst_capacity:
                ctypes.memset(int(p.dst), 0, int(p.dst_capacity))
            return capi.QF_OK

        def _mock_plan_tiles(self, p_ptr: Any) -> int:
            self.call_order.append("qf_upscale_plan_tiles")
            p = _deref(p_ptr)
            self.tile_plan_records.append(
                {"world_size": int(p.world_size), "flags": int(p.flags), "rank": int(p.rank)}
            )
            if self.fail_auth_symbol == "qf_upscale_plan_tiles":
                self._last_error = self.auth_detail_bytes
                return capi.QF_ERR_AUTH
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = int(p.target_full_height or p.full_height or 64)
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = int(p.target_full_width or p.full_width or 64)
            return capi.QF_OK

        def _mock_clip_info(self, _p: Any, info_ptr: Any) -> int:
            inf = _deref(info_ptr)
            inf.arch = 7
            inf.weight_fmt = 2
            inf.hidden_size = 128
            inf.num_layers = 12
            inf.act_dtype = capi.QF_DTYPE_BF16
            inf.num_q_heads = 8
            inf.num_kv_heads = 4
            inf.head_dim = 64
            inf.vocab_size = 32000
            inf.supports_current_sm = 1
            return capi.QF_OK

        def _mock_clip_probe(self, _w: Any, _c: Any, info_ptr: Any) -> int:
            self.call_order.append("qf_clip_probe")
            return self._mock_clip_info(None, info_ptr)

        def _mock_clip_create(self, _w: Any, _c: Any, out_ptr: Any) -> int:
            self.call_order.append("qf_clip_create")
            self._next_clip_id += 1
            _deref(out_ptr).value = self._next_clip_id
            return capi.QF_OK

    spy_lib = _AuthOrderMockLib()

    # 1. CDLL vs non-CDLL mock guard + negative device_id rejected + explicit AuthConfig never clobbered
    assert qf_handle.configure_native_auth(SimpleNamespace()) is False
    with pytest.raises(ValueError, match="device_id"):
        qf_handle.configure_native_auth(spy_lib, device_id=-1)
    with pytest.raises(ValueError, match="device_id"):
        sync_native_auth_config(spy_lib, device_id=-1)
    try:
        import ctypes.util

        libc_name = ctypes.util.find_library("c")
        real_cdll = ctypes.CDLL(libc_name) if libc_name else ctypes.CDLL(None)
    except OSError:
        real_cdll = None
    if real_cdll is not None:
        with pytest.raises(errors.UnsupportedError, match="qf_auth_configure"):
            qf_handle.configure_native_auth(real_cdll)

    explicit_auth = AuthConfig(
        api_key=explicit_key,
        server_url="https://service.quantfunc.com",
        cache_dir=str(explicit_cache),
        source="explicit",
    )
    resolved_default = sync_native_auth_config(spy_lib, None)
    assert resolved_default.api_key == cfg_key
    assert spy_lib.auth_configs[-1]["api_key"] == cfg_key
    assert spy_lib.auth_configs[-1]["device_id"] == 0
    resolved_explicit = sync_native_auth_config(spy_lib, explicit_auth)
    assert resolved_explicit.api_key == explicit_key
    assert spy_lib.auth_configs[-1]["api_key"] == explicit_key
    assert spy_lib.auth_configs[-1]["cache_dir"] == str(explicit_cache)

    # 2. VSR all 3 pipelines (SeedVR2/RelayVSR/FlashVSR) explicit api_key+cache_dir < qf_xfm_create < qf_vae_create
    dit_s = _write_st(tmp_path / "seedvr2_ema_3b.safetensors", {})
    vae_s = _write_st(tmp_path / "seedvr2_ema_vae.safetensors", {})
    dit_r = _write_st(tmp_path / "relayvsr_x4.safetensors", {})
    vae_r = _write_st(tmp_path / "relayvsr_flash_vae.safetensors", {})
    dit_f = _write_st(tmp_path / "flashvsr_1_3b.safetensors", {})
    tcd_f = _write_st(tmp_path / "TCDecoder.safetensors", {})

    with monkeypatch.context() as mp:
        mp.setattr(loader, "load_lib", lambda **_kw: spy_lib)
        for cls_vsr, d_p, v_p in (
            (pvsr.QuantFuncSeedVR2Pipeline, dit_s, vae_s),
            (pvsr.QuantFuncRelayVSRPipeline, dit_r, vae_r),
            (pvsr.QuantFuncFlashVSRPipeline, dit_f, tcd_f),
        ):
            spy_lib.call_order.clear()
            spy_lib.auth_configs.clear()
            with cls_vsr.from_pretrained(
                d_p,
                v_p,
                api_key=explicit_key,
                cache_dir=str(explicit_cache),
                sm_probe=lambda _i: 89,
            ):
                pass
            auth_idx = spy_lib.call_order.index("qf_auth_configure")
            xfm_idx = spy_lib.call_order.index("qf_xfm_create")
            vae_idx = spy_lib.call_order.index("qf_vae_create")
            assert auth_idx < xfm_idx < vae_idx
            assert spy_lib.auth_configs[0]["api_key"] == explicit_key
            assert spy_lib.auth_configs[0]["cache_dir"] == os.path.abspath(str(explicit_cache))

    # M-S2 negative: models/vsr.plan_vsr_tiles QF_ERR_AUTH raises structured AuthError
    spy_lib.fail_auth_symbol = "qf_upscale_plan_tiles"
    try:
        with pytest.raises(errors.AuthError) as vsr_tile_exc:
            mvsr.plan_vsr_tiles(64, 64, scale_factor=4, lib=spy_lib)
        assert vsr_tile_exc.value.error_code == "SUBSCRIPTION_REQUIRED"
    finally:
        spy_lib.fail_auth_symbol = None

    # 3. PSSR: auth=None preserves QF_CONFIG_PATH; auth=explicit_auth precedes qf_xfm_create, qf_upscale_plan_tiles, qf_vae_create
    pssr_base = _write_st(tmp_path / "pssr_base_30l.safetensors", {"patch_embedding.weight": ("BF16", [1536, 32, 1, 2, 2])})
    pssr_ctx = _write_st(tmp_path / "empty_prompt_context.safetensors", {"context": ("F32", [1, 4, 4096])})
    pssr_vae = _write_st(tmp_path / "wan21_vae.safetensors", {"decoder.conv1.weight": ("BF16", [16, 16, 3, 3, 3])})

    spy_lib.call_order.clear()
    spy_lib.auth_configs.clear()
    pssr_default = ppssr.load_pssr_pipeline(
        pssr_base, vae_path=pssr_vae, empty_context_path=pssr_ctx, _lib=spy_lib, _sm_probe=lambda _i: 89
    )
    try:
        assert spy_lib.auth_configs[-1]["api_key"] == cfg_key
        assert spy_lib.call_order.index("qf_auth_configure") < spy_lib.call_order.index("qf_xfm_create")
    finally:
        pssr_default.close()

    spy_lib.call_order.clear()
    spy_lib.auth_configs.clear()
    pssr_exp = ppssr.load_pssr_pipeline(
        pssr_base,
        vae_path=pssr_vae,
        empty_context_path=pssr_ctx,
        auth=explicit_auth,
        _lib=spy_lib,
        _sm_probe=lambda _i: 89,
    )
    try:
        assert spy_lib.auth_configs[-1]["api_key"] == explicit_key
        assert spy_lib.call_order.index("qf_auth_configure") < spy_lib.call_order.index("qf_xfm_create")

        spy_lib.call_order.clear()
        spy_lib.auth_configs.clear()
        _ = pssr_exp(torch.rand((5, 64, 96, 3), dtype=torch.float32), mode="fast", scale=1.5)
        assert len(spy_lib.auth_configs) >= 2
        assert all(rec["api_key"] == explicit_key for rec in spy_lib.auth_configs)
        plan_idx = spy_lib.call_order.index("qf_upscale_plan_tiles")
        vae_idx_p = spy_lib.call_order.index("qf_vae_create")
        assert max(i for i, op in enumerate(spy_lib.call_order[:plan_idx]) if op == "qf_auth_configure") < plan_idx
        assert max(i for i, op in enumerate(spy_lib.call_order[:vae_idx_p]) if op == "qf_auth_configure") < vae_idx_p

        spy_lib.fail_auth_symbol = "qf_upscale_plan_tiles"
        try:
            with pytest.raises(errors.AuthError) as pssr_auth_exc:
                pssr_exp(torch.rand((5, 64, 96, 3), dtype=torch.float32), mode="fast", scale=1.5)
            assert pssr_auth_exc.value.error_code == "SUBSCRIPTION_REQUIRED"
        finally:
            spy_lib.fail_auth_symbol = None
    finally:
        pssr_exp.close()

    # 4. QuantFuncVAE eager & lazy ensure(), QuantFuncAudioVAE, QuantFuncMiniMaxH3VideoVAE (create + estimate_vram)
    flux1_ckpt = _write_st(
        tmp_path / "flux1_vae.safetensors",
        {
            "decoder.conv_in.weight": ("F32", [8, 16, 3, 3]),
            "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
            "decoder.up.0.block.0.conv1.weight": ("F32", [4, 4, 3, 3]),
            "decoder.up.1.upsample.conv.weight": ("F32", [4, 8, 3, 3]),
            "decoder.up.2.upsample.conv.weight": ("F32", [8, 8, 3, 3]),
            "decoder.up.3.upsample.conv.weight": ("F32", [8, 8, 3, 3]),
            "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
        },
    )
    with monkeypatch.context() as mp:
        mp.setattr(mvae, "_acquire_native_lib_for_vae", lambda *_a, **_kw: spy_lib)
        spy_lib.call_order.clear()
        spy_lib.auth_configs.clear()
        v_eager = mvae.QuantFuncVAE.from_pretrained(flux1_ckpt, device="cuda:0", lazy=False)
        assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_create"]
        assert spy_lib.auth_configs[-1]["api_key"] == cfg_key
        v_eager.close()

        spy_lib.call_order.clear()
        spy_lib.auth_configs.clear()
        v_lazy = mvae.QuantFuncVAE.from_pretrained(flux1_ckpt, device="cuda:0", lazy=True)
        assert spy_lib.call_order == []
        v_lazy.ensure()
        assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_create"]
        assert spy_lib.auth_configs[-1]["api_key"] == cfg_key
        v_lazy.close()

        # CR #2 DEFECT-5: load_vae() forwards explicit api_key, server_url, license_path to QuantFuncVAE (lazy & eager),
        # including estimate_vram() and .to("cuda:1") migration across both LazyNativeVaeHandle and direct NativeVaeHandle.
        exp_key = "qf_" + ("9876543210fedcba" * 4)
        exp_url = "https://custom.quantfunc.test"
        exp_lic = str(tmp_path / "custom_vae.lic")
        for is_lazy in (False, True):
            spy_lib.call_order.clear()
            spy_lib.auth_configs.clear()
            spy_lib.vae_create_cfgs.clear()
            v_fwd = mvae.load_vae(
                flux1_ckpt,
                device="cuda:0",
                lazy=is_lazy,
                api_key=exp_key,
                server_url=exp_url,
                license_path=exp_lic,
            )
            try:
                if is_lazy:
                    assert spy_lib.call_order == []
                    v_fwd.ensure()
                assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_create"]
                assert spy_lib.auth_configs[-1]["api_key"] == exp_key
                assert spy_lib.auth_configs[-1]["server_url"] == exp_url
                assert spy_lib.vae_create_cfgs[-1]["license_path"] == exp_lic

                # estimate_vram() forwards explicit _auth_config before qf_vae_estimate_vram
                spy_lib.call_order.clear()
                spy_lib.auth_configs.clear()
                _ = v_fwd.estimate_vram()
                assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_estimate_vram"]
                assert spy_lib.auth_configs[-1]["api_key"] == exp_key
                assert spy_lib.auth_configs[-1]["server_url"] == exp_url

                # .to("cuda:1") on materialized LazyNativeFastVaeHandle forwards explicit _auth_config
                spy_lib.call_order.clear()
                spy_lib.auth_configs.clear()
                spy_lib.vae_create_cfgs.clear()
                v_fwd.to("cuda:1")
                assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_create"]
                assert spy_lib.auth_configs[-1]["api_key"] == exp_key
                assert spy_lib.auth_configs[-1]["server_url"] == exp_url
                assert spy_lib.vae_create_cfgs[-1]["license_path"] == exp_lic
            finally:
                v_fwd.close()

        # Direct (non-lazy) NativeFastVaeHandle path in QuantFuncVAE.estimate_vram() and .to("cuda:1")
        direct_auth = AuthConfig(api_key=exp_key, server_url=exp_url)
        direct_nh = mvae.NativeFastVaeHandle.create(
            spy_lib,
            weights_path=flux1_ckpt,
            device_id=0,
            config_dict={"license_path": exp_lic},
        )
        v_direct = mvae.QuantFuncVAE(
            v_lazy.info,
            native_handle=direct_nh,
            compute_dtype=torch.bfloat16,
            device=torch.device("cuda", 0),
            auth_config=direct_auth,
        )
        try:
            spy_lib.call_order.clear()
            spy_lib.auth_configs.clear()
            _ = v_direct.estimate_vram()
            assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_estimate_vram"]
            assert spy_lib.auth_configs[-1]["api_key"] == exp_key
            assert spy_lib.auth_configs[-1]["server_url"] == exp_url

            spy_lib.call_order.clear()
            spy_lib.auth_configs.clear()
            spy_lib.vae_create_cfgs.clear()
            v_direct.to("cuda:1")
            assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_create"]
            assert spy_lib.auth_configs[-1]["api_key"] == exp_key
            assert spy_lib.auth_configs[-1]["server_url"] == exp_url
            assert spy_lib.vae_create_cfgs[-1]["license_path"] == exp_lic
        finally:
            v_direct.close()

        # Negative: invalid license_path (blank, NUL, bytes, non-pathlike) rejected fail-closed on QuantFuncVAE
        for bad_lic in ("", "   ", "bad\x00.lic", b"bytes.lic"):
            with pytest.raises(ValueError, match="license_path"):
                mvae.load_vae(flux1_ckpt, device="cuda:0", license_path=bad_lic)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            mvae.load_vae(flux1_ckpt, device="cuda:0", license_path=123)  # type: ignore[arg-type]

    ltx_aud_ckpt = _write_st(
        tmp_path / "ltx_aud.safetensors",
        {
            "audio_vae.decoder.conv_in.conv.weight": ("F32", [512, 8, 3, 3]),
            "audio_vae.encoder.conv_in.conv.weight": ("F32", [512, 2, 3, 3]),
            "vocoder.vocoder.resblocks.0.convs1.0.weight": ("F32", [16, 16, 3]),
        },
    )
    spy_lib.call_order.clear()
    spy_lib.auth_configs.clear()
    v_aud = mvae.QuantFuncAudioVAE.from_pretrained(ltx_aud_ckpt, device="cuda:0", lib=spy_lib)
    assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_audio_vae_create"]
    assert spy_lib.auth_configs[-1]["api_key"] == cfg_key
    v_aud.close()

    # CR #2 DEFECT-5: load_vae() forwards explicit api_key, server_url, license_path to QuantFuncAudioVAE
    exp_aud_key = "qf_" + ("abcdef0123456789" * 4)
    exp_aud_url = "https://audio-auth.quantfunc.test"
    exp_aud_lic = str(tmp_path / "custom_audio.lic")
    spy_lib.call_order.clear()
    spy_lib.auth_configs.clear()
    spy_lib.audio_vae_create_cfgs.clear()
    v_aud_fwd = mvae.load_vae(
        ltx_aud_ckpt,
        device="cuda:0",
        api_key=exp_aud_key,
        server_url=exp_aud_url,
        license_path=exp_aud_lic,
        lib=spy_lib,
    )
    try:
        assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_audio_vae_create"]
        assert spy_lib.auth_configs[-1]["api_key"] == exp_aud_key
        assert spy_lib.auth_configs[-1]["server_url"] == exp_aud_url
        assert spy_lib.audio_vae_create_cfgs[-1]["license_path"] == exp_aud_lic
    finally:
        v_aud_fwd.close()

    # Negative: invalid license_path (blank, NUL, bytes, non-pathlike) rejected fail-closed on QuantFuncAudioVAE
    for bad_lic in ("", "   ", "bad\x00.lic", b"bytes.lic"):
        with pytest.raises(ValueError, match="license_path"):
            mvae.load_vae(ltx_aud_ckpt, device="cuda:0", license_path=bad_lic, lib=spy_lib)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        mvae.load_vae(ltx_aud_ckpt, device="cuda:0", license_path=123, lib=spy_lib)  # type: ignore[arg-type]

    h3_vae_ckpt, _ = _build_synthetic_vae_checkpoint(tmp_path / "h3_vae.safetensors", num_layers=1, quant="dense", seed=42)
    with monkeypatch.context() as mp:
        mp.setattr(mh3_vae, "_acquire_native_lib_for_vae", lambda *_a, **_kw: spy_lib)
        spy_lib.call_order.clear()
        spy_lib.auth_configs.clear()
        v_h3 = mh3_vae.QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            h3_vae_ckpt, backend="native", device="cuda:0", lazy=False
        )
        assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_create"]
        assert spy_lib.auth_configs[-1]["api_key"] == cfg_key
        spy_lib.call_order.clear()
        _ = v_h3._native_handle.estimate_vram()
        assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_vae_estimate_vram"]
        v_h3._native_handle.destroy()

    # 5. MiniMaxH3NeuralLatentUpscaler (normal + QF_ERR_AUTH never silently falls back to Python)
    up_ckpt = _write_st(tmp_path / "h3_upscaler.safetensors", {"conv_in.weight": ("F32", [1, 1])})
    orig_to = torch.Tensor.to
    orig_empty = torch.empty

    def _cpu_to(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        na = [torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a for a in args]
        nk = {k: (torch.device("cpu") if k == "device" and isinstance(v, torch.device) and v.type == "cuda" else v) for k, v in kwargs.items()}
        return orig_to(self_t, *na, **nk)

    def _cpu_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if isinstance(kwargs.get("device"), torch.device) and kwargs["device"].type == "cuda":
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return orig_empty(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.Tensor, "to", _cpu_to)
        mp.setattr(torch, "empty", _cpu_empty)

        upscaler = h3_up.MiniMaxH3NeuralLatentUpscaler(up_ckpt, backend="auto", device="cuda:0", _lib=spy_lib)
        spy_lib.call_order.clear()
        spy_lib.auth_configs.clear()
        _ = upscaler(h3_up.LatentBundle(video_or_image=torch.randn(1, 24, 1, 4, 4)), target_height=128, target_width=128)
        assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_upscaler_create"]
        assert spy_lib.auth_configs[-1]["api_key"] == cfg_key

        h3_up.clear_h3_upscaler_cache()
        spy_lib.fail_auth_symbol = "qf_upscaler_create"
        try:
            with pytest.raises(errors.AuthError) as up_exc:
                upscaler(h3_up.LatentBundle(video_or_image=torch.randn(1, 24, 1, 4, 4)), target_height=128, target_width=128)
            assert up_exc.value.error_code == "SUBSCRIPTION_REQUIRED"
        finally:
            spy_lib.fail_auth_symbol = None
            h3_up.clear_h3_upscaler_cache()

    # 6. FastClipEncoder (probe + create) & OpenH3RegeneratePipeline (retains explicit auth before qf_upscaler_create)
    spy_lib.call_order.clear()
    spy_lib.auth_configs.clear()
    _ = mclip.FastClipEncoder.probe("gemma3.safetensors", arch="gemma3", lib=spy_lib)
    assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_clip_probe"]
    assert spy_lib.auth_configs[-1]["api_key"] == cfg_key

    spy_lib.call_order.clear()
    spy_lib.auth_configs.clear()
    with mclip.load_fast_clip("gemma3.safetensors", arch="gemma3", lib=spy_lib):
        pass
    assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_clip_create"]
    assert spy_lib.auth_configs[-1]["api_key"] == cfg_key

    sil_ckpt = _write_st(tmp_path / "silence_audio_124f.safetensors", {"audio_latent": ("F32", [1, 124, 64])})

    class _RegenXfm:
        xfm = ctypes.c_void_p(0x5555)

        def _text_dim(self) -> int:
            return 64

        def __call__(self, x: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor]:
            return (torch.zeros_like(x),)

    class _RegenVae:
        def denormalize_latents(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = return_dict
            return (torch.zeros((int(z.shape[0]), 3, int(z.shape[2]), 2176, 3840), dtype=torch.float32),)

        def denormalize_pixels(self, s: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            return s.clamp(0.0, 1.0) if clamp else s

    spy_lib.call_order.clear()
    spy_lib.auth_configs.clear()
    regen_pipe = ohr.load_openh3_regenerate_pipeline(
        transformer=_RegenXfm(),
        vae=_RegenVae(),
        variant="regenerate_2k",
        silence_audio_path=sil_ckpt,
        upscale_model_path=up_ckpt,
        auth=explicit_auth,
        _lib=spy_lib,
    )
    _ = regen_pipe(torch.ones((1, 24, 2, 16, 16), dtype=torch.float32), target_resolution="1080p", refine_steps=3, seed=42)
    assert spy_lib.call_order.index("qf_auth_configure") < spy_lib.call_order.index("qf_upscaler_create")
    assert spy_lib.auth_configs[-1]["api_key"] == explicit_key

    # 7. enforce_multigpu_entitlement & probe_multigpu_entitlement (world_size=1 skips, world_size>1 enforces)
    spy_lib.call_order.clear()
    spy_lib.tile_plan_records.clear()
    enforce_multigpu_entitlement(spy_lib, 1)
    assert spy_lib.call_order == []
    assert spy_lib.tile_plan_records == []

    enforce_multigpu_entitlement(spy_lib, 2, auth_cfg=explicit_auth)
    assert spy_lib.call_order[:2] == ["qf_auth_configure", "qf_upscale_plan_tiles"]
    assert spy_lib.auth_configs[-1]["api_key"] == explicit_key
    assert spy_lib.tile_plan_records[-1]["world_size"] == 2
    assert (spy_lib.tile_plan_records[-1]["flags"] & capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD) != 0

    spy_lib.fail_auth_symbol = "qf_upscale_plan_tiles"
    try:
        with pytest.raises(errors.AuthError) as mgpu_exc:
            enforce_multigpu_entitlement(spy_lib, 2)
        assert mgpu_exc.value.error_code == "SUBSCRIPTION_REQUIRED"
    finally:
        spy_lib.fail_auth_symbol = None


def test_device_id_default_visibility_loader_and_privacy_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """100% branch/path/negative/mutation coverage for anonymous Device ID visibility across loader & CLI."""
    import logging
    import re

    import quantfunc
    import quantfunc.cli as cli
    from quantfunc.native import errors, loader

    monkeypatch.setenv("QF_ENGINE_DIR", str(tmp_path / "empty_engine_dir"))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)

    g1_uuid = "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
    g1_sha = "3a0e12957e34ecb3344a2f1e391e5be14214d82cb5494f1b90b646eecc5777c5"
    g2_uuid = "9a6c01e9-a43f-5a24-b81c-f83e09777484"

    # 1. SSOT check: cli reuses L0 loader helpers directly (no duplicated implementation)
    assert cli.compute_machine_gpu_uuid is loader.compute_machine_gpu_uuid
    assert cli.sanitize_device_id is loader.sanitize_device_id
    assert quantfunc.get_device_id is loader.get_device_id

    # 2. Direct unmocked `cli._probe_machine_gpu_uuid()` production paths:
    #    (a) native_abi17 auto-load uses keyword so_path= (catches positional device_id=so_path bug)
    load_calls: list[dict[str, Any]] = []

    class _GoodNativeLib:
        def qf_query_hardware_ids(self, _dev: int, out_p: Any) -> int:
            out_p._obj.machine_gpu_uuid = g2_uuid.upper().encode("ascii")
            out_p._obj.machine_fingerprint_sha256 = b"aa" * 32
            out_p._obj.physical_gpu_count = 1
            out_p._obj.visible_gpu_count = 1
            out_p._obj.used_nvml = 1
            return 0

    with monkeypatch.context() as mp:
        mp.setattr(loader, "_LIB", None)
        mp.setattr(loader, "resolve_so_path", lambda: "/tmp/fake_libquantfunc.so")

        def _spy_load_lib(*args: Any, **kwargs: Any) -> _GoodNativeLib:
            assert args == (), f"load_lib must be called with keyword so_path=, got positional {args!r}"
            assert kwargs.get("so_path") == "/tmp/fake_libquantfunc.so"
            load_calls.append(dict(kwargs))
            return _GoodNativeLib()

        mp.setattr(loader, "load_lib", _spy_load_lib)
        mp.setattr(loader, "bind_optional_commercial_trust", lambda _l: True)
        mp.setattr(loader, "has_native_hardware_ids_api", lambda _l: True)
        hw_nat = cli._probe_machine_gpu_uuid()
        assert len(load_calls) == 1
        assert hw_nat["source"] == "native_abi17"
        assert hw_nat["machine_gpu_uuid"] == g2_uuid

    #    (b) native returning OS hostname is REJECTED and falls back to nvidia-smi (POSIX + Windows path)
    class _HostnameLib:
        def qf_query_hardware_ids(self, _dev: int, out_p: Any) -> int:
            out_p._obj.machine_gpu_uuid = b"WORKSTATION-ALICE.local"
            out_p._obj.physical_gpu_count = 1
            return 0

    with monkeypatch.context() as mp:
        mp.setattr(loader, "_LIB", _HostnameLib())
        mp.setattr(loader, "bind_optional_commercial_trust", lambda _l: True)
        mp.setattr(loader, "has_native_hardware_ids_api", lambda _l: True)
        mp.setattr(loader.shutil, "which", lambda _name: None)
        mp.setattr(loader, "_IS_WINDOWS", True)
        win_root = tmp_path / "WinRoot"
        win_smi = win_root / "System32" / "nvidia-smi.exe"
        win_smi.parent.mkdir(parents=True)
        win_smi.write_text("", encoding="utf-8")
        mp.setenv("SystemRoot", str(win_root))
        mp.setattr(
            loader.subprocess,
            "check_output",
            lambda cmd, **_kw: (
                "GPU-9F8E7D6C-5B4A-3210-FEDC-BA9876543210\n"
                "11223344-5566-7788-99aa-bbccddeeff00\n"
                if cmd[0] == str(win_smi)
                else ""
            ),
        )
        hw_fb = cli._probe_machine_gpu_uuid()
        assert hw_fb["source"] == "nvidia_smi"
        assert hw_fb["machine_gpu_uuid"] == g1_uuid

    #    (c) non-ASCII garbled OR plain ASCII non-UUID nvidia-smi output does NOT crash or forge a UUID
    for bad_smi in ("无法初始化 GPU\ufffd\n", "No devices were found\n", "[Not Supported]\n", "N/A\n"):
        with monkeypatch.context() as mp:
            mp.setattr(loader, "_LIB", None)
            mp.setattr(loader, "_CACHED_DEVICE_ID", None)
            mp.setattr(loader, "resolve_so_path", lambda: None)
            mp.setattr(loader, "_find_nvidia_smi", lambda: "/usr/bin/nvidia-smi")
            mp.setattr(loader.subprocess, "check_output", lambda *_a, _b=bad_smi, **_kw: _b)
            hw_bad = cli._probe_machine_gpu_uuid()
            assert hw_bad["source"] == "unavailable", bad_smi
            assert hw_bad["machine_gpu_uuid"] is None, bad_smi
            assert cli.main(["doctor"]) == 0
            out_unavail = capsys.readouterr().out
            assert "Device ID:     unavailable" in out_unavail

    # 3. `quantfunc doctor` & `license status`: valid, unavailable, and poisoned hostname defense
    with monkeypatch.context() as mp:
        mp.setattr(
            cli,
            "_probe_machine_gpu_uuid",
            lambda device_id=0: {
                "machine_gpu_uuid": g1_uuid,
                "machine_fingerprint_sha256": g1_sha,
                "physical_gpu_count": 2,
                "visible_gpu_count": 2,
                "used_nvml": True,
                "source": "mock",
            },
        )
        assert cli.main(["doctor"]) == 0
        assert f"Device ID:     {g1_uuid}" in capsys.readouterr().out

        assert cli.main(["doctor", "--json"]) == 0
        doc_json = json.loads(capsys.readouterr().out)
        assert doc_json["device_id"] == g1_uuid
        assert doc_json["machine_gpu_uuid"] == g1_uuid

        # `license status` without file shows local Device ID
        missing_lic = tmp_path / "missing_lic.json"
        assert cli.main(["license", "status", "--license-path", str(missing_lic)]) == 0
        assert f"Device ID:    {g1_uuid}" in capsys.readouterr().out
        assert cli.main(["license", "status", "--license-path", str(missing_lic), "--json"]) == 0
        st_missing_json = json.loads(capsys.readouterr().out)
        assert st_missing_json["present"] is False
        assert st_missing_json["device_id"] == g1_uuid

        # `license status` with valid existing license file shows canonical Device ID
        valid_lic = tmp_path / "valid_lic.json"
        valid_lic.write_text(
            json.dumps({"version": 2, "key_id": "k1", "payload": {"tier": "vip", "mode": "offline_file", "machine_gpu_uuid": g2_uuid}}),
            encoding="utf-8",
        )
        assert cli.main(["license", "status", "--license-path", str(valid_lic), "--json"]) == 0
        st_valid_json = json.loads(capsys.readouterr().out)
        assert st_valid_json["present"] is True
        assert st_valid_json["device_id"] == g1_uuid

    # Poisoned hostname from probe or disk license file MUST NEVER leak into doctor / license status
    with monkeypatch.context() as mp:
        mp.setattr(
            cli,
            "_probe_machine_gpu_uuid",
            lambda device_id=0: {"machine_gpu_uuid": "WORKSTATION-ALICE.local", "physical_gpu_count": 1, "source": "mock"},
        )
        assert cli.main(["doctor", "--json"]) == 0
        poison_doc = json.loads(capsys.readouterr().out)
        assert poison_doc["device_id"] is None
        assert poison_doc["machine_gpu_uuid"] is None

        poison_lic = tmp_path / "poison_lic.json"
        poison_lic.write_text(
            json.dumps({"version": 2, "key_id": "k1", "payload": {"tier": "vip", "mode": "offline_file", "machine_gpu_uuid": "WORKSTATION-ALICE.local"}}),
            encoding="utf-8",
        )
        assert cli.main(["license", "status", "--license-path", str(poison_lic), "--json"]) == 0
        st_poison_json = json.loads(capsys.readouterr().out)
        assert st_poison_json["device_id"] is None

        # Verify `license status` native load path passes keyword so_path=
        status_loads: list[dict[str, Any]] = []
        mp.setattr(loader, "_LIB", None)
        mp.setattr(cli, "resolve_so_path", lambda: "/tmp/fake_status.so")

        def _spy_status_load(*args: Any, **kwargs: Any) -> Any:
            assert args == () and kwargs.get("so_path") == "/tmp/fake_status.so"
            status_loads.append(dict(kwargs))
            return SimpleNamespace()

        mp.setattr(cli, "load_lib", _spy_status_load)
        mp.setattr(cli, "has_native_license_tier_api", lambda _l: False)
        assert cli.main(["license", "status", "--license-path", str(poison_lic)]) == 0
        capsys.readouterr()
        assert len(status_loads) == 1

    # 4. `_format_cli_auth_error` all 3 branches (guidance, error_code-only, bare message) + unavailable/hostname suppression
    with monkeypatch.context() as mp:
        mp.setattr(cli, "_probe_machine_gpu_uuid", lambda device_id=0: {"machine_gpu_uuid": g1_uuid})
        auth_detail = (
            "[QF_GUIDANCE:MACHINE_LIMIT_REACHED] Seat quota reached. "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        )
        auth_err = errors.status_to_exception(7, context="render", detail=auth_detail)
        mp.setattr(cli, "_normalize_cli_model", lambda _m: (_ for _ in ()).throw(auth_err))
        assert cli.main(["render", "--model", "minimax_h3", "--model-id", "dummy", "--prompt", "hi"]) == 1
        assert f"device_id: {g1_uuid}" in capsys.readouterr().err

        err_code_only = errors.AuthError("Quota reached", error_code="MACHINE_LIMIT_REACHED")
        fmt_code_only = cli._format_cli_auth_error(err_code_only)
        assert "[MACHINE_LIMIT_REACHED]" in fmt_code_only and f"device_id: {g1_uuid}" in fmt_code_only

        err_bare = errors.AuthError("Auth failed")
        fmt_bare = cli._format_cli_auth_error(err_bare)
        assert f"(device_id: {g1_uuid})" in fmt_bare

        mp.setattr(cli, "_probe_machine_gpu_uuid", lambda device_id=0: {"machine_gpu_uuid": "WORKSTATION-ALICE.local"})
        assert "device_id" not in cli._format_cli_auth_error(err_code_only)
        assert "device_id" not in cli._format_cli_auth_error(err_bare)

    # 5. Real `load_lib()` integration: runs `_announce_device_id_once` ONCE outside `_LIB_LOCK`, plus `get_device_id()` cache/refresh/none
    fake_so = tmp_path / "libquantfunc.so"
    fake_so.write_bytes(b"\x7fELF")
    lock_states_at_announce: list[bool] = []
    real_announce = loader._announce_device_id_once

    class _FakeLoadedLib:
        def qf_set_log_level(self, _lvl: int) -> None:
            return None

        def qf_set_log_stderr(self, _lvl: int) -> None:
            return None

        def qf_query_hardware_ids(self, _dev: int, out_p: Any) -> int:
            out_p._obj.machine_gpu_uuid = g1_uuid.encode("ascii")
            out_p._obj.physical_gpu_count = 2
            out_p._obj.visible_gpu_count = 2
            out_p._obj.used_nvml = 1
            return 0

    with monkeypatch.context() as mp:
        mp.setattr(loader, "_LIB", None)
        mp.setattr(loader, "_LIB_PATH", None)
        mp.setattr(loader, "_CACHED_DEVICE_ID", None)
        mp.setattr(loader, "_DEVICE_ID_LOGGED", False)
        mp.setattr(loader, "_IS_WINDOWS", False)
        mp.setattr(loader, "assert_toolchain_compatible", lambda *_a, **_kw: None)
        mp.setattr(loader, "elf_needed", lambda _p: [])
        mp.setattr(loader, "_torch_cuda_plan", lambda *_a, **_kw: ([], [], []))
        mp.setattr(loader, "_engine_load_ok", lambda _p: None)
        mp.setattr(loader, "_assert_torch_cuda_family", lambda *_a, **_kw: None)
        mp.setattr(loader, "_resolve_engine_version", lambda *_a, **_kw: (0, 0, 28))
        mp.setattr(loader.ctypes, "CDLL", lambda *_a, **_kw: object())
        mp.setattr(loader, "_bind", lambda _raw: _FakeLoadedLib())
        mp.setattr(loader, "bind_optional_commercial_trust", lambda _l: True)
        mp.setattr(loader, "has_native_hardware_ids_api", lambda _l: True)

        def _wrapped_announce(lib: Any = None, device_id: int = 0) -> str | None:
            lock_states_at_announce.append(loader._LIB_LOCK.locked())
            return real_announce(lib=lib, device_id=device_id)

        mp.setattr(loader, "_announce_device_id_once", _wrapped_announce)
        with caplog.at_level(logging.INFO, logger="quantfunc"):
            lib1 = loader.load_lib(so_path=str(fake_so))
            lib2 = loader.load_lib(so_path=str(fake_so))
        assert lib1 is lib2
        assert lock_states_at_announce == [False]
        assert capsys.readouterr().out == ""
        dev_logs = [rec.getMessage() for rec in caplog.records if g1_uuid in rec.getMessage()]
        assert len(dev_logs) == 1
        assert "https://www.quantfunc.com/account" in dev_logs[0]

    # Public `quantfunc.get_device_id()` with `lib=None`: nvidia-smi, cache hit, force_refresh, and unavailable None
    smi_calls = 0

    def _counting_smi(*_a: Any, **_kw: Any) -> str:
        nonlocal smi_calls
        smi_calls += 1
        return "01234567-89ab-cdef-0123-456789abcdef\n"

    with monkeypatch.context() as mp:
        mp.setattr(loader, "_LIB", None)
        mp.setattr(loader, "_CACHED_DEVICE_ID", None)
        mp.setattr(loader, "_find_nvidia_smi", lambda: "/usr/bin/nvidia-smi")
        mp.setattr(loader.subprocess, "check_output", _counting_smi)
        assert quantfunc.get_device_id() == g2_uuid
        assert quantfunc.get_device_id() == g2_uuid
        assert smi_calls == 1
        assert quantfunc.get_device_id(force_refresh=True) == g2_uuid
        assert smi_calls == 2
        mp.setattr(loader, "_CACHED_DEVICE_ID", None)
        mp.setattr(loader, "_find_nvidia_smi", lambda: None)
        assert quantfunc.get_device_id() is None

    # 6. Mutation check: relaxing `_DEVICE_ID_UUID_RE` leaks OS hostname in both `get_device_id` and `doctor`
    with monkeypatch.context() as mp:
        mp.setattr(loader, "_CACHED_DEVICE_ID", None)
        mp.setattr(loader, "_find_nvidia_smi", lambda: None)
        mp.setattr(loader, "bind_optional_commercial_trust", lambda _l: True)
        mp.setattr(loader, "has_native_hardware_ids_api", lambda _l: True)
        assert loader.get_device_id(lib=_HostnameLib(), force_refresh=True) is None
        mp.setattr(loader, "_DEVICE_ID_UUID_RE", re.compile(r"^.+$"))
        assert loader.get_device_id(lib=_HostnameLib(), force_refresh=True) == "workstation-alice.local"
        mp.setattr(cli, "_probe_machine_gpu_uuid", lambda device_id=0: {"machine_gpu_uuid": "WORKSTATION-ALICE.local", "source": "mock"})
        assert cli.main(["doctor", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["device_id"] == "workstation-alice.local"


def test_default_cache_dir_windows_localappdata_and_posix_xdg_parity(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """CR #1 DEFECT-1: default_cache_dir() and L0 _default_sdk_cache_dir() match C++ & installer Windows LOCALAPPDATA / POSIX XDG precedence."""
    from quantfunc.core import config as qf_cfg
    from quantfunc.native import handle as qf_handle

    fake_home = str(tmp_path / "home")
    fake_localappdata = str(tmp_path / "AppData" / "Local")
    fake_xdg = str(tmp_path / "xdg_cache")
    fake_override = str(tmp_path / "custom_qf_cache")

    for fn in (qf_cfg.default_cache_dir, qf_handle._default_sdk_cache_dir):
        # 1. QF_CACHE_DIR overrides all platform defaults
        with monkeypatch.context() as mp:
            mp.setenv("QF_CACHE_DIR", fake_override)
            mp.setenv("LOCALAPPDATA", fake_localappdata)
            mp.setenv("XDG_CACHE_HOME", fake_xdg)
            mp.setattr(os, "name", "nt")
            assert fn() == os.path.abspath(fake_override)
            mp.setattr(os, "name", "posix")
            assert fn() == os.path.abspath(fake_override)

        # 2. Windows (os.name == "nt"): LOCALAPPDATA/quantfunc when set, else ~/.cache/quantfunc
        with monkeypatch.context() as mp:
            mp.delenv("QF_CACHE_DIR", raising=False)
            mp.setenv("LOCALAPPDATA", fake_localappdata)
            mp.setenv("XDG_CACHE_HOME", fake_xdg)
            mp.setattr(os, "name", "nt")
            assert fn() == os.path.abspath(os.path.join(fake_localappdata, "quantfunc"))

            mp.delenv("LOCALAPPDATA", raising=False)
            mp.setattr(os.path, "expanduser", lambda p: fake_home if p == "~" else p)
            assert fn() == os.path.abspath(os.path.join(fake_home, ".cache", "quantfunc"))

        # 3. POSIX (os.name == "posix"): XDG_CACHE_HOME/quantfunc when set, else ~/.cache/quantfunc
        with monkeypatch.context() as mp:
            mp.delenv("QF_CACHE_DIR", raising=False)
            mp.setenv("LOCALAPPDATA", fake_localappdata)
            mp.setenv("XDG_CACHE_HOME", fake_xdg)
            mp.setattr(os, "name", "posix")
            assert fn() == os.path.abspath(os.path.join(fake_xdg, "quantfunc"))

            mp.delenv("XDG_CACHE_HOME", raising=False)
            mp.setattr(os.path, "expanduser", lambda p: fake_home if p == "~" else p)
            assert fn() == os.path.abspath(os.path.join(fake_home, ".cache", "quantfunc"))


def test_dit_base_transformer_syncs_plugin_code_before_create_recreate_and_estimate(
    tmp_path: Path,
    monkeypatch: Any,
    fake_qf_lib: Any,
) -> None:
    """R52 Seat A DEFECT-1: all 13 DiT families sync set_plugin_code() -> qf_auth_configure before xfm create/recreate/estimate."""
    pytest.importorskip("torch")
    import quantfunc
    from quantfunc.models.krea2 import QuantFuncKrea2Transformer2DModel

    weights = tmp_path / "krea2-turbo-quantfunc-int4-r128.safetensors"
    weights.write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}")

    order: list[str] = []
    orig_auth = fake_qf_lib.qf_auth_configure
    orig_create = fake_qf_lib.qf_xfm_create
    orig_est = fake_qf_lib.qf_xfm_estimate_vram

    def _rec_auth(cfg_ptr: Any) -> int:
        order.append("qf_auth_configure")
        return int(orig_auth(cfg_ptr))

    def _rec_create(params_ptr: Any, out_ptr: Any) -> int:
        order.append("qf_xfm_create")
        return int(orig_create(params_ptr, out_ptr))

    def _rec_est(params_ptr: Any, out_ptr: Any) -> int:
        order.append("qf_xfm_estimate_vram")
        return int(orig_est(params_ptr, out_ptr))

    fake_qf_lib.qf_auth_configure = _rec_auth
    fake_qf_lib.qf_xfm_create = _rec_create
    fake_qf_lib.qf_xfm_estimate_vram = _rec_est

    try:
        monkeypatch.setenv("QUANTFUNC_PLUGIN_CODE", "ENV23456")
        assert quantfunc.set_plugin_code("DKT34567") == "DKT34567"

        model = QuantFuncKrea2Transformer2DModel.from_pretrained(
            str(weights),
            lib=fake_qf_lib,
            device_id=0,
        )
        try:
            assert order.index("qf_auth_configure") < order.index("qf_xfm_create")
            assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "DKT34567"

            # estimate_vram() and _recreate_handle_on_device() also sync qf_auth_configure before native calls
            order.clear()
            model.estimate_vram()
            assert order.index("qf_auth_configure") < order.index("qf_xfm_estimate_vram")
            assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "DKT34567"

            order.clear()
            model._recreate_handle_on_device(0)
            assert order.index("qf_auth_configure") < order.index("qf_xfm_create")
            assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "DKT34567"

            # When _auth_config is None, live set_plugin_code() updates are picked up dynamically
            order.clear()
            model._auth_config = None
            assert quantfunc.set_plugin_code("EST45678") == "EST45678"
            model.estimate_vram()
            assert order.index("qf_auth_configure") < order.index("qf_xfm_estimate_vram")
            assert fake_qf_lib.auth_configs[-1]["plugin_promo_code"] == "EST45678"
        finally:
            model.close()
    finally:
        quantfunc.set_plugin_code(None)

