"""Unit, boundary, OpSec, and mutation tests for `quantfunc license status` free_wm support."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import quantfunc.cli as qf_cli
from quantfunc._cli import diag_cmds
from quantfunc.native import capi, loader
from test_layering_and_hygiene import (
    _dec as _hygiene_dec,
    scan_public_output_opsec,
    scan_test_source_opsec_self_leak,
)

_DEV_UUID = "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
_FREE_WM_LABEL = "Perpetual Free (Watermarked)"
_UPGRADE_URL = "https://www.quantfunc.com/#pricing"
_ACCOUNT_URL = "https://www.quantfunc.com/account"
_EXPECTED_CAPABILITIES = [
    "INT4 inference",
    "Multi-GPU execution",
    "Commercial models (translucent watermark applied)",
]

_BANNED_CLI_RE = re.compile(
    r"(?:qf-lic-v2|qf-machine-gpu-v1|\.qf_license|uid-scoped|account uid|"
    r"6-digit|epoch\s*/\s*seq|lease_seq=|/api/v1/license/)",
    re.IGNORECASE,
)


def _write_license(path: Path, payload: Any, *, raw_doc: Any | None = None) -> Path:
    doc = (
        raw_doc
        if raw_doc is not None
        else {"version": 2, "key_id": "k1", "payload": payload}
    )
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _configure_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    native_info: Any | None = None,
    has_native_api: bool = True,
) -> None:
    monkeypatch.setenv("QF_ENGINE_DIR", str(tmp_path / "empty_engine_dir"))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.setattr(
        diag_cmds,
        "_probe_machine_gpu_uuid",
        lambda device_id=0: {"machine_gpu_uuid": _DEV_UUID, "physical_gpu_count": 2, "source": "mock"},
    )
    if native_info is None:
        monkeypatch.setattr(loader, "_LIB", None)
        monkeypatch.setattr(diag_cmds._eng, "resolve_so_path", lambda: None)
    else:
        monkeypatch.setattr(loader, "_LIB", object())
        monkeypatch.setattr(diag_cmds, "has_native_license_tier_api", lambda _lib: has_native_api)
        monkeypatch.setattr(
            diag_cmds,
            "get_license_tier_info",
            lambda _lib, device_id=0, license_path="": native_info,
        )


def _make_native_struct(
    *,
    valid: int = 1,
    tier: bytes = b"free_wm",
    mode: bytes = b"offline_file",
    status_code: bytes = b"OK",
    feature_mask: int = 0x10,
    in_grace_period: int = 0,
    days_until_hard_cutoff: int = 3,
    gpu_count_bound: int = 2,
) -> capi.QFLicenseTierInfo:
    info = capi.QFLicenseTierInfo()
    info.valid = valid
    info.in_grace_period = in_grace_period
    info.days_until_hard_cutoff = days_until_hard_cutoff
    info.gpu_count_bound = gpu_count_bound
    info.allow_pro_cards = 0
    info.binding_epoch = 2
    info.lease_seq = 5
    info.last_verified_at = 1700000000
    info.soft_refresh_at = 1700086400
    info.hard_expire_at = 1700259200
    info.entitlement_end_at = 0
    info.feature_mask = feature_mask
    info.model_allow_mask = 0
    info.tier = tier
    info.mode = mode
    info.status_code = status_code
    return info


def _run_status(capsys: pytest.CaptureFixture[str], lic_path: Path, *, as_json: bool = False) -> tuple[int, str, str]:
    argv = ["license", "status", "--license-path", str(lic_path)]
    if as_json:
        argv.append("--json")
    rc = qf_cli.main(argv)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _assert_free_wm_outputs(plain: str, data: dict[str, Any], *, expect_mask: int | None) -> None:
    assert _FREE_WM_LABEL in plain
    for cap in _EXPECTED_CAPABILITIES:
        assert cap in plain
    assert _ACCOUNT_URL in plain
    assert "Capabilities:" in plain
    assert "Account:" in plain
    assert "Upgrade:" not in plain
    assert "remove watermarks" not in plain.lower()
    assert "#pricing" not in plain.lower()
    assert "feature_mask" not in plain.lower()

    assert data["watermarked_free"] is True
    assert data["tier_label"] == _FREE_WM_LABEL
    assert data["feature_mask"] == expect_mask
    assert data["capabilities"] == _EXPECTED_CAPABILITIES
    assert data["upgrade_url"] is None
    assert data["account_url"] == _ACCOUNT_URL


def _assert_no_free_wm_outputs(plain: str, data: dict[str, Any]) -> None:
    assert _FREE_WM_LABEL not in plain
    assert "Capabilities:" not in plain
    assert "Account:" not in plain
    assert "Upgrade:" not in plain
    assert "translucent watermark" not in plain.lower()

    assert data["watermarked_free"] is False
    assert data["capabilities"] == []
    assert data["upgrade_url"] is None
    assert data["account_url"] is None


@pytest.mark.parametrize(
    ("native_tier", "native_mask", "file_payload", "expected_mask"),
    [
        (b"free_wm", 0x10, {"tier": "free_wm", "mode": "offline_file", "feature_mask": 0x10, "gpu_count_bound": 2}, 0x10),
        (b"FREE_WM", 0x10, {"tier": "free_wm", "mode": "offline_file", "feature_mask": 0x10}, 0x10),
        (b"", 0x10, {"tier": "vip", "mode": "offline_file", "feature_mask": 0x0F}, 0x10),
        (b"vip", 0x10, {"tier": "vip", "mode": "offline_file", "feature_mask": 0x0F}, 0x10),
        (b"free_wm", 0, {"tier": "free_wm", "mode": "offline_file", "feature_mask": 0}, 0),
        (b"free_wm", 0x1F, {"tier": "free_wm", "mode": "offline_file", "feature_mask": 0x1F}, 0x1F),
    ],
)
def test_license_status_free_wm_native_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    native_tier: bytes,
    native_mask: int,
    file_payload: dict[str, Any],
    expected_mask: int,
) -> None:
    lic_path = _write_license(tmp_path / "machine_entitlement.json", file_payload)
    info = _make_native_struct(valid=1, tier=native_tier, feature_mask=native_mask, status_code=b"OK")
    _configure_env(monkeypatch, tmp_path, native_info=info)

    rc_txt, plain, err_txt = _run_status(capsys, lic_path, as_json=False)
    rc_js, raw_js, err_js = _run_status(capsys, lic_path, as_json=True)
    assert rc_txt == 0 and rc_js == 0
    assert err_txt == "" and err_js == ""

    data = json.loads(raw_js)
    _assert_free_wm_outputs(plain, data, expect_mask=expected_mask)
    assert data["native_status"]["valid"] is True
    assert data["native_status"]["feature_mask"] == expected_mask
    assert data["present"] is True
    assert "bound to account)" in plain
    assert f"Device ID:    {_DEV_UUID}" in plain


def test_license_status_free_wm_native_without_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lic_path = tmp_path / "missing_entitlement.json"
    info = _make_native_struct(valid=1, tier=b"free_wm", feature_mask=0x10)
    _configure_env(monkeypatch, tmp_path, native_info=info)

    rc_txt, plain, _ = _run_status(capsys, lic_path, as_json=False)
    rc_js, raw_js, _ = _run_status(capsys, lic_path, as_json=True)
    assert rc_txt == 0 and rc_js == 0
    data = json.loads(raw_js)
    assert data["present"] is False
    assert data["tier"] is None
    assert f"Tier:         {_FREE_WM_LABEL}" in plain
    _assert_free_wm_outputs(plain, data, expect_mask=0x10)


@pytest.mark.parametrize(
    ("file_payload", "expected_mask"),
    [
        ({"tier": "free_wm", "mode": "offline_file", "feature_mask": 0x10, "gpu_count_bound": 1}, 0x10),
        ({"tier": "free_wm", "mode": "offline_file"}, None),
        ({"tier": "vip", "mode": "offline_file", "feature_mask": 0x10}, 0x10),
    ],
)
def test_license_status_free_wm_file_only_without_native(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    file_payload: dict[str, Any],
    expected_mask: int | None,
) -> None:
    lic_path = _write_license(tmp_path / "machine_entitlement.json", file_payload)
    _configure_env(monkeypatch, tmp_path, native_info=None)

    rc_txt, plain, _ = _run_status(capsys, lic_path, as_json=False)
    rc_js, raw_js, _ = _run_status(capsys, lic_path, as_json=True)
    assert rc_txt == 0 and rc_js == 0
    data = json.loads(raw_js)
    assert data["native_status"] is None
    _assert_free_wm_outputs(plain, data, expect_mask=expected_mask)


@pytest.mark.parametrize(
    ("tier", "expected_label", "mask"),
    [
        ("trial", "Trial", 0x0F),
        ("personal", "Personal", 0x0F),
        ("vip", "VIP", 0x0F),
        ("studio", "Studio", 0x0F),
        ("team", "Team", 0x0F),
        ("enterprise", "Enterprise", 0x0F),
        ("custom_plan", "CUSTOM_PLAN", 0x0F),
    ],
)
def test_license_status_trial_and_paid_tiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tier: str,
    expected_label: str,
    mask: int,
) -> None:
    lic_path = _write_license(
        tmp_path / "machine_entitlement.json",
        {"tier": tier, "mode": "offline_file", "feature_mask": mask, "license_id": f"lic_{tier}"},
    )
    info = _make_native_struct(valid=1, tier=tier.encode("utf-8"), feature_mask=mask, status_code=b"OK")
    _configure_env(monkeypatch, tmp_path, native_info=info)

    rc_txt, plain, _ = _run_status(capsys, lic_path, as_json=False)
    rc_js, raw_js, _ = _run_status(capsys, lic_path, as_json=True)
    assert rc_txt == 0 and rc_js == 0
    data = json.loads(raw_js)
    assert data["tier"] == tier
    assert data["tier_label"] == expected_label
    assert data["feature_mask"] == mask
    assert f"Tier / Mode:  {tier} / offline_file (bound to account)" in plain
    _assert_no_free_wm_outputs(plain, data)

    # File-only mode produces identical non-free_wm classification.
    _configure_env(monkeypatch, tmp_path, native_info=None)
    rc_txt2, plain2, _ = _run_status(capsys, lic_path, as_json=False)
    rc_js2, raw_js2, _ = _run_status(capsys, lic_path, as_json=True)
    assert rc_txt2 == 0 and rc_js2 == 0
    data2 = json.loads(raw_js2)
    assert data2["tier_label"] == expected_label
    _assert_no_free_wm_outputs(plain2, data2)


def test_license_status_native_paid_overrides_stale_free_wm_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lic_path = _write_license(
        tmp_path / "machine_entitlement.json",
        {"tier": "free_wm", "mode": "offline_file", "feature_mask": 0x10},
    )
    for info in (
        _make_native_struct(valid=1, tier=b"vip", feature_mask=0x0F, status_code=b"OK"),
        SimpleNamespace(valid=1, tier=b"vip", mode=b"offline_file", status_code=b"OK"),
    ):
        _configure_env(monkeypatch, tmp_path, native_info=info)
        rc_txt, plain, _ = _run_status(capsys, lic_path, as_json=False)
        rc_js, raw_js, _ = _run_status(capsys, lic_path, as_json=True)
        assert rc_txt == 0 and rc_js == 0
        data = json.loads(raw_js)
        assert data["tier"] == "vip"
        assert data["mode"] == "offline_file"
        assert data["tier_label"] == "VIP"
        assert "Tier / Mode:  vip / offline_file (bound to account)" in plain
        assert "free_wm / offline_file" not in plain
        _assert_no_free_wm_outputs(plain, data)

    # Conflict between valid native result (personal / cloud_lease) and stale file (free_wm / offline_file):
    # JSON and plain output must consistently reflect the valid native result without mixing!
    _configure_env(
        monkeypatch,
        tmp_path,
        native_info=_make_native_struct(
            valid=1, tier=b"personal", mode=b"cloud_lease", feature_mask=0x0F, status_code=b"OK"
        ),
    )
    rc_txt, plain, _ = _run_status(capsys, lic_path, as_json=False)
    rc_js, raw_js, _ = _run_status(capsys, lic_path, as_json=True)
    assert rc_txt == 0 and rc_js == 0
    data = json.loads(raw_js)
    assert data["tier"] == "personal"
    assert data["tier_label"] == "Personal"
    assert data["mode"] == "cloud_lease"
    assert "Tier / Mode:  personal / cloud_lease (bound to account)" in plain
    assert "offline_file" not in plain
    _assert_no_free_wm_outputs(plain, data)

    # Valid native tier with empty mode must NEVER borrow stale file mode for a conflicting tier.
    _configure_env(
        monkeypatch,
        tmp_path,
        native_info=_make_native_struct(
            valid=1, tier=b"enterprise", mode=b"", feature_mask=0x0F, status_code=b"OK"
        ),
    )
    rc_txt2, plain2, _ = _run_status(capsys, lic_path, as_json=False)
    rc_js2, raw_js2, _ = _run_status(capsys, lic_path, as_json=True)
    assert rc_txt2 == 0 and rc_js2 == 0
    data2 = json.loads(raw_js2)
    assert data2["tier"] == "enterprise"
    assert data2["tier_label"] == "Enterprise"
    assert data2["mode"] is None
    assert "Tier / Mode:  enterprise / unknown (bound to account)" in plain2
    assert "enterprise / offline_file" not in plain2
    _assert_no_free_wm_outputs(plain2, data2)


@pytest.mark.parametrize(
    ("native_tier", "native_mask", "status_code", "file_tier", "file_mask"),
    [
        (b"free_wm", 0x10, b"EXPIRED", "free_wm", 0x10),
        (b"free_wm", 0x10, b"LIC_HARD_EXPIRED", "free_wm", 0x10),
        (b"", 0x10, b"REVOKED", "free_wm", 0x10),
        (b"trial", 0x0F, b"EXPIRED", "trial", 0x0F),
        (b"vip", 0x0F, b"LIC_EXPIRED", "free_wm", 0x10),
    ],
)
def test_license_status_expired_or_invalid_suppresses_free_wm_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    native_tier: bytes,
    native_mask: int,
    status_code: bytes,
    file_tier: str,
    file_mask: int,
) -> None:
    lic_path = _write_license(
        tmp_path / "machine_entitlement.json",
        {"tier": file_tier, "mode": "offline_file", "feature_mask": file_mask},
    )
    info = _make_native_struct(
        valid=0,
        tier=native_tier,
        feature_mask=native_mask,
        status_code=status_code,
        days_until_hard_cutoff=-2,
    )
    _configure_env(monkeypatch, tmp_path, native_info=info)

    rc_txt, plain, _ = _run_status(capsys, lic_path, as_json=False)
    rc_js, raw_js, _ = _run_status(capsys, lic_path, as_json=True)
    assert rc_txt == 0 and rc_js == 0
    data = json.loads(raw_js)
    assert data["native_status"]["valid"] is False
    assert data["native_status"]["days_until_hard_cutoff"] == -2
    assert data["tier_label"] is None
    _assert_no_free_wm_outputs(plain, data)


def test_license_status_missing_fields_and_legacy_native_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Missing license file and no native engine.
    missing_path = tmp_path / "does_not_exist.json"
    _configure_env(monkeypatch, tmp_path, native_info=None)
    rc_txt, plain, _ = _run_status(capsys, missing_path, as_json=False)
    rc_js, raw_js, _ = _run_status(capsys, missing_path, as_json=True)
    assert rc_txt == 0 and rc_js == 0
    data = json.loads(raw_js)
    assert data["present"] is False
    assert data["tier_label"] is None
    assert data["feature_mask"] is None
    _assert_no_free_wm_outputs(plain, data)

    # 2. Empty JSON, missing payload fields, malformed payload, invalid types.
    for idx, raw_doc in enumerate(
        (
            {},
            {"payload": {}},
            {"payload": "not-a-dict"},
            {"payload": {"tier": ["free_wm"], "feature_mask": "0x10"}},
            {"payload": {"tier": "vip", "feature_mask": True}},
            {"payload": {"tier": "vip", "feature_mask": -1}},
            {"payload": {"tier": "vip", "feature_mask": 16.0}},
        )
    ):
        p = _write_license(tmp_path / f"bad_{idx}.json", None, raw_doc=raw_doc)
        rc_t, out_t, _ = _run_status(capsys, p, as_json=False)
        rc_j, out_j, _ = _run_status(capsys, p, as_json=True)
        assert rc_t == 0 and rc_j == 0
        parsed = json.loads(out_j)
        assert parsed["feature_mask"] is None
        assert parsed["tier_label"] == ("VIP" if idx in (4, 5, 6) else None)
        _assert_no_free_wm_outputs(out_t, parsed)

    # 3. Legacy native stub missing optional fields (including feature_mask) must not drop native_status.
    legacy_stub = SimpleNamespace(valid=1)
    free_file = _write_license(
        tmp_path / "legacy_free.json",
        {"tier": "free_wm", "mode": "offline_file", "feature_mask": 0x10},
    )
    _configure_env(monkeypatch, tmp_path, native_info=legacy_stub)
    rc_t, out_t, _ = _run_status(capsys, free_file, as_json=False)
    rc_j, out_j, _ = _run_status(capsys, free_file, as_json=True)
    assert rc_t == 0 and rc_j == 0
    parsed = json.loads(out_j)
    assert parsed["native_status"] is not None
    assert parsed["native_status"]["valid"] is True
    assert parsed["native_status"]["feature_mask"] is None
    _assert_free_wm_outputs(out_t, parsed, expect_mask=0x10)

    # 4. Corrupt JSON file still surfaces valid native free_wm state while returning exit code 1.
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not-json", encoding="utf-8")
    _configure_env(monkeypatch, tmp_path, native_info=_make_native_struct(valid=1, tier=b"free_wm", feature_mask=0x10))
    rc_c, out_c, err_c = _run_status(capsys, corrupt_path, as_json=False)
    assert rc_c == 1
    assert "Warning:" in err_c
    assert _FREE_WM_LABEL in out_c


def test_license_status_opsec_no_internal_terms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lic_path = _write_license(
        tmp_path / "machine_entitlement.json",
        {"tier": "free_wm", "mode": "offline_file", "feature_mask": 0x10, "license_id": "lic_free_1"},
    )
    info = _make_native_struct(valid=1, tier=b"free_wm", feature_mask=0x10)
    _configure_env(monkeypatch, tmp_path, native_info=info)

    _, plain, _ = _run_status(capsys, lic_path, as_json=False)
    _, raw_js, _ = _run_status(capsys, lic_path, as_json=True)
    assert not _BANNED_CLI_RE.search(plain), f"CLI banned token in plain output: {plain}"
    assert scan_public_output_opsec(plain) == [], f"OpSec term in plain output: {plain}"
    assert not _BANNED_CLI_RE.search(raw_js), f"CLI banned token in JSON output: {raw_js}"
    assert scan_public_output_opsec(raw_js, allow_underscore=("machine_gpu_uuid",)) == [], (
        f"OpSec term in JSON output: {raw_js}"
    )

    # Verify this test source file itself leaks zero plaintext internal terms under hygiene scanner.
    self_src = Path(__file__).resolve().read_text(encoding="utf-8")
    assert scan_test_source_opsec_self_leak(self_src) == []


def test_license_status_free_wm_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lic_path = _write_license(
        tmp_path / "machine_entitlement.json",
        {"tier": "vip", "mode": "offline_file", "feature_mask": 0x0F},
    )

    # M1: Breaking feature_mask bit (0x10 -> 0x08) must break mask-only free_wm detection.
    mask_only_info = _make_native_struct(valid=1, tier=b"", feature_mask=0x10)
    _configure_env(monkeypatch, tmp_path, native_info=mask_only_info)
    with monkeypatch.context() as mp:
        mp.setattr(diag_cmds, "_FEATURE_WATERMARKED_FREE", 0x08)
        _, plain_m1, _ = _run_status(capsys, lic_path, as_json=False)
        _, raw_js_m1, _ = _run_status(capsys, lic_path, as_json=True)
        with pytest.raises(AssertionError):
            _assert_free_wm_outputs(plain_m1, json.loads(raw_js_m1), expect_mask=0x10)

    # M2: Removing the `valid` gate must trip the expired free_wm zero-prompt assertion.
    expired_info = _make_native_struct(valid=0, tier=b"free_wm", feature_mask=0x10, status_code=b"EXPIRED")
    _configure_env(monkeypatch, tmp_path, native_info=expired_info)
    with monkeypatch.context() as mp:
        def _leaky_resolver(native_info: Any, payload: Any) -> tuple[bool, int | None, str | None]:
            _ = payload
            return True, native_info.get("feature_mask"), _FREE_WM_LABEL

        mp.setattr(diag_cmds, "_resolve_license_tier_display", _leaky_resolver)
        _, plain_m2, _ = _run_status(capsys, lic_path, as_json=False)
        _, raw_js_m2, _ = _run_status(capsys, lic_path, as_json=True)
        with pytest.raises(AssertionError):
            _assert_no_free_wm_outputs(plain_m2, json.loads(raw_js_m2))

    # M3: Dropping the negative/bool guard in _parse_feature_mask turns -1 into bit-4=1 (false positive).
    neg_mask_path = _write_license(
        tmp_path / "neg_mask.json",
        {"tier": "vip", "mode": "offline_file", "feature_mask": -1},
    )
    _configure_env(monkeypatch, tmp_path, native_info=None)
    with monkeypatch.context() as mp:
        mp.setattr(diag_cmds, "_parse_feature_mask", lambda v: v if isinstance(v, int) else None)
        _, plain_m3, _ = _run_status(capsys, neg_mask_path, as_json=False)
        _, raw_js_m3, _ = _run_status(capsys, neg_mask_path, as_json=True)
        with pytest.raises(AssertionError):
            _assert_no_free_wm_outputs(plain_m3, json.loads(raw_js_m3))

    # M4: Injecting the original OpSec-sensitive marker (hex-decoded, zero plaintext in source) must trip hygiene scan,
    # including identifier-stem/prefix suffix variants such as `<term>24`.
    valid_free = _make_native_struct(valid=1, tier=b"free_wm", feature_mask=0x10)
    _configure_env(monkeypatch, tmp_path, native_info=valid_free)
    orig_m4_tok = _hygiene_dec("73697068617368")
    with monkeypatch.context() as mp:
        mp.setattr(diag_cmds, "_FREE_WM_CAPABILITIES", ("INT4 inference", f"{orig_m4_tok} marker"))
        _, plain_m4, _ = _run_status(capsys, lic_path, as_json=False)
        assert scan_public_output_opsec(plain_m4) != []
    assert scan_public_output_opsec(f"sample {orig_m4_tok}24 output") != []
    assert scan_test_source_opsec_self_leak(f"probe = '{orig_m4_tok}24'") != []

    # Verify representative multi-category OpSec probes (plain & digit-suffixed, all hex-decoded) trip centralized scanner
    for probe_hex in (
        "62666c7932",
        "73796d37",
        "686164616d617264",
        "6b765f7365616c",
        "77617465726d61726b5f73656564",
        "6c617965722061",
        "635f776d5f753332",
        "65643235353139",
        "7368612d323536",
    ):
        probe_val = _hygiene_dec(probe_hex)
        assert scan_public_output_opsec(f"sample {probe_val} output") != []
        if " " not in probe_val:
            assert scan_public_output_opsec(f"sample {probe_val}24 output") != []


def test_r2_native_mask_only_conflicts_never_leak_stale_file_tier_or_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R2 P2-2: Valid native result with empty tier/mode decided only by feature_mask must not leak stale file tier/mode."""
    # Case 1: Stale file says vip/offline_file, but valid native result has empty tier/mode + mask 0x10 (free_wm)
    vip_lic = _write_license(
        tmp_path / "stale_vip.json",
        {"tier": "vip", "mode": "offline_file", "feature_mask": 0x03},
    )
    native_free_mask_only = _make_native_struct(valid=1, tier=b"", mode=b"", feature_mask=0x10)
    _configure_env(monkeypatch, tmp_path, native_info=native_free_mask_only)
    rc1, _, _ = _run_status(capsys, vip_lic, as_json=False)
    rc1_j, raw1, _ = _run_status(capsys, vip_lic, as_json=True)
    assert rc1 == 0 and rc1_j == 0
    doc1 = json.loads(raw1)
    assert doc1["watermarked_free"] is True
    assert doc1["tier"] == "free_wm"
    assert doc1["mode"] is None
    assert doc1["tier_label"] == _FREE_WM_LABEL

    # Case 2: Stale file says free_wm/free_wm, but valid native result has empty tier/mode + mask 0x03 (non-free)
    free_lic = _write_license(
        tmp_path / "stale_free.json",
        {"tier": "free_wm", "mode": "free_wm", "feature_mask": 0x10},
    )
    native_paid_mask_only = _make_native_struct(valid=1, tier=b"", mode=b"", feature_mask=0x03)
    _configure_env(monkeypatch, tmp_path, native_info=native_paid_mask_only)
    rc2, _, _ = _run_status(capsys, free_lic, as_json=False)
    rc2_j, raw2, _ = _run_status(capsys, free_lic, as_json=True)
    assert rc2 == 0 and rc2_j == 0
    doc2 = json.loads(raw2)
    assert doc2["watermarked_free"] is False
    assert doc2["tier"] is None
    assert doc2["mode"] is None
    assert doc2["tier_label"] is None
