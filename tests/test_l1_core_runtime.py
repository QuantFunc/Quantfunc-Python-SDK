"""L1 unit & M2 mutation tests: Sol, Config/Auth, LoRA, 3-tier Session, Registry & Presets (pure CPU)."""

from __future__ import annotations

import copy
import json
import logging
import os
import stat
import struct
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeQFLib

from quantfunc.core import checkpoint, config, lora, overrides, registry, session, sol
from quantfunc.core import clear_api_key as core_clear_api_key
from quantfunc.native.capi import QF_DTYPE_BF16, QF_ERR_INTERNAL
from quantfunc.native.handle import QFEngineHandle


def _write_synthetic_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    hdr: dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = metadata
    blob = bytearray()
    off = 0
    for name, (dtype, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        blob += raw
        off += len(raw)
    hj = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hj += b" " * ((8 - (len(hj) % 8)) % 8)
    path.write_bytes(struct.pack("<Q", len(hj)) + hj + bytes(blob))
    return path


# ── Test 12: SolConfig v2 wire mapping, interpolation, no-sigmas warning, legacy ──


def test_sol_v2_wire_mapping_interpolation_and_legacy() -> None:
    sol._reset_no_sigmas_warning()

    # Disabled Sol returns None
    assert sol.SolConfig(enabled=False).to_native(sigmas=[1.0, 0.5, 0.0]) is None

    # min_sequence_length maps to wire "min_tokens" + all 14 sparse wire keys supported
    cfg = sol.SolConfig(
        enabled=True,
        tau=1.3,
        selector="svg2",
        window_enabled=True,
        start_percent=0.25,
        end_percent=0.75,
        min_sequence_length=8192,
        sink_conditioning="exact_kv_and_rows",
        first_layers_dense=2,
        first_steps_dense=1,
        first_steps_dense_frac=0.2,
        plan_interval=2,
        auto_dense_guard=True,
        require_permute=False,
        top_p=0.9,
        cdf=0.95,
    )
    # Uniform schedule interpolation
    native = cfg.to_native(sigmas=[1.0, 0.5, 0.0])
    assert native is not None
    assert native["min_tokens"] == 8192
    assert "min_sequence_length" not in native
    assert native["window"] == pytest.approx({"sigma_start": 0.75, "sigma_end": 0.25})
    assert set(native.keys()) == {
        "enabled",
        "selector",
        "tau",
        "top_p",
        "cdf",
        "min_tokens",
        "first_layers_dense",
        "first_steps_dense",
        "first_steps_dense_frac",
        "plan_interval",
        "auto_dense_guard",
        "require_permute",
        "window",
        "sink_conditioning",
    }

    # Non-uniform schedule interpolation
    assert sol.percent_to_sigma([1.0, 0.8, 0.0], 0.0) == pytest.approx(1.0)
    assert sol.percent_to_sigma([1.0, 0.8, 0.0], 0.25) == pytest.approx(0.9)
    assert sol.percent_to_sigma([1.0, 0.8, 0.0], 0.5) == pytest.approx(0.8)
    assert sol.percent_to_sigma([1.0, 0.8, 0.0], 0.75) == pytest.approx(0.4)
    assert sol.percent_to_sigma([1.0, 0.8, 0.0], 1.0) == pytest.approx(0.0)

    # to_native(sigmas=None) warns ONCE and degrades gracefully with window=None
    sol._reset_no_sigmas_warning()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        n1 = cfg.to_native(sigmas=None)
        n2 = cfg.to_native(sigmas=None)
    assert n1 is not None and n1["window"] is None
    assert n2 is not None and n2["window"] is None
    assert len(caught) == 1

    # Validation refusals
    with pytest.raises(ValueError):
        sol.SolConfig(enabled=True, tau=5.0)
    with pytest.raises(ValueError):
        sol.SolConfig(enabled=True, tau=float("nan"))
    with pytest.raises(ValueError):
        sol.SolConfig(enabled=True, tau=float("inf"))
    with pytest.raises(ValueError):
        sol.SolConfig(enabled=True, start_percent=0.8, end_percent=0.2)
    with pytest.raises(ValueError):
        sol.SolConfig(enabled=True, sink_conditioning="unknown_mode")
    with pytest.raises(ValueError):
        sol.SolConfig(enabled=True, selector="bad_selector")
    with pytest.raises(ValueError):
        sol.SolConfig(enabled=True, plan_interval=0)

    # Legacy v1 Acklam migration parity
    off1 = sol.from_legacy(1.0)
    assert off1.enabled is False
    assert sol.from_legacy(0.0).enabled is False
    half = sol.from_legacy(0.5)
    assert half.enabled is True
    assert half.tau == pytest.approx(0.0, abs=1e-5)
    assert half.window_enabled is False
    assert half.min_sequence_length == 0
    assert half.sink_conditioning == "off"
    with pytest.raises(ValueError):
        sol.from_legacy(1.5)


# ── Test 13: AttentionBackend, CacheConfig, EngineConfig, QF_SERVER_URL ──────


def test_config_validation_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.ATTENTION_BACKENDS == ("auto", "int8", "i4xi8", "int4", "fp16")
    assert config.normalize_attention_backend(None) == "auto"
    assert config.normalize_attention_backend("INT4_PV8") == "i4xi8"
    assert config.normalize_attention_backend("sage") == "int8"
    assert config.normalize_attention_backend("fp16_native") == "fp16"
    assert config.normalize_attention_backend("native") == "fp16"
    assert config.normalize_attention_backend("flash") == "fp16"
    with pytest.raises(ValueError):
        config.normalize_attention_backend("nonexistent_backend")

    # CacheConfig boundaries
    cc = config.CacheConfig(step_cache=0.12, block_cache=0.05)
    assert cc.to_session_options() == {"step_cache_thresh": 0.12, "block_cache_thresh": 0.05}
    for bad in (-0.1, float("nan"), float("inf"), 101.0, True):
        with pytest.raises(ValueError):
            config.CacheConfig(step_cache=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            config.CacheConfig(block_cache=bad)  # type: ignore[arg-type]

    # EngineConfig 12-key serialization + bounds
    ec = config.EngineConfig(
        model_arch="auto",
        attention_backend="int4_pv8",
        offload_mode="block_offload",
        pinned_memory=True,
        vram_budget_mb=16384,
        device_id=1,
        producer_stream_mode="torch_current",
    )
    cd = ec.to_create_dict()
    assert cd["attention_backend"] == "i4xi8"
    assert cd["offload_mode"] == "block_offload"
    assert "device_id" not in cd
    assert "producer_stream_mode" not in cd

    with pytest.raises(ValueError):
        config.EngineConfig(offload_mode="invalid_mode")
    with pytest.raises(ValueError):
        config.EngineConfig(vram_budget_mb=-1)
    with pytest.raises(ValueError):
        config.EngineConfig(vram_budget_mb=config.MAX_VRAM_BUDGET_MB + 1)
    with pytest.raises(ValueError):
        config.EngineConfig(server_url="http://insecure.quantfunc.com")

    # QF_SERVER_URL non-HTTPS rejected
    monkeypatch.setenv("QF_SERVER_URL", "http://plaintext.quantfunc.com")
    with pytest.raises(ValueError):
        config.resolve_auth()


# ── Test 14: AuthConfig precedence, redaction, cross-platform atomic save ────


def test_auth_resolution_redaction_and_atomic_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_file = tmp_path / "secure_cfg" / "config.json"
    k_file = "qf_" + "1" * 64
    k_env = "qf_" + "2" * 64
    k_exp = "qf_" + "3" * 64

    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)

    # Save key atomically on POSIX -> parent 0o700, file 0o600
    saved = config.save_api_key(k_file, keyfile=key_file)
    assert Path(saved) == key_file.resolve()
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(key_file.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(key_file).st_mode) == 0o600

    # Priority: explicit > QUANTFUNC_API_KEY > config.json
    a1 = config.resolve_auth(keyfile=key_file)
    assert a1.api_key == k_file and a1.source == "config_file"

    monkeypatch.setenv("QUANTFUNC_API_KEY", k_env)
    a2 = config.resolve_auth(keyfile=key_file)
    assert a2.api_key == k_env and a2.source == "env"

    a3 = config.resolve_auth(api_key=k_exp, keyfile=key_file)
    assert a3.api_key == k_exp and a3.source == "explicit"

    # Redaction never exposes secret body in repr or validation error
    assert k_exp not in repr(a3)
    assert config.redact_api_key(k_exp) == "qf_3333...3333"
    bad_secret = "qf_NOT_A_VALID_SECRET_TOKEN_12345"
    with pytest.raises(ValueError) as exc_info:
        config.validate_api_key(bad_secret)
    assert bad_secret not in str(exc_info.value)

    # Atomic failure preserves old config.json and leaves no tmp files
    def _boom_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated replace error")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated replace error"):
        config.save_api_key(k_exp, keyfile=key_file)
    monkeypatch.undo()
    assert json.loads(key_file.read_text(encoding="utf-8"))["api_key"] == k_file
    assert [p for p in key_file.parent.iterdir() if ".tmp-" in p.name] == []

    # Windows mock branch (os.name == "nt", no O_NOFOLLOW, no fchmod)
    win_keyfile = tmp_path / "win_cfg" / "config.json"
    monkeypatch.setattr(config.os, "name", "nt")
    monkeypatch.delattr(config.os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(config.os, "fchmod", raising=False)
    monkeypatch.setattr(config.os, "O_BINARY", 0, raising=False)
    config.save_api_key(k_exp, keyfile=win_keyfile)
    assert json.loads(win_keyfile.read_text(encoding="utf-8"))["api_key"] == k_exp


# ── Test 15: LoRA pure-stdlib converter, refusals, LoRAManager cache & unload ─


def test_lora_converter_manager_and_unload(
    tmp_path: Path,
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload_a = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    payload_b = struct.pack("<4f", 5.0, 6.0, 7.0, 8.0)
    payload_te = struct.pack("<2f", 9.0, 10.0)

    # Kohya + BFL + TE keys -> canonical diffusers with TE dropped and bytes preserved
    kohya_bfl = _write_synthetic_safetensors(
        tmp_path / "kohya_bfl.safetensors",
        {
            "lora_unet_blocks_0_attn_wq.lora_down.weight": ("F32", [2, 2], payload_a),
            "lora_unet_blocks_0_attn_wq.lora_up.weight": ("F32", [2, 2], payload_b),
            "lora_unet_txtfusion_projector.lora_down.weight": ("F32", [2, 2], payload_a),
            "lora_te1_text_model_layers_0.lora_down.weight": ("F32", [2], payload_te),
        },
        metadata={"lora_adapter_metadata": json.dumps({"r": 8})},
    )
    out_st = tmp_path / "converted.safetensors"
    lora.convert_lora_file(kohya_bfl, out_st)
    hdr, blob = lora._read_safetensors(str(out_st))
    assert "transformer_blocks.0.attn.to_q.lora_A.weight" in hdr
    assert "transformer_blocks.0.attn.to_q.lora_B.weight" in hdr
    assert "text_fusion.projector.lora_A.weight" in hdr
    assert not any("lora_te" in k for k in hdr)
    b0, b1 = hdr["transformer_blocks.0.attn.to_q.lora_A.weight"]["data_offsets"]
    assert blob[b0:b1] == payload_a

    # PEFT adapter-name form + --model exact inverse
    ckpt = _write_synthetic_safetensors(
        tmp_path / "model_ckpt.safetensors",
        {"custom_block_x.sub_proj.weight": ("F32", [2, 2], payload_a)},
    )
    kohya_custom = _write_synthetic_safetensors(
        tmp_path / "kohya_custom.safetensors",
        {"lora_unet_custom_block_x_sub_proj.lora_down.weight": ("F32", [2, 2], payload_a)},
    )
    out_custom = tmp_path / "converted_custom.safetensors"
    lora.convert_lora_file(kohya_custom, out_custom, model_path=ckpt)
    hdr_c = checkpoint.sniff_safetensors_header(out_custom)
    assert "custom_block_x.sub_proj.lora_A.weight" in hdr_c

    # Fail-closed refusals: DoRA, LyCORIS, OFT, unmapped key, alpha_pattern on BFL rename
    for fname, bad_tensors, bad_meta in (
        ("dora.safetensors", {"blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], payload_a), "blocks.0.attn.to_q.lora_magnitude_vector": ("F32", [2], payload_te)}, None),
        ("lycoris.safetensors", {"blocks.0.attn.to_q.lokr_w1": ("F32", [2, 2], payload_a)}, None),
        ("oft.safetensors", {"blocks.0.attn.to_q.oft_blocks": ("F32", [2, 2], payload_a)}, None),
        ("unmapped.safetensors", {"blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], payload_a), "blocks.0.attn.to_q.diff": ("F32", [2, 2], payload_a)}, None),
        (
            "alpha_pat.safetensors",
            {"diffusion_model.txtfusion.projector.lora_A.weight": ("F32", [2, 2], payload_a)},
            {"lora_adapter_metadata": json.dumps({"r": 8, "alpha_pattern": {"txtfusion.projector": 4}})},
        ),
    ):
        p = _write_synthetic_safetensors(tmp_path / fname, bad_tensors, metadata=bad_meta)
        with pytest.raises(ValueError):
            lora.convert_lora_file(p, tmp_path / f"out_{fname}")

    # LoRAManager: converts once, hits cache on second load, closes open session, unload sends []
    eng = QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    eng.session_begin(512, 512, 4, (1, 16, 64), QF_DTYPE_BF16, {})
    assert eng.current_session is not None

    conv_calls = {"n": 0}
    real_conv = lora.convert_lora_file

    def spy_conv(*a: Any, **kw: Any) -> str:
        conv_calls["n"] += 1
        return real_conv(*a, **kw)

    monkeypatch.setattr(lora, "convert_lora_file", spy_conv)
    mgr = lora.LoRAManager(eng, cache_dir=tmp_path / "lora_cache")
    mgr.load_lora(kohya_bfl, scale=0.75)
    assert eng.current_session is None  # closed open session before qf_xfm_set_loras
    assert conv_calls["n"] == 1
    assert len(fake_qf_lib.loras_history[-1]) == 1
    assert fake_qf_lib.loras_history[-1][0]["scale"] == pytest.approx(0.75)

    # Second load hits disk cache without re-converting
    mgr.load_lora(kohya_bfl, scale=0.5)
    assert conv_calls["n"] == 1

    # Unload closes session and sends []
    eng.session_begin(512, 512, 4, (1, 16, 64), QF_DTYPE_BF16, {})
    mgr.unload_loras()
    assert eng.current_session is None
    assert fake_qf_lib.loras_history[-1] == []
    assert mgr.active_loras == ()
    eng.destroy()


# ── Test 16: AutoSessionTracker + SamplingSession 3-tier + BUSY retry ────────


def test_session_3tier_default_steps_and_busy_retry(fake_qf_lib: FakeQFLib) -> None:
    fake_qf_lib.busy_once = True
    eng = QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    tracker = session.AutoSessionTracker(eng, busy_retry_delay_s=0.0)
    assert tracker.tier == 2
    assert tracker.default_steps == session.DEFAULT_AUTO_SESSION_MAX_STEPS == 256

    with pytest.raises(ValueError):
        tracker.set_default_steps(0)
    with pytest.raises(ValueError):
        tracker.set_default_steps(-5)

    tracker.set_default_steps(12)
    assert tracker.default_steps == 12

    def open_fn(num_steps: int, opts: dict[str, Any]) -> Any:
        return eng.session_begin(512, 512, num_steps, (1, 64, 128), QF_DTYPE_BF16, opts)

    # Tier 2 first call hits busy_once -> retries and succeeds with num_steps=12
    step0, total0, key1 = tracker.resolve_step_and_session(0.9, ("g", 512), 16, {"attention_backend": "auto"}, open_fn)
    assert (step0, total0, key1) == (0, 12, 1)
    assert fake_qf_lib.sessions[-1]["num_steps"] == 12

    # Sequential split-CFG at same sigma reuses step_index=0 and assigns ctx_key=2
    step0_b, total0_b, key2 = tracker.resolve_step_and_session(0.9, ("g", 512), 16, {"attention_backend": "auto"}, open_fn)
    assert (step0_b, total0_b, key2) == (0, 12, 2)
    assert len(fake_qf_lib.sessions) == 1

    # Decreasing sigma advances step_index=1
    step1, _, _ = tracker.resolve_step_and_session(0.5, ("g", 512), 16, {"attention_backend": "auto"}, open_fn)
    assert step1 == 1
    assert len(fake_qf_lib.sessions) == 1

    # Increasing sigma triggers clean reopen
    step_new, _, _ = tracker.resolve_step_and_session(0.95, ("g", 512), 16, {"attention_backend": "auto"}, open_fn)
    assert step_new == 0
    assert len(fake_qf_lib.sessions) == 2

    # Geometry change triggers reopen
    tracker.resolve_step_and_session(0.8, ("g", 1024), 16, {"attention_backend": "auto"}, open_fn)
    assert len(fake_qf_lib.sessions) == 3

    # Dial change triggers reopen
    tracker.resolve_step_and_session(0.7, ("g", 1024), 16, {"attention_backend": "int8"}, open_fn)
    assert len(fake_qf_lib.sessions) == 4

    # Tier 1 overrides Tier 2
    tracker.close_if_open()
    tracker.set_staged_schedule(session.StagedSchedule(sigmas=(1.0, 0.5, 0.25, 0.0), num_steps=3, do_cfg=True))
    assert tracker.tier == 1
    st_t1, tot_t1, _ = tracker.resolve_step_and_session(0.5, ("g", 512), 16, {}, open_fn)
    assert (st_t1, tot_t1) == (1, 3)

    # Tier 3 overrides Tier 1 and guarantees session close on exception
    with pytest.raises(RuntimeError, match="user crash"):
        with session.SamplingSession(
            eng,
            tracker=tracker,
            width=512,
            height=512,
            num_steps=5,
            max_context_dims=(1, 64, 128),
            cond_dtype=QF_DTYPE_BF16,
            options={},
        ):
            assert tracker.tier == 3
            assert eng.current_session is not None
            _, tot_t3, _ = tracker.resolve_step_and_session(0.9, ("g", 512), 16, {}, open_fn)
            assert tot_t3 == 5
            raise RuntimeError("user crash")

    assert eng.current_session is None
    assert fake_qf_lib.sessions[-1]["ended"] is True
    eng.destroy()


def test_session_cursor_indexing_empty_sigmas_and_schedule_scale(fake_qf_lib: FakeQFLib) -> None:
    # StagedSchedule validation for timestep_scale and use_cursor_indexing
    for bad_scale in (0.0, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timestep_scale"):
            session.StagedSchedule(sigmas=(1.0, 0.0), num_steps=1, timestep_scale=bad_scale)  # type: ignore[arg-type]

    default_sched = session.StagedSchedule(sigmas=(1.0, 0.5, 0.0), num_steps=2)
    assert default_sched.timestep_scale is None
    assert default_sched.use_cursor_indexing is False

    eng = QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    tracker = session.AutoSessionTracker(eng, busy_retry_delay_s=0.0)

    def open_fn(num_steps: int, opts: dict[str, Any]) -> Any:
        return eng.session_begin(512, 512, num_steps, (1, 64, 128), QF_DTYPE_BF16, opts)

    # 1. Cursor indexing with empty sigmas (DDIMScheduler-style) + split-CFG at same cursor
    ddim_sched = session.StagedSchedule(sigmas=(), num_steps=4, timestep_scale=1000.0, use_cursor_indexing=True)
    tracker.set_staged_schedule(ddim_sched)
    assert tracker.step_cursor == 0

    with pytest.raises(ValueError, match="step_cursor"):
        tracker.set_step_cursor(True)  # type: ignore[arg-type]
    tracker.set_step_cursor(-5)
    assert tracker.step_cursor == 0

    ddim_indices: list[int] = []
    for i, sig in enumerate((0.75, 0.50, 0.25, 0.0)):
        tracker.set_step_cursor(i)
        s_idx, tot, _ = tracker.resolve_step_and_session(sig, ("g", 512), 16, {}, open_fn)
        assert tot == 4
        assert tracker.active_branch_count == 1
        ddim_indices.append(s_idx)
        # Second CFG branch at same step keeps identical step_index and bumps branch count
        s_idx_cfg, _, _ = tracker.resolve_step_and_session(sig, ("g", 512), 16, {}, open_fn)
        assert s_idx_cfg == s_idx
        assert tracker.active_branch_count == 2
    assert ddim_indices == [0, 1, 2, 3]
    assert len(fake_qf_lib.sessions) == 1

    # Overflow cursor clamps to eff_total - 1; close_if_open resets cursor to 0
    tracker.set_step_cursor(99)
    clamped_idx, _, _ = tracker.resolve_step_and_session(0.0, ("g", 512), 16, {}, open_fn)
    assert clamped_idx == 3
    tracker.close_if_open()
    assert tracker.step_cursor == 0

    # 2. HeunDiscreteScheduler-style EDM sigmas with duplicate predictor/corrector sigmas
    heun_sigmas = (25.146, 4.496, 4.496, 1.214, 1.214, 0.029, 0.029, 0.0)
    heun_sched = session.StagedSchedule(
        sigmas=heun_sigmas,
        num_steps=7,
        timestep_scale=1000.0,
        use_cursor_indexing=True,
    )
    tracker.set_staged_schedule(heun_sched)
    heun_norm_ts = (0.999, 0.666, 0.666, 0.333, 0.333, 0.0, 0.0)
    heun_indices: list[int] = []
    heun_branches: list[int] = []
    for i, sig in enumerate(heun_norm_ts):
        tracker.set_step_cursor(i)
        s_idx, tot, _ = tracker.resolve_step_and_session(sig, ("g", 512), 16, {}, open_fn)
        assert tot == 7
        heun_indices.append(s_idx)
        heun_branches.append(tracker.active_branch_count)
    assert heun_indices == [0, 1, 2, 3, 4, 5, 6]
    # Duplicate sigma across predictor/corrector steps must NOT be misclassified as split-CFG
    assert heun_branches == [1, 1, 1, 1, 1, 1, 1]

    # on_session_closed & set_schedule reset cursor to 0
    tracker.set_step_cursor(5)
    tracker.on_session_closed()
    assert tracker.step_cursor == 0
    tracker.set_step_cursor(3)
    tracker.set_schedule(session.StagedSchedule(sigmas=(), num_steps=4, use_cursor_indexing=False))
    assert tracker.step_cursor == 0

    # 3. Direct empty-sigmas StagedSchedule WITHOUT use_cursor_indexing falls back monotonically
    fallback_indices: list[int] = []
    for sig in (0.75, 0.75, 0.50, 0.25, 0.0):
        s_idx, tot, _ = tracker.resolve_step_and_session(sig, ("g", 512), 16, {}, open_fn)
        assert tot == 4
        fallback_indices.append(s_idx)
    assert fallback_indices == [0, 0, 1, 2, 3]

    # 4. FlowMatch 4-step sigmas with final 0.001 maps to exact [0, 1, 2, 3]
    tracker.close_if_open()
    fm_sched = session.StagedSchedule(
        sigmas=(1.0, 0.667, 0.334, 0.001, 0.0),
        num_steps=4,
        timestep_scale=1000.0,
        use_cursor_indexing=False,
    )
    tracker.set_staged_schedule(fm_sched)
    fm_indices = [
        tracker.resolve_step_and_session(sig, ("g", 512), 16, {}, open_fn)[0]
        for sig in (1.0, 0.667, 0.334, 0.001)
    ]
    assert fm_indices == [0, 1, 2, 3]

    eng.destroy()


# ── Test 17: Registry 5th model extensibility + Presets + detect_model_arch ──


def test_registry_5th_model_and_presets(tmp_path: Path) -> None:
    # All 20 bundled presets load cleanly including frame_grid, default_fps & modality fields
    arches = checkpoint.list_bundled_presets()
    assert set(arches) == {
        "krea2",
        "qwenimage21",
        "ltx25",
        "minimax_h3",
        "minimax_h3_image",
        "moss_image",
        "flux2",
        "flux3",
        "qwen_image",
        "wan",
        "scail2",
        "ideogram46",
        "zimage",
        "fibo2",
        "pssr",
        "seedvr2",
        "relayvsr",
        "flashvsr",
        "kandinsky_imagesr",
        "kandinsky_vsr",
    }

    h3 = checkpoint.PresetMetadata.from_arch("minimax_h3")
    assert h3.spatial_compression == 16
    assert h3.default_fps == 24.0
    assert h3.frame_grid is not None
    assert h3.frames_from_latent_t(2) == 5
    assert h3.frames_from_latent_t(7) == 22
    assert h3.default_quality_ratio == 0.8

    ltx = checkpoint.PresetMetadata.from_arch("ltx25")
    assert ltx.spatial_compression == 32
    assert ltx.temporal_compression == 8
    assert ltx.audio_latent_channels == 8
    assert ltx.audio_mel_bins == 16

    # Sibling non-transformer repo metadata config.json must NOT shadow bundled transformer config
    meta_dir = tmp_path / "repo_meta"
    meta_dir.mkdir()
    w_meta = meta_dir / "krea2-quantfunc.safetensors"
    w_meta.write_bytes(b"stub")
    (meta_dir / "config.json").write_text('{"framework": "pytorch"}', encoding="utf-8")
    cfg_meta, path_meta = checkpoint.resolve_transformer_config("krea2", weights_path=w_meta)
    assert cfg_meta["in_channels"] == 64
    assert "presets" in path_meta

    # Partial sibling transformer config merges bundled defaults while preserving overrides
    part_dir = tmp_path / "repo_partial"
    part_dir.mkdir()
    w_part = part_dir / "krea2-quantfunc.safetensors"
    w_part.write_bytes(b"stub")
    (part_dir / "config.json").write_text('{"num_layers": 30}', encoding="utf-8")
    cfg_part, _ = checkpoint.resolve_transformer_config("krea2", weights_path=w_part)
    assert cfg_part["num_layers"] == 30
    assert cfg_part["in_channels"] == 64
    assert ltx.frames_from_latent_t(16) == 121

    qi = checkpoint.PresetMetadata.from_arch("qwenimage21")
    assert qi.default_quality_ratio == 0.85

    k2 = checkpoint.PresetMetadata.from_arch("krea2")
    assert k2.default_quality_ratio == 0.8

    # Auto-detection across filename hints and config dicts
    assert registry.detect_model_arch("my-krea2-quantfunc-int4.safetensors") == "krea2"
    assert registry.detect_model_arch({"_class_name": "QwenImage21Transformer2DModel"}) == "qwenimage21"
    assert registry.detect_model_arch({"image_model": "minimax_h3"}) == "minimax_h3"
    assert registry.detect_model_arch({"_class_name": "AVTransformer3DModel"}) == "ltx25"

    # Unrecognizable input fails closed
    with pytest.raises(ValueError, match="Unable to detect"):
        registry.detect_model_arch("completely_unknown_weights.safetensors")

    # Register 5th custom model with default_config_path & engine_arch="auto"
    custom_cfg = tmp_path / "custom5_config.json"
    custom_cfg.write_text(json.dumps({"_class_name": "Custom5Transformer", "in_channels": 16}), encoding="utf-8")

    @registry.register_model(
        "custom5",
        transformer_classes=("Custom5Transformer",),
        file_hints=("*custom5*",),
        default_config_path=custom_cfg,
        engine_arch="auto",
    )
    class _Custom5Model:
        pass

    try:
        assert "custom5" in registry.list_registered_models()
        spec = registry.get_model_spec("custom5")
        assert spec.engine_arch == "auto"
        assert spec.default_config_path == custom_cfg
        assert registry.get_model_class("custom5") is _Custom5Model
        assert registry.detect_model_arch("weights-custom5-v1.safetensors") == "custom5"
        assert registry.detect_model_arch({"_class_name": "Custom5Transformer"}) == "custom5"
        cfg_dict, cfg_path = checkpoint.resolve_transformer_config(default_config_path=spec.default_config_path)
        assert cfg_dict["in_channels"] == 16
        assert Path(cfg_path) == custom_cfg.resolve()
    finally:
        registry.unregister_model("custom5")


# ── Test 18 (Mutation M2): Breaking L1 rules must turn assertions red ────────


def test_mutation_l1_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    dora_file = _write_synthetic_safetensors(
        tmp_path / "m2_dora.safetensors",
        {
            "blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], payload),
            "blocks.0.attn.to_q.lora_magnitude_vector": ("F32", [2], payload[:8]),
        },
    )

    # M2a: DoRA refusal works normally; mutating unsupported_lora_kind to None breaks refusal
    with pytest.raises(ValueError, match="DoRA"):
        lora.convert_lora_file(dora_file, tmp_path / "out1.safetensors")
    monkeypatch.setattr(lora, "unsupported_lora_kind", lambda keys: None)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(ValueError, match="DoRA"):
            lora.convert_lora_file(dora_file, tmp_path / "out2.safetensors")
    monkeypatch.undo()

    # M2b: SolConfig start_percent > end_percent refusal; mutating __post_init__ breaks refusal
    with pytest.raises(ValueError):
        sol.SolConfig(enabled=True, start_percent=0.9, end_percent=0.1)
    monkeypatch.setattr(sol.SolConfig, "__post_init__", lambda self: None)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(ValueError):
            sol.SolConfig(enabled=True, start_percent=0.9, end_percent=0.1)
    monkeypatch.undo()

    # M2c: save_api_key POSIX 0o600 enforcement; mutating fchmod to 0o644 breaks security check
    if os.name == "posix":
        kf = tmp_path / "m2_key" / "config.json"
        valid_k = "qf_" + "a" * 64
        config.save_api_key(valid_k, keyfile=kf)
        assert stat.S_IMODE(os.stat(kf).st_mode) == 0o600

        real_fchmod = os.fchmod
        monkeypatch.setattr(os, "fchmod", lambda fd, mode: real_fchmod(fd, 0o644))
        kf2 = tmp_path / "m2_key2" / "config.json"
        config.save_api_key(valid_k, keyfile=kf2)
        with pytest.raises(AssertionError):
            assert stat.S_IMODE(os.stat(kf2).st_mode) == 0o600

    # M2d: Disabling cursor indexing on Heun EDM sigmas breaks monotonic [0..6] step indexing
    heun_sigmas = (25.146, 4.496, 4.496, 1.214, 1.214, 0.029, 0.029, 0.0)
    mut_lib = FakeQFLib()
    mut_eng = QFEngineHandle.create(mut_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    try:
        mut_tracker = session.AutoSessionTracker(mut_eng, busy_retry_delay_s=0.0)
        mut_tracker.set_staged_schedule(
            session.StagedSchedule(
                sigmas=heun_sigmas,
                num_steps=7,
                timestep_scale=1000.0,
                use_cursor_indexing=False,  # MUTATION: cursor indexing disabled on EDM sigmas
            )
        )

        def _open(n: int, opts: dict[str, Any]) -> Any:
            return mut_eng.session_begin(512, 512, n, (1, 64, 128), QF_DTYPE_BF16, opts)

        mut_indices = []
        for idx, sig in enumerate((0.999, 0.666, 0.666, 0.333, 0.333, 0.0, 0.0)):
            mut_tracker.set_step_cursor(idx)
            mut_indices.append(mut_tracker.resolve_step_and_session(sig, ("g", 512), 16, {}, _open)[0])
        with pytest.raises(AssertionError):
            assert mut_indices == [0, 1, 2, 3, 4, 5, 6]
    finally:
        mut_eng.destroy()


# ── Test 36: SolConfig.from_dict / to_dict 18-field roundtrip & strict validation ──


def test_sol_from_dict_roundtrip_and_strict_validation() -> None:
    cfg = sol.SolConfig(
        enabled=True,
        tau=1.25,
        selector="meansim",
        window_enabled=True,
        start_percent=0.15,
        end_percent=0.85,
        sigma_start=0.9,
        sigma_end=0.1,
        min_sequence_length=8192,
        sink_conditioning="exact_kv",
        first_layers_dense=2,
        first_steps_dense=1,
        first_steps_dense_frac=0.25,
        plan_interval=3,
        auto_dense_guard=True,
        require_permute=False,
        top_p=0.92,
        cdf=0.96,
    )
    as_dict = cfg.to_dict()
    assert len(as_dict) == 24
    assert sol.SolConfig.from_dict(as_dict) == cfg
    assert sol.SolConfig.from_dict(json.loads(json.dumps(as_dict))) == cfg
    assert sol.SolConfig.from_dict({}) == sol.SolConfig()

    # Wire alias min_tokens -> min_sequence_length (alone or matching canonical)
    via_alias = sol.SolConfig.from_dict({"enabled": True, "min_tokens": 4096})
    assert via_alias.enabled is True
    assert via_alias.min_sequence_length == 4096
    matching = sol.SolConfig.from_dict({"min_tokens": 4096, "min_sequence_length": 4096})
    assert matching.min_sequence_length == 4096

    # Fail-closed refusals
    for bad in (
        {"min_tokens": 4096, "min_sequence_length": 8192},
        {"min_tokens": True},
        {"min_tokens": True, "min_sequence_length": 1},
        {"enabled": True, "foo": 1},
        {1: "bad_key"},
        {"enabled": True, "tau": float("nan")},
        {"enabled": True, "tau": float("inf")},
        {"enabled": True, "start_percent": 0.9, "end_percent": 0.2},
        {"enabled": True, "sigma_start": 0.8},
    ):
        with pytest.raises(ValueError):
            sol.SolConfig.from_dict(bad)  # type: ignore[arg-type]

    for non_mapping in (None, [("enabled", True)], "invalid", 42):
        with pytest.raises(ValueError):
            sol.SolConfig.from_dict(non_mapping)  # type: ignore[arg-type]


# ── Test 37: RuntimeOverrides pure-stdlib, UNSET vs None, aliases & refusals ──


def test_runtime_overrides_aliases_unset_and_refusals() -> None:
    # Pure-stdlib / zero-torch verification in isolated subprocess
    repo_root = Path(__file__).resolve().parent.parent
    probe = """
import sys
for mod in ("diffusers", "transformers", "accelerate", "huggingface_hub", "modelscope", "fastapi", "uvicorn", "torch"):
    sys.modules[mod] = None
from quantfunc.core.overrides import RuntimeOverrides, UNSET, VALID_SAMPLERS
from quantfunc.core.sol import SolConfig
assert VALID_SAMPLERS == ("res_multistep", "euler", "lcm")
ov = RuntimeOverrides.from_dict({
    "fbcache": 0.05,
    "stepcache": 0.1,
    "sol": {"enabled": True, "min_tokens": 4096},
    "loras": [{"name": "style", "scale": 0.8}],
    "sampler": "euler",
})
assert ov.block_cache == 0.05 and ov.step_cache == 0.1
assert isinstance(ov.sol, SolConfig) and ov.sol.min_sequence_length == 4096
assert ov.sampler == "euler"
assert ov.to_dict()["sampler"] == "euler"
assert ov.quality_enhance is UNSET
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # UNSET sentinel invariants
    assert bool(overrides.UNSET) is False
    assert repr(overrides.UNSET) == "UNSET"
    assert overrides.UNSET is not None
    assert copy.copy(overrides.UNSET) is overrides.UNSET
    assert copy.deepcopy(overrides.UNSET) is overrides.UNSET
    assert type(overrides.UNSET)() is overrides.UNSET

    # Empty & from_any behavior
    empty = overrides.RuntimeOverrides.from_dict({})
    assert empty.is_empty() is True
    assert empty.to_dict() == {}
    assert empty.sol is overrides.UNSET
    assert empty.loras is overrides.UNSET
    assert empty.sampler is overrides.UNSET
    assert overrides.RuntimeOverrides.from_any(None) == empty
    assert overrides.RuntimeOverrides.from_any(overrides.UNSET) == empty  # type: ignore[arg-type]
    assert overrides.RuntimeOverrides.from_any(empty) is empty

    # Explicit sol=None vs UNSET; explicit loras=[] vs UNSET
    sol_off = overrides.RuntimeOverrides.from_dict({"sol": None})
    assert sol_off.sol is None
    assert sol_off.sol is not overrides.UNSET
    assert sol_off.is_empty() is False
    assert sol_off.to_dict() == {"sol": None}
    assert overrides.RuntimeOverrides.from_dict(sol_off.to_dict()) == sol_off

    clear_loras = overrides.RuntimeOverrides.from_dict({"loras": []})
    assert clear_loras.loras == ()
    assert clear_loras.to_dict() == {"loras": []}

    # Aliases (fbcache/stepcache, matching canonical, attention aliases, LoRA formats)
    full = overrides.RuntimeOverrides.from_dict(
        {
            "quality_enhance": True,
            "fbcache": 0.05,
            "block_cache": 0.05,
            "stepcache": 0.12,
            "step_cache": 0.12,
            "sol": {"enabled": True, "tau": 1.3, "min_tokens": 2048},
            "attention_backend": "int4_pv8",
            "loras": [
                "a.safetensors",
                ["b.safetensors", 0.75],
                ("c.safetensors", -0.25),
                {"name": "style_alias", "scale": 0.6},
                {"path": "same", "name": "same", "scale": 1.0},
            ],
            "default_steps": 24,
            "sampler": "euler",
        }
    )
    assert full.quality_enhance is True
    assert full.block_cache == pytest.approx(0.05)
    assert full.step_cache == pytest.approx(0.12)
    assert isinstance(full.sol, sol.SolConfig) and full.sol.min_sequence_length == 2048
    assert full.attention_backend == "i4xi8"
    assert full.default_steps == 24
    assert full.sampler == "euler"
    assert full.loras == (
        lora.LoRAEntry("a.safetensors", 1.0),
        lora.LoRAEntry("b.safetensors", 0.75),
        lora.LoRAEntry("c.safetensors", -0.25),
        lora.LoRAEntry("style_alias", 0.6),
        lora.LoRAEntry("same", 1.0),
    )
    assert overrides.RuntimeOverrides.from_dict(full.to_dict()) == full
    for valid_sampler in ("euler", "res_multistep", "lcm"):
        s_ov = overrides.RuntimeOverrides.from_dict({"sampler": valid_sampler})
        assert s_ov.is_empty() is False
        assert s_ov.to_dict() == {"sampler": valid_sampler}
        assert overrides.RuntimeOverrides.from_dict(s_ov.to_dict()) == s_ov
    assert overrides.RuntimeOverrides.from_dict({"attention_backend": "sage"}).attention_backend == "int8"
    assert overrides.RuntimeOverrides.from_dict({"attention_backend": "flash"}).attention_backend == "fp16"

    # Partial to_dict omits UNSET fields
    partial = overrides.RuntimeOverrides(quality_enhance=False, block_cache=0.04)
    assert partial.to_dict() == {"quality_enhance": False, "block_cache": 0.04}

    # Fail-closed refusals
    bad_payloads: list[Any] = [
        {"unknown_dial": 1},
        {1: "non_string_key"},
        {"fbcache": 0.05, "block_cache": 0.1},
        {"stepcache": 0.1, "step_cache": 0.2},
        {"fbcache": True, "block_cache": 1.0},
        {"quality_enhance": None},
        {"quality_enhance": 1},
        {"quality_enhance": "true"},
        {"block_cache": None},
        {"block_cache": -0.1},
        {"block_cache": 100.1},
        {"block_cache": True},
        {"block_cache": float("nan")},
        {"block_cache": float("inf")},
        {"step_cache": None},
        {"step_cache": -1.0},
        {"step_cache": False},
        {"step_cache": float("nan")},
        {"sol": True},
        {"sol": 1},
        {"sol": "enabled"},
        {"sol": ["bad"]},
        {"sol": {"unknown": 1}},
        {"attention_backend": None},
        {"attention_backend": ""},
        {"attention_backend": "   "},
        {"attention_backend": "int8\x00"},
        {"attention_backend": "nonexistent"},
        {"default_steps": None},
        {"default_steps": 0},
        {"default_steps": -5},
        {"default_steps": True},
        {"default_steps": 4.5},
        {"loras": None},
        {"loras": "a.safetensors"},
        {"loras": ""},
        {"loras": b"a.safetensors"},
        {"loras": {"path": "a.safetensors"}},
        {"loras": [123]},
        {"loras": [("only_one",)]},
        {"loras": [("a.safetensors", 1.0, "extra")]},
        {"loras": [("a.safetensors", True)]},
        {"loras": [("a.safetensors", float("nan"))]},
        {"loras": [("a.safetensors", float("inf"))]},
        {"loras": ["a\x00b.safetensors"]},
        {"loras": [{"scale": 0.5}]},
        {"loras": [{"path": "a", "name": "b"}]},
        {"loras": [{"path": "a", "extra": 1}]},
        {"loras": [{"name": "a\x00b"}]},
        {"loras": [{"path": "a", "scale": None}]},
        {"sampler": None},
        {"sampler": "bogus"},
        {"sampler": ""},
        {"sampler": True},
        {"sampler": 123},
    ]
    for bad in bad_payloads:
        with pytest.raises(ValueError, match="."):
            overrides.RuntimeOverrides.from_dict(bad)

    for non_map in (123, ["a"], "str"):
        with pytest.raises(ValueError):
            overrides.RuntimeOverrides.from_dict(non_map)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            overrides.RuntimeOverrides.from_any(non_map)  # type: ignore[arg-type]


# ── Test 38: LoRAManager O(1) stat-cached no-op, scale-only hit, invalidation & force ──


def test_lora_manager_o1_noop_invalidation_and_force(
    tmp_path: Path,
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    lora_a = _write_synthetic_safetensors(
        tmp_path / "lora_a.safetensors",
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw),
            "transformer_blocks.0.attn.to_q.lora_B.weight": ("F32", [2, 2], raw),
        },
    )
    lora_link = tmp_path / "lora_a_symlink.safetensors"
    lora_link.symlink_to(lora_a)

    eng = QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    hdr_calls = {"n": 0}
    rebind_calls = {"n": 0}
    real_read_hdr = lora._read_safetensors_header

    def spy_read_hdr(path: str) -> dict[str, Any]:
        hdr_calls["n"] += 1
        return real_read_hdr(path)

    def spy_before_rebind() -> None:
        rebind_calls["n"] += 1
        eng.end_session_if_open()

    monkeypatch.setattr(lora, "_read_safetensors_header", spy_read_hdr)
    mgr = lora.LoRAManager(
        eng,
        cache_dir=tmp_path / "lora_cache",
        lora_registry={"alias_a": lora_a},
        on_before_rebind=spy_before_rebind,
    )

    try:
        # 1. Empty unload / set_loras([]) on already-empty manager is O(1) no-op
        eng.session_begin(512, 512, 4, (1, 16, 64), QF_DTYPE_BF16, {})
        mgr.unload_loras()
        mgr.set_loras([])
        assert eng.current_session is not None
        assert hdr_calls["n"] == 0
        assert rebind_calls["n"] == 0
        assert len(fake_qf_lib.loras_history) == 0

        # 2. First bind reads header, triggers on_before_rebind, calls qf_xfm_set_loras
        mgr.set_loras([(lora_a, 0.8)])
        assert eng.current_session is None
        assert hdr_calls["n"] == 1
        assert rebind_calls["n"] == 1
        assert len(fake_qf_lib.loras_history) == 1

        # 3. Identical stack via direct path, symlink, relative path, and registry alias -> O(1) no-op
        eng.session_begin(512, 512, 4, (1, 16, 64), QF_DTYPE_BF16, {})
        mgr.set_loras([(lora_a, 0.8)])
        mgr.set_loras([(lora_link, 0.8)])
        mgr.set_loras([{"name": "alias_a", "scale": 0.8}])
        monkeypatch.chdir(tmp_path)
        mgr.set_loras([(Path("lora_a.safetensors"), 0.8)])
        assert eng.current_session is not None  # Session never closed!
        assert hdr_calls["n"] == 1
        assert rebind_calls["n"] == 1
        assert len(fake_qf_lib.loras_history) == 1

        # 4. Scale-only change -> 0 header reads (hits _prepared_cache), triggers rebind + qf_xfm_set_loras
        mgr.set_loras([(lora_a, 0.5)])
        assert eng.current_session is None
        assert hdr_calls["n"] == 1
        assert rebind_calls["n"] == 2
        assert len(fake_qf_lib.loras_history) == 2
        assert fake_qf_lib.loras_history[-1][0]["scale"] == pytest.approx(0.5)

        # 5. In-place disk modification (mtime_ns / size change) invalidates cache & re-reads header
        raw2 = struct.pack("<8f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        _write_synthetic_safetensors(
            lora_a,
            {
                "transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 4], raw2),
                "transformer_blocks.0.attn.to_q.lora_B.weight": ("F32", [4, 2], raw2),
            },
        )
        old_st = os.stat(lora_a)
        os.utime(lora_a, ns=(old_st.st_atime_ns, old_st.st_mtime_ns + 10_000_000))
        mgr.set_loras([(lora_a, 0.5)])
        assert hdr_calls["n"] == 2
        assert rebind_calls["n"] == 3
        assert len(fake_qf_lib.loras_history) == 3

        # 6. Atomic replacement via os.replace (new inode, even with identical size & mtime_ns!) invalidates
        st_before = os.stat(lora_a)
        replacement = _write_synthetic_safetensors(
            tmp_path / "lora_a_replacement.safetensors",
            {
                "transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 4], raw2),
                "transformer_blocks.0.attn.to_q.lora_B.weight": ("F32", [4, 2], raw2),
            },
        )
        os.utime(replacement, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
        os.replace(replacement, lora_a)
        assert os.stat(lora_a).st_ino != st_before.st_ino
        mgr.set_loras([(lora_a, 0.5)])
        assert hdr_calls["n"] == 3
        assert rebind_calls["n"] == 4
        assert len(fake_qf_lib.loras_history) == 4

        # 7. force=True bypasses both stack cache and _prepared_cache
        mgr.set_loras([(lora_a, 0.5)], force=True)
        assert hdr_calls["n"] == 4
        assert rebind_calls["n"] == 5
        assert len(fake_qf_lib.loras_history) == 5

        # 8. Direct handle bypass (handle.set_loras([])) detected via applied_lora_sig cross-check
        eng.set_loras([])
        assert len(fake_qf_lib.loras_history) == 6
        mgr.set_loras([(lora_a, 0.5)])
        assert len(fake_qf_lib.loras_history) == 7

        # 9. unload_loras sends [] once, then becomes O(1) no-op; unload_loras(force=True) forces call
        mgr.unload_loras()
        assert len(fake_qf_lib.loras_history) == 8
        assert fake_qf_lib.loras_history[-1] == []
        mgr.unload_loras()
        mgr.set_loras([])
        assert len(fake_qf_lib.loras_history) == 8
        mgr.unload_loras(force=True)
        assert len(fake_qf_lib.loras_history) == 9

        # 10. Native qf_xfm_set_loras failure clears _bound_stack_sig so retry is NEVER skipped
        mgr.set_loras([(lora_a, 0.5)])
        assert len(fake_qf_lib.loras_history) == 10
        orig_set = fake_qf_lib.qf_xfm_set_loras._fn

        def _fail_once(xfm: Any, payload: Any) -> int:
            return fake_qf_lib._fail(QF_ERR_INTERNAL, "injected lora bind failure")

        fake_qf_lib.qf_xfm_set_loras._fn = _fail_once
        with pytest.raises(RuntimeError, match="injected lora bind failure"):
            mgr.set_loras([(lora_a, 0.9)])
        assert mgr._bound_stack_sig is None

        fake_qf_lib.qf_xfm_set_loras._fn = orig_set
        # Retrying previously bound scale (0.5) MUST still rebind because cache was cleared on error
        mgr.set_loras([(lora_a, 0.5)])
        assert len(fake_qf_lib.loras_history) == 11
    finally:
        eng.destroy()


# ── Test 39: LoRA registry & allowed_lora_roots LFI / path traversal defense ──


def test_lora_registry_and_allowed_roots_lfi_defense(
    tmp_path: Path,
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    root = tmp_path / "loras"
    sub = root / "sub"
    sub.mkdir(parents=True)
    sibling_evil = tmp_path / "loras_evil"
    sibling_evil.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    good_file = _write_synthetic_safetensors(
        sub / "good.safetensors",
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw),
            "transformer_blocks.0.attn.to_q.lora_B.weight": ("F32", [2, 2], raw),
        },
    )
    evil_sibling_file = _write_synthetic_safetensors(
        sibling_evil / "evil.safetensors",
        {"transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw)},
    )
    outside_secret = _write_synthetic_safetensors(
        outside / "secret.safetensors",
        {"transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw)},
    )

    sym_inside_ok = root / "sym_good.safetensors"
    sym_inside_ok.symlink_to(good_file)
    sym_escape_existing = root / "sym_escape_existing.safetensors"
    sym_escape_existing.symlink_to(outside_secret)
    sym_escape_missing = root / "sym_escape_missing.safetensors"
    sym_escape_missing.symlink_to(outside / "does_not_exist.safetensors")

    # Positive resolution: alias, inside root, and symlink staying inside root
    assert (
        lora.resolve_lora_path(
            "style",
            lora_registry={"style": good_file},
            allowed_lora_roots=[root],
            strict_registry=True,
        )
        == os.path.realpath(good_file)
    )
    assert lora.resolve_lora_path(good_file, allowed_lora_roots=[root]) == os.path.realpath(good_file)
    assert lora.resolve_lora_path(sym_inside_ok, allowed_lora_roots=[root]) == os.path.realpath(good_file)

    # All 6 attack vectors fail closed BEFORE os.stat/open (zero existence oracle!)
    traversal_existing = str(root / ".." / "outside" / "secret.safetensors")
    traversal_missing = str(root / ".." / "outside" / "nonexistent.safetensors")
    sibling_missing = str(sibling_evil / "missing.safetensors")

    eng = QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    mgr = lora.LoRAManager(
        eng,
        cache_dir=tmp_path / "cache",
        lora_registry={"style": good_file, "bad_alias": outside_secret},
        allowed_lora_roots=[root],
        strict_registry=False,
    )
    stat_targets: list[str] = []
    hdr_reads = {"n": 0}
    real_stat = lora.os.stat
    real_hdr = lora._read_safetensors_header

    def spy_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        stat_targets.append(os.fspath(path))
        return real_stat(path, *args, **kwargs)

    def spy_hdr(path: str) -> dict[str, Any]:
        hdr_reads["n"] += 1
        return real_hdr(path)

    monkeypatch.setattr(lora.os, "stat", spy_stat)
    monkeypatch.setattr(lora, "_read_safetensors_header", spy_hdr)

    try:
        for attack in (
            traversal_existing,
            traversal_missing,
            str(evil_sibling_file),
            sibling_missing,
            str(sym_escape_existing),
            str(sym_escape_missing),
            str(root),
            str(root / "."),
            "bad_alias",
        ):
            stat_targets.clear()
            with pytest.raises(PermissionError):
                mgr.set_loras([attack])
            assert stat_targets == [], f"Existence oracle: os.stat called for rejected vector {attack!r}"
            assert hdr_reads["n"] == 0

        # NUL byte rejected with ValueError
        with pytest.raises(ValueError):
            lora.resolve_lora_path(f"{root}/bad\x00.safetensors", allowed_lora_roots=[root])

        # strict_registry=True rejects unregistered path even inside allowed_lora_roots
        mgr.configure_policy(strict_registry=True)
        stat_targets.clear()
        with pytest.raises(PermissionError):
            mgr.set_loras([str(good_file)])
        assert stat_targets == []
        # Registered alias still allowed
        mgr.set_loras(["style"])
        assert len(fake_qf_lib.loras_history) == 1

        # Inside-root nonexistent file and inside-root directory raise FileNotFoundError (404)
        mgr.configure_policy(strict_registry=False)
        with pytest.raises(FileNotFoundError):
            mgr.set_loras([str(root / "missing_inside.safetensors")])
        with pytest.raises(FileNotFoundError):
            mgr.set_loras([str(sub)])

        # Bare string allowed_lora_roots rejected (prevents char-by-char '/' root bug); empty list denies all
        with pytest.raises(ValueError):
            lora.resolve_lora_path(good_file, allowed_lora_roots=str(root))  # type: ignore[arg-type]
        with pytest.raises(PermissionError):
            lora.resolve_lora_path(good_file, allowed_lora_roots=[])
    finally:
        eng.destroy()


# ── Test 40 (Mutation Arm M7): L1 security, stat invalidation & strict-keys mutations ──


def test_mutation_m7_overrides_and_lora_security(
    tmp_path: Path,
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    root = tmp_path / "loras"
    root.mkdir()
    sibling = tmp_path / "loras_evil"
    sibling.mkdir()
    evil_file = _write_synthetic_safetensors(
        sibling / "x.safetensors",
        {"transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw)},
    )
    good_file = _write_synthetic_safetensors(
        root / "good.safetensors",
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw),
            "transformer_blocks.0.attn.to_q.lora_B.weight": ("F32", [2, 2], raw),
        },
    )

    # M7a: Replacing commonpath with naive str.startswith breaks sibling-prefix LFI rejection
    with pytest.raises(PermissionError):
        lora.resolve_lora_path(evil_file, allowed_lora_roots=[root])

    real_commonpath = os.path.commonpath

    def _naive_startswith_commonpath(paths: list[str]) -> str:
        if len(paths) == 2 and paths[1].startswith(paths[0]):
            return paths[0]
        return real_commonpath(paths)

    monkeypatch.setattr(lora.os.path, "commonpath", _naive_startswith_commonpath)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(PermissionError):
            lora.resolve_lora_path(evil_file, allowed_lora_roots=[root])
    monkeypatch.undo()

    # M7b: Ignoring mtime_ns/size/ino (constant stat fingerprint) breaks disk-modification invalidation
    eng = QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    try:
        mgr = lora.LoRAManager(eng, cache_dir=tmp_path / "cache")
        mgr.set_loras([(good_file, 0.8)])
        assert len(fake_qf_lib.loras_history) == 1

        # Rewrite file on disk -> production code invalidates and rebinds
        raw2 = struct.pack("<8f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        _write_synthetic_safetensors(
            good_file,
            {
                "transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 4], raw2),
                "transformer_blocks.0.attn.to_q.lora_B.weight": ("F32", [4, 2], raw2),
            },
        )
        st_cur = os.stat(good_file)
        os.utime(good_file, ns=(st_cur.st_atime_ns, st_cur.st_mtime_ns + 5_000_000))
        mgr.set_loras([(good_file, 0.8)])
        assert len(fake_qf_lib.loras_history) == 2

        # Mutate os.stat so (mtime_ns, size, ino) appear constant -> disk change fails to rebind!
        frozen_st = os.stat(good_file)
        monkeypatch.setattr(lora.os, "stat", lambda path: frozen_st)
        _write_synthetic_safetensors(
            good_file,
            {
                "transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw),
                "transformer_blocks.0.attn.to_q.lora_B.weight": ("F32", [2, 2], raw),
            },
        )
        mgr.set_loras([(good_file, 0.8)])
        with pytest.raises(AssertionError):
            assert len(fake_qf_lib.loras_history) == 3
        monkeypatch.undo()
    finally:
        eng.destroy()

    # M7c: Dropping unknown-key rejection in RuntimeOverrides.from_dict turns refusal assertion red
    with pytest.raises(ValueError, match="Unknown"):
        overrides.RuntimeOverrides.from_dict({"unknown_dial": 1})

    orig_from_dict = overrides.RuntimeOverrides.from_dict.__func__

    def _permissive_from_dict(cls: type[overrides.RuntimeOverrides], data: dict[str, Any]) -> overrides.RuntimeOverrides:
        filtered = {k: v for k, v in data.items() if k in overrides._ALLOWED_KEYS}
        return orig_from_dict(cls, filtered)

    monkeypatch.setattr(overrides.RuntimeOverrides, "from_dict", classmethod(_permissive_from_dict))
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(ValueError):
            overrides.RuntimeOverrides.from_dict({"unknown_dial": 1})
    monkeypatch.undo()


# ── Test 41 (U-C03): producer_stream_mode default "torch_current" & cudaStreamLegacy (0x1) ──


def test_producer_stream_mode_default_and_legacy_sentinel(
    tmp_path: Path,
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from quantfunc.models import QuantFuncKrea2Transformer2DModel
    from quantfunc.native.handle import CREATE_CONFIG_ALLOWLIST

    # 1. EngineConfig default is "torch_current" and to_create_dict() stays strictly within 13-key allowlist
    ec_default = config.EngineConfig()
    assert ec_default.producer_stream_mode == "torch_current"
    assert ec_default.keep_host_backup is None
    cd_default = ec_default.to_create_dict()
    assert set(cd_default.keys()).issubset(CREATE_CONFIG_ALLOWLIST)
    assert "producer_stream_mode" not in cd_default
    assert "keep_host_backup" not in cd_default
    assert len(CREATE_CONFIG_ALLOWLIST) == 23
    for policy in ("auto", "off", "on"):
        cd_khb = config.EngineConfig(keep_host_backup=policy).to_create_dict()
        assert cd_khb["keep_host_backup"] == policy
        assert set(cd_khb.keys()).issubset(CREATE_CONFIG_ALLOWLIST)
    with pytest.raises(ValueError, match="keep_host_backup"):
        config.EngineConfig(keep_host_backup="invalid_policy")

    # 2. Explicit "sync" contract preserved; invalid producer_stream_mode rejected
    ec_sync = config.EngineConfig(producer_stream_mode="sync")
    assert ec_sync.producer_stream_mode == "sync"
    for bad_mode in ("", "cuda", "legacy", "ASYNC", None, 123, True):
        with pytest.raises(ValueError, match="producer_stream_mode"):
            config.EngineConfig(producer_stream_mode=bad_mode)  # type: ignore[arg-type]

    # 3. _resolve_producer_stream / _producer_stream_ptr across default stream (0->1), custom stream, CPU, and "sync"
    ckpt = _write_synthetic_safetensors(
        tmp_path / "krea2-stream-test.safetensors",
        {"transformer_blocks.0.attn.to_q.weight": ("F32", [1, 2], struct.pack("<2f", 1.0, 2.0))},
    )
    m_default = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, lib=fake_qf_lib, torch_dtype=torch.float32)
    m_sync = QuantFuncKrea2Transformer2DModel.from_pretrained(
        ckpt, lib=fake_qf_lib, torch_dtype=torch.float32, producer_stream_mode="sync"
    )
    try:
        assert m_default._producer_stream_mode == "torch_current"
        assert m_sync._producer_stream_mode == "sync"

        # CPU tensor always resolves to 0
        cpu_t = torch.zeros(1, 2, dtype=torch.float32)
        assert m_default._resolve_producer_stream(cpu_t) == 0
        assert m_default._producer_stream_ptr(cpu_t) == 0
        assert m_sync._resolve_producer_stream(cpu_t) == 0

        class _FakeCudaTensor:
            is_cuda = True
            device = torch.device("cpu")

        class _FakeStream:
            def __init__(self, ptr: int) -> None:
                self.cuda_stream = ptr

        fake_cuda = _FakeCudaTensor()

        # Default PyTorch CUDA stream (raw == 0) -> cudaStreamLegacy sentinel 1 (0x1)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: _FakeStream(0))
        assert m_default._resolve_producer_stream(fake_cuda) == 1  # type: ignore[arg-type]
        assert m_default._producer_stream_ptr(fake_cuda) == 1  # type: ignore[arg-type]
        # Explicit "sync" mode still returns 0 even for CUDA tensor
        assert m_sync._resolve_producer_stream(fake_cuda) == 0  # type: ignore[arg-type]

        # Non-zero custom CUDA stream passes through verbatim
        custom_ptr = 0x7F12345600
        monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: _FakeStream(custom_ptr))
        assert m_default._resolve_producer_stream(fake_cuda) == custom_ptr  # type: ignore[arg-type]
        assert m_default._producer_stream_ptr(fake_cuda) == custom_ptr  # type: ignore[arg-type]
        assert m_sync._resolve_producer_stream(fake_cuda) == 0  # type: ignore[arg-type]
    finally:
        m_default.close()
        m_sync.close()


# ── Test 42 (U-C06): Depth-1 safetensors JSON-key byte scanner (0 json.loads) ──


def test_safetensors_depth1_key_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.models.ltx25 import _file_has_both_connectors

    raw = struct.pack("<2f", 1.0, 2.0)

    # 1. Valid wrapped connector keys + unicode/quote escapes, with zero json.loads calls
    good_st = _write_synthetic_safetensors(
        tmp_path / "ltx25_connectors_wrapped.safetensors",
        {
            "model.diffusion_model.video_embeddings_connector.blocks.0.weight": ("F32", [1, 2], raw),
            "model.diffusion_model.audio_embeddings_connector.blocks.0.weight": ("F32", [1, 2], raw),
            "other.weight": ("F32", [1, 2], raw),
        },
        metadata={"format": "pt", "desc": 'escaped \\"quote\\" and } { braces'},
    )

    # 2. Spoofed file: connector strings appear ONLY inside __metadata__ (including escaped quotes & fake JSON)
    #    and inside a tensor attribute value, NEVER as a depth-1 tensor key.
    spoof_hdr = (
        b'{"__metadata__":{'
        b'"fake":"video_embeddings_connector.blocks.0.weight",'
        b'"escaped":"foo \\"audio_embeddings_connector.weight\\" \\\\",'
        b'"injection":"} , \\"video_embeddings_connector.inject\\":{\\"dtype\\":\\"F32\\"}",'
        b'"nested":{"inner":["audio_embeddings_connector.nested",{"video_connector.deep":1}]}'
        b'},'
        b'"normal.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8],'
        b'"note":"audio_embeddings_connector.attr_spoof \\"video_embeddings_connector.attr\\""}}'
    )
    spoof_st = tmp_path / "spoof_metadata.safetensors"
    spoof_st.write_bytes(struct.pack("<Q", len(spoof_hdr)) + spoof_hdr + raw)

    # 3. Escaped depth-1 key (\u005f == '_')
    esc_hdr = (
        b'{"__metadata__":{"ignored":"audio_connector.x"},'
        b'"video_embeddings\\u005fconnector.proj.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}'
    )
    esc_st = tmp_path / "escaped_key.safetensors"
    esc_st.write_bytes(struct.pack("<Q", len(esc_hdr)) + esc_hdr + raw)

    # 4. Empty JSON object header
    empty_st = tmp_path / "empty_obj.safetensors"
    empty_st.write_bytes(struct.pack("<Q", 2) + b"{}")

    # Forbid json.loads across all scanner calls (must be 0 json.loads!)
    def _forbid_json_loads(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("json.loads must NOT be called by safetensors_header_has_key_markers")

    monkeypatch.setattr(json, "loads", _forbid_json_loads)
    monkeypatch.setattr(checkpoint.json, "loads", _forbid_json_loads)

    # Substring match hits wrapped connector keys
    res_sub = checkpoint.safetensors_header_has_key_markers(
        good_st,
        ["video_embeddings_connector.", "audio_embeddings_connector.", "missing_marker."],
        match="substring",
    )
    assert res_sub == {
        "video_embeddings_connector.": True,
        "audio_embeddings_connector.": True,
        "missing_marker.": False,
    }

    # Prefix match distinguishes true prefix from mid-key substring
    res_pfx = checkpoint.safetensors_header_has_key_markers(
        good_st,
        ["model.diffusion_model.", "video_embeddings_connector.", "other."],
        match="prefix",
    )
    assert res_pfx == {
        "model.diffusion_model.": True,
        "video_embeddings_connector.": False,
        "other.": True,
    }

    # Spoofed __metadata__ and tensor attribute strings MUST all return False
    res_spoof = checkpoint.safetensors_header_has_key_markers(
        spoof_st,
        ["video_embeddings_connector.", "audio_embeddings_connector.", "video_connector.", "normal."],
        match="substring",
    )
    assert res_spoof == {
        "video_embeddings_connector.": False,
        "audio_embeddings_connector.": False,
        "video_connector.": False,
        "normal.": True,
    }

    # Escaped depth-1 key decodes without json.loads while ignoring __metadata__
    res_esc = checkpoint.safetensors_header_has_key_markers(
        esc_st,
        ["video_embeddings_connector.", "audio_connector."],
        match="substring",
    )
    assert res_esc == {"video_embeddings_connector.": True, "audio_connector.": False}

    # Empty object & empty markers
    assert checkpoint.safetensors_header_has_key_markers(empty_st, ["a."], match="prefix") == {"a.": False}
    assert checkpoint.safetensors_header_has_key_markers(good_st, [], match="substring") == {}

    # ltx25._file_has_both_connectors integration (0 json.loads)
    assert _file_has_both_connectors(good_st) == (True, True, True)
    assert _file_has_both_connectors(spoof_st) == (False, False, False)
    assert _file_has_both_connectors(esc_st) == (False, True, False)

    # Negative / malformed / truncated / oversized header refusals
    trunc_len = tmp_path / "trunc_len.safetensors"
    trunc_len.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="Truncated"):
        checkpoint.safetensors_header_has_key_markers(trunc_len, ["a."])
    assert _file_has_both_connectors(trunc_len) == (False, False, False)

    zero_hdr = tmp_path / "zero_hdr.safetensors"
    zero_hdr.write_bytes(struct.pack("<Q", 0))
    with pytest.raises(ValueError, match="Implausible"):
        checkpoint.safetensors_header_has_key_markers(zero_hdr, ["a."])

    oversized = tmp_path / "oversized.safetensors"
    oversized.write_bytes(struct.pack("<Q", 1024) + b"{}")
    with pytest.raises(ValueError, match="Implausible"):
        checkpoint.safetensors_header_has_key_markers(oversized, ["a."], max_header_bytes=64)

    trunc_payload = tmp_path / "trunc_payload.safetensors"
    trunc_payload.write_bytes(struct.pack("<Q", 100) + b'{"a":1}')
    with pytest.raises(ValueError, match="Truncated"):
        checkpoint.safetensors_header_has_key_markers(trunc_payload, ["a"])

    non_obj = tmp_path / "non_obj.safetensors"
    non_obj.write_bytes(struct.pack("<Q", 7) + b"[1,2,3]")
    with pytest.raises(ValueError, match="not a JSON object"):
        checkpoint.safetensors_header_has_key_markers(non_obj, ["a"])

    with pytest.raises(ValueError, match="Unsupported match mode"):
        checkpoint.safetensors_header_has_key_markers(good_st, ["a"], match="regex")  # type: ignore[arg-type]

    # 5. Whitespace, simple escapes, UTF-16 surrogates, primitives, early-exit & all malformed forms
    ws_esc_hdr = (
        b' \t\r\n{\n'
        b'  "prim_str" : "hello \\"world\\"" ,\n'
        b'  "prim_num" : -12.5e3 ,\n'
        b'  "prim_bool" : true ,\n'
        b'  "prim_null" : null ,\n'
        b'  "esc_key_\\"\\\\\\/\\b\\f\\n\\r\\t_\\uD83D\\uDE00_\\uD83D\\u0041" : [ 1 , { "x" : 2 } ]\n'
        b'} \n'
    )
    ws_esc_st = tmp_path / "ws_esc.safetensors"
    ws_esc_st.write_bytes(struct.pack("<Q", len(ws_esc_hdr)) + ws_esc_hdr + raw)
    res_ws = checkpoint.safetensors_header_has_key_markers(
        ws_esc_st,
        ['esc_key_"\\/\b\f\n\r\t_\U0001f600_\ud83dA'],
        match="prefix",
    )
    assert res_ws == {'esc_key_"\\/\b\f\n\r\t_\U0001f600_\ud83dA': True}

    # Early exit when all pending markers match before trailing keys
    early_hdr = (
        b'{"video_connector.w":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},'
        b'"bad\\q":{"dtype":"F32"}}'
    )
    early_st = tmp_path / "early_exit.safetensors"
    early_st.write_bytes(struct.pack("<Q", len(early_hdr)) + early_hdr + raw)
    assert checkpoint.safetensors_header_has_key_markers(early_st, ["video_connector."]) == {
        "video_connector.": True
    }

    # Direct _unescape_json_string trailing backslash & strict RFC-8259 \uXXXX checks
    with pytest.raises(ValueError, match="Unterminated escape"):
        checkpoint._unescape_json_string(b"abc\\")

    for bad_u in (b"\\u+041", b"\\u 041", b"\\u 41", b"\\u0_41", b"\\uZZZZ", b"\\u12"):
        with pytest.raises(ValueError, match=r"\\u escape"):
            checkpoint._unescape_json_string(bad_u)
        # Parity with stdlib json.loads: RFC-8259 forbids sign/space/underscore in \uXXXX
        monkeypatch.undo()
        with pytest.raises(ValueError):
            json.loads('"' + bad_u.decode("ascii") + '"')
        monkeypatch.setattr(json, "loads", _forbid_json_loads)
        monkeypatch.setattr(checkpoint.json, "loads", _forbid_json_loads)

    for bad_surr in (b"\\uD83D\\u+C00", b"\\uD83D\\u 000", b"\\uD83D\\u0_00", b"\\uD83D\\uZZZZ"):
        with pytest.raises(ValueError, match="surrogate"):
            checkpoint._unescape_json_string(bad_surr)

    malformed_cases: list[tuple[bytes, str]] = [
        (b'{"bad\\q":1}', "Invalid escape"),
        (b'{"unterminated', "Unterminated JSON string"),
        (b'{"a":', "Unexpected end"),
        (b'{"a":[1,2', "Unterminated JSON container"),
        (b'{"a":[1,2}}', "Mismatched JSON container delimiter"),
        (b'{"a":{]}', "Mismatched JSON container delimiter"),
        (b'{"a":,}', "Malformed JSON primitive"),
        (b'{123:1}', "Malformed safetensors header JSON key"),
        (b'{"\xff\xfe":1}', "Malformed UTF-8"),
        (b'{"a" 1}', "missing ':'"),
        (b'{"a":1 ', "Truncated safetensors header JSON"),
        (b'{"a":1,', "Truncated safetensors header JSON"),
        (b'{"a":1,}', "Malformed safetensors header JSON key"),
        (b'{"a":1 "b":2}', "expected ',' or '}'"),
    ]
    for idx, (bad_hdr, pat) in enumerate(malformed_cases):
        bad_p = tmp_path / f"malformed_{idx}.safetensors"
        bad_p.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr)
        with pytest.raises(ValueError, match=pat):
            checkpoint.safetensors_header_has_key_markers(bad_p, ["never_match"])


def test_session_keepalive_reset_and_factory_ordering(fake_qf_lib: FakeQFLib) -> None:
    from quantfunc.native.errors import OutOfMemoryError

    eng = QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    try:
        events: list[str] = []
        tracker = session.AutoSessionTracker(
            eng,
            busy_retry_delay_s=0.0,
            on_session_reset=lambda: events.append("reset"),
        )

        def _open(num_steps: int, opts: dict[str, Any]) -> Any:
            events.append("open")
            return eng.session_begin(256, 256, num_steps, (1, 64, 128), QF_DTYPE_BF16, opts)

        # Round 1: open then sig_id_factory runs AFTER open
        _, _, k1 = tracker.resolve_step_and_session(
            0.9,
            ("g", 1),
            16,
            {},
            _open,
            sig_id_factory=lambda: (events.append("fp1"), ("ctx", 1))[1],
        )
        assert k1 == 1
        assert events == ["reset", "open", "fp1"]

        # Step 1 same session: no reset/open, computes fp1 -> same key 1
        events.clear()
        _, _, k1_b = tracker.resolve_step_and_session(
            0.5,
            ("g", 1),
            16,
            {},
            _open,
            sig_id_factory=lambda: (events.append("fp1_b"), ("ctx", 1))[1],
        )
        assert k1_b == 1
        assert events == ["fp1_b"]

        # Round 2 (sigma increases -> need_open=True): reset MUST fire BEFORE open & sig_id_factory!
        events.clear()
        _, _, k2 = tracker.resolve_step_and_session(
            0.95,
            ("g", 1),
            16,
            {},
            _open,
            sig_id_factory=lambda: (events.append("fp2"), ("ctx", 2))[1],
        )
        assert k2 == 1
        assert events == ["reset", "open", "fp2"]

        # Failing open_fn never invokes sig_id_factory and already triggered reset
        events.clear()
        fp_called = {"n": 0}

        def _boom_open(num_steps: int, opts: dict[str, Any]) -> Any:
            raise OutOfMemoryError("oom open")

        with pytest.raises(OutOfMemoryError):
            tracker.resolve_step_and_session(
                0.99,
                ("g", 1),
                16,
                {},
                _boom_open,
                sig_id_factory=lambda: fp_called.__setitem__("n", fp_called["n"] + 1) or "x",
            )
        assert events == ["reset"]
        assert fp_called["n"] == 0

        # SamplingSession on_session_end fires on __enter__, normal __exit__, error __exit__, and __enter__ failure
        end_calls = {"n": 0}
        with session.SamplingSession(
            eng,
            tracker=tracker,
            width=256,
            height=256,
            num_steps=3,
            max_context_dims=(1, 64, 128),
            cond_dtype=QF_DTYPE_BF16,
            options={},
            on_session_end=lambda: end_calls.__setitem__("n", end_calls["n"] + 1),
        ):
            assert end_calls["n"] >= 1
        after_norm = end_calls["n"]
        assert after_norm >= 2

        with pytest.raises(RuntimeError, match="boom"):
            with session.SamplingSession(
                eng,
                tracker=tracker,
                width=256,
                height=256,
                num_steps=3,
                max_context_dims=(1, 64, 128),
                cond_dtype=QF_DTYPE_BF16,
                options={},
                on_session_end=lambda: end_calls.__setitem__("n", end_calls["n"] + 1),
            ):
                raise RuntimeError("boom")
        assert end_calls["n"] > after_norm

        # Schedule-only SamplingSession (width=None -> skips session_begin, still invokes on_session_end)
        before_sched_only = end_calls["n"]
        with session.SamplingSession(
            eng,
            tracker=tracker,
            sigmas=(1.0, 0.5, 0.0),
            on_session_end=lambda: end_calls.__setitem__("n", end_calls["n"] + 1),
        ) as sess_only:
            assert sess_only.session_handle is None
        assert end_calls["n"] >= before_sched_only + 2

        orig_begin = eng.session_begin

        def _boom_begin(*args: Any, **kwargs: Any) -> Any:
            raise OutOfMemoryError("begin boom")

        eng.session_begin = _boom_begin  # type: ignore[method-assign]
        before_enter_fail = end_calls["n"]
        with pytest.raises(OutOfMemoryError, match="begin boom"):
            with session.SamplingSession(
                eng,
                tracker=tracker,
                width=256,
                height=256,
                num_steps=3,
                max_context_dims=(1, 64, 128),
                cond_dtype=QF_DTYPE_BF16,
                options={},
                on_session_end=lambda: end_calls.__setitem__("n", end_calls["n"] + 1),
            ):
                pass
        eng.session_begin = orig_begin  # type: ignore[method-assign]
        assert end_calls["n"] >= before_enter_fail + 2
    finally:
        eng.destroy()


# ── Engine 0.0.22 Unified Sparse Profiles & SolConfig Tuning Knobs ──────────


def test_sol_engine_0022_profiles_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    sol._reset_no_sigmas_warning()
    assert sol.SPARSE_PROFILES == ("off", "balanced", "quality", "fast")

    # Profile factory matches ComfyUI-QuantFunc 0.0.10+ / Engine 0.0.22 wire contract
    for prof in ("balanced", "quality", "fast"):
        expected_last = 0 if prof == "fast" else 1
        cfg = sol.SolConfig.from_profile(f"  {prof.upper()} ")
        assert cfg.enabled is True
        assert cfg.profile == prof
        assert cfg.window_enabled is False
        assert cfg.min_sequence_length == 0
        assert cfg.first_steps_dense == 1
        assert cfg.last_steps_dense == expected_last
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wire = cfg.to_native(sigmas=None)
        assert caught == []
        assert wire == {
            "enabled": True,
            "profile": prof,
            "min_tokens": 0,
            "sink_conditioning": "exact_kv_and_rows",
            "window": None,
            "first_steps_dense": 1,
            "last_steps_dense": expected_last,
        }
        assert sol.SolConfig.from_dict(cfg.to_dict()) == cfg
        assert sol.SolConfig.from_dict({"profile": prof}) == cfg

    # "off" profile disables Sol cleanly and returns None from to_native
    off_cfg = sol.SolConfig.from_profile("off")
    assert off_cfg.enabled is False
    assert off_cfg.profile == "off"
    assert off_cfg.to_native() is None
    assert sol.SolConfig.from_dict({"profile": "off"}) == off_cfg

    # Full Engine 0.0.22 overrides & boundaries roundtrip and emit exact wire keys
    tuned = sol.SolConfig.from_profile(
        "quality",
        min_sequence_length=4096,
        selector="unified",
        first_layers_dense=2,
        last_layers_dense=2,
        first_steps_dense=1,
        last_steps_dense=2,
        cdf_temp=64.0,
        keep_min=0.0,
        keep_max=1.0,
    )
    tuned_wire = tuned.to_native()
    assert tuned_wire is not None
    assert tuned_wire["profile"] == "quality"
    assert tuned_wire["selector"] == "unified"
    assert tuned_wire["min_tokens"] == 4096
    assert tuned_wire["first_layers_dense"] == 2
    assert tuned_wire["last_layers_dense"] == 2
    assert tuned_wire["first_steps_dense"] == 1
    assert tuned_wire["last_steps_dense"] == 2
    assert tuned_wire["cdf_temp"] == pytest.approx(64.0)
    assert tuned_wire["keep_min"] == pytest.approx(0.0)
    assert tuned_wire["keep_max"] == pytest.approx(1.0)
    assert "tau" not in tuned_wire
    assert sol.SolConfig.from_dict(json.loads(json.dumps(tuned.to_dict()))) == tuned

    # Equal keep_min == keep_max and whist_cdf selector are allowed
    eq_cfg = sol.SolConfig(enabled=True, selector="whist_cdf", keep_min=0.5, keep_max=0.5)
    assert eq_cfg.to_native(sigmas=[1.0, 0.0]) is not None

    # Explicit enabled=False or explicit None overrides in from_dict are respected
    dis = sol.SolConfig.from_dict({"profile": "balanced", "enabled": False})
    assert dis.enabled is False and dis.profile == "balanced" and dis.to_native() is None
    none_steps = sol.SolConfig.from_dict({"profile": "balanced", "first_steps_dense": None, "last_steps_dense": None})
    assert none_steps.first_steps_dense is None and none_steps.last_steps_dense is None
    with_win = sol.SolConfig.from_dict({"profile": "balanced", "start_percent": 0.1, "end_percent": 0.9})
    assert with_win.window_enabled is True

    # Negative / boundary refusals
    for bad_kwargs in (
        {"enabled": True, "profile": "off"},
        {"enabled": True, "profile": "golden"},
        {"enabled": True, "profile": "invalid"},
        {"enabled": True, "profile": 123},
        {"enabled": True, "last_layers_dense": -1},
        {"enabled": True, "last_layers_dense": True},
        {"enabled": True, "last_layers_dense": 1 << 31},
        {"enabled": True, "last_steps_dense": -1},
        {"enabled": True, "last_steps_dense": False},
        {"enabled": True, "last_steps_dense": 1 << 31},
        {"enabled": True, "first_layers_dense": 1 << 31},
        {"enabled": True, "first_steps_dense": 1 << 31},
        {"enabled": True, "plan_interval": 1 << 31},
        {"enabled": True, "cdf_temp": 0.0},
        {"enabled": True, "cdf_temp": -1.0},
        {"enabled": True, "cdf_temp": 64.1},
        {"enabled": True, "cdf_temp": float("nan")},
        {"enabled": True, "cdf_temp": float("inf")},
        {"enabled": True, "keep_min": -0.01},
        {"enabled": True, "keep_min": 1.01},
        {"enabled": True, "keep_min": float("nan")},
        {"enabled": True, "keep_max": 0.0},
        {"enabled": True, "keep_max": 1.01},
        {"enabled": True, "keep_max": float("inf")},
        {"enabled": True, "keep_min": 0.6, "keep_max": 0.4},
    ):
        with pytest.raises(ValueError):
            sol.SolConfig(**bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        sol.SolConfig.from_profile("balanced", enabled=False)
    with pytest.raises(TypeError):
        sol.SolConfig.from_profile("balanced", profile="fast")  # type: ignore[misc]
    with pytest.raises(ValueError):
        sol.SolConfig.from_profile("golden")
    with pytest.raises(ValueError):
        sol.SolConfig.from_dict({"profile": "off", "enabled": True})

    # RuntimeOverrides shorthand profile strings & profile dicts roundtrip cleanly
    for prof in ("balanced", "quality", "fast", "off"):
        ov = overrides.RuntimeOverrides.from_dict({"sol": prof})
        assert ov.sol == sol.SolConfig.from_profile(prof)
        assert overrides.RuntimeOverrides.from_dict(ov.to_dict()) == ov

    ov_dict = overrides.RuntimeOverrides.from_dict({"sol": {"profile": "fast", "min_tokens": 2048}})
    assert isinstance(ov_dict.sol, sol.SolConfig)
    assert ov_dict.sol.profile == "fast" and ov_dict.sol.min_sequence_length == 2048
    assert overrides.RuntimeOverrides.from_dict(ov_dict.to_dict()) == ov_dict

    for bad_sol_str in ("enabled", "golden", "", "   "):
        with pytest.raises(ValueError):
            overrides.RuntimeOverrides.from_dict({"sol": bad_sol_str})

    # Mutation check: dropping keep_min <= keep_max guard turns refusal assertion red
    with pytest.raises(ValueError, match="keep_min"):
        sol.SolConfig(enabled=True, keep_min=0.7, keep_max=0.3)
    monkeypatch.setattr(sol.SolConfig, "__post_init__", lambda self: None)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(ValueError):
            sol.SolConfig(enabled=True, keep_min=0.7, keep_max=0.3)


def test_official_comfy_quant_file_hints_and_negatives() -> None:
    presets = {arch: checkpoint.PresetMetadata.from_arch(arch) for arch in checkpoint.list_bundled_presets()}
    positives = [
        ("minimax_h3_fl2va_pruned_int8_convrot.safetensors", "minimax_h3"),
        ("minimax_h3_ref2va_pruned_int8_convrot.safetensors", "minimax_h3"),
        ("MiniMax_H3_FL2VA_pruned_mixed_int4_int8_convrot.safetensors", "minimax_h3"),
        ("minimax_h3_fl2va_nvfp4.safetensors", "minimax_h3"),
        ("ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "ltx25"),
        ("ltx-2.5-22b-distilled-transformer-nvfp4.safetensors", "ltx25"),
        ("krea2_turbo_int8_convrot.safetensors", "krea2"),
        ("krea2_turbo_a8w4.safetensors", "krea2"),
        ("krea-2-nvfp4.safetensors", "krea2"),
        ("qwen_image_2.1_int8_convrot.safetensors", "qwenimage21"),
        ("qwenImage21INT8INT4_int4W4A8.safetensors", "qwenimage21"),
        ("qwen_image_2.1_nvfp4.safetensors", "qwenimage21"),
        ("minimax_h3_image_int8_convrot.safetensors", "minimax_h3_image"),
        ("MiniMax-H3-Image-nvfp4.safetensors", "minimax_h3_image"),
        ("h3img_w4a8.safetensors", "minimax_h3_image"),
        ("moss_image_int8_convrot.safetensors", "moss_image"),
        ("MOSS-Image-Preview-nvfp4.safetensors", "moss_image"),
        ("moss_img_quantfunc.safetensors", "moss_image"),
        ("flux-2-klein-base-4b-nvfp4.safetensors", "flux2"),
        ("flux3-dev-int8-convrot.safetensors", "flux3"),
        ("qwen_image_edit_int8_convrot.safetensors", "qwen_image"),
        ("wan2.2_t2v_high_noise_14B_int8_convrot.safetensors", "wan"),
        ("ideogram-4.6-int8-convrot.safetensors", "ideogram46"),
        ("z_image_turbo_int8_convrot.safetensors", "zimage"),
        ("fibo2_int8_convrot.safetensors", "fibo2"),
    ]
    for fname, expected in positives:
        hits = [
            a
            for a, p in presets.items()
            if checkpoint.name_matches_hints(fname, p.file_hints, exclude_patterns=p.exclude_file_hints)
        ]
        assert hits == [expected], f"{fname} matched {hits}, expected {[expected]}"

    negatives = [
        "minimax_h3_video_vae_int8_convrot.safetensors",
        "minimax_h3_sol_vae_int8_convrot.safetensors",
        "minimax_h3_audio_vae_fp32.safetensors",
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        "ltx-2.5-connectors-comfy-int8-convrot.safetensors",
        "minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_bf16.safetensors",
        "minimax_h3_image_vae_int8_convrot.safetensors",
        "minimax_h3_image_text_encoder_nvfp4.safetensors",
        "moss_image_vae_int8_convrot.safetensors",
        "qwen35_moss_image_text_encoder_nvfp4.safetensors",
        "moss_image_clip_nvfp4.safetensors",
        "ideogram46_my_style_lora.safetensors",
        "qwen_image_edit_lora.safetensors",
        "wan2.2_lightning_lora.safetensors",
        "z_image_turbo_lora.safetensors",
    ]
    for fname in negatives:
        hits = [
            a
            for a, p in presets.items()
            if checkpoint.name_matches_hints(fname, p.file_hints, exclude_patterns=p.exclude_file_hints)
        ]
        assert hits == [], f"non-DiT {fname} falsely matched {hits}"


# ── Parity Track A Tests: Sol total_steps, clear_api_key, qfa alias & mutations ──


def test_sol_total_steps_tail_clamp_and_short_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    sol._reset_no_sigmas_warning()
    step_cases: tuple[int | None, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 20, 0, None)

    for prof in ("off", "balanced", "quality", "fast"):
        cfg = sol.SolConfig.from_profile(prof)
        assert sol.SolConfig.from_dict({"profile": prof}) == cfg
        for steps in step_cases:
            wire = cfg.to_native(total_steps=steps)
            if prof == "off":
                assert wire is None
                continue
            assert wire is not None
            assert wire["first_steps_dense"] == 1
            eff_steps = steps if (steps is not None and steps > 0) else None
            if prof == "fast":
                expected_last = 0
            elif eff_steps is None:
                expected_last = 1
            elif eff_steps in (3, 4, 5):
                expected_last = min(1, max(0, eff_steps - 1 - 1))
            else:
                expected_last = min(1, max(0, eff_steps - 1 - 4))
            assert wire["last_steps_dense"] == expected_last
            if eff_steps is not None and eff_steps <= 6:
                assert wire["plan_interval"] == 1
                assert wire["budget_edge_steps"] == 0
            else:
                assert "plan_interval" not in wire
                assert "budget_edge_steps" not in wire

    # Specific key boundary assertions (steps <= 6 emit budget_edge_steps=0 for balanced/quality/fast)
    for tiny_s in (1, 2):
        w_tiny = sol.SolConfig.from_profile("balanced").to_native(total_steps=tiny_s)
        assert (
            w_tiny is not None
            and w_tiny["last_steps_dense"] == 0
            and w_tiny["plan_interval"] == 1
            and w_tiny["budget_edge_steps"] == 0
        )
    for short_s in (3, 4, 5, 6):
        w_bal = sol.SolConfig.from_profile("balanced").to_native(total_steps=short_s)
        w_qual = sol.SolConfig.from_profile("quality").to_native(total_steps=short_s)
        w_fast = sol.SolConfig.from_profile("fast").to_native(total_steps=short_s)
        assert (
            w_bal is not None
            and w_bal["last_steps_dense"] == 1
            and w_bal["plan_interval"] == 1
            and w_bal["budget_edge_steps"] == 0
        )
        assert (
            w_qual is not None
            and w_qual["last_steps_dense"] == 1
            and w_qual["plan_interval"] == 1
            and w_qual["budget_edge_steps"] == 0
        )
        assert (
            w_fast is not None
            and w_fast["last_steps_dense"] == 0
            and w_fast["plan_interval"] == 1
            and w_fast["budget_edge_steps"] == 0
        )
    for long_s in (None, 0, 7, 8, 20):
        for prof in ("fast", "balanced", "quality"):
            w_long = sol.SolConfig.from_profile(prof).to_native(total_steps=long_s)
            assert w_long is not None and "budget_edge_steps" not in w_long
    for prof in ("fast", "balanced", "quality"):
        with pytest.raises(ValueError, match="total_steps must be >= 0"):
            sol.SolConfig.from_profile(prof).to_native(total_steps=-1)
    w6 = sol.SolConfig.from_profile("balanced").to_native(total_steps=6)
    assert w6 is not None and w6["last_steps_dense"] == 1 and w6["plan_interval"] == 1 and w6["budget_edge_steps"] == 0
    w7 = sol.SolConfig.from_profile("balanced").to_native(total_steps=7)
    assert w7 is not None and w7["last_steps_dense"] == 1 and "plan_interval" not in w7 and "budget_edge_steps" not in w7

    # Explicit plan_interval is never overwritten on short schedules
    explicit_pi = sol.SolConfig.from_profile("balanced", plan_interval=2).to_native(total_steps=4)
    assert explicit_pi is not None and explicit_pi["plan_interval"] == 2

    # Explicit last_steps_dense=2 on profile gets clamped cleanly across {3,4,5,6,8}, explicit None preserved
    q_custom_tail = sol.SolConfig.from_profile("quality", last_steps_dense=2)
    assert q_custom_tail.to_native(total_steps=3)["last_steps_dense"] == 1  # type: ignore[index]
    assert q_custom_tail.to_native(total_steps=4)["last_steps_dense"] == 2  # type: ignore[index]
    assert q_custom_tail.to_native(total_steps=5)["last_steps_dense"] == 2  # type: ignore[index]
    assert q_custom_tail.to_native(total_steps=6)["last_steps_dense"] == 1  # type: ignore[index]
    assert q_custom_tail.to_native(total_steps=8)["last_steps_dense"] == 2  # type: ignore[index]

    fast_explicit = sol.SolConfig.from_profile("fast", last_steps_dense=1)
    assert fast_explicit.last_steps_dense == 1
    assert sol.SolConfig.from_dict({"profile": "fast", "last_steps_dense": 1}) == fast_explicit
    fast_none = sol.SolConfig.from_profile("fast", last_steps_dense=None)
    assert fast_none.last_steps_dense is None
    assert "last_steps_dense" not in (fast_none.to_native(total_steps=5) or {})
    assert sol.SolConfig.from_dict({"profile": "fast", "last_steps_dense": None}) == fast_none

    # Explicit first_steps_dense=None uses 0 for tail clamp calculation
    none_first = sol.SolConfig.from_profile("balanced", first_steps_dense=None, last_steps_dense=2)
    assert none_first.to_native(total_steps=5)["last_steps_dense"] == 2  # type: ignore[index]

    # Non-profile SolConfig does NOT clamp tail and omits budget_edge_steps, while adding plan_interval=1 on steps <= 6
    non_prof = sol.SolConfig(enabled=True, window_enabled=False, last_steps_dense=2)
    np_wire = non_prof.to_native(total_steps=5)
    assert np_wire is not None
    assert np_wire["last_steps_dense"] == 2
    assert np_wire["plan_interval"] == 1
    assert "budget_edge_steps" not in np_wire

    # Mutation M8 (core): reverting fast last_steps_dense to 1 or disabling short-schedule plan_interval turns assertions red
    fast_mut = sol.SolConfig.from_profile("fast", last_steps_dense=1)
    with pytest.raises(AssertionError):
        assert fast_mut.to_native(total_steps=20)["last_steps_dense"] == 0  # type: ignore[index]

    monkeypatch.setattr(sol, "_SHORT_SCHEDULE_MAX_STEPS", 0)
    mut_short = sol.SolConfig.from_profile("balanced").to_native(total_steps=6)
    with pytest.raises(AssertionError):
        assert mut_short is not None and mut_short.get("plan_interval") == 1

    # Mutation M13: bumping _MIN_SPARSE_STEPS_BEFORE_TAIL or breaking (3,4,5) tail formula turns assertions RED
    monkeypatch.setattr(sol, "_MIN_SPARSE_STEPS_BEFORE_TAIL", 6)
    with pytest.raises(AssertionError):
        # 6 steps no longer recovers tail == 1 when min sparse steps raised to 6
        assert sol.SolConfig.from_profile("balanced").to_native(total_steps=6)["last_steps_dense"] == 1  # type: ignore[index]
    monkeypatch.undo()
    # Direct source mutation arm: replacing `if steps in (3, 4, 5):` with old universal subtraction fails 3-step balanced
    import inspect as _inspect

    sol_src = _inspect.getsource(sol.SolConfig.to_native)
    assert "steps in (3, 4, 5)" in sol_src
    mut_src = sol_src.replace("if steps in (3, 4, 5):", "if False:")
    ns: dict[str, Any] = {
        "SolConfig": sol.SolConfig,
        "_MIN_SPARSE_STEPS_BEFORE_TAIL": sol._MIN_SPARSE_STEPS_BEFORE_TAIL,
        "_SHORT_SCHEDULE_MAX_STEPS": sol._SHORT_SCHEDULE_MAX_STEPS,
        "_require_int": sol._require_int,
        "_warn_no_sigmas_once": lambda: None,
        "percent_to_sigma": sol.percent_to_sigma,
    }
    exec("import math\n" + mut_src.lstrip(), ns)
    mut_fn = ns["to_native"]
    mut_3 = mut_fn(sol.SolConfig.from_profile("balanced"), total_steps=3)
    with pytest.raises(AssertionError):
        assert mut_3["last_steps_dense"] == 1

    # Mutation M18: restricting budget_edge_steps=0 back to fast-only breaks 4-step balanced/quality assertions
    assert "self.profile is not None and steps is not None and steps <= _SHORT_SCHEDULE_MAX_STEPS" in sol_src
    mut_m18_src = sol_src.replace(
        "if self.profile is not None and steps is not None and steps <= _SHORT_SCHEDULE_MAX_STEPS:",
        'if self.profile == "fast" and steps is not None and steps <= _SHORT_SCHEDULE_MAX_STEPS:',
        1,
    )
    ns_m18: dict[str, Any] = dict(ns)
    exec("import math\n" + mut_m18_src.lstrip(), ns_m18)
    mut_m18_fn = ns_m18["to_native"]
    for prof_m18 in ("balanced", "quality"):
        mut_4 = mut_m18_fn(sol.SolConfig.from_profile(prof_m18), total_steps=4)
        with pytest.raises(AssertionError):
            assert mut_4.get("budget_edge_steps") == 0


def test_sol_total_steps_rejects_invalid() -> None:
    for cfg in (sol.SolConfig.from_profile("balanced"), sol.SolConfig.from_profile("off")):
        for bad_steps in (True, False, -1, -10, 6.5, "6", [5]):
            with pytest.raises(ValueError):
                cfg.to_native(total_steps=bad_steps)  # type: ignore[arg-type]


def test_clear_api_key_preserves_server_url_and_perms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert core_clear_api_key is config.clear_api_key
    kf = tmp_path / "secure_cfg" / "config.json"
    valid_key = "qf_" + "a" * 64
    custom_url = "https://custom.quantfunc.example"

    config.save_api_key(valid_key, keyfile=kf, server_url=custom_url)
    raw_obj = json.loads(kf.read_text(encoding="utf-8"))
    raw_obj["cache_dir"] = str(tmp_path / "cache")
    raw_obj["extra_meta"] = {"tier": "pro", "flags": [1, 2]}
    config._atomic_write_config_json(str(kf), raw_obj)

    cleared = config.clear_api_key(keyfile=kf)
    assert cleared is True
    after = json.loads(kf.read_text(encoding="utf-8"))
    assert "api_key" not in after
    assert after["server_url"] == custom_url
    assert after["cache_dir"] == str(tmp_path / "cache")
    assert after["extra_meta"] == {"tier": "pro", "flags": [1, 2]}
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(kf.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(kf).st_mode) == 0o600

    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)
    auth = config.resolve_auth(keyfile=kf)
    assert auth.api_key == ""
    assert auth.source == "none"
    assert auth.server_url == custom_url

    # Second call sees api_key absent -> False
    assert config.clear_api_key(keyfile=kf) is False

    # Alias keyword `path=` and env-driven default path (`QF_CONFIG_PATH`) both work
    kf_path = tmp_path / "via_path" / "config.json"
    config.save_api_key(valid_key, keyfile=kf_path, server_url=custom_url)
    assert core_clear_api_key(path=kf_path) is True
    assert json.loads(kf_path.read_text(encoding="utf-8")) == {"server_url": custom_url}

    kf_env = tmp_path / "via_env" / "config.json"
    monkeypatch.setenv("QF_CONFIG_PATH", str(kf_env))
    config.save_api_key(valid_key, server_url=custom_url)
    assert core_clear_api_key() is True
    assert json.loads(kf_env.read_text(encoding="utf-8")) == {"server_url": custom_url}
    monkeypatch.delenv("QF_CONFIG_PATH", raising=False)

    # Atomic failure during replace preserves old config.json and leaves zero tmp files
    kf_atom = tmp_path / "atomic_cfg" / "config.json"
    config.save_api_key(valid_key, keyfile=kf_atom, server_url=custom_url)
    monkeypatch.setattr(
        os,
        "replace",
        lambda src, dst: (_ for _ in ()).throw(OSError("simulated replace failure")),
    )
    with pytest.raises(OSError, match="simulated replace failure"):
        config.clear_api_key(keyfile=kf_atom)
    monkeypatch.undo()
    assert json.loads(kf_atom.read_text(encoding="utf-8"))["api_key"] == valid_key
    assert [p for p in kf_atom.parent.iterdir() if ".tmp-" in p.name] == []

    # Windows mock branch (os.name == "nt", no O_NOFOLLOW, no fchmod)
    kf_win = tmp_path / "win_clear" / "config.json"
    config.save_api_key(valid_key, keyfile=kf_win, server_url=custom_url)
    monkeypatch.setattr(config.os, "name", "nt")
    monkeypatch.delattr(config.os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(config.os, "fchmod", raising=False)
    monkeypatch.setattr(config.os, "O_BINARY", 0, raising=False)
    assert config.clear_api_key(keyfile=kf_win) is True
    assert json.loads(kf_win.read_text(encoding="utf-8")) == {"server_url": custom_url}
    monkeypatch.undo()

    # Mutation M11: dropping non-key fields (server_url) during atomic write in real clear_api_key turns assertion red
    kf_mut = tmp_path / "mut_cfg" / "config.json"
    config.save_api_key(valid_key, keyfile=kf_mut, server_url=custom_url)
    orig_atomic_write = config._atomic_write_config_json
    with monkeypatch.context() as mp:
        mp.setattr(
            config,
            "_atomic_write_config_json",
            lambda target, _data: orig_atomic_write(target, {}),
        )
        assert config.clear_api_key(keyfile=kf_mut) is True
    with pytest.raises(AssertionError):
        assert json.loads(kf_mut.read_text(encoding="utf-8")).get("server_url") == custom_url


def test_clear_api_key_absent_missing_key_and_corrupt(tmp_path: Path) -> None:
    missing_dir = tmp_path / "never_created_dir"
    missing_file = missing_dir / "config.json"
    assert config.clear_api_key(keyfile=missing_file) is False
    assert not missing_file.exists()
    assert not missing_dir.exists()

    no_key_file = tmp_path / "no_key.json"
    no_key_file.write_text(json.dumps({"server_url": config.DEFAULT_SERVER_URL}), encoding="utf-8")
    assert config.clear_api_key(keyfile=no_key_file) is False
    assert json.loads(no_key_file.read_text(encoding="utf-8")) == {"server_url": config.DEFAULT_SERVER_URL}

    for empty_val in ("", "   ", None):
        empty_file = tmp_path / "already_empty.json"
        empty_file.write_text(
            json.dumps({"api_key": empty_val, "server_url": config.DEFAULT_SERVER_URL}),
            encoding="utf-8",
        )
        assert config.clear_api_key(keyfile=empty_file) is False

    for bad_payload in ("[]", '"just a string"', "123", "true", "null", "{corrupt"):
        bad_file = tmp_path / "bad_config.json"
        bad_file.write_text(bad_payload, encoding="utf-8")
        with pytest.raises(ValueError):
            config.clear_api_key(keyfile=bad_file)

    with pytest.raises(TypeError):
        config.clear_api_key(keyfile=no_key_file, path=no_key_file)

    with pytest.raises(ValueError):
        config.clear_api_key(keyfile=f"{tmp_path}/bad\x00cfg.json")


def test_attention_backend_qfa_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw in ("qfa", "QFA", "  qfa  ", " QfA "):
        assert config.normalize_attention_backend(raw) == "int8"

    ec = config.EngineConfig(attention_backend="qfa")
    assert ec.attention_backend == "int8"
    assert ec.to_create_dict()["attention_backend"] == "int8"

    ov = overrides.RuntimeOverrides.from_dict({"attention_backend": "qfa"})
    assert ov.attention_backend == "int8"

    # Mutation M13 (G14): removing "qfa" alias must break normalization to "int8"
    monkeypatch.delitem(config._ATTENTION_BACKEND_ALIASES, "qfa")
    with pytest.raises((AssertionError, ValueError)):
        assert config.normalize_attention_backend("qfa") == "int8"


# ── U4 & F4c: Pre-session CUDA empty_cache + Safe LoRA preflight ─────────────


def test_u4_pre_session_soft_empty_torch_cache_and_zero_torch(
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    assert session._TORCH_CACHE_SOFT_EMPTY_MIN_BYTES == (256 << 20)

    # _normalize_cuda_device rejects bool, negative int, and CPU devices
    assert session._normalize_cuda_device(None) is None
    assert session._normalize_cuda_device(True) is None
    assert session._normalize_cuda_device(False) is None
    assert session._normalize_cuda_device(-1) is None
    assert session._normalize_cuda_device(0) == 0
    assert session._normalize_cuda_device(2) == 2
    assert session._normalize_cuda_device(torch.device("cpu")) is None
    assert session._normalize_cuda_device(torch.device("cuda:1")) == torch.device("cuda:1")

    # Isolated subprocess verifies quantfunc.core.session has zero top-level torch import
    repo_root = Path(__file__).resolve().parent.parent
    probe = "import sys; sys.modules['torch'] = None; import quantfunc.core.session; assert sys.modules.get('torch') is None"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"

    events: list[str] = []
    seen_devs: list[Any] = []
    mem_state = {"reserved": (512 << 20), "allocated": (256 << 20), "avail": True}

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: mem_state["avail"])
    monkeypatch.setattr(
        torch.cuda,
        "memory_reserved",
        lambda *a: (seen_devs.append(("r", a)), mem_state["reserved"])[1],
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_allocated",
        lambda *a: (seen_devs.append(("a", a)), mem_state["allocated"])[1],
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    eng = QFEngineHandle.create(fake_qf_lib, "/fake/m.safetensors", {"model_arch": "krea2"})
    orig_session_begin = eng.session_begin

    def _spy_begin(*args: Any, **kwargs: Any) -> Any:
        events.append("session_begin")
        return orig_session_begin(*args, **kwargs)

    monkeypatch.setattr(eng, "session_begin", _spy_begin)
    try:
        # 1. Exact >= 256 MiB slack triggers empty_cache BEFORE session_begin on SamplingSession
        with session.SamplingSession(
            eng,
            width=512,
            height=512,
            num_steps=4,
            max_context_dims=(1, 16, 64),
            cond_dtype=QF_DTYPE_BF16,
        ):
            assert events == ["empty_cache", "session_begin"]
            assert seen_devs == [("r", (0,)), ("a", (0,))]

        # 2. 256 MiB - 1 byte does NOT trigger empty_cache!
        events.clear()
        mem_state["reserved"] = (512 << 20) - 1
        mem_state["allocated"] = (256 << 20)
        with session.SamplingSession(
            eng,
            width=512,
            height=512,
            num_steps=4,
            max_context_dims=(1, 16, 64),
            cond_dtype=QF_DTYPE_BF16,
        ):
            assert events == ["session_begin"]

        # 3. AutoSessionTracker triggers empty_cache on session open ONLY (never per-step)
        events.clear()
        mem_state["reserved"] = (600 << 20)
        mem_state["allocated"] = (200 << 20)
        tracker = session.AutoSessionTracker(eng, default_steps=3)
        tracker.prepare_step(
            width=512,
            height=512,
            sigma=1.0,
            max_context_dims=(1, 16, 64),
            cond_dtype=QF_DTYPE_BF16,
            options={},
            geometry_key="g1",
            ctx_identity="c1",
        )
        tracker.prepare_step(
            width=512,
            height=512,
            sigma=0.5,
            max_context_dims=(1, 16, 64),
            cond_dtype=QF_DTYPE_BF16,
            options={},
            geometry_key="g1",
            ctx_identity="c1",
        )
        assert events == ["empty_cache", "session_begin"]
        tracker.close_if_open()

        # 4. dev=None no-arg branch + CUDA unavailable / query error clean degradation
        seen_devs.clear()
        events.clear()
        mem_state["avail"] = True
        mem_state["reserved"] = (512 << 20)
        mem_state["allocated"] = (256 << 20)
        assert session._maybe_soft_empty_torch_cache(None) is True
        assert seen_devs == [("r", ()), ("a", ())]
        assert events == ["empty_cache"]

        events.clear()
        mem_state["avail"] = False
        assert session._maybe_soft_empty_torch_cache(0) is False
        mem_state["avail"] = True
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: (_ for _ in ()).throw(RuntimeError("cache err")))
        assert session._maybe_soft_empty_torch_cache(0) is False

        # Mutation M_U4: with working empty_cache and exact 256 MiB slack, baseline is True;
        # raising threshold to (256 MiB + 1) or 512 MiB kills exact boundary trim -> RED
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
        mem_state["reserved"] = (512 << 20)
        mem_state["allocated"] = (256 << 20)
        events.clear()
        assert session._maybe_soft_empty_torch_cache(0) is True
        assert events == ["empty_cache"]

        events.clear()
        monkeypatch.setattr(session, "_TORCH_CACHE_SOFT_EMPTY_MIN_BYTES", (256 << 20) + 1)
        with pytest.raises(AssertionError):
            assert session._maybe_soft_empty_torch_cache(0) is True
        assert events == []

        monkeypatch.setattr(session, "_TORCH_CACHE_SOFT_EMPTY_MIN_BYTES", 512 << 20)
        with pytest.raises(AssertionError):
            assert session._maybe_soft_empty_torch_cache(0) is True
        assert events == []
    finally:
        eng.destroy()


def test_f4c_lora_safe_header_preflight_bounds_and_malformed_guards(
    fake_qf_lib: FakeQFLib,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert lora._MAX_HEADER_BYTES == 128 * 1024 * 1024

    # 1. File < 8 bytes, oversized > 128 MiB header, header len > st_size - 8, non-dict JSON, bad __metadata__
    tiny = tmp_path / "tiny.safetensors"
    tiny.write_bytes(b"1234")
    with pytest.raises(ValueError, match="too small"):
        lora._read_safetensors_header(str(tiny))

    oversized_claim = tmp_path / "oversized_claim.safetensors"
    oversized_claim.write_bytes(struct.pack("<Q", lora._MAX_HEADER_BYTES + 1) + b"{}")
    with pytest.raises(ValueError, match="Implausible safetensors header size"):
        lora._read_safetensors_header(str(oversized_claim))

    trunc_fstat = tmp_path / "trunc_fstat.safetensors"
    trunc_fstat.write_bytes(struct.pack("<Q", 512) + b'{"a":1}')
    with pytest.raises(ValueError, match="exceeds file size"):
        lora._read_safetensors_header(str(trunc_fstat))

    non_dict = tmp_path / "non_dict.safetensors"
    payload = b"[1, 2, 3]"
    non_dict.write_bytes(struct.pack("<Q", len(payload)) + payload)
    with pytest.raises(ValueError, match="JSON object"):
        lora._read_safetensors_header(str(non_dict))

    bad_meta = tmp_path / "bad_meta.safetensors"
    meta_bytes = json.dumps({"__metadata__": {"rank": 16}}).encode("utf-8")
    bad_meta.write_bytes(struct.pack("<Q", len(meta_bytes)) + meta_bytes)
    with pytest.raises(ValueError, match="dict\\[str, str\\]"):
        lora._read_safetensors_header(str(bad_meta))

    # 2. Dangling symlink, missing file, and all malformed files NEVER crash preflight_lora_compatibility!
    dangling = tmp_path / "dangling.safetensors"
    dangling.symlink_to(tmp_path / "nonexistent_target.safetensors")

    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    mismatch_lora = _write_synthetic_safetensors(
        tmp_path / "other_family_lora.safetensors",
        {"transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw)},
        metadata={"base_model": "arch_alpha_v1"},
    )
    policy = lora.LoRACompatibilityPolicy(
        model_family="arch_beta",
        model_name="beta_v1",
        family_aliases={"arch_alpha": ("arch_alpha",), "arch_beta": ("arch_beta",)},
    )

    with caplog.at_level(logging.WARNING):
        for bad_path in (tiny, oversized_claim, trunc_fstat, non_dict, bad_meta, dangling, tmp_path / "missing.safetensors"):
            warns = lora.preflight_lora_compatibility(bad_path, policy=policy)
            assert len(warns) == 1 and "skipped" in warns[0]
        family_warns = lora.preflight_lora_compatibility(mismatch_lora, policy=policy)
        assert len(family_warns) == 1 and "family mismatch" in family_warns[0]

    # Unreadable PermissionError never crashes preflight
    with monkeypatch.context() as mp:
        mp.setattr(lora, "_read_safetensors_header", lambda _p: (_ for _ in ()).throw(PermissionError("denied")))
        perm_warns = lora.preflight_lora_compatibility(mismatch_lora, policy=policy)
        assert len(perm_warns) == 1 and "denied" in perm_warns[0]

    # Matching metadata produces zero warnings
    ok_lora = _write_synthetic_safetensors(
        tmp_path / "matching_lora.safetensors",
        {"transformer_blocks.0.attn.to_q.lora_A.weight": ("F32", [2, 2], raw)},
        metadata={"base_model": "arch_beta_base"},
    )
    assert lora.preflight_lora_compatibility(ok_lora, policy=policy) == []

    # Mutation M_F4c: raising cap back to 512 MiB would let a 200 MiB header claim pass size cap -> RED
    claim_200m = tmp_path / "claim_200m.safetensors"
    claim_200m.write_bytes(struct.pack("<Q", 200 * 1024 * 1024) + b"{}")
    with pytest.raises(ValueError, match="Implausible safetensors header size"):
        lora._read_safetensors_header(str(claim_200m))
    with monkeypatch.context() as mp:
        mp.setattr(lora, "_MAX_HEADER_BYTES", 512 * 1024 * 1024)
        with pytest.raises(ValueError, match="exceeds file size"):  # no longer rejected at size cap!
            lora._read_safetensors_header(str(claim_200m))

    # 3. CR closures: dead symbol removed, FIFO non-blocking guard, direct metadata=, load_lora policy forwarding, strict_registry block
    assert not hasattr(lora, "read_lora_header_safe")
    assert "read_lora_header_safe" not in lora.__all__

    # Direct metadata= valid & invalid paths (bypassing disk file read)
    direct_warns = lora.preflight_lora_compatibility(
        tmp_path / "does_not_exist.safetensors",
        policy=policy,
        metadata={"base_model": "arch_alpha_v2"},
    )
    assert len(direct_warns) == 1 and "family mismatch" in direct_warns[0]
    direct_bad_meta = lora.preflight_lora_compatibility(
        tmp_path / "does_not_exist.safetensors",
        policy=policy,
        metadata={"rank": 16},  # type: ignore[dict-item]
    )
    assert len(direct_bad_meta) == 1 and "skipped" in direct_bad_meta[0]

    # FIFO / named pipe returns immediately without blocking (os.O_NONBLOCK + fstat S_ISREG)
    if hasattr(os, "mkfifo"):
        fifo_path = tmp_path / "blocking_pipe.safetensors"
        os.mkfifo(fifo_path)
        with pytest.raises(ValueError, match="not a regular file"):
            lora._read_safetensors_header(str(fifo_path))
        fifo_warns = lora.preflight_lora_compatibility(fifo_path, policy=policy)
        assert len(fifo_warns) == 1 and "not a regular file" in fifo_warns[0]

    # LoRAManager.load_lora forwards compatibility_policy identically to set_loras; strict_registry safely warns
    eng_lora = QFEngineHandle.create(fake_qf_lib, "/fake/lora_host.safetensors", {"model_arch": "krea2"})
    try:
        mgr = lora.LoRAManager(eng_lora, compatibility_policy=None)
        override_policy = lora.LoRACompatibilityPolicy(
            model_family="arch_beta",
            model_name="beta_v1",
            family_aliases={"arch_alpha": ("arch_alpha",), "arch_beta": ("arch_beta",)},
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            mgr.load_lora(mismatch_lora, scale=0.8, compatibility_policy=override_policy)
        load_warnings = [r.message for r in caplog.records if "family mismatch" in r.message]
        assert len(load_warnings) == 1

        mgr2 = lora.LoRAManager(eng_lora, compatibility_policy=None)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            mgr2.set_loras([lora.LoRAEntry(path=str(mismatch_lora), scale=0.7)], compatibility_policy=override_policy)
        set_warnings = [r.message for r in caplog.records if "family mismatch" in r.message]
        assert len(set_warnings) == 1
        assert load_warnings[0] == set_warnings[0]

        if hasattr(os, "mkfifo"):
            fifo_mgr_warns = mgr.preflight_lora(tmp_path / "blocking_pipe.safetensors", compatibility_policy=override_policy)
            assert len(fifo_mgr_warns) == 1 and "not a regular file" in fifo_mgr_warns[0]

        mgr_strict = lora.LoRAManager(
            eng_lora,
            lora_registry={"ok": str(ok_lora)},
            allowed_lora_roots=[str(tmp_path)],
            strict_registry=True,
            compatibility_policy=override_policy,
        )
        strict_warns = mgr_strict.preflight_lora(mismatch_lora)
        assert len(strict_warns) == 1 and "skipped" in strict_warns[0]
    finally:
        eng_lora.destroy()


# ── Tests #5–#6 & M_SDK_4, M_SDK_13a: 6 Presets, Exclude Hints, Meta Safety & Session Rotate ──


def test_registry_6_presets_exclude_hints_and_meta_safety(tmp_path: Path) -> None:
    arches = checkpoint.list_bundled_presets()
    assert len(arches) == 20
    assert set(arches) == {
        "krea2",
        "ltx25",
        "minimax_h3",
        "minimax_h3_image",
        "moss_image",
        "qwenimage21",
        "flux2",
        "flux3",
        "qwen_image",
        "wan",
        "scail2",
        "ideogram46",
        "zimage",
        "fibo2",
        "pssr",
        "seedvr2",
        "relayvsr",
        "flashvsr",
        "kandinsky_imagesr",
        "kandinsky_vsr",
    }

    # Verify v0.0.27 all_tensor_hints / require_header_check / detect_priority semantics
    p_flux2 = checkpoint.PresetMetadata.from_arch("flux2")
    p_flux3 = checkpoint.PresetMetadata.from_arch("flux3")
    p_fibo2 = checkpoint.PresetMetadata.from_arch("fibo2")
    p_zimg = checkpoint.PresetMetadata.from_arch("zimage")
    assert p_flux3.detect_priority > p_flux2.detect_priority
    assert p_fibo2.detect_priority >= p_zimg.detect_priority
    assert p_zimg.ref_patch_size == 2
    assert p_flux2.all_tensor_hints and p_flux3.all_tensor_hints

    # require_header_check blocks filename & metadata bypass when safetensors header lacks required hints
    spoof_dir = tmp_path / "spoof_ideogram40"
    spoof_dir.mkdir()
    spoof_file = _write_synthetic_safetensors(
        spoof_dir / "ideogram-4.6-int8-convrot.safetensors",
        {"legacy_unrelated.weight": ("BF16", [4], b"\x00" * 8)},
        metadata={"model_arch": "ideogram46", "source_config": json.dumps({"_class_name": "Ideogram46Transformer2DModel"})},
    )
    with pytest.raises(ValueError, match="failed verification"):
        registry.detect_model_arch(spoof_file)
    with pytest.raises(ValueError, match="failed verification"):
        registry.detect_model_arch(spoof_dir)

    p_h3 = checkpoint.PresetMetadata.from_arch("minimax_h3")
    p_h3i = checkpoint.PresetMetadata.from_arch("minimax_h3_image")
    p_moss = checkpoint.PresetMetadata.from_arch("moss_image")
    assert p_h3i.modality == "image" and p_moss.modality == "image"
    assert p_h3i.min_engine_version == "0.0.25" and p_moss.min_engine_version == "0.0.25"
    assert p_h3i.detect_priority == 10 and p_moss.detect_priority == 10
    assert p_h3i.vae_scale_factors == (1, 16, 16) and p_moss.vae_scale_factors == (1, 16, 16)
    assert p_h3i.audio_latent_channels == 0 and p_moss.audio_latent_channels == 0
    assert p_h3i.frame_grid is None and p_moss.frame_grid is None
    assert p_h3i.default_fps is None and p_moss.default_fps is None

    # resolve_checkpoint uses exclude_file_hints to keep H3, H3-Image, and VAEs isolated in shared dir
    shared_dir = tmp_path / "shared_checkpoints"
    shared_dir.mkdir()
    h3_av = _write_synthetic_safetensors(
        shared_dir / "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        {"adaln_t_table": ("BF16", [4], b"\x00" * 8), "audio_patch_proj.weight": ("BF16", [4], b"\x00" * 8)},
    )
    h3_img = _write_synthetic_safetensors(
        shared_dir / "minimax_h3_image_int8_convrot.safetensors",
        {"adaln_t_table": ("BF16", [4], b"\x00" * 8), "blocks.0.attn.qkv_proj.weight": ("BF16", [4], b"\x00" * 8)},
    )
    _write_synthetic_safetensors(
        shared_dir / "minimax_h3_video_vae_int8_convrot.safetensors",
        {"vae.weight": ("BF16", [4], b"\x00" * 8)},
    )
    assert (
        checkpoint.resolve_checkpoint(shared_dir, file_hints=p_h3.file_hints, exclude_file_hints=p_h3.exclude_file_hints)
        == h3_av
    )
    assert (
        checkpoint.resolve_checkpoint(shared_dir, file_hints=p_h3i.file_hints, exclude_file_hints=p_h3i.exclude_file_hints)
        == h3_img
    )

    moss_dir = tmp_path / "moss_dir"
    moss_dir.mkdir()
    _write_synthetic_safetensors(
        moss_dir / "moss_image_vae_int8_convrot.safetensors",
        {"vae.weight": ("BF16", [4], b"\x00" * 8)},
    )
    moss_dit = _write_synthetic_safetensors(
        moss_dir / "moss_image_int8_convrot.safetensors",
        {
            "shared_block_modulation.weight": ("BF16", [4], b"\x00" * 8),
            "video_head_modulation.weight": ("BF16", [4], b"\x00" * 8),
        },
    )
    assert (
        checkpoint.resolve_checkpoint(
            moss_dir, file_hints=p_moss.file_hints, exclude_file_hints=p_moss.exclude_file_hints
        )
        == moss_dit
    )

    # Disambiguation on neutral filenames using tensor keys & transformer config.json
    ambig_av = _write_synthetic_safetensors(
        tmp_path / "neutral_a.safetensors",
        {"adaln_t_table": ("BF16", [4], b"\x00" * 8), "audio_patch_proj.weight": ("BF16", [4], b"\x00" * 8)},
    )
    ambig_img = _write_synthetic_safetensors(
        tmp_path / "neutral_b.safetensors",
        {"adaln_t_table": ("BF16", [4], b"\x00" * 8), "token_refiner.blocks.0.weight": ("BF16", [4], b"\x00" * 8)},
    )
    ambig_moss = _write_synthetic_safetensors(
        tmp_path / "neutral_c.safetensors",
        {
            "shared_block_modulation.weight": ("BF16", [4], b"\x00" * 8),
            "video_head_modulation.weight": ("BF16", [4], b"\x00" * 8),
        },
    )
    assert registry.detect_model_arch(ambig_av) == "minimax_h3"
    assert registry.detect_model_arch(ambig_img) == "minimax_h3_image"
    assert registry.detect_model_arch(ambig_moss) == "moss_image"

    # _looks_like_transformer_config positive & negative for MOSS-Image
    assert checkpoint._looks_like_transformer_config(
        {"_class_name": "MossImageTransformer2DModel", "dim": 3072, "num_heads": 24, "latent_channels": 128}
    )
    assert checkpoint._looks_like_transformer_config({"dim": 3072, "latent_channels": 128})
    assert not checkpoint._looks_like_transformer_config({"scaling_factor": 0.18215, "shift_factor": 0.0})
    assert not checkpoint._looks_like_transformer_config({"foo": 1, "bar": 2})

    moss_cfg_dir = tmp_path / "moss_cfg_dir"
    (moss_cfg_dir / "transformer").mkdir(parents=True)
    (moss_cfg_dir / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "_class_name": "MossImageTransformer2DModel",
                "dim": 3072,
                "num_heads": 24,
                "latent_channels": 128,
            }
        ),
        encoding="utf-8",
    )
    assert registry.detect_model_arch(moss_cfg_dir) == "moss_image"

    # __metadata__["config"] safety: >64KiB, depth>8, RecursionError & invalid JSON degrade cleanly
    deep_nested: dict[str, Any] = {"_class_name": "MossImageTransformer2DModel", "dim": 3072, "latent_channels": 128}
    for _ in range(10):
        deep_nested = {"wrap": deep_nested}
    deep_meta_st = _write_synthetic_safetensors(
        tmp_path / "unknown_deep_meta.safetensors",
        {"unrelated.weight": ("BF16", [4], b"\x00" * 8)},
        metadata={"config": json.dumps(deep_nested)},
    )
    oversize_meta = json.dumps(
        {
            "_class_name": "MossImageTransformer2DModel",
            "dim": 3072,
            "latent_channels": 128,
            "pad": "x" * 70_000,
        }
    )
    oversize_meta_st = _write_synthetic_safetensors(
        tmp_path / "unknown_oversize_meta.safetensors",
        {"unrelated.weight": ("BF16", [4], b"\x00" * 8)},
        metadata={"config": oversize_meta},
    )
    rec_meta_st = _write_synthetic_safetensors(
        tmp_path / "unknown_rec_meta.safetensors",
        {"unrelated.weight": ("BF16", [4], b"\x00" * 8)},
        metadata={"config": "[" * 5000 + "1" + "]" * 5000},
    )
    for bad_meta_st in (deep_meta_st, oversize_meta_st, rec_meta_st):
        with pytest.raises(ValueError, match="Unable to detect QuantFunc model architecture"):
            registry.detect_model_arch(bad_meta_st)

    bad_json_meta_st = _write_synthetic_safetensors(
        tmp_path / "moss_image_int8_convrot.safetensors",
        {"unrelated.weight": ("BF16", [4], b"\x00" * 8)},
        metadata={"config": "{broken json"},
    )
    assert registry.detect_model_arch(bad_json_meta_st) == "moss_image"


def test_auto_session_tracker_options_rotate_preserves_ctx_state(
    fake_qf_lib: FakeQFLib, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = QFEngineHandle.create(fake_qf_lib, "/fake/moss.safetensors", {"model_arch": "moss_image"})
    try:
        # 1. preserve_ctx_state_on_options_rotate=True preserves ctx_key across Step 0 cond/uncond options rotate
        tracker = session.AutoSessionTracker(eng, busy_retry_delay_s=0.0)
        opts_cond = {"rope_options": {"scale_x": 1.0}, "ref_latents_method": "index_timestep_zero_isolated"}
        opts_uncond = {"rope_options": {"scale_x": 0.5}, "ref_latents_method": "index_timestep_zero_isolated"}

        def _assert_step0_cond_uncond() -> None:
            fresh_tracker = session.AutoSessionTracker(eng, busy_retry_delay_s=0.0)
            s0, _, k_cond = fresh_tracker.prepare_step(
                width=512,
                height=512,
                sigma=1.0,
                max_context_dims=(1, 16, 128),
                cond_dtype=QF_DTYPE_BF16,
                options=opts_cond,
                geometry_key=("g", 512, 512),
                ctx_identity="cond",
                preserve_ctx_state_on_options_rotate=True,
            )
            assert (s0, k_cond) == (0, 1)

            s0_u, _, k_uncond = fresh_tracker.prepare_step(
                width=512,
                height=512,
                sigma=1.0,
                max_context_dims=(1, 16, 128),
                cond_dtype=QF_DTYPE_BF16,
                options=opts_uncond,
                geometry_key=("g", 512, 512),
                ctx_identity="uncond",
                preserve_ctx_state_on_options_rotate=True,
            )
            assert k_uncond == 2
            assert s0_u == 0

        _assert_step0_cond_uncond()

        # Continue into multi-step & verify true new round (sigma increases or geometry changes) resets ctx state
        _, _, k_c0 = tracker.prepare_step(
            width=512,
            height=512,
            sigma=1.0,
            max_context_dims=(1, 16, 128),
            cond_dtype=QF_DTYPE_BF16,
            options=opts_cond,
            geometry_key=("g", 512, 512),
            ctx_identity="cond",
            preserve_ctx_state_on_options_rotate=True,
        )
        _, _, k_u0 = tracker.prepare_step(
            width=512,
            height=512,
            sigma=1.0,
            max_context_dims=(1, 16, 128),
            cond_dtype=QF_DTYPE_BF16,
            options=opts_uncond,
            geometry_key=("g", 512, 512),
            ctx_identity="uncond",
            preserve_ctx_state_on_options_rotate=True,
        )
        _, _, k_c1 = tracker.prepare_step(
            width=512,
            height=512,
            sigma=0.5,
            max_context_dims=(1, 16, 128),
            cond_dtype=QF_DTYPE_BF16,
            options=opts_cond,
            geometry_key=("g", 512, 512),
            ctx_identity="cond",
            preserve_ctx_state_on_options_rotate=True,
        )
        assert (k_c0, k_u0, k_c1) == (1, 2, 1)

        # True new round (sigma increased 0.5 -> 1.0) MUST reset ctx assigner back to 1 even for fresh identity
        _, _, k_new_round = tracker.prepare_step(
            width=512,
            height=512,
            sigma=1.0,
            max_context_dims=(1, 16, 128),
            cond_dtype=QF_DTYPE_BF16,
            options=opts_uncond,
            geometry_key=("g", 512, 512),
            ctx_identity="new_round_branch",
            preserve_ctx_state_on_options_rotate=True,
        )
        assert k_new_round == 1

        # 2. Default preserve_ctx_state_on_options_rotate=False keeps original reset behavior
        default_tracker = session.AutoSessionTracker(eng, busy_retry_delay_s=0.0)
        _, _, d1 = default_tracker.prepare_step(
            width=512,
            height=512,
            sigma=1.0,
            max_context_dims=(1, 16, 128),
            cond_dtype=QF_DTYPE_BF16,
            options=opts_cond,
            geometry_key=("g", 512, 512),
            ctx_identity="cond",
        )
        _, _, d2 = default_tracker.prepare_step(
            width=512,
            height=512,
            sigma=1.0,
            max_context_dims=(1, 16, 128),
            cond_dtype=QF_DTYPE_BF16,
            options=opts_uncond,
            geometry_key=("g", 512, 512),
            ctx_identity="uncond",
        )
        assert (d1, d2) == (1, 1)

        # 3. M_SDK_13a: ignoring preserve_ctx_state_on_options_rotate turns options-rotate preservation RED
        real_resolve = session.AutoSessionTracker.resolve_step_and_session

        def _mutated_resolve(self_arg: Any, *args: Any, **kwargs: Any) -> tuple[int, int, int]:
            kwargs["preserve_ctx_state_on_options_rotate"] = False
            return real_resolve(self_arg, *args, **kwargs)

        monkeypatch.setattr(session.AutoSessionTracker, "resolve_step_and_session", _mutated_resolve)
        with pytest.raises(AssertionError):
            _assert_step0_cond_uncond()
    finally:
        eng.destroy()


def test_mutation_h3_vs_h3_image_disambiguation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h3_img_name = _write_synthetic_safetensors(
        tmp_path / "minimax_h3_image_quantfunc.safetensors",
        {"unrelated.weight": ("BF16", [4], b"\x00" * 8)},
    )
    h3_img_tensors = _write_synthetic_safetensors(
        tmp_path / "ambig_h3_img.safetensors",
        {"adaln_t_table": ("BF16", [4], b"\x00" * 8), "token_refiner.blocks.0.weight": ("BF16", [4], b"\x00" * 8)},
    )
    h3_av_tensors = _write_synthetic_safetensors(
        tmp_path / "ambig_h3_av.safetensors",
        {"adaln_t_table": ("BF16", [4], b"\x00" * 8), "audio_patch_proj.weight": ("BF16", [4], b"\x00" * 8)},
    )

    def _assert_disambiguated() -> None:
        assert registry.detect_model_arch(h3_img_name) == "minimax_h3_image"
        assert registry.detect_model_arch(h3_img_tensors) == "minimax_h3_image"
        assert registry.detect_model_arch(h3_av_tensors) == "minimax_h3"

    _assert_disambiguated()

    # M_SDK_4a: flatten detect_priority + clear exclude_file_hints -> H3-Image quantfunc filename & token_refiner tensors misclassified as H3
    real_iter = registry._iter_bundled_presets

    def _make_mutated_iter(*, drop_priority: bool, drop_exclude_tensors: bool, drop_exclude_files: bool) -> Any:
        def _mutated_iter() -> list[tuple[checkpoint.PresetMetadata, dict[str, Any]]]:
            mutated: list[tuple[checkpoint.PresetMetadata, dict[str, Any]]] = []
            for p, raw_doc in real_iter():
                if p.arch in ("minimax_h3", "minimax_h3_image"):
                    mutated.append(
                        (
                            checkpoint.PresetMetadata(
                                arch=p.arch,
                                display_name=p.display_name,
                                modality=p.modality,
                                vae_scale_factors=p.vae_scale_factors,
                                spatial_compression=p.spatial_compression,
                                temporal_compression=p.temporal_compression,
                                default_quality_ratio=p.default_quality_ratio,
                                audio_latent_channels=p.audio_latent_channels,
                                audio_mel_bins=p.audio_mel_bins,
                                audio_stereo_channels=p.audio_stereo_channels,
                                frame_grid=p.frame_grid,
                                default_fps=p.default_fps,
                                pipeline_classes=p.pipeline_classes,
                                transformer_classes=p.transformer_classes,
                                file_hints=p.file_hints,
                                tensor_hints=p.tensor_hints,
                                exclude_tensor_hints=() if drop_exclude_tensors else p.exclude_tensor_hints,
                                exclude_file_hints=() if drop_exclude_files else p.exclude_file_hints,
                                detect_priority=0 if drop_priority else p.detect_priority,
                                min_engine_version=p.min_engine_version,
                            ),
                            raw_doc,
                        )
                    )
                else:
                    mutated.append((p, raw_doc))
            mutated.sort(key=lambda item: (-item[0].detect_priority, item[0].arch.lower()))
            return mutated

        return _mutated_iter

    monkeypatch.setattr(
        registry,
        "_iter_bundled_presets",
        _make_mutated_iter(drop_priority=True, drop_exclude_tensors=False, drop_exclude_files=True),
    )
    with pytest.raises(AssertionError):
        _assert_disambiguated()

    # M_SDK_4b: drop exclude_tensor_hints while keeping priority -> H3 AV tensors stolen by H3-Image
    monkeypatch.setattr(
        registry,
        "_iter_bundled_presets",
        _make_mutated_iter(drop_priority=False, drop_exclude_tensors=True, drop_exclude_files=False),
    )
    with pytest.raises(AssertionError):
        _assert_disambiguated()

