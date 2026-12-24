"""Unit, lifecycle, concurrency, selective loading, pipeline, and SM1-SM9 mutation tests for H3 VAE agile loading."""

from __future__ import annotations

import ast
import gc
import inspect
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import safetensors as st_mod
import torch
import torch.nn as nn
from conftest import _decode_cstr, _deref
from safetensors.torch import save_file as st_save_file
from test_l4_moss_and_h3_image import _make_h3_image_ckpt
from test_minimax_h3_image_vae import _build_image_vae_checkpoint, _ImageAwareMockVaeEngineLib
from test_minimax_h3_vae import _build_synthetic_vae_checkpoint
from test_minimax_h3_vae_native import _patch_cuda_to_for_cpu_fallback

import quantfunc.pipelines.minimax_h3 as h3_pipe_mod
import quantfunc.pipelines.minimax_h3_image as h3_img_pipe_mod
from quantfunc.core import config as core_config
from quantfunc.models import minimax_h3_vae
from quantfunc.models.minimax_h3_vae import (
    QuantFuncMiniMaxH3VideoVAE,
    _LazyNativeVaeHandle,
    _resolve_vae_vram_budget_mb,
    _validate_regular_safetensors_path,
    detect_minimax_h3_vae_checkpoint,
)
from quantfunc.native import capi, errors, handle, loader

REPO_ROOT = Path(__file__).resolve().parent.parent


class _EstimateCapturingMockVaeLib(_ImageAwareMockVaeEngineLib):
    """MockVaeEngineLib that also records every ``qf_vae_estimate_vram`` ``config_json`` payload."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.vae_estimates: list[dict[str, Any]] = []

    def _impl_vae_estimate_vram(self, params_ptr: Any, out_ptr: Any) -> int:
        params = _deref(params_ptr)
        if params is not None:
            raw_cfg = _decode_cstr(params.config_json)
            cfg = json.loads(raw_cfg) if raw_cfg else {}
            self.vae_estimates.append(
                {
                    "weights_path": _decode_cstr(params.weights_path),
                    "device_id": int(params.device_id),
                    "config": cfg,
                }
            )
        return super()._impl_vae_estimate_vram(params_ptr, out_ptr)


# ── S02: lazy=False eager create & post-create leak guard ───────────────────


def test_eager_lazy_false_and_post_create_leak_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_eager.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
        has_encoder=True,
    )

    lib = _EstimateCapturingMockVaeLib()
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16", lazy=False)
        try:
            assert len(lib.vae_created) == 1
            assert vae.materialized is True
            assert vae.resident_vram_bytes() == lib.vae_initial_resident_bytes
            cfg = lib.vae_created[0]["config"]
            assert cfg["pinned_memory"] is False
            assert cfg["offload_mode"] == "auto"
            assert cfg["vram_budget_mb"] == 0
        finally:
            vae.close()

    # Post-create __init__ exception with lazy=False MUST destroy native handle immediately
    class _FailingVae(QuantFuncMiniMaxH3VideoVAE):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("boom in __init__")

    for lazy_opt, exp_created, exp_destroyed in ((False, 1, 1), (True, 0, 0)):
        lib_boom = _EstimateCapturingMockVaeLib()
        loader._bind(lib_boom)
        with monkeypatch.context() as mp:
            mp.setattr(minimax_h3_vae, "load_lib", lambda _l=lib_boom, **_kw: _l)
            with pytest.raises(RuntimeError, match="boom in __init__"):
                _FailingVae.from_pretrained(ckpt, device="cuda", dtype="fp16", lazy=lazy_opt)
        assert len(lib_boom.vae_created) == exp_created
        assert len(lib_boom.vae_destroyed) == exp_destroyed
        assert lib_boom.vae_handles == {}


# ── S03: Cold estimate_vram direct call (no create, no cross-call cache) ────


def test_cold_estimate_vram_no_create_and_live_error_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_est.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )
    lib = _EstimateCapturingMockVaeLib(vae_estimate_resident_bytes=400 * (1 << 20))
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    try:
        est = vae.estimate_vram()
        assert est.resident_weight_bytes == 400 * (1 << 20)
        assert len(lib.vae_created) == 0
        assert len(lib.vae_estimates) == 1
        est_cfg = lib.vae_estimates[0]["config"]
        assert est_cfg["pinned_memory"] is False
        assert est_cfg["offload_mode"] == "auto"
        assert est_cfg["vram_budget_mb"] == 0

        # Live error probe on the SAME instance is NOT masked by any cache
        lib.vae_estimate_rc = capi.QF_ERR_IO
        bad_est = vae.estimate_vram()
        assert bad_est.resident_weight_bytes is None
        assert "status 4" in (bad_est.note or "")
        assert len(lib.vae_created) == 0
        assert len(lib.vae_estimates) == 2

        # Missing qf_vae_estimate_vram symbol on live handle gracefully reports unavailable
        delattr(lib, "qf_vae_estimate_vram")
        assert vae.estimate_vram().bytes is None
        assert "unavailable" in (vae.estimate_vram().note or "")

        # Missing qf_vae_estimate_vram in auto mode causes has_native_vae_api -> False (Python fallback)
        lib_no_est = _EstimateCapturingMockVaeLib(omit_vae_symbol="qf_vae_estimate_vram")
        loader._bind(lib_no_est)
        with monkeypatch.context() as mp:
            if not torch.cuda.is_available():
                _patch_cuda_to_for_cpu_fallback(mp)
            mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_no_est)
            vae_no_est = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
        assert vae_no_est.backend == "python"
        assert vae_no_est.estimate_vram() == capi.ColdNeed(None, "not backed by native handle")
        vae_no_est.close()

        # Python-backed VAE reports not backed by native handle
        vae_py = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu", backend="python")
        assert vae_py.estimate_vram() == capi.ColdNeed(None, "not backed by native handle")
    finally:
        vae.close()


# ── S04: Cold VRAM queries, unload validation, to('cpu'/'cuda:1'), close ─────


def test_cold_vram_queries_unload_validation_and_to_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_s04.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )
    lib = _EstimateCapturingMockVaeLib(vae_initial_resident_bytes=300 * (1 << 20))
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    try:
        z = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)

        assert vae.resident_vram_bytes() == 0
        assert vae.unload_vram() == 0
        assert lib.vae_unload_requests == []
        assert lib.vae_created == []

        for bad_req in (-1, True, capi.QF_UINT64_MAX + 1):
            with pytest.raises(ValueError, match="uint64"):
                vae.unload_vram(bad_req)  # type: ignore[arg-type]
        assert lib.vae_unload_requests == []

        # Cold to("cpu") is a 0-call no-op; decode/ensure on CPU fail closed without creating
        vae.to("cpu")
        assert vae.device == torch.device("cpu")
        assert lib.vae_unload_requests == []
        assert lib.vae_created == []
        with pytest.raises(RuntimeError, match="CUDA"):
            vae.decode(z)
        with pytest.raises(RuntimeError, match="CUDA"):
            vae.ensure()
        assert lib.vae_created == []

        # Cold to("cuda:1") updates device_id=1 while staying cold
        vae.to("cuda:1")
        assert vae.device == torch.device("cuda", 1)
        assert vae._native_handle is not None and vae._native_handle.device_id == 1
        assert vae.materialized is False
        assert lib.vae_created == []
        assert lib.vae_destroyed == []

        # First decode materializes on cuda:1
        out1 = vae.decode(z)
        assert out1.sample.shape == (1, 3, 1, 32, 32)
        assert len(lib.vae_created) == 1
        assert lib.vae_created[0]["device_id"] == 1
        hid1 = lib._next_vae_id

        # Hot to("cuda:0") destroys hid1 and recreates on device_id=0
        vae.to("cuda:0")
        assert hid1 in lib.vae_destroyed
        assert len(lib.vae_created) == 2
        assert lib.vae_created[1]["device_id"] == 0
        assert vae.device == torch.device("cuda", 0)
    finally:
        vae.close()

    # Cold close() is idempotent and seals all post-close ensure/decode/to("cuda:0")
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_closed = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    created_before = len(lib.vae_created)
    destroyed_before = len(lib.vae_destroyed)
    vae_closed.close()
    vae_closed.close()
    assert len(lib.vae_created) == created_before
    assert len(lib.vae_destroyed) == destroyed_before
    assert vae_closed.materialized is False
    assert vae_closed.resident_vram_bytes() == 0
    assert vae_closed.unload_vram() == 0
    with pytest.raises(ValueError, match="uint64"):
        vae_closed.unload_vram(True)
    assert vae_closed._native_handle is not None
    with pytest.raises(ValueError, match="uint64"):
        vae_closed._native_handle.unload_vram(True)
    with pytest.raises(RuntimeError, match="closed"):
        vae_closed.ensure()
    with pytest.raises(RuntimeError, match="closed"):
        vae_closed.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
    with pytest.raises(RuntimeError, match="closed"):
        vae_closed.decode_tiled(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
    with pytest.raises(RuntimeError, match="closed"):
        vae_closed.decode_normalized_latents_to_pixels(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
    with pytest.raises(RuntimeError, match="closed"):
        vae_closed.to("cuda:0")
    assert len(lib.vae_created) == created_before


def test_hot_migrate_device_concurrent_ensure_and_create_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: hot migrate_device holds _lock across destroy+create and cleans up on failure."""
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_migrate_conc.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )

    class _RaceProbeMockLib(_EstimateCapturingMockVaeLib):
        def __init__(self) -> None:
            super().__init__()
            self.entered_dev1 = threading.Event()
            self.release_dev1 = threading.Event()
            self.fail_dev1 = False

        def _impl_vae_create(self, params_ptr: Any, out_ptr: Any) -> int:
            params = _deref(params_ptr)
            dev_id = int(params.device_id) if params is not None else -1
            if dev_id == 1:
                self.entered_dev1.set()
                assert self.release_dev1.wait(timeout=5.0)
                if self.fail_dev1:
                    return self._fail(capi.QF_ERR_BACKEND, "injected dev=1 create failure")
            return super()._impl_vae_create(params_ptr, out_ptr)

    # (a) Concurrent to("cuda:1") blocking inside create(dev=1) overlapping ensure()
    lib_conc = _RaceProbeMockLib()
    loader._bind(lib_conc)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_conc)
        vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    try:
        assert vae.ensure() is True
        assert [c["device_id"] for c in lib_conc.vae_created] == [0]
        hid0 = lib_conc._next_vae_id

        t_mig = threading.Thread(target=lambda: vae.to("cuda:1"))
        t_mig.start()
        assert lib_conc.entered_dev1.wait(timeout=5.0)

        ensure_results: list[bool] = []
        ensure_done = threading.Event()

        def _ensure_worker() -> None:
            ensure_results.append(vae.ensure())
            ensure_done.set()

        t_ens = threading.Thread(target=_ensure_worker)
        t_ens.start()
        # ensure() must wait on _LazyNativeVaeHandle._lock until migrate_device finishes
        assert not ensure_done.wait(timeout=0.05)

        lib_conc.release_dev1.set()
        t_mig.join(timeout=5.0)
        t_ens.join(timeout=5.0)
        assert not t_mig.is_alive() and not t_ens.is_alive()
        assert ensure_results == [True]
        assert [c["device_id"] for c in lib_conc.vae_created] == [0, 1]
        assert lib_conc.vae_destroyed == [hid0]
        assert vae._native_handle is not None and vae._native_handle.device_id == 1
        assert vae._native_handle._real is not None and vae._native_handle._real.device_id == 1
        assert vae.device == torch.device("cuda", 1)
    finally:
        vae.close()

    # (b) Failure rollback inside migrate_device: old handle destroyed, _real stays None, lock released cleanly
    lib_fail = _RaceProbeMockLib()
    lib_fail.fail_dev1 = True
    lib_fail.release_dev1.set()
    loader._bind(lib_fail)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_fail)
        vae_err = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    try:
        assert vae_err.ensure() is True
        hid_old = lib_fail._next_vae_id
        with pytest.raises(errors.BackendError, match="injected dev=1 create failure"):
            vae_err.to("cuda:1")
        assert lib_fail.vae_destroyed == [hid_old]
        assert vae_err._native_handle is not None
        assert vae_err._native_handle._real is None
        assert vae_err._native_handle.device_id == 0
        assert vae_err.device == torch.device("cuda", 0)
        assert vae_err.materialized is False
        # Lock is NOT stuck: subsequent ensure() cleanly recreates on dev=0
        assert vae_err.ensure() is True
        assert [c["device_id"] for c in lib_fail.vae_created] == [0, 0]
    finally:
        vae_err.close()


# ── S05: Invalid decode inputs & tile args rejected BEFORE ensure() ─────────


def test_invalid_decode_inputs_rejected_before_ensure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    vid_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_s05.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )
    img_ckpt = _build_image_vae_checkpoint(
        tmp_path / "img_s05.safetensors",
        variant="image_2d",
        dim=256,
        heads=4,
        ffn_dim=512,
        pqc_ndim=4,
    )
    lib = _EstimateCapturingMockVaeLib()
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_vid = QuantFuncMiniMaxH3VideoVAE.from_pretrained(vid_ckpt, device="cuda", dtype="fp16")
        vae_img = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cuda", dtype="fp16")
    try:
        for bad_vid in (
            torch.zeros((1, 24, 2, 2), dtype=torch.float16),
            torch.zeros((1, 16, 1, 2, 2), dtype=torch.float16),
            torch.zeros((0, 24, 1, 2, 2), dtype=torch.float16),
            torch.full((1, 24, 1, 2, 2), float("nan"), dtype=torch.float16),
            torch.full((1, 24, 1, 2, 2), float("inf"), dtype=torch.float16),
        ):
            with pytest.raises(ValueError):
                vae_vid.decode(bad_vid)
            with pytest.raises(ValueError):
                vae_vid.decode_tiled(bad_vid)
            with pytest.raises(ValueError):
                vae_vid.decode_normalized_latents_to_pixels(bad_vid)

        for bad_img in (
            torch.zeros((1, 24, 2), dtype=torch.float16),
            torch.zeros((1, 24, 2, 2, 2), dtype=torch.float16),
            torch.full((1, 24, 2, 2), float("nan"), dtype=torch.float16),
        ):
            with pytest.raises(ValueError):
                vae_img.decode(bad_img)
            with pytest.raises(ValueError):
                vae_img.decode_tiled(bad_img)
            with pytest.raises(ValueError):
                vae_img.decode_normalized_latents_to_pixels(bad_img)

        z_ok = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)
        for bad_tile_kw in (
            {"tile_x": 0},
            {"tile_x": True},
            {"tile_y": -1},
            {"overlap": -1},
            {"tile_t": -2},
        ):
            with pytest.raises(ValueError):
                vae_vid.decode_tiled(z_ok, **bad_tile_kw)  # type: ignore[arg-type]

        assert len(lib.vae_created) == 0
    finally:
        vae_vid.close()
        vae_img.close()


# ── S06: Concurrent 8-thread ensure() / decode() single create ──────────────


def test_concurrent_8thread_ensure_single_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_s06.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )

    class _SlowCreateLib(_EstimateCapturingMockVaeLib):
        def _impl_vae_create(self, params_ptr: Any, out_ptr: Any) -> int:
            time.sleep(0.03)
            return super()._impl_vae_create(params_ptr, out_ptr)

    for call_mode in ("decode", "ensure"):
        lib = _SlowCreateLib()
        loader._bind(lib)
        with monkeypatch.context() as mp:
            mp.setattr(minimax_h3_vae, "load_lib", lambda _l=lib, **_kw: _l)
            vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
        try:
            barrier = threading.Barrier(8)
            z = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)

            def _worker(
                _idx: int,
                _barrier: threading.Barrier = barrier,
                _mode: str = call_mode,
                _vae: QuantFuncMiniMaxH3VideoVAE = vae,
                _z: torch.Tensor = z,
            ) -> Any:
                _barrier.wait(timeout=5.0)
                if _mode == "decode":
                    return _vae.decode(_z).sample
                return _vae.ensure()

            with ThreadPoolExecutor(max_workers=8) as pool:
                outs = list(pool.map(_worker, range(8)))
            assert len(lib.vae_created) == 1
            if call_mode == "decode":
                assert all(o.shape == (1, 3, 1, 32, 32) and torch.isfinite(o).all() for o in outs)
            else:
                assert outs == [True] * 8
        finally:
            vae.close()


# ── S07: Lazy UnsupportedError fallback across entries + cuda:1 alignment ───


def test_lazy_unsupported_fallback_all_entries_and_cuda1_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    sol_gs64, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_s07_gs64.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    img_ckpt = _build_image_vae_checkpoint(
        tmp_path / "img_s07.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
    )

    lib_u18 = _EstimateCapturingMockVaeLib(
        unsupported_groupsizes=(64,),
        unsupported_arches=("minimax_h3_image",),
    )
    loader._bind(lib_u18)

    z_sol = torch.randn((1, 24, 1, 2, 2), dtype=torch.float32)
    z_img = torch.randn((1, 24, 2, 2), dtype=torch.float32)

    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_u18)

        # All 4 entrypoints trigger lazy fallback in auto mode without monkeypatching CUDA
        for entry_kind in ("decode", "decode_tiled", "decode_normalized_latents_to_pixels", "ensure"):
            vae_s = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", dtype="fp32", backend="auto")
            assert vae_s.backend == "native" and vae_s.materialized is False
            if entry_kind == "decode":
                res = vae_s.decode(z_sol).sample
                assert res.shape == (1, 3, 1, 32, 32) and torch.isfinite(res).all()
            elif entry_kind == "decode_tiled":
                res = vae_s.decode_tiled(z_sol, tile_x=1, tile_y=1, overlap=0).sample
                assert res.shape == (1, 3, 1, 32, 32) and torch.isfinite(res).all()
            elif entry_kind == "decode_normalized_latents_to_pixels":
                res = vae_s.decode_normalized_latents_to_pixels(z_sol, clamp=True)
                assert res.shape == (1, 3, 1, 32, 32) and torch.isfinite(res).all()
            else:
                assert vae_s.ensure() is False
            assert vae_s.backend == "python"
            assert vae_s._native_handle is None
            assert vae_s._native_device is None
            assert vae_s._qf_is_native_vae is False
            assert vae_s.encoder is None and vae_s.quant_conv is None

        # Unsupported image_2d arch also falls back across entries
        vae_i = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cuda", dtype="fp32", backend="auto")
        assert vae_i.decode(z_img).sample.shape == (1, 3, 32, 32)
        assert vae_i.backend == "python"

        # Cold vae.to("cuda:1") then lazy fallback:
        # (1) CPU-only / non-physical CUDA host -> eff_dev == cpu cleanly
        with monkeypatch.context() as mp_cpu:
            mp_cpu.setattr(minimax_h3_vae, "_is_physical_cuda_device", lambda _dev: False)
            vae_cu1_cpu = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", dtype="fp32", backend="auto")
            vae_cu1_cpu.to("cuda:1")
            assert vae_cu1_cpu.device == torch.device("cuda", 1)
            assert vae_cu1_cpu.ensure() is False
            assert vae_cu1_cpu.device == torch.device("cpu")

        # (2) Physical CUDA host simulation -> nn.Module.to receives device=cuda:1, dtype=fp16
        vae_cu1_phys = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", dtype="fp16", backend="auto")
        vae_cu1_phys.to("cuda:1")
        to_calls: list[tuple[Any, Any]] = []
        orig_nn_to = nn.Module.to

        def _spy_nn_to(self_m: nn.Module, *a: Any, **kw: Any) -> Any:
            if self_m is vae_cu1_phys:
                to_calls.append((kw.get("device"), kw.get("dtype")))
                return self_m
            return orig_nn_to(self_m, *a, **kw)

        with monkeypatch.context() as mp2:
            mp2.setattr(minimax_h3_vae, "_is_physical_cuda_device", lambda dev: dev.type == "cuda")
            mp2.setattr(nn.Module, "to", _spy_nn_to)
            assert vae_cu1_phys.ensure() is False
        assert to_calls == [(torch.device("cuda", 1), torch.float16)]

        # 8-thread concurrent lazy fallback builds Python decoder ONLY once
        vae_conc = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", dtype="fp32", backend="auto")
        orig_load_dec = vae_conc._load_python_decoder_from_checkpoint
        load_dec_calls = 0

        def _spy_load_dec(*a: Any, **kw: Any) -> None:
            nonlocal load_dec_calls
            if not a and "sf" not in kw:
                load_dec_calls += 1
            time.sleep(0.02)
            orig_load_dec(*a, **kw)

        vae_conc._load_python_decoder_from_checkpoint = _spy_load_dec  # type: ignore[method-assign]
        created_before = len(lib_u18.vae_created)
        barrier = threading.Barrier(8)

        def _fb_worker(_idx: int) -> torch.Tensor:
            barrier.wait(timeout=5.0)
            return vae_conc.decode(z_sol).sample

        with ThreadPoolExecutor(max_workers=8) as pool:
            outs = list(pool.map(_fb_worker, range(8)))
        assert len(lib_u18.vae_created) == created_before + 1
        assert load_dec_calls == 1
        assert all(o.shape == (1, 3, 1, 32, 32) and torch.isfinite(o).all() for o in outs)

        # Fallback load failure rolls back decoder=None, post_quant_conv=None
        vae_rollback = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", dtype="fp32", backend="auto")
        orig_rb_load = vae_rollback._load_python_decoder_from_checkpoint

        def _boom_load(*a: Any, **kw: Any) -> None:
            orig_rb_load(*a, **kw)
            assert vae_rollback.decoder is not None
            raise RuntimeError("injected mid-fallback error")

        vae_rollback._load_python_decoder_from_checkpoint = _boom_load  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="injected mid-fallback error"):
            vae_rollback.ensure()
        assert vae_rollback.decoder is None
        assert vae_rollback.post_quant_conv is None
        assert vae_rollback.backend == "native"

        # Changing QF_VAE_BACKEND after load does NOT affect existing instances
        vae_snap_auto = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", dtype="fp32", backend="auto")
        vae_snap_nat = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", dtype="fp32", backend="native")
        mp.setenv("QF_VAE_BACKEND", "native")
        assert vae_snap_auto.ensure() is False
        assert vae_snap_auto.backend == "python"
        mp.setenv("QF_VAE_BACKEND", "auto")
        with pytest.raises(RuntimeError, match="unsupported convrot_groupsize=64"):
            vae_snap_nat.decode(z_sol)
        with pytest.raises(RuntimeError, match="unsupported convrot_groupsize=64"):
            vae_snap_nat.decode_tiled(z_sol)
        with pytest.raises(RuntimeError, match="unsupported convrot_groupsize=64"):
            vae_snap_nat.decode_normalized_latents_to_pixels(z_sol)


# ── S08: Non-UNSUPPORTED create errors & runtime decode UNSUPPORTED fail closed


def test_non_unsupported_and_runtime_unsupported_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_s08.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )
    for rc, exc_cls in (
        (capi.QF_ERR_OOM, errors.OutOfMemoryError),
        (capi.QF_ERR_INVALID_ARG, errors.InvalidArgError),
        (capi.QF_ERR_IO, errors.EngineIOError),
        (capi.QF_ERR_BACKEND, errors.BackendError),
        (capi.QF_ERR_INTERNAL, errors.InternalEngineError),
    ):
        lib_err = _EstimateCapturingMockVaeLib(vae_create_rc=rc)
        loader._bind(lib_err)
        with monkeypatch.context() as mp:
            mp.setattr(minimax_h3_vae, "load_lib", lambda _l=lib_err, **_kw: _l)
            vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16", backend="auto")
            with pytest.raises(exc_cls):
                vae.ensure()
            assert vae.backend == "native"
            assert vae._native_handle is not None
            vae.close()

    # QF_OK + null handle fails closed as InternalEngineError in auto mode too
    lib_null = _EstimateCapturingMockVaeLib(vae_create_null_handle=True)
    loader._bind(lib_null)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_null)
        vae_null = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16", backend="auto")
        with pytest.raises(errors.InternalEngineError):
            vae_null.ensure()
        assert vae_null.backend == "native"
        vae_null.close()

    # Hot runtime query_output_shape / decode QF_ERR_UNSUPPORTED fails closed (NO fallback!)
    lib_rt = _EstimateCapturingMockVaeLib()
    loader._bind(lib_rt)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_rt)
        vae_rt = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16", backend="auto")
        assert vae_rt.ensure() is True
    try:
        z = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)
        lib_rt.vae_query_rc = capi.QF_ERR_UNSUPPORTED
        with pytest.raises(errors.UnsupportedError):
            vae_rt.decode(z)
        assert vae_rt.backend == "native"
        lib_rt.vae_query_rc = capi.QF_OK

        lib_rt.vae_decode_rc = capi.QF_ERR_UNSUPPORTED
        with pytest.raises(errors.UnsupportedError):
            vae_rt.decode(z)
        assert vae_rt.backend == "native"
    finally:
        vae_rt.close()


# ── S09: Shared config validation, mutual exclusion, and FP32 stats preflight ─


def test_config_validation_and_fp32_stats_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_s09.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )

    # Reject invalid kwargs BEFORE touching disk or loading engine
    missing = tmp_path / "never_opened.safetensors"
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: (_ for _ in ()).throw(AssertionError("load_lib")))

    for bad_kw in (
        {"pinned_memory": 0},
        {"pinned_memory": 1},
        {"pinned_memory": "false"},
        {"pinned_memory": None},
        {"offload_mode": "AUTO"},
        {"offload_mode": " auto "},
        {"offload_mode": "cpu"},
        {"offload_mode": ""},
        {"offload_mode": None},
        {"offload_mode": 1},
        {"vram_budget_mb": -1},
        {"vram_budget_mb": True},
        {"vram_budget_mb": 1.5},
        {"vram_budget_mb": "0"},
        {"vram_budget_mb": core_config.MAX_VRAM_BUDGET_MB + 1},
        {"lazy": 0},
        {"lazy": 1},
        {"lazy": "true"},
        {"lazy": None},
        {"vram_budget_bytes": 0},
        {"vram_budget_bytes": -1},
        {"vram_budget_bytes": True},
        {"vram_budget_bytes": 1.5},
        {"vram_budget_bytes": (core_config.MAX_VRAM_BUDGET_MB + 1) << 20},
        {"vram_budget_bytes": 4096 * (1 << 20), "vram_budget_mb": 1024},
    ):
        with pytest.raises(ValueError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(missing, **bad_kw)  # type: ignore[arg-type]

    # Verify EngineConfig reuses shared L1 validate_runtime_memory_options
    calls: list[dict[str, Any]] = []
    orig_val = core_config.validate_runtime_memory_options

    def _spy_val(**kw: Any) -> tuple[bool, str, int]:
        calls.append(dict(kw))
        return orig_val(**kw)

    with monkeypatch.context() as mp:
        mp.setattr(core_config, "validate_runtime_memory_options", _spy_val)
        core_config.EngineConfig(pinned_memory=True, offload_mode="block_offload", vram_budget_mb=1024)
    assert calls == [{"pinned_memory": True, "offload_mode": "block_offload", "vram_budget_mb": 1024}]

    # Verify valid explicit overrides serialize into BOTH estimate_vram and qf_vae_create
    lib = _EstimateCapturingMockVaeLib()
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_ovr = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            ckpt,
            device="cuda",
            dtype="fp16",
            pinned_memory=True,
            offload_mode="block_offload",
            vram_budget_mb=2048,
        )
        try:
            vae_ovr.estimate_vram()
            assert vae_ovr.ensure() is True
            for cfg in (lib.vae_estimates[-1]["config"], lib.vae_created[-1]["config"]):
                assert cfg["pinned_memory"] is True
                assert cfg["offload_mode"] == "block_offload"
                assert cfg["vram_budget_mb"] == 2048
        finally:
            vae_ovr.close()

    # Verify FP32 stats overflow/underflow rejected BEFORE qf_vae_create under both lazy=True and lazy=False
    for idx, bad_meta in enumerate(({"latents_mean": [1e40] * 24}, {"latents_std": [1e-46] * 24})):
        bad_ckpt = _build_image_vae_checkpoint(
            tmp_path / f"s09_bad_stats_{idx}.safetensors",
            variant="image_2d",
            pqc_ndim=4,
            metadata_override=bad_meta,
            include_latents_stats_tensors=False,
        )
        for lazy_opt in (True, False):
            lib_stats = _EstimateCapturingMockVaeLib()
            loader._bind(lib_stats)
            with monkeypatch.context() as mp:
                mp.setattr(minimax_h3_vae, "load_lib", lambda _l=lib_stats, **_kw: _l)
                with pytest.raises(ValueError, match="latents_"):
                    QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                        bad_ckpt, device="cuda", dtype="fp16", lazy=lazy_opt
                    )
            assert lib_stats.vae_created == []


# ── S10: Selective safe_open, deferred encoder, 2D quant_conv, regular check ─


def test_selective_safe_open_deferred_encoder_and_2d_qc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_s10.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    img_ckpt = _build_image_vae_checkpoint(
        tmp_path / "img_s10.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=5,
        enc_conv_ndim=5,
    )

    read_keys: list[str] = []
    orig_safe_open = st_mod.safe_open

    class _SpySafeOpen:
        def __init__(self, path: Any, *args: Any, **kwargs: Any) -> None:
            self._inner = orig_safe_open(path, *args, **kwargs)

        def __enter__(self) -> _SpySafeOpen:
            self._sf = self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

        def keys(self) -> Any:
            return self._sf.keys()

        def metadata(self) -> Any:
            return self._sf.metadata()

        def get_tensor(self, name: str) -> torch.Tensor:
            read_keys.append(name)
            return self._sf.get_tensor(name)

    with monkeypatch.context() as mp:
        mp.setattr(st_mod, "safe_open", _SpySafeOpen)

        # (a) Native lazy=True reads ONLY latents_mean / latents_std
        lib = _EstimateCapturingMockVaeLib()
        loader._bind(lib)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        read_keys.clear()
        vae_nat = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cuda", dtype="fp16")
        assert set(read_keys) <= {"latents_mean", "latents_std"}
        vae_nat.close()

        # (b) Python fallback (both image_2d & sol) skips encoder.*, quant_conv.*, *.comfy_quant, mask_token
        read_keys.clear()
        vae_img_py = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cpu", backend="python")
        assert vae_img_py.encoder is None and vae_img_py.quant_conv is None
        assert not any(
            k.startswith(("encoder.", "quant_conv.", "decoder.quant_conv."))
            or k.endswith(".comfy_quant")
            or k.endswith("mask_token")
            for k in read_keys
        )

        # First encode() reads ONLY encoder.* and quant_conv.* (zero decoder keys!)
        read_keys.clear()
        px = torch.rand((1, 3, 32, 32))
        enc_out = vae_img_py.encode_pixels_to_normalized_latents(px)
        assert enc_out.shape == (1, 24, 1, 2, 2)
        assert vae_img_py.encoder is not None and vae_img_py.quant_conv is not None
        assert read_keys and all(
            k.startswith(("encoder.", "quant_conv.", "decoder.quant_conv.")) for k in read_keys
        )

        # (c) Lazy UnsupportedError fallback also skips encoder & comfy_quant until encode()
        lib_u18 = _EstimateCapturingMockVaeLib(unsupported_groupsizes=(64,))
        loader._bind(lib_u18)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_u18)
        vae_lazy_fb = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cuda", dtype="fp32")
        orig_fb_load = vae_lazy_fb._load_python_decoder_from_checkpoint

        def _clear_then_fb_load(*a: Any, **kw: Any) -> None:
            if not a and "sf" not in kw:
                read_keys.clear()
            orig_fb_load(*a, **kw)

        vae_lazy_fb._load_python_decoder_from_checkpoint = _clear_then_fb_load  # type: ignore[method-assign]
        assert vae_lazy_fb.ensure() is False
        assert vae_lazy_fb.encoder is None and vae_lazy_fb.quant_conv is None
        assert read_keys and not any(
            k.startswith(("encoder.", "quant_conv.")) or k.endswith(".comfy_quant")
            for k in read_keys
        )
        read_keys.clear()
        px_sol = torch.rand((1, 3, 1, 32, 32))
        enc_sol = vae_lazy_fb.encode_pixels_to_normalized_latents(px_sol)
        assert enc_sol.shape == (1, 24, 1, 2, 2)
        assert read_keys and all(
            k.startswith(("encoder.", "quant_conv.", "decoder.quant_conv.")) for k in read_keys
        )

    # (d) 2D [2C, 2C] quant_conv.weight detection + reshape to (2C, 2C, 1, 1, 1) on both image_2d & sol
    for base_ckpt, tag, px_sample in (
        (img_ckpt, "img_2d_qc", torch.rand((1, 3, 32, 32))),
        (sol_ckpt, "sol_2d_qc", torch.rand((1, 3, 1, 32, 32))),
    ):
        tmap: dict[str, torch.Tensor] = {}
        with orig_safe_open(str(base_ckpt), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                if k == "quant_conv.weight":
                    t = t.reshape(48, 48)
                tmap[k] = t
        ckpt_2d = tmp_path / f"{tag}.safetensors"
        st_save_file(tmap, str(ckpt_2d))
        info_2d = detect_minimax_h3_vae_checkpoint(ckpt_2d)
        assert info_2d.has_encoder is True
        vae_2d = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_2d, device="cpu", backend="python")
        assert vae_2d.encoder is None and vae_2d.quant_conv is None
        lat_2d = vae_2d.encode_pixels_to_normalized_latents(px_sample)
        assert lat_2d.shape == (1, 24, 1, 2, 2)
        assert vae_2d.quant_conv is not None and tuple(vae_2d.quant_conv.weight.shape) == (48, 48, 1, 1, 1)

    # (e) Negative: 4D-vs-5D mismatches and video 4D quant_conv STILL fail closed
    t_img: dict[str, torch.Tensor] = {}
    with orig_safe_open(str(img_ckpt), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            t_img[k] = sf.get_tensor(k)
    t_img_4d_qc = dict(t_img)
    t_img_4d_qc["quant_conv.weight"] = t_img_4d_qc["quant_conv.weight"].reshape(48, 48, 1, 1)
    p_5d_enc_4d_qc = tmp_path / "mismatch_5d_4d.safetensors"
    st_save_file(t_img_4d_qc, str(p_5d_enc_4d_qc))
    with pytest.raises(ValueError, match="Mismatched dimensions"):
        detect_minimax_h3_vae_checkpoint(p_5d_enc_4d_qc)

    # (f) Direct cls(info) keeps defer_encoder=False -> eager encoder
    info_sol = detect_minimax_h3_vae_checkpoint(sol_ckpt)
    direct_vae = QuantFuncMiniMaxH3VideoVAE(info_sol)
    assert direct_vae.encoder is not None and direct_vae.quant_conv is not None

    # (g) Regular file pre-check rejects dir, broken symlink, and FIFO before safe_open
    with pytest.raises(ValueError, match="regular file"):
        _validate_regular_safetensors_path(tmp_path)
    broken = tmp_path / "broken_s10.safetensors"
    broken.symlink_to(tmp_path / "missing_target.safetensors")
    with pytest.raises(ValueError, match="regular file"):
        _validate_regular_safetensors_path(broken)
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "fifo_s10.safetensors"
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match="regular file"):
            _validate_regular_safetensors_path(fifo)


# ── S11: L0 _LIVE_HANDLES integration, GC, deferred discard, and atexit LIFO ─


def test_l0_live_handles_gc_deferred_discard_and_atexit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. minimax_h3_vae.py (and all _h3_vae submodules) must NOT register their own atexit hook; handle.__all__ untouched
    from tests._source_map import read_logical_source

    vae_src = read_logical_source(REPO_ROOT, "quantfunc/models/minimax_h3_vae.py")
    tree = ast.parse(vae_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name != "atexit" for a in node.names)
        elif isinstance(node, ast.Attribute) and node.attr == "register":
            assert not (isinstance(node.value, ast.Name) and node.value.id == "atexit")
    assert "register_live_handle" not in handle.__all__
    assert "discard_live_handle" not in handle.__all__

    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_s11.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )
    lib = _EstimateCapturingMockVaeLib()
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_gc = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
        assert vae_gc.ensure() is True
    gc_hid = lib._next_vae_id
    with handle._LIVE_HANDLES_LOCK:
        assert vae_gc._native_handle._real in handle._LIVE_HANDLES  # type: ignore[union-attr]

    # del + gc.collect() non-blockingly enqueues native handle onto _DEFERRED_RAW_C_DESTROYS; safe drain destroys it!
    del vae_gc
    gc.collect()
    handle._drain_deferred_raw_c_destroys(suppress_errors=True)
    assert gc_hid in lib.vae_destroyed

    # _REGISTRY_SNAPSHOT_DEPTH > 0 defers discard with (self, True, False) without reference_audio_pending
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_snap = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
        assert vae_snap.ensure() is True
    real_nh = vae_snap._native_handle._real  # type: ignore[union-attr]
    assert not hasattr(real_nh, "reference_audio_pending")
    with handle._LIVE_HANDLES_LOCK:
        handle._REGISTRY_SNAPSHOT_DEPTH += 1
        try:
            real_nh.destroy()  # type: ignore[union-attr]
            assert any(item[0] is real_nh and item[1:] == (True, False) for item in handle._DEFERRED_REG_DISCARDS)
        finally:
            handle._REGISTRY_SNAPSHOT_DEPTH -= 1
            if handle._REGISTRY_SNAPSHOT_DEPTH == 0 and handle._DEFERRED_REG_DISCARDS:
                handle._apply_registry_discards_locked(handle._DEFERRED_REG_DISCARDS)
                handle._DEFERRED_REG_DISCARDS.clear()
        assert real_nh not in handle._LIVE_HANDLES

    # Real subprocess atexit LIFO verification: cancel cb -> oom cb -> _shutdown_all_handles destroys VAE
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(REPO_ROOT / 'tests')!r})
        import torch
        from test_minimax_h3_vae_native import MockVaeEngineLib
        from quantfunc.models import minimax_h3_vae
        from quantfunc.native import capi, loader

        events = []
        lib = MockVaeEngineLib(include_oom_cb=True, include_vae=True)
        orig_destroy = lib.qf_vae_destroy
        def _spy_vae_destroy(h):
            events.append("destroy_vae")
            return orig_destroy(h)
        lib.qf_vae_destroy = _spy_vae_destroy

        orig_oom_fn = lib.qf_set_host_oom_reclaim_cb._fn
        def _spy_oom(cb, ud):
            if cb is None:
                events.append("unreg_oom")
            return orig_oom_fn(cb, ud)
        lib.qf_set_host_oom_reclaim_cb._fn = _spy_oom

        def _spy_cancel(cb, ud):
            if cb is None:
                events.append("unreg_cancel")
            return capi.QF_OK
        lib.qf_set_cancel_cb = _spy_cancel

        loader._bind(lib)
        loader.set_cancel_callback(lib, lambda: 0)
        minimax_h3_vae.load_lib = lambda **_kw: lib
        vae = minimax_h3_vae.QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            {str(ckpt)!r}, device="cuda", dtype="fp16", backend="native"
        )
        vae.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
        # Register print after handle/loader atexit registrations? Wait: atexit runs LIFO, so register printer FIRST:
        # Instead, wrap _shutdown_all_handles to print events right after it completes!
        import quantfunc.native.handle as hmod
        orig_shutdown = hmod._shutdown_all_handles
        def _wrapped_shutdown():
            orig_shutdown()
            print("EVENTS=" + ",".join(events), flush=True)
        # Replace atexit target by wrapping globals used inside handle._shutdown_all_handles or monkeypatching fn in place
        hmod._LIVE_HANDLES_LOCK  # keep reference
        orig_cls_shutdown = minimax_h3_vae._NativeVaeHandle._destroy_for_shutdown
        def _spy_shutdown_item(self_h):
            orig_cls_shutdown(self_h)
            print("EVENTS=" + ",".join(events), flush=True)
        minimax_h3_vae._NativeVaeHandle._destroy_for_shutdown = _spy_shutdown_item
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "ignore::FutureWarning", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == "", f"Unexpected stderr:\n{proc.stderr}"
    assert "EVENTS=unreg_cancel,unreg_oom,destroy_vae" in proc.stdout


# ── S12: Pipeline vae_* forwarding & failure cleanup (h3 & h3_image) ────────


def test_pipeline_vae_kwargs_forwarding_and_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "pipe_sol.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )
    img_vae_ckpt = _build_image_vae_checkpoint(
        tmp_path / "pipe_img_vae.safetensors", variant="image_2d", pqc_ndim=4
    )
    xfm_ckpt = _make_h3_image_ckpt(tmp_path / "pipe_h3_img_xfm.safetensors", pdd_steps=6)

    seen_calls: list[dict[str, Any]] = []
    stub_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cpu", backend="python")

    class _StubXfm:
        _is_quantfunc_transformer = True
        device = torch.device("cpu")

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

    class _FakePipe:
        @classmethod
        def from_pretrained(cls, model_id: str, transformer: Any, **kw: Any) -> Any:
            return SimpleNamespace(model_id=model_id, transformer=transformer, vae=kw.get("vae"), scheduler=None)

    with monkeypatch.context() as mp:
        mp.setattr(
            minimax_h3_vae.QuantFuncMiniMaxH3VideoVAE,
            "from_pretrained",
            classmethod(lambda cls, p, **kw: seen_calls.append(dict(kw)) or stub_vae),
        )
        # Default forwarding on both pipelines
        h3_pipe_mod.load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            transformer=_StubXfm(),
            vae_path=sol_ckpt,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_FakePipe,
        )
        h3_img_pipe_mod.load_minimax_h3_image_pipeline(
            xfm_ckpt,
            transformer=_StubXfm(),
            vae_path=img_vae_ckpt,
            attach_hooks=False,
            scheduler=None,
        )
        for kw in seen_calls:
            assert kw["pinned_memory"] is False
            assert kw["offload_mode"] == "auto"
            assert kw["vram_budget_mb"] == 0
            assert kw["lazy"] is True

        # Explicit override forwarding on both pipelines
        seen_calls.clear()
        h3_pipe_mod.load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            transformer=_StubXfm(),
            vae_path=sol_ckpt,
            vae_pinned_memory=True,
            vae_offload_mode="block_offload",
            vae_vram_budget_mb=2048,
            vae_lazy=False,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_FakePipe,
        )
        h3_img_pipe_mod.load_minimax_h3_image_pipeline(
            xfm_ckpt,
            transformer=_StubXfm(),
            vae_path=img_vae_ckpt,
            vae_pinned_memory=True,
            vae_offload_mode="block_offload",
            vae_vram_budget_mb=2048,
            vae_lazy=False,
            attach_hooks=False,
            scheduler=None,
        )
        for kw in seen_calls:
            assert kw["pinned_memory"] is True
            assert kw["offload_mode"] == "block_offload"
            assert kw["vram_budget_mb"] == 2048
            assert kw["lazy"] is False

    # Failure cleanup in load_minimax_h3_pipeline for BOTH vae_lazy=True and vae_lazy=False
    orig_close = QuantFuncMiniMaxH3VideoVAE.close
    orig_from_pretrained = QuantFuncMiniMaxH3VideoVAE.from_pretrained

    for vae_lazy_opt in (True, False):
        lib_fail = _EstimateCapturingMockVaeLib()
        loader._bind(lib_fail)
        closed_vaes: list[QuantFuncMiniMaxH3VideoVAE] = []

        def _spy_close(
            self_v: QuantFuncMiniMaxH3VideoVAE,
            _closed: list[QuantFuncMiniMaxH3VideoVAE] = closed_vaes,
        ) -> None:
            _closed.append(self_v)
            orig_close(self_v)

        class _BoomPipe:
            @classmethod
            def from_pretrained(cls, *_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("boom pipe")

        with monkeypatch.context() as mp:
            mp.setattr(minimax_h3_vae, "load_lib", lambda _l=lib_fail, **_kw: _l)
            mp.setattr(
                minimax_h3_vae.QuantFuncMiniMaxH3VideoVAE,
                "from_pretrained",
                classmethod(lambda cls, p, **kw: orig_from_pretrained(p, **{**kw, "device": "cuda"})),
            )
            mp.setattr(QuantFuncMiniMaxH3VideoVAE, "close", _spy_close)
            with pytest.raises(RuntimeError, match="boom pipe"):
                h3_pipe_mod.load_minimax_h3_pipeline(
                    "MiniMaxAI/MiniMax-H3",
                    transformer=_StubXfm(),
                    vae_path=sol_ckpt,
                    vae_lazy=vae_lazy_opt,
                    attach_hooks=False,
                    scheduler=None,
                    pipeline_cls=_BoomPipe,
                )
        assert len(closed_vaes) == 1
        assert closed_vaes[0]._native_handle is not None and closed_vaes[0]._native_handle._is_closed()
        assert lib_fail.vae_handles == {}
        if vae_lazy_opt:
            assert len(lib_fail.vae_created) == 0 and len(lib_fail.vae_destroyed) == 0
        else:
            assert len(lib_fail.vae_created) == 1 and len(lib_fail.vae_destroyed) == 1

    # External caller-provided VAE is NEVER closed on post-init failure, while newly created transformer IS closed
    ext_vae_closes = 0

    class _ExtVae:
        def close(self) -> None:
            nonlocal ext_vae_closes
            ext_vae_closes += 1

    xfm_closed = 0

    class _CreatedXfm:
        _is_quantfunc_transformer = True

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

        def close(self) -> None:
            nonlocal xfm_closed
            xfm_closed += 1

    class _BoomPipe2:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("boom pipe 2")

    with monkeypatch.context() as mp:
        mp.setattr(
            h3_pipe_mod.QuantFuncMiniMaxH3Transformer3DModel,
            "from_pretrained",
            classmethod(lambda cls, *_a, **_kw: _CreatedXfm()),
        )
        with pytest.raises(RuntimeError, match="boom pipe 2"):
            h3_pipe_mod.load_minimax_h3_pipeline(
                "MiniMaxAI/MiniMax-H3",
                vae=_ExtVae(),
                attach_hooks=False,
                scheduler=None,
                pipeline_cls=_BoomPipe2,
            )
    assert ext_vae_closes == 0
    assert xfm_closed == 1


# ── S14: Mutation arms SM1-SM9 (source-level exec mutations MUST turn RED!) ─


def test_agile_loading_mutations_turn_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt_256, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sm_256.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
        has_encoder=True,
    )
    ckpt_64, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sm_64.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )

    fp_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE.from_pretrained))
    try_src = textwrap.dedent(inspect.getsource(minimax_h3_vae._try_load_native_vae_handle))
    unl_src = textwrap.dedent(inspect.getsource(_LazyNativeVaeHandle.unload_vram))
    ens_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE._ensure_native_or_fallback))
    res_src = textwrap.dedent(inspect.getsource(_resolve_vae_vram_budget_mb))

    # SM1: mutating from_pretrained default lazy=True -> lazy=False -> S01 turns RED
    mut_sm1 = fp_src.replace("lazy: bool = True,", "lazy: bool = False,", 1)
    assert mut_sm1 != fp_src
    ns1: dict[str, Any] = {}
    exec(mut_sm1, minimax_h3_vae.__dict__, ns1)
    lib1 = _EstimateCapturingMockVaeLib()
    loader._bind(lib1)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib1)
        mp.setattr(QuantFuncMiniMaxH3VideoVAE, "from_pretrained", ns1["from_pretrained"])
        vae1 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_256, device="cuda", dtype="fp16")
        try:
            with pytest.raises(AssertionError):
                assert len(lib1.vae_created) == 0
        finally:
            vae1.close()

    # SM2: mutating _try_load_native_vae_handle pinned_memory -> True -> S01/S09 turns RED
    mut_sm2 = try_src.replace('"pinned_memory": pinned_memory,', '"pinned_memory": True,', 1)
    assert mut_sm2 != try_src
    ns2: dict[str, Any] = {}
    exec(mut_sm2, minimax_h3_vae.__dict__, ns2)
    lib2 = _EstimateCapturingMockVaeLib()
    loader._bind(lib2)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib2)
        mp.setattr(minimax_h3_vae, "_try_load_native_vae_handle", ns2["_try_load_native_vae_handle"])
        vae2 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_256, device="cuda", dtype="fp16")
        try:
            vae2.ensure()
            with pytest.raises(AssertionError):
                assert lib2.vae_created[-1]["config"]["pinned_memory"] is False
        finally:
            vae2.close()

    # SM3: mutating _try_load_native_vae_handle offload_mode -> "resident" -> S01/S09 turns RED
    mut_sm3 = try_src.replace('"offload_mode": offload_mode,', '"offload_mode": "resident",', 1)
    assert mut_sm3 != try_src
    ns3: dict[str, Any] = {}
    exec(mut_sm3, minimax_h3_vae.__dict__, ns3)
    lib3 = _EstimateCapturingMockVaeLib()
    loader._bind(lib3)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib3)
        mp.setattr(minimax_h3_vae, "_try_load_native_vae_handle", ns3["_try_load_native_vae_handle"])
        vae3 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_256, device="cuda", dtype="fp16")
        try:
            vae3.ensure()
            with pytest.raises(AssertionError):
                assert lib3.vae_created[-1]["config"]["offload_mode"] == "auto"
        finally:
            vae3.close()

    # SM4: mutating _LazyNativeVaeHandle.unload_vram to call self.ensure() -> S04 turns RED
    from quantfunc.native._handle import vae_audio_handle as _vae_handle_mod

    mut_sm4 = unl_src.replace("if real is None:\n            return 0", "if real is None:\n            real = self.ensure()", 1)
    assert mut_sm4 != unl_src
    ns4: dict[str, Any] = {}
    exec(mut_sm4, _vae_handle_mod.__dict__, ns4)
    lib4 = _EstimateCapturingMockVaeLib()
    loader._bind(lib4)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib4)
        vae4 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_256, device="cuda", dtype="fp16")
        mp.setattr(_LazyNativeVaeHandle, "unload_vram", ns4["unload_vram"])
        try:
            vae4.unload_vram()
            with pytest.raises(AssertionError):
                assert lib4.vae_created == []
        finally:
            vae4.close()

    # SM5: mutating _LazyNativeVaeHandle.unload_vram to skip _validate_unload_bytes_uint64 -> S04 turns RED
    mut_sm5 = unl_src.replace("req = _w._validate_unload_bytes_uint64(bytes_requested)", "req = bytes_requested", 1)
    assert mut_sm5 != unl_src
    ns5: dict[str, Any] = {}
    exec(mut_sm5, _vae_handle_mod.__dict__, ns5)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib4)
        vae5 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_256, device="cuda", dtype="fp16")
        mp.setattr(_LazyNativeVaeHandle, "unload_vram", ns5["unload_vram"])
        assert vae5._native_handle is not None
        try:
            with pytest.raises(pytest.fail.Exception):
                with pytest.raises(ValueError, match="uint64"):
                    vae5._native_handle.unload_vram(True)
        finally:
            vae5.close()

    # SM6: mutating _ensure_native_or_fallback to ignore self._require_native -> S07 turns RED
    mut_sm6 = ens_src.replace("if self._require_native:\n                raise RuntimeError(str(exc)) from exc", "pass", 1)
    assert mut_sm6 != ens_src
    ns6: dict[str, Any] = {}
    exec(mut_sm6, minimax_h3_vae.__dict__, ns6)
    lib6 = _EstimateCapturingMockVaeLib(unsupported_groupsizes=(64,))
    loader._bind(lib6)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib6)
        vae6 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_64, device="cuda", dtype="fp32", backend="native")
        mp.setattr(QuantFuncMiniMaxH3VideoVAE, "_ensure_native_or_fallback", ns6["_ensure_native_or_fallback"])
        with pytest.raises(pytest.fail.Exception):
            with pytest.raises(RuntimeError, match="unsupported convrot_groupsize=64"):
                vae6.ensure()

    # SM7: mutating _ensure_native_or_fallback to hardcode cpu instead of eff_dev -> S07 turns RED
    from quantfunc.models._h3_vae import video_vae as _h3_video_vae_mod

    mut_sm7 = ens_src.replace(
        'eff_dev = target_dev if _nv._is_physical_cuda_device(target_dev) else torch.device("cpu")',
        'eff_dev = torch.device("cpu")',
        1,
    )
    assert mut_sm7 != ens_src
    ns7: dict[str, Any] = {}
    exec(mut_sm7, _h3_video_vae_mod.__dict__, ns7)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib6)
        vae7 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_64, device="cuda", dtype="fp16", backend="auto")
        vae7.to("cuda:1")
        seen_devs: list[Any] = []
        orig_nn_to7 = nn.Module.to
        mp.setattr(QuantFuncMiniMaxH3VideoVAE, "_ensure_native_or_fallback", ns7["_ensure_native_or_fallback"])
        mp.setattr(minimax_h3_vae, "_is_physical_cuda_device", lambda dev: dev.type == "cuda")
        mp.setattr(
            nn.Module,
            "to",
            lambda self_m, *a, **kw: (seen_devs.append(kw.get("device")) or self_m)
            if self_m is vae7
            else orig_nn_to7(self_m, *a, **kw),
        )
        vae7.ensure()
        with pytest.raises(AssertionError):
            assert seen_devs == [torch.device("cuda", 1)]

    # SM8: mutating _resolve_vae_vram_budget_mb to drop mutual exclusion check -> S09 turns RED
    mut_sm8 = res_src.replace("if vram_budget_mb > 0:", "if False:", 1)
    assert mut_sm8 != res_src
    ns8: dict[str, Any] = {}
    exec(mut_sm8, {**minimax_h3_vae.__dict__, **_resolve_vae_vram_budget_mb.__globals__}, ns8)
    mut_fn8 = ns8.get("_resolve_vae_vram_budget_mb") or ns8["resolve_vram_budget_mb"]
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "_resolve_vae_vram_budget_mb", mut_fn8)
        with pytest.raises(pytest.fail.Exception):
            with pytest.raises(ValueError, match="Cannot pass both"):
                QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                    ckpt_256,
                    device="cpu",
                    backend="python",
                    vram_budget_bytes=4096 * (1 << 20),
                    vram_budget_mb=1024,
                )

    # SM9: mutating from_pretrained Python path defer_encoder=True -> defer_encoder=False -> S10 turns RED
    mut_sm9 = fp_src.replace("defer_encoder=True,", "defer_encoder=False,", 1)
    assert mut_sm9 != fp_src
    ns9: dict[str, Any] = {}
    exec(mut_sm9, minimax_h3_vae.__dict__, ns9)
    with monkeypatch.context() as mp:
        mp.setattr(QuantFuncMiniMaxH3VideoVAE, "from_pretrained", ns9["from_pretrained"])
        vae9 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_64, device="cpu", backend="python")
        with pytest.raises(AssertionError):
            assert vae9.encoder is None and vae9.quant_conv is None
