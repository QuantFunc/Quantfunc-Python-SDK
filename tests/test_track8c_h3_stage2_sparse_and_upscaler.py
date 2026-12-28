"""Track 8C SDK unit tests: Stage-2 FP32-rounded sparse split and post-device upscaler BF16 + unload."""
from __future__ import annotations

import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from quantfunc.core.sol import (
    SolConfig,
    compute_effective_dense_steps,
    split_stage_dense_steps,
)
from quantfunc.models.upscalers.h3_latent_upscaler import (
    H3_LATENTS_MEAN,
    H3_LATENTS_STD,
)
from quantfunc.pipelines.h3_upscaler import MiniMaxH3NeuralLatentUpscaler
from quantfunc.pipelines.minimax_h3 import (
    _stage_sparse_dense_scope,
    make_minimax_h3_two_stage_stages,
)


def test_cpp_fp32_rounding_and_type_guards():
    # Match FP32-rounded fraction ceiling semantics exactly
    assert compute_effective_dense_steps(0, 0.1, 10) == 2
    assert split_stage_dense_steps(0, 0.1, 10, 1) == (1, 1)
    assert compute_effective_dense_steps(0, 0.2, 10) == 3
    assert split_stage_dense_steps(0, 0.2, 10, 2) == (2, 1)
    assert compute_effective_dense_steps(1, 0.5, 10) == 1
    assert split_stage_dense_steps(0, 0.75, 4, 2) == (2, 1)
    # Boundary coverage: total_steps=0, split_step=0, split>=total, None, tiny 1e-50 frac
    assert compute_effective_dense_steps(None, None, 10) == 0
    assert compute_effective_dense_steps(0, 0.5, 0) == 0
    assert split_stage_dense_steps(0, 0.5, 0, 0) == (0, 0)
    assert split_stage_dense_steps(2, 0.0, 4, 0) == (0, 2)
    assert split_stage_dense_steps(2, 0.0, 4, 4) == (2, 0)
    assert compute_effective_dense_steps(0, 1e-50, 10) == 0

    # Mutation arm #24: compile real mutated compute_effective_dense_steps (FP64) & _stage_sparse_dense_scope (omit frac=0.0)
    import contextlib as _contextlib
    import inspect as _inspect
    import textwrap as _textwrap
    import quantfunc.pipelines.minimax_h3 as _mh3

    eff_src = _textwrap.dedent(_inspect.getsource(compute_effective_dense_steps))
    assert eff_src.count("_f32(fsf)") == 1
    eff_ns: dict = {}
    exec(compile(eff_src.replace("_f32(fsf)", "fsf", 1), "<mut_m24_eff>", "exec"), compute_effective_dense_steps.__globals__, eff_ns)
    with pytest.raises(AssertionError):
        assert eff_ns["compute_effective_dense_steps"](0, 0.1, 10) == 2

    scope_fn = _mh3._stage_sparse_dense_scope
    scope_src = _textwrap.dedent(_inspect.getsource(scope_fn))
    assert scope_src.count("first_steps_dense_frac=0.0,") == 1
    scope_ns: dict = {}
    mut_scope_src = scope_src.replace(
        "first_steps_dense_frac=0.0,",
        "first_steps_dense_frac=cur_sol.first_steps_dense_frac,",
        1,
    )
    exec(
        compile(mut_scope_src, "<mut_m24_scope>", "exec"),
        {**scope_fn.__wrapped__.__globals__, "contextlib": _contextlib},
        scope_ns,
    )
    mut_scope = scope_ns["_stage_sparse_dense_scope"]
    mut_pipe = SimpleNamespace(
        transformer=SimpleNamespace(
            sol_config=SolConfig.from_profile("fast", first_steps_dense=0, first_steps_dense_frac=0.75)
        )
    )
    with mut_scope(mut_pipe, total_steps=4, split_step=2, is_stage2=True):
        with pytest.raises(AssertionError):
            assert mut_pipe.transformer.sol_config.first_steps_dense_frac == 0.0

    for bad in (True, False, "1", -1, 1.5):
        with pytest.raises(ValueError):
            compute_effective_dense_steps(first_steps_dense=bad, total_steps=10)
        with pytest.raises(ValueError):
            split_stage_dense_steps(0, 0.1, 10, bad)
    for bad_frac in (True, "0.1", -0.01, 1.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            compute_effective_dense_steps(0, bad_frac, 10)


def test_stage2_sparse_global_partition_sdk_and_exception_restore():
    captured_sols = []

    class _FakePipe:
        def __init__(self, sol_cfg):
            self.transformer = SimpleNamespace(sol_config=sol_cfg)

        def __call__(self, **_kwargs):
            captured_sols.append(self.transformer.sol_config)
            return SimpleNamespace(frames=torch.zeros((1, 4, 2, 4, 4)), audio=None)

    def _run_stages(sol_cfg, *, total_steps=4, split_step=2, sigmas=None):
        captured_sols.clear()
        orig = sol_cfg
        pipe = _FakePipe(orig)
        stages = make_minimax_h3_two_stage_stages(
            width=384,
            height=672,
            num_frames=25,
            total_steps=total_steps,
            split_step=split_step,
            sigmas=sigmas,
            output_type="latent",
        )
        stages[0].stage_call_adapter(pipe, stages[0], None, {})
        stages[1].stage_call_adapter(pipe, stages[1], None, {})
        assert pipe.transformer.sol_config is orig
        return list(captured_sols)

    # fsd=1, total=4, split=2 -> S1=1, S2=0 with explicit first_steps_dense_frac=0.0
    s1, s2 = _run_stages(SolConfig.from_profile("fast", first_steps_dense=1))
    assert s1.first_steps_dense == 1 and s1.first_steps_dense_frac == 0.0
    assert s2.first_steps_dense == 0 and s2.first_steps_dense_frac == 0.0

    # fsd=0, frac=0.75, total=4 (eff=3), split=2 -> S1=2, S2=1
    s1, s2 = _run_stages(SolConfig.from_profile("fast", first_steps_dense=0, first_steps_dense_frac=0.75))
    assert s1.first_steps_dense == 2 and s1.first_steps_dense_frac == 0.0
    assert s2.first_steps_dense == 1 and s2.first_steps_dense_frac == 0.0

    # FP32 rounding boundary: frac=0.1, total=10, split=1 -> eff=2 -> S1=1, S2=1
    sig10 = [1.0 - 0.1 * i for i in range(11)]
    s1, s2 = _run_stages(
        SolConfig.from_profile("fast", first_steps_dense=0, first_steps_dense_frac=0.1),
        split_step=1,
        sigmas=sig10,
    )
    assert s1.first_steps_dense == 1 and s2.first_steps_dense == 1 and s2.first_steps_dense_frac == 0.0

    # FP32 rounding boundary: frac=0.2, total=10, split=2 -> eff=3 -> S1=2, S2=1
    s1, s2 = _run_stages(
        SolConfig.from_profile("fast", first_steps_dense=0, first_steps_dense_frac=0.2),
        split_step=2,
        sigmas=sig10,
    )
    assert s1.first_steps_dense == 2 and s2.first_steps_dense == 1 and s2.first_steps_dense_frac == 0.0

    # Direct SolConfig(enabled=True, profile=...) with default None preserves Stage-1 dense=1
    for prof in ("fast", "balanced", "quality"):
        s1, s2 = _run_stages(SolConfig(enabled=True, profile=prof))
        assert s1.first_steps_dense == 1 and s1.first_steps_dense_frac == 0.0, prof
        assert s2.first_steps_dense == 0 and s2.first_steps_dense_frac == 0.0, prof

    # Explicit first_steps_dense=0 overrides profile default
    s1, s2 = _run_stages(SolConfig(enabled=True, profile="fast", first_steps_dense=0))
    assert s1.first_steps_dense == 0 and s2.first_steps_dense == 0

    # off / None are strict no-ops
    off_cfg = SolConfig.from_profile("off")
    s1, s2 = _run_stages(off_cfg)
    assert s1 is off_cfg and s2 is off_cfg
    s1, s2 = _run_stages(None)
    assert s1 is None and s2 is None

    # Exception restores original sol_config unconditionally
    orig_cfg = SolConfig.from_profile("fast", first_steps_dense=1)
    pipe_err = _FakePipe(orig_cfg)
    with pytest.raises(RuntimeError, match="boom"):
        with _stage_sparse_dense_scope(pipe_err, total_steps=4, split_step=2, is_stage2=True):
            assert pipe_err.transformer.sol_config.first_steps_dense == 0
            raise RuntimeError("boom")
    assert pipe_err.transformer.sol_config is orig_cfg

    # Invalid sol_config type fails closed
    pipe_bad = _FakePipe({"enabled": True})
    with pytest.raises(ValueError, match="SolConfig"):
        with _stage_sparse_dense_scope(pipe_bad, total_steps=4, split_step=2, is_stage2=True):
            pass


def test_sdk_upscaler_post_device_dtype_native_and_python_unload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ckpt = tmp_path / "up.safetensors"
    ckpt.write_bytes(b"\x00" * 16)
    c = len(H3_LATENTS_MEAN)
    video = torch.zeros((1, c, 2, 4, 4), dtype=torch.float32)

    seen_cfgs = []
    seen_dtypes = []
    destroyed = [0]

    class _FakeHandle:
        def new_run_params(self):
            return SimpleNamespace()

        def run(self, rp):
            seen_dtypes.append((rp.in_dtype, rp.out_dtype))
            raise RuntimeError("native_run_boom")

        def destroy(self):
            destroyed[0] += 1

    def _fake_create(_lib, *, weights_path, device_id, config_json):
        seen_cfgs.append((device_id, dict(config_json)))
        return _FakeHandle()

    orig_to = torch.Tensor.to
    orig_empty = torch.empty

    def _cpu_to(self_t, *a, **kw):
        dev = kw.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kw = dict(kw, device=torch.device("cpu"))
        return orig_to(self_t, *a, **kw)

    def _cpu_empty(*a, **kw):
        dev = kw.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kw = dict(kw, device=torch.device("cpu"))
        return orig_empty(*a, **kw)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 6) if dev.index == 1 else (7, 5))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: SimpleNamespace(cuda_stream=0x1234))
    monkeypatch.setattr(torch.Tensor, "to", _cpu_to)
    monkeypatch.setattr(torch, "empty", _cpu_empty)

    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_fake_create),
        mock.patch("quantfunc.native.handle.sync_native_auth_config", create=True),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config"),
    ):
        # parallel_config routes to cuda:1 (SM86 -> bf16) even though video is on CPU
        up_sm86 = MiniMaxH3NeuralLatentUpscaler(
            model_path=str(ckpt),
            backend="native",
            devices=[1],
            _lib=object(),
        )
        with pytest.raises(RuntimeError, match="native_run_boom"):
            up_sm86.upscale_tensor(video, target_height=256, target_width=256)
        assert seen_cfgs[-1][0] == 1
        assert seen_cfgs[-1][1]["compute_dtype"] == "bf16"
        assert seen_dtypes[-1] == (2, 2)  # QF_DTYPE_BF16
        assert destroyed[0] == 1

        # SM75 (cuda:0) -> fp32
        up_sm75 = MiniMaxH3NeuralLatentUpscaler(
            model_path=str(ckpt),
            backend="native",
            device="cuda:0",
            _lib=object(),
        )
        with pytest.raises(RuntimeError, match="native_run_boom"):
            up_sm75.upscale_tensor(video, target_height=256, target_width=256)
        assert seen_cfgs[-1][1]["compute_dtype"] == "fp32"
        assert seen_dtypes[-1] == (0, 0)  # QF_DTYPE_FP32
        assert destroyed[0] == 2

        # Positive native path + explicit fp16 / fp32 / float64 (float64 coerced to fp32: zero 8B/4B mismatch!)
        native_seen_sizes: list[tuple[int, int, int, int]] = []

        class _OkFakeHandle:
            def new_run_params(self):
                return SimpleNamespace()

            def run(self, rp):
                native_seen_sizes.append((rp.in_dtype, rp.out_dtype, rp.latent_in_bytes, rp.latent_out_capacity))
                # Fill output buffer via ctypes float view with 1.0 -> y == std + mean
                if rp.out_dtype == 0:
                    ctypes_arr = (ctypes.c_float * (rp.latent_out_capacity // 4)).from_address(rp.latent_out)
                    for i in range(len(ctypes_arr)):
                        ctypes_arr[i] = 1.0
                else:
                    ctypes.memset(rp.latent_out, 0, rp.latent_out_capacity)

            def destroy(self):
                destroyed[0] += 1

        import ctypes

        with mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=lambda *_a, **kw: (seen_cfgs.append((kw["device_id"], dict(kw["config_json"]))), _OkFakeHandle())[1]):
            # Positive fp32 path verifies y_norm.float() * norm_std + norm_mean
            up_fp32 = MiniMaxH3NeuralLatentUpscaler(
                model_path=str(ckpt),
                backend="native",
                device="cuda:0",
                compute_dtype=torch.float32,
                _lib=object(),
            )
            out_ok = up_fp32.upscale_tensor(video, target_height=256, target_width=256)
            expected_ch0 = float(H3_LATENTS_STD[0] + H3_LATENTS_MEAN[0])
            assert torch.allclose(out_ok[:, 0], torch.full_like(out_ok[:, 0], expected_ch0), atol=1e-4)
            assert seen_cfgs[-1][1]["compute_dtype"] == "fp32"

            # Explicit fp16 honored
            up_fp16 = MiniMaxH3NeuralLatentUpscaler(
                model_path=str(ckpt),
                backend="native",
                device="cuda:0",
                compute_dtype=torch.float16,
                _lib=object(),
            )
            up_fp16.upscale_tensor(video, target_height=256, target_width=256)
            assert seen_cfgs[-1][1]["compute_dtype"] == "fp16"
            assert native_seen_sizes[-1][0] == 1 and native_seen_sizes[-1][1] == 1  # QF_DTYPE_FP16

            # float64 coerced to fp32 (4 B/elem, never 8 B/elem!)
            up_fp64 = MiniMaxH3NeuralLatentUpscaler(
                model_path=str(ckpt),
                backend="native",
                device="cuda:0",
                compute_dtype=torch.float64,
                _lib=object(),
            )
            out_fp64 = up_fp64.upscale_tensor(video, target_height=256, target_width=256)
            assert seen_cfgs[-1][1]["compute_dtype"] == "fp32"
            assert native_seen_sizes[-1][0] == 0 and native_seen_sizes[-1][1] == 0
            expected_in_bytes = int(video.numel() * 4)
            expected_out_bytes = int(out_fp64.numel() * 4)
            assert native_seen_sizes[-1][2] == expected_in_bytes
            assert native_seen_sizes[-1][3] == expected_out_bytes
            assert torch.allclose(out_fp64[:, 0], torch.full_like(out_fp64[:, 0], expected_ch0), atol=1e-4)

    # _resolve_compute_dtype with unqualified torch.device("cuda") when current_device() != 0 & CUDA unavailable
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert up_sm75._resolve_compute_dtype(torch.device("cuda")) == torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert up_sm75._resolve_compute_dtype(torch.device("cuda")) == torch.float32
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # Python fallback path offloads model back to CPU in finally on both success and exception
    moves = []
    raise_in_call = [False]

    class _MockPyModel:
        _qf_upscaler_arch = "3d"
        tier_dim = 0

        def __init__(self):
            self.conv_in = SimpleNamespace(out_channels=512)

        def to(self, *, device):
            moves.append(str(device))
            return self

        def __call__(self, x, **_kw):
            if raise_in_call[0]:
                raise RuntimeError("py_boom")
            return x

    with (
        mock.patch(
            "quantfunc.models.upscalers.h3_latent_upscaler._load_cached_upscaler",
            return_value=_MockPyModel(),
        ),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler._try_empty_cuda_cache"),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler._query_free_cuda_bytes", return_value=16 << 30),
    ):
        up_py = MiniMaxH3NeuralLatentUpscaler(model_path=str(ckpt), backend="python", devices=[1])
        out = up_py.upscale_tensor(video, target_height=128, target_width=128)
        assert out.shape == (1, c, 2, 4, 4)
        assert up_py._last_compute_dtype == torch.bfloat16
        out2 = up_py.upscale_tensor(video, target_height=256, target_width=256)
        assert out2.shape == (1, c, 2, 4, 4)
        assert moves == ["cuda:1", "cpu", "cuda:1", "cpu"]

        # Exception path still offloads model back to CPU
        raise_in_call[0] = True
        with pytest.raises(RuntimeError, match="py_boom"):
            up_py.upscale_tensor(video, target_height=256, target_width=256)
        assert moves[-2:] == ["cuda:1", "cpu"]

        # Mutation arm #26: compile real mutated upscale_tensor with finally CPU offload removed
        import inspect as _inspect
        import textwrap as _textwrap

        orig_upscale = MiniMaxH3NeuralLatentUpscaler.upscale_tensor
        up_src = _textwrap.dedent(_inspect.getsource(orig_upscale))
        assert up_src.count('model.to(device="cpu")') == 1
        up_ns: dict = {}
        exec(
            compile(up_src.replace('model.to(device="cpu")', "pass", 1), "<mut_m26_upscale>", "exec"),
            orig_upscale.__globals__,
            up_ns,
        )
        mut_upscale = up_ns["upscale_tensor"]
        moves.clear()
        raise_in_call[0] = False
        mut_upscale(up_py, video, target_height=256, target_width=256)
        with pytest.raises(AssertionError):
            assert moves[-2:] == ["cuda:1", "cpu"]


def test_h3_upscaler_pre_v031_omits_compute_dtype_and_uses_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Engine < 0.0.31 backward compat: omit 'compute_dtype' from config_json and keep FP32 wire buffers."""
    ckpt = tmp_path / "up_v030_compat.safetensors"
    ckpt.write_bytes(b"\x00" * 16)
    video = torch.zeros(1, 24, 1, 2, 2, dtype=torch.float32)
    seen_cfgs: list[dict] = []
    seen_dtypes: list[tuple[int, int]] = []

    class _FakeHandle:
        def new_run_params(self):
            return SimpleNamespace()

        def run(self, rp):
            seen_dtypes.append((rp.in_dtype, rp.out_dtype))
            raise RuntimeError("stop_after_inspect")

        def destroy(self):
            pass

    orig_to = torch.Tensor.to
    orig_empty = torch.empty

    def _cpu_to(self_t, *a, **kw):
        dev = kw.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kw = dict(kw, device=torch.device("cpu"))
        return orig_to(self_t, *a, **kw)

    def _cpu_empty(*a, **kw):
        dev = kw.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kw = dict(kw, device=torch.device("cpu"))
        return orig_empty(*a, **kw)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: SimpleNamespace(cuda_stream=0x1234))
    monkeypatch.setattr(torch.Tensor, "to", _cpu_to)
    monkeypatch.setattr(torch, "empty", _cpu_empty)

    with (
        mock.patch(
            "quantfunc.native.handle.NativeUpscalerHandle.create",
            side_effect=lambda _lib, *, weights_path, device_id, config_json: (
                seen_cfgs.append(dict(config_json)),
                _FakeHandle(),
            )[1],
        ),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 30)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config"),
    ):
        up_old = MiniMaxH3NeuralLatentUpscaler(
            model_path=str(ckpt), backend="native", device="cuda:0", _lib=object()
        )
        with pytest.raises(RuntimeError, match="stop_after_inspect"):
            up_old.upscale_tensor(video, target_height=128, target_width=128)
    assert seen_cfgs == [{"offload_mode": "auto", "vram_budget_mb": 0}]
    assert seen_dtypes == [(0, 0)]  # QF_DTYPE_FP32
