"""Unit and mutation tests for stochastic scheduler cache guard (S01-S04, M14-M16)."""

from __future__ import annotations

import ast
import gc
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.core import _pipe_hooks as hooks_mod
from quantfunc.core import _scheduler_policy as core_policy_mod
from quantfunc.core.config import WIRE_QUALITY_RATIO_KEY, CacheConfig, EngineConfig
from quantfunc.core.session import AutoSessionTracker, SamplingSession, StagedSchedule
from quantfunc.models import base as base_mod
from quantfunc.models.base import QuantFuncBaseTransformer
from quantfunc.pipelines import fibo2 as fibo2_mod
from quantfunc.pipelines import ltx25 as ltx25_mod
from quantfunc.pipelines import moss_image as moss_mod
from quantfunc.sampling.lcm import FlowMatchLCMScheduler, use_lcm_scheduler
from quantfunc.sampling.policy import is_stochastic_scheduler
from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyHandle:
    def __init__(self, lib: Any | None = None) -> None:
        self.lib = lib
        self.current_session = None

    def end_session_if_open(self) -> tuple[bool, bool]:
        was_open = self.current_session is not None
        self.current_session = None
        return (was_open, True)


def _make_stub_transformer(
    *,
    model_arch: str = "minimax_h3",
    lib: Any | None = None,
    step_cache: float = 0.08,
    block_cache: float = 0.05,
    default_quality_ratio: float | None = 0.80,
    quality_enhance: bool = False,
) -> QuantFuncBaseTransformer:
    xfm = object.__new__(QuantFuncBaseTransformer)
    xfm.model_arch = model_arch
    xfm._lib = lib if lib is not None else object()
    xfm._handle = _DummyHandle(lib=xfm._lib)
    xfm._engine_config = EngineConfig(model_arch=model_arch)
    xfm._preset = (
        SimpleNamespace(default_quality_ratio=default_quality_ratio)
        if default_quality_ratio is not None
        else None
    )
    xfm._cache_config = CacheConfig(step_cache=step_cache, block_cache=block_cache)
    xfm._sol_config = None
    xfm._sol_sigmas = None
    xfm._staged_schedule = None
    xfm._bound_scheduler_ref = None
    xfm._last_stochastic_guard_log_key = None
    xfm._quality_enhance = quality_enhance
    xfm._attention_backend = "auto"
    xfm._default_steps = 20
    xfm._peer_release_on_last_step = None
    xfm._peer_policy = None
    xfm._parallel_rank_pin = None
    xfm._prefix_2x = None
    xfm._cuda_graph_mode = None
    xfm._refine_steps = None
    xfm._refine_step_pct = None
    xfm._refine_step_anchor = None
    xfm._scratch = {}
    xfm._session_ctx_keepalive = {}
    xfm._closed = False
    xfm._session_tracker = AutoSessionTracker(xfm._handle, default_steps=20)
    xfm._clear_session_bind_caches = lambda: None
    return xfm


class _FrozenCfgDict(dict[str, Any]):
    pass


# ── S01: Full SDK + Diffusers scheduler matrix & non-finite hardening ───────


def test_scheduler_policy_matrix() -> None:
    # Single-source identity: L3 sampling facade re-exports L1 core implementation.
    assert is_stochastic_scheduler is core_policy_mod.is_stochastic_scheduler

    class _CustomLCMChild(FlowMatchLCMScheduler):
        pass

    class _FlowMatchCustomLCM:
        pass

    # Positive stochastic SDK & config-based cases
    lcm_euler_mode = FlowMatchLCMScheduler()
    lcm_euler_mode.sampler_mode = "euler"
    stochastic_cases = [
        FlowMatchLCMScheduler(),
        _CustomLCMChild(),
        lcm_euler_mode,
        FlowMatchResMultistepScheduler(sampler_mode="lcm"),
        SimpleNamespace(sampler_mode="lcm"),
        SimpleNamespace(config={"sampler_mode": "lcm"}),
        SimpleNamespace(config={"algorithm_type": "sde-dpmsolver++"}),
        SimpleNamespace(config={"algorithm_type": "er_sde"}),
        SimpleNamespace(algorithm_type="dpmpp_2m_sde"),
        SimpleNamespace(stochastic_sampling=True),
        SimpleNamespace(config={"stochastic_sampling": True}),
        SimpleNamespace(stochastic_sampling="yes"),
        SimpleNamespace(eta=0.5),
        SimpleNamespace(eta=-0.1),
        SimpleNamespace(s_churn=0.25),
        SimpleNamespace(config={"eta": 1.0}),
        SimpleNamespace(config={"s_churn": 2.0}),
        # Non-finite / malformed dials MUST fail closed without TypeError
        SimpleNamespace(eta=float("nan")),
        SimpleNamespace(eta=float("inf")),
        SimpleNamespace(eta=float("-inf")),
        SimpleNamespace(eta=True),
        SimpleNamespace(eta="bad"),
        SimpleNamespace(s_churn=float("nan")),
        SimpleNamespace(s_churn=float("inf")),
        SimpleNamespace(s_churn=False),
        SimpleNamespace(s_churn="bad"),
        SimpleNamespace(config={"eta": float("nan")}),
        SimpleNamespace(config={"s_churn": True}),
    ]
    for sched in stochastic_cases:
        is_stoch, reason = is_stochastic_scheduler(sched)
        assert is_stoch is True, f"Expected stochastic=True for {sched!r}, got {(is_stoch, reason)!r}"
        assert isinstance(reason, str) and len(reason) > 0

    # Deterministic SDK & neutral config cases
    deterministic_cases = [
        None,
        FlowMatchResMultistepScheduler(sampler_mode="euler"),
        FlowMatchResMultistepScheduler(sampler_mode="res_multistep"),
        SimpleNamespace(sampler_mode="euler", config={"sampler_mode": "lcm"}),
        SimpleNamespace(eta=0.0, s_churn=0.0, stochastic_sampling=False),
        SimpleNamespace(config={"eta": 0.0, "s_churn": 0.0, "stochastic_sampling": False}),
        SimpleNamespace(config={"algorithm_type": "dpmsolver++"}),
        _FlowMatchCustomLCM(),  # wait: name has LCM -> tested separately below
    ]
    # Remove _FlowMatchCustomLCM from deterministic list and verify it IS matched as stochastic.
    lcm_named = deterministic_cases.pop()
    assert is_stochastic_scheduler(lcm_named)[0] is True
    for sched in deterministic_cases:
        assert is_stochastic_scheduler(sched) == (False, ""), f"Unexpected verdict for {sched!r}"

    # Live Diffusers schedulers when installed
    try:
        from diffusers import (
            DDIMScheduler,
            DDPMScheduler,
            DPMSolverMultistepScheduler,
            DPMSolverSDEScheduler,
            EulerAncestralDiscreteScheduler,
            FlowMatchEulerDiscreteScheduler,
            HeunDiscreteScheduler,
            KDPM2AncestralDiscreteScheduler,
            LCMScheduler,
            UniPCMultistepScheduler,
        )
    except ImportError:
        return

    for diff_stoch in (
        DDPMScheduler(),
        EulerAncestralDiscreteScheduler(),
        KDPM2AncestralDiscreteScheduler(),
        DPMSolverSDEScheduler(),
        LCMScheduler(),
        DPMSolverMultistepScheduler(algorithm_type="sde-dpmsolver++"),
    ):
        is_stoch, reason = is_stochastic_scheduler(diff_stoch)
        assert is_stoch is True, f"Expected diffusers stochastic for {type(diff_stoch).__name__}"
        assert reason

    for diff_det in (
        FlowMatchEulerDiscreteScheduler(),
        DDIMScheduler(),
        DPMSolverMultistepScheduler(algorithm_type="dpmsolver++"),
        HeunDiscreteScheduler(),
        UniPCMultistepScheduler(),
    ):
        assert is_stochastic_scheduler(diff_det) == (False, ""), (
            f"Expected diffusers deterministic for {type(diff_det).__name__}"
        )


# ── S02: Live weakref scheduler mutation & capability-driven x0 CAT guard ───


def _run_inplace_mutation_and_capability_checks(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    xfm = _make_stub_transformer(model_arch="minimax_h3", step_cache=0.08, block_cache=0.05)
    sched = FlowMatchResMultistepScheduler(sampler_mode="euler")
    pipe = SimpleNamespace(transformer=xfm, scheduler=sched)

    policy_state: dict[str, Any] = {"value": {"supports_x0_space_cat": True}}

    def _fake_policy(lib: Any, arch_id: str, *, sm_arch: int = 0, use_cache: bool = True) -> Any:
        del lib, arch_id, sm_arch, use_cache
        val = policy_state["value"]
        if isinstance(val, BaseException):
            raise val
        return val

    monkeypatch.setattr(base_mod, "query_model_runtime_policy", _fake_policy)
    monkeypatch.setattr(base_mod, "resolve_effective_engine_version", lambda _lib: (0, 0, 30))

    hooks_mod.attach_session_hooks(pipe)
    sched.set_timesteps(6)

    # Baseline deterministic: both caches enabled and CAT enabled
    opts_det = xfm._build_base_session_options()
    assert opts_det["step_cache_thresh"] == pytest.approx(0.08)
    assert opts_det["block_cache_thresh"] == pytest.approx(0.05)
    assert opts_det[WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.80)

    # In-place mutation WITHOUT calling set_timesteps() again!
    sched.sampler_mode = "lcm"
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=base_mod.logger.name):
        opts_x0_on = xfm._build_base_session_options()
        opts_x0_on_2 = xfm._build_base_session_options()
    assert "step_cache_thresh" not in opts_x0_on
    assert "block_cache_thresh" not in opts_x0_on
    assert opts_x0_on[WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.80)
    assert opts_x0_on_2[WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.80)
    assert len([r for r in caplog.records if "Stochastic scheduler detected" in r.getMessage()]) == 1

    # supports_x0_space_cat == False -> force cat_keep_ratio == 1.0 and drop caches
    policy_state["value"] = {"supports_x0_space_cat": False}
    opts_x0_off = xfm._build_base_session_options()
    assert "step_cache_thresh" not in opts_x0_off
    assert "block_cache_thresh" not in opts_x0_off
    assert opts_x0_off[WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)

    # Old DLL missing key / None / exception / non-bool truthy -> fail-closed 1.0
    for legacy_pol in (
        {"max_batch": 1},
        None,
        RuntimeError("old_dll_no_96"),
        {"supports_x0_space_cat": "true"},
        {"supports_x0_space_cat": 1},
    ):
        policy_state["value"] = legacy_pol
        opts_old = xfm._build_base_session_options()
        assert "step_cache_thresh" not in opts_old
        assert "block_cache_thresh" not in opts_old
        assert opts_old[WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0), f"legacy={legacy_pol!r}"

    # quality_enhance=True under stochastic still drops step/block cache keys
    xfm._quality_enhance = True
    policy_state["value"] = {"supports_x0_space_cat": True}
    opts_qe = xfm._build_base_session_options()
    assert "step_cache_thresh" not in opts_qe
    assert "block_cache_thresh" not in opts_qe
    assert opts_qe[WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
    xfm._quality_enhance = False

    # Mutate back to euler in-place -> caches re-enabled immediately
    sched.sampler_mode = "euler"
    opts_back = xfm._build_base_session_options()
    assert opts_back["step_cache_thresh"] == pytest.approx(0.08)
    assert opts_back["block_cache_thresh"] == pytest.approx(0.05)
    assert opts_back[WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.80)

    # use_lcm_scheduler(pipe) without set_timesteps() activates guard immediately
    new_lcm = use_lcm_scheduler(pipe)
    assert isinstance(new_lcm, FlowMatchLCMScheduler)
    policy_state["value"] = {"supports_x0_space_cat": True}
    opts_use_lcm = xfm._build_base_session_options()
    assert "step_cache_thresh" not in opts_use_lcm
    assert "block_cache_thresh" not in opts_use_lcm
    assert opts_use_lcm[WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.80)

    # Idempotent use_lcm_scheduler(pipe) after mutating sampler_mode back to euler
    new_lcm.sampler_mode = "euler"
    same_lcm = use_lcm_scheduler(pipe)
    assert same_lcm is new_lcm
    assert same_lcm.sampler_mode == "lcm"
    assert xfm.live_stochastic_status()[0] is True

    # SamplingSession weakref binding & live schedule reflection
    sess = SamplingSession(handle=xfm._handle, sigmas=(1.0, 0.5, 0.0), num_steps=2)
    sess_sched = FlowMatchResMultistepScheduler(sampler_mode="euler")
    sess.set_bound_scheduler(sess_sched)
    assert sess.live_stochastic_status() == (False, "")
    assert sess.schedule is not None and sess.schedule.is_stochastic_sampler is False
    sess_sched.sampler_mode = "lcm"
    assert sess.live_stochastic_status()[0] is True
    assert sess.schedule is not None and sess.schedule.is_stochastic_sampler is True

    # Explicit Tier-3 SamplingSession overrides deterministic Tier-1 binding
    det_sched = FlowMatchResMultistepScheduler(sampler_mode="euler")
    xfm.set_bound_scheduler(det_sched)
    xfm._session_tracker.enter_explicit_session(sess)
    assert xfm.live_stochastic_status()[0] is True
    xfm._session_tracker.exit_explicit_session()
    assert xfm.live_stochastic_status() == (False, "")

    # Weakref must NOT leak deleted weakrefable scheduler
    assert sess._bound_scheduler_ref is not None and sess._bound_scheduler_ref._strong is None
    del sess_sched
    gc.collect()
    assert sess.bound_scheduler is None
    assert sess.live_stochastic_status() == (False, "")

    # Non-weakrefable SimpleNamespace scheduler must not crash and still reflects live mutations
    ns_sched = SimpleNamespace(sampler_mode="euler")
    xfm.set_bound_scheduler(ns_sched)
    assert xfm.live_stochastic_status() == (False, "")
    ns_sched.sampler_mode = "lcm"
    assert xfm.live_stochastic_status()[0] is True
    xfm.set_bound_scheduler(None)
    assert xfm.bound_scheduler is None

    # Detach clears matching bound_scheduler only
    hooks_mod.detach_session_hooks(pipe)
    other_sched = FlowMatchResMultistepScheduler(sampler_mode="euler")
    xfm.set_bound_scheduler(other_sched)
    hooks_mod.attach_session_hooks(pipe)
    assert xfm.bound_scheduler is pipe.scheduler
    xfm.set_bound_scheduler(other_sched)
    hooks_mod.detach_session_hooks(pipe)
    assert xfm.bound_scheduler is other_sched


def test_inplace_mutation_and_x0_cat_capability(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _run_inplace_mutation_and_capability_checks(monkeypatch, caplog)


# ── S03: fibo2/moss_image StagedSchedule, dual-stage split & ltx25 dedup ────


def test_fibo2_moss_dual_stage_and_ltx25_dedup() -> None:
    # (1) Single-stage & dual-stage hook propagation
    xfm_hi = _make_stub_transformer(model_arch="wan")
    xfm_lo = _make_stub_transformer(model_arch="wan")
    lcm_sched = FlowMatchLCMScheduler()
    dual_pipe = SimpleNamespace(
        transformer=xfm_hi,
        transformer_2=xfm_lo,
        scheduler=lcm_sched,
        boundary_ratio=0.5,
    )
    hooks_mod.attach_session_hooks(dual_pipe)
    lcm_sched.set_timesteps(num_inference_steps=4, sigmas=[1.0, 0.8, 0.4, 0.2, 0.0])
    assert xfm_hi._staged_schedule is not None
    assert xfm_lo._staged_schedule is not None
    assert xfm_hi._staged_schedule.is_stochastic_sampler is True
    assert xfm_lo._staged_schedule.is_stochastic_sampler is True
    assert xfm_hi._staged_schedule.stochastic_reason
    assert xfm_lo._staged_schedule.stochastic_reason == xfm_hi._staged_schedule.stochastic_reason
    assert xfm_hi.bound_scheduler is lcm_sched
    assert xfm_lo.bound_scheduler is lcm_sched

    # Equal-length fallback branch in _split_dual_stage_schedules
    fallback_pair = hooks_mod._split_dual_stage_schedules(
        SimpleNamespace(),
        lcm_sched,
        [xfm_hi, xfm_lo],
        sigmas_tuple=(1.0, 0.5, 0.0),
        ts_list=None,
        total_calls=2,
        guidance_scale=1.0,
        do_cfg=False,
        timestep_scale=None,
    )
    assert all(s.is_stochastic_sampler is True and s.stochastic_reason for s, _ in fallback_pair)

    # Single-transformer deterministic hook propagation
    xfm_single = _make_stub_transformer(model_arch="flux2")
    euler_sched = FlowMatchResMultistepScheduler(sampler_mode="euler")
    single_pipe = SimpleNamespace(transformer=xfm_single, scheduler=euler_sched)
    hooks_mod.attach_session_hooks(single_pipe)
    euler_sched.set_timesteps(4)
    assert xfm_single._staged_schedule is not None
    assert xfm_single._staged_schedule.is_stochastic_sampler is False
    assert xfm_single._staged_schedule.stochastic_reason == ""

    # (2) Custom pipeline StagedSchedule propagation: FIBO 2.0 & MOSS-Image
    class _PipeMockXfm:
        _is_quantfunc_transformer = True

        def __init__(self, scale: int = 16, out_ch: int = 128) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self._scale = scale
            self._out_ch = out_ch
            self.latent_channels = out_ch
            self.in_channels = out_ch
            self.config = {}
            self._staged_schedule: StagedSchedule | None = None
            self.seen_schedules: list[StagedSchedule] = []
            self._session_tracker = SimpleNamespace(explicit_session=None, bound_scheduler=None)
            self.bound_scheduler: Any | None = None

        def _spatial_scale(self) -> int:
            return self._scale

        def _latent_channels(self) -> int:
            return self._out_ch

        def _in_channels(self) -> int:
            return self._out_ch

        def reset_request_state(self) -> None:
            self._staged_schedule = None

        def set_bound_scheduler(self, scheduler: Any | None) -> None:
            self.bound_scheduler = scheduler

        def set_staged_schedule(self, schedule: StagedSchedule | None) -> None:
            self._staged_schedule = schedule
            if schedule is not None:
                self.seen_schedules.append(schedule)

        def set_sol_sigmas(self, _sigmas: Any) -> None:
            return None

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

        def _end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

        def cache_context(self, _name: str):
            import contextlib

            return contextlib.nullcontext()

        def __call__(self, sample: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor]:
            return (torch.zeros_like(sample),)

    for expected_stoch, sched_obj in (
        (True, FlowMatchLCMScheduler()),
        (False, FlowMatchResMultistepScheduler(sampler_mode="euler")),
    ):
        fx = _PipeMockXfm(scale=16, out_ch=128)
        fibo_pipe = fibo2_mod.QuantFuncFibo2Pipeline(transformer=fx, scheduler=sched_obj)
        fibo_pipe(
            prompt_embeds=torch.zeros(1, 4, 8),
            width=32,
            height=32,
            num_inference_steps=2,
            guidance_scale=1.0,
            latents=torch.zeros(1, 128, 2, 2),
            output_type="latent",
        )
        assert fx.seen_schedules, "Expected FIBO 2.0 to push a StagedSchedule"
        assert fx.seen_schedules[-1].is_stochastic_sampler is expected_stoch
        assert fx.bound_scheduler is sched_obj

        mx = _PipeMockXfm(scale=16, out_ch=128)
        moss_pipe = moss_mod.QuantFuncMOSSImagePipeline(transformer=mx, scheduler=sched_obj)
        moss_pipe(
            prompt_embeds=torch.zeros(1, 4, 8),
            width=32,
            height=32,
            num_inference_steps=2,
            guidance_scale=1.0,
            latents=torch.zeros(1, 128, 2, 2),
            output_type="latent",
        )
        assert mx.seen_schedules, "Expected MOSS-Image to push a StagedSchedule"
        assert mx.seen_schedules[-1].is_stochastic_sampler is expected_stoch
        assert mx.bound_scheduler is sched_obj

    # (3) ltx25.py deduplication: zero local _STOCHASTIC_SCHEDULER_CLASS_RE, imports single source
    ltx_src = (REPO_ROOT / "quantfunc" / "pipelines" / "ltx25.py").read_text(encoding="utf-8")
    assert "_STOCHASTIC_SCHEDULER_CLASS_RE" not in ltx_src
    tree = ast.parse(ltx_src)
    imported_policy = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "quantfunc.sampling.policy"
        and any(alias.name == "is_stochastic_scheduler" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert imported_policy is True

    # Ensure deterministic guard still neutralizes eta/s_churn/stochastic_sampling in place
    class _DialOnlySched:
        def __init__(self) -> None:
            self.eta = 0.4
            self.s_churn = 0.2
            self.config = _FrozenCfgDict({"stochastic_sampling": True})

    dial_pipe = SimpleNamespace(scheduler=_DialOnlySched())
    with pytest.warns(UserWarning, match="Neutralized stochastic scheduler settings"):
        ltx25_mod.ensure_deterministic_scheduler(dial_pipe)
    assert dial_pipe.scheduler.eta == 0.0
    assert dial_pipe.scheduler.s_churn == 0.0
    assert dial_pipe.scheduler.config["stochastic_sampling"] is False


# ── S04: Mutation arms M14-M16 ──────────────────────────────────────────────


def test_mutations(monkeypatch: pytest.MonkeyPatch) -> None:
    # M14: disabling live bound_scheduler causes S02 in-place switch assertion to fail
    xfm_m14 = _make_stub_transformer(model_arch="minimax_h3", step_cache=0.08, block_cache=0.05)
    sched_m14 = FlowMatchResMultistepScheduler(sampler_mode="euler")
    pipe_m14 = SimpleNamespace(transformer=xfm_m14, scheduler=sched_m14)
    monkeypatch.setattr(
        base_mod,
        "query_model_runtime_policy",
        lambda *_a, **_kw: {"supports_x0_space_cat": True},
    )
    hooks_mod.attach_session_hooks(pipe_m14)
    sched_m14.set_timesteps(4)
    with monkeypatch.context() as mp:
        mp.setattr(AutoSessionTracker, "bound_scheduler", property(lambda _self: None))
        sched_m14.sampler_mode = "lcm"
        opts_m14 = xfm_m14._build_base_session_options()
        with pytest.raises(AssertionError):
            assert "step_cache_thresh" not in opts_m14

    # M15: Fail-Open default True on missing supports_x0_space_cat breaks old-DLL fail-closed check
    xfm_m15 = _make_stub_transformer(model_arch="qwenimage21", step_cache=0.08, block_cache=0.05)
    xfm_m15.set_bound_scheduler(FlowMatchLCMScheduler())
    with monkeypatch.context() as mp:
        mp.setattr(base_mod, "query_model_runtime_policy", lambda *_a, **_kw: {"max_batch": 1})
        mp.setattr(
            QuantFuncBaseTransformer,
            "_supports_x0_space_cat",
            lambda self: bool(
                base_mod.query_model_runtime_policy(self._lib, self.model_arch, sm_arch=0).get(
                    "supports_x0_space_cat", True
                )
            ),
        )
        opts_m15 = xfm_m15._build_base_session_options()
        with pytest.raises(AssertionError):
            assert opts_m15[WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)

    # M16: _pipe_hooks stops propagating is_stochastic_sampler -> S03 check fails
    xfm_m16 = _make_stub_transformer(model_arch="wan")
    lcm_m16 = FlowMatchLCMScheduler()
    pipe_m16 = SimpleNamespace(transformer=xfm_m16, scheduler=lcm_m16)
    with monkeypatch.context() as mp:
        mp.setattr(hooks_mod, "is_stochastic_scheduler", lambda _s: (False, ""))
        hooks_mod.attach_session_hooks(pipe_m16)
        lcm_m16.set_timesteps(4)
        with pytest.raises(AssertionError):
            assert xfm_m16._staged_schedule is not None
            assert xfm_m16._staged_schedule.is_stochastic_sampler is True


def test_scheduler_policy_adversarial_and_base_cleanups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adversarial fail-closed tests for _scheduler_policy, ltx25 wrapper guard, lcm unhooked bind, and base.py cleanups."""
    from quantfunc.native._handle.introspection import query_model_runtime_policy as real_query_policy

    # 1. Hostile @property raising on config / knobs / __wrapped__
    for prop_name in ("config", "sampler_mode", "algorithm_type", "stochastic_sampling", "eta", "s_churn", "__wrapped__", "_qf_orig_sampler_name"):
        hostile_cls = type(
            f"_Hostile_{prop_name}",
            (),
            {prop_name: property(lambda _self, _n=prop_name: (_ for _ in ()).throw(RuntimeError(f"boom:{_n}")))},
        )
        is_s, reason = core_policy_mod.is_stochastic_scheduler(hostile_cls())
        assert is_s is True and prop_name in reason, (prop_name, is_s, reason)

    # 2. EvilFloatRaise, EvilEq, tensors, EvilStr, non-str/callable modes, EvilIntZeroSubclass
    class _EvilFloatRaise(float):
        def __float__(self) -> float:
            raise RuntimeError("float boom")

    class _EvilEq:
        def __eq__(self, other: object) -> bool:
            return other in (0, 0.0)

    class _EvilStr(str):
        def strip(self, chars: str | None = None) -> str:
            raise RuntimeError("strip boom")

    class _EvilIntZeroSubclass(int):
        def __float__(self) -> float:
            return 0.0

    for hostile_obj in (
        SimpleNamespace(eta=_EvilFloatRaise(0.0)),
        SimpleNamespace(s_churn=_EvilIntZeroSubclass(5)),
        SimpleNamespace(eta=True),
        SimpleNamespace(s_churn="0.0"),
        SimpleNamespace(eta=torch.tensor(0.0)),
        SimpleNamespace(stochastic_sampling=_EvilEq()),
        SimpleNamespace(stochastic_sampling=torch.tensor(0.0)),
        SimpleNamespace(stochastic_sampling=torch.tensor([1, 2])),
        SimpleNamespace(sampler_mode=123),
        SimpleNamespace(sampler_mode=True),
        SimpleNamespace(sampler_mode=lambda: "euler"),
        SimpleNamespace(sampler_mode=_EvilStr("euler")),
        SimpleNamespace(algorithm_type=123),
        SimpleNamespace(algorithm_type=lambda: "dpmsolver"),
        SimpleNamespace(algorithm_type=_EvilStr("dpmsolver")),
        SimpleNamespace(_qf_orig_sampler_name=123),
        SimpleNamespace(_qf_orig_sampler_name="sample_lcm"),
        SimpleNamespace(sampler_mode=None, config={"sampler_mode": "lcm"}),
        SimpleNamespace(algorithm_type=None, config={"algorithm_type": "sde-dpmsolver++"}),
        SimpleNamespace(stochastic_sampling=None, config={"stochastic_sampling": True}),
        SimpleNamespace(stochastic_sampling=None, config={"stochastic_sampling": "no"}),
    ):
        is_s, _ = core_policy_mod.is_stochastic_scheduler(hostile_obj)
        assert is_s is True, f"Expected fail-closed stochastic for {hostile_obj!r}"

    # 3. Benign negative zero stays deterministic
    assert core_policy_mod.is_stochastic_scheduler(
        SimpleNamespace(eta=-0.0, s_churn=-0.0, stochastic_sampling=-0.0)
    ) == (False, "")

    # 4. Bounded __wrapped__ traversal + cyclic guard + ltx25 wrapper replacement
    class _Wrap:
        def __init__(self, inner: Any) -> None:
            self.__wrapped__ = inner

    assert core_policy_mod.is_stochastic_scheduler(_Wrap(FlowMatchLCMScheduler()))[0] is True
    # Cycle terminates cleanly as deterministic
    cyc_a = _Wrap(None)
    cyc_b = _Wrap(cyc_a)
    cyc_a.__wrapped__ = cyc_b
    assert core_policy_mod.is_stochastic_scheduler(cyc_a) == (False, "")
    # Depth > 8 fails closed
    deep: Any = SimpleNamespace(sampler_mode="euler")
    for _ in range(10):
        deep = _Wrap(deep)
    assert core_policy_mod.is_stochastic_scheduler(deep) == (True, "invalid_attr:__wrapped_depth__")

    # ltx25.ensure_deterministic_scheduler intercepts EvilWrapper(LCM) & _qf_orig_sampler_name
    for bad_sched in (
        _Wrap(FlowMatchLCMScheduler()),
        SimpleNamespace(_qf_orig_sampler_name="sample_lcm", config={}),
    ):
        p_ltx = SimpleNamespace(scheduler=bad_sched)
        with pytest.warns(UserWarning, match="Neutralized stochastic scheduler settings"):
            ltx25_mod.ensure_deterministic_scheduler(p_ltx)
        assert isinstance(p_ltx.scheduler, FlowMatchResMultistepScheduler)
        assert p_ltx.scheduler.sampler_mode == "euler"

    # 5. Unhooked use_lcm_scheduler(pipe) binds new_sched onto transformer without attaching hooks
    xfm_unhooked = _make_stub_transformer(model_arch="minimax_h3")
    base_sched = FlowMatchResMultistepScheduler(sampler_mode="euler")
    pipe_unhooked = SimpleNamespace(transformer=xfm_unhooked, scheduler=base_sched)
    new_lcm = use_lcm_scheduler(pipe_unhooked)
    assert pipe_unhooked.scheduler is new_lcm
    assert hooks_mod._get_hook_state(pipe_unhooked) is None
    assert xfm_unhooked.bound_scheduler is new_lcm
    assert xfm_unhooked.live_stochastic_status()[0] is True

    # 6. base.py: engine_arch fallback, lib=None, real query missing symbol, reset_request_state, detach _strong, dual-ref sync, single lookup
    xfm_eng = _make_stub_transformer(model_arch="placeholder", lib=object())
    xfm_eng.model_arch = ""
    xfm_eng._engine_config = None  # type: ignore[assignment]
    xfm_eng.engine_arch = "minimax_h3"
    seen_arches: list[str] = []

    def _spy_query(_lib: Any, arch: str, sm_arch: int = 0) -> dict[str, Any]:
        del sm_arch
        seen_arches.append(arch)
        return {"supports_x0_space_cat": True}

    with monkeypatch.context() as mp:
        mp.setattr(base_mod, "query_model_runtime_policy", _spy_query)
        assert xfm_eng._supports_x0_space_cat() is True
        assert seen_arches == ["minimax_h3"]

        # Single lookup per _build_base_session_options on stochastic, 0 on deterministic
        seen_arches.clear()
        lcm_live = FlowMatchLCMScheduler()
        xfm_eng.set_bound_scheduler(lcm_live)
        xfm_eng._build_base_session_options()
        assert len(seen_arches) == 1

        seen_arches.clear()
        det_live = FlowMatchResMultistepScheduler(sampler_mode="euler")
        xfm_eng.set_bound_scheduler(det_live)
        xfm_eng._build_base_session_options()
        assert len(seen_arches) == 0

    # lib=None -> False
    xfm_nolib = _make_stub_transformer(model_arch="minimax_h3", lib=None)
    xfm_nolib._lib = None
    xfm_nolib._handle = _DummyHandle(lib=None)
    assert xfm_nolib._supports_x0_space_cat() is False

    # Real query_model_runtime_policy on mock lib missing qf_query_model_runtime_policy_json -> fail-closed False
    xfm_old = _make_stub_transformer(model_arch="minimax_h3", lib=SimpleNamespace())
    with monkeypatch.context() as mp:
        mp.setattr(base_mod, "query_model_runtime_policy", real_query_policy)
        assert xfm_old._supports_x0_space_cat() is False

    # reset_request_state clears staged_schedule and _last_stochastic_guard_log_key
    xfm_eng._last_stochastic_guard_log_key = ("lcm", True)
    xfm_eng.set_staged_schedule(
        StagedSchedule(sigmas=(1.0, 0.0), num_steps=1, guidance_scale=1.0, do_cfg=False, is_stochastic_sampler=True)
    )
    xfm_eng.reset_request_state()
    assert xfm_eng._last_stochastic_guard_log_key is None
    assert xfm_eng._staged_schedule is None

    # Dual-ref consistency: mutating/clearing tracker keeps xfm.bound_scheduler and live_stochastic_status in lockstep
    s1 = FlowMatchResMultistepScheduler(sampler_mode="euler")
    s2 = FlowMatchLCMScheduler()
    xfm_eng.set_bound_scheduler(s1)
    assert xfm_eng.bound_scheduler is s1 and xfm_eng.live_stochastic_status()[0] is False
    xfm_eng._session_tracker.set_bound_scheduler(s2)
    assert xfm_eng.bound_scheduler is s2 and xfm_eng.live_stochastic_status()[0] is True
    xfm_eng._session_tracker.set_bound_scheduler(None)
    assert xfm_eng.bound_scheduler is None and xfm_eng.live_stochastic_status()[0] is False

    # detach_session_hooks clears non-weakrefable _strong reference cleanly
    ns_primary = SimpleNamespace(sampler_mode="euler")
    xfm_ns = _make_stub_transformer(model_arch="minimax_h3")
    pipe_ns = SimpleNamespace(transformer=xfm_ns, scheduler=ns_primary)
    hooks_mod.attach_session_hooks(pipe_ns)
    assert xfm_ns._session_tracker._bound_scheduler_ref is not None
    assert xfm_ns._session_tracker._bound_scheduler_ref._strong is ns_primary
    hooks_mod.detach_session_hooks(pipe_ns)
    assert xfm_ns.bound_scheduler is None
    assert xfm_ns._session_tracker._bound_scheduler_ref is None

    # 7. Ephemeral @property __wrapped__ (12 dynamic hops) must NOT recycle id() past depth limit
    class _EphemeralPropWrapper:
        def __init__(self, rem: int) -> None:
            self._rem = rem

        @property
        def __wrapped__(self) -> Any:
            return _EphemeralPropWrapper(self._rem - 1) if self._rem > 0 else FlowMatchLCMScheduler()

    assert core_policy_mod.is_stochastic_scheduler(_EphemeralPropWrapper(12)) == (
        True,
        "invalid_attr:__wrapped_depth__",
    )

    # 8. ltx25.ensure_deterministic_scheduler replaces Deep9(LCM) and RaisingConfig without raising
    class _RaisingConfigSched:
        @property
        def config(self) -> Any:
            raise RuntimeError("config boom")

    deep9: Any = FlowMatchLCMScheduler()
    for _ in range(9):
        deep9 = _Wrap(deep9)
    for hostile_ltx in (deep9, _RaisingConfigSched()):
        p_hostile = SimpleNamespace(scheduler=hostile_ltx)
        with pytest.warns(UserWarning, match="Neutralized stochastic scheduler settings"):
            ltx25_mod.ensure_deterministic_scheduler(p_hostile)
        assert isinstance(p_hostile.scheduler, FlowMatchResMultistepScheduler)
        assert p_hostile.scheduler.sampler_mode == "euler"

    # 9. Duck-typed tracker lacking set_bound_scheduler keeps bound_scheduler & live_stochastic_status on _bound_scheduler_ref
    xfm_duck = _make_stub_transformer(model_arch="minimax_h3")
    xfm_duck._session_tracker = SimpleNamespace(explicit_session=None, bound_scheduler=None)  # type: ignore[assignment]
    sched_lcm = FlowMatchLCMScheduler()
    xfm_duck.set_bound_scheduler(sched_lcm)
    assert xfm_duck.bound_scheduler is sched_lcm
    assert xfm_duck.live_stochastic_status()[0] is True
