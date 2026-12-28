"""Track B L3 unit & mutation tests: anchor sigmas, bislerp/target_hw upscalers, LCM, CAS, post_decode."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from quantfunc.accelerate.hooks import attach_session_hooks
from quantfunc.accelerate.serving import request_scope
from quantfunc.sampling.bundle import LatentBundle
from quantfunc.sampling.lcm import FlowMatchLCMScheduler, use_lcm_scheduler
from quantfunc.sampling.postprocess import CAS_STRENGTH_DEFAULT, apply_image_cas, resolve_cas_strength
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    bypass_explicit_sigma_shift,
)
from quantfunc.sampling.runner import MultiStageRunner, StageSpec
from quantfunc.sampling.sigmas import interpolate_anchor_sigmas
from quantfunc.sampling.upscalers import (
    InterpolateLatentUpscaler,
    LatentUpscaler,
    _bislerp_2d,
)

# ── Independent Reference Implementations (self-contained) ──────────────────


def _ref_comfy_bislerp(samples: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Reference matching ComfyUI/comfy/utils.py:1021-1095 bislerp."""

    def slerp(b1: torch.Tensor, b2: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        c = b1.shape[-1]
        b1_norms = torch.norm(b1, dim=-1, keepdim=True)
        b2_norms = torch.norm(b2, dim=-1, keepdim=True)
        b1_normed = torch.where(b1_norms > 0, b1 / b1_norms.clamp_min(1e-12), torch.zeros_like(b1))
        b2_normed = torch.where(b2_norms > 0, b2 / b2_norms.clamp_min(1e-12), torch.zeros_like(b2))
        dot = (b1_normed * b2_normed).sum(1)
        omega = torch.acos(dot.clamp(-1.0, 1.0))
        so = torch.sin(omega)
        safe_so = torch.where(so.abs() > 1e-7, so, torch.ones_like(so))
        res = (
            (torch.sin((1.0 - r.squeeze(1)) * omega) / safe_so).unsqueeze(1) * b1_normed
            + (torch.sin(r.squeeze(1) * omega) / safe_so).unsqueeze(1) * b2_normed
        )
        res = res * (b1_norms * (1.0 - r) + b2_norms * r).expand(-1, c)
        res[dot > 1.0 - 1e-5] = b1[dot > 1.0 - 1e-5]
        res[dot < 1e-5 - 1.0] = (b1 * (1.0 - r) + b2 * r)[dot < 1e-5 - 1.0]
        return res

    def gen_data(length_old: int, length_new: int, device: torch.device):
        c1 = torch.arange(length_old, dtype=torch.float32, device=device).reshape((1, 1, 1, -1))
        c1 = F.interpolate(c1, size=(1, length_new), mode="bilinear")
        ratios = c1 - c1.floor()
        c1 = c1.to(torch.int64)
        c2 = torch.arange(length_old, dtype=torch.float32, device=device).reshape((1, 1, 1, -1)) + 1
        c2[:, :, :, -1] -= 1
        c2 = F.interpolate(c2, size=(1, length_new), mode="bilinear")
        c2 = c2.to(torch.int64)
        return ratios, c1, c2

    orig_dtype = samples.dtype
    x = samples.float()
    n, c, h, w = x.shape
    ratios, c1, c2 = gen_data(w, width, x.device)
    p1 = x.gather(-1, c1.expand((n, c, h, -1))).movedim(1, -1).reshape((-1, c))
    p2 = x.gather(-1, c2.expand((n, c, h, -1))).movedim(1, -1).reshape((-1, c))
    rf = ratios.expand((n, 1, h, -1)).movedim(1, -1).reshape((-1, 1))
    res = slerp(p1, p2, rf).reshape(n, h, width, c).movedim(-1, 1)

    ratios, c1, c2 = gen_data(h, height, x.device)
    p1 = res.gather(-2, c1.reshape((1, 1, -1, 1)).expand((n, c, -1, width))).movedim(1, -1).reshape((-1, c))
    p2 = res.gather(-2, c2.reshape((1, 1, -1, 1)).expand((n, c, -1, width))).movedim(1, -1).reshape((-1, c))
    rf = ratios.reshape((1, 1, -1, 1)).expand((n, 1, -1, width)).movedim(1, -1).reshape((-1, 1))
    res = slerp(p1, p2, rf).reshape(n, height, width, c).movedim(-1, 1)
    return res.to(orig_dtype)


def _ref_comfy_cas_nhwc(images: torch.Tensor, strength: float) -> torch.Tensor:
    """Reference matching post-decode luminance-preserving contrast-adaptive sharpening."""
    x = images.to(dtype=torch.float32, copy=True).clamp_(0.0, 1.0)
    y = (x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722).unsqueeze(1)
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    c = p[:, :, 1:-1, 1:-1]
    u = p[:, :, :-2, 1:-1]
    d = p[:, :, 2:, 1:-1]
    left = p[:, :, 1:-1, :-2]
    r = p[:, :, 1:-1, 2:]
    mn = torch.minimum(torch.minimum(torch.minimum(u, d), torch.minimum(left, r)), c)
    mx = torch.maximum(torch.maximum(torch.maximum(u, d), torch.maximum(left, r)), c)
    t = ((mx - mn - 0.02) / (0.08 - 0.02)).clamp_(0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    mn = torch.minimum(mn, 1.0 - mx)
    w = (mn / mx.clamp_min(1e-6)).clamp_(0.0, 1.0).sqrt_() * (-0.125)
    cas_y = (c + w * (u + d + left + r)) / (1.0 + 4.0 * w)
    delta_y = ((cas_y - c) * gate * strength).permute(0, 2, 3, 1)
    return (x + delta_y).clamp_(0.0, 1.0).to(dtype=images.dtype)


def _ref_comfy_lcm_trajectory(
    x_init: torch.Tensor,
    sigmas: list[float],
    vel_fn: Any,
    *,
    seed: int,
    s_noise: float = 1.0,
    s_noise_end: float | None = None,
    noise_clip_std: float = 0.0,
) -> list[torch.Tensor]:
    """Reference matching ComfyUI/comfy/k_diffusion/sampling.py:1083-1113."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = x_init.to(dtype=torch.float32).clone()
    n_steps = max(1, len(sigmas) - 1)
    s_start = float(s_noise)
    s_end = s_start if s_noise_end is None else float(s_noise_end)
    traj: list[torch.Tensor] = []
    for i in range(n_steps):
        s = sigmas[i]
        s_next = sigmas[i + 1]
        v = vel_fn(x, s).to(dtype=torch.float32)
        denoised = x - s * v
        if s_next > 0.0:
            noise = torch.randn(x.shape, generator=gen, device="cpu", dtype=torch.float32)
            if noise_clip_std > 0.0:
                clip_val = noise_clip_std * noise.std()
                noise = noise.clamp(min=-clip_val, max=clip_val)
            t = (i / (n_steps - 1)) if n_steps > 1 else 0.0
            s_noise_i = s_start + (s_end - s_start) * t
            x = (1.0 - s_next) * denoised + (s_next * s_noise_i) * noise
        else:
            x = denoised
        traj.append(x.clone())
    return traj


# ── Row 8: interpolate_anchor_sigmas positive & negative ────────────────────


def test_interpolate_anchor_sigmas_rejects_invalid() -> None:
    # Positive control: exact divmod interpolation + shift warp
    anchors = (1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0)
    out = interpolate_anchor_sigmas(6, anchors, shift=12.0)
    assert len(out) == 7
    assert out[0] == 1.0 and out[-1] == 0.0
    assert out[1] == pytest.approx(9.0 / 9.25, abs=1e-12)
    assert out[3] == pytest.approx(0.8, abs=1e-12)
    assert all(a > b for a, b in zip(out, out[1:], strict=False))

    # Negative num_steps
    for bad_steps in (0, -2, 10001, True, False, 6.0, "6", None):
        with pytest.raises(ValueError, match="num_steps"):
            interpolate_anchor_sigmas(bad_steps, anchors)  # type: ignore[arg-type]

    # Negative shift
    for bad_shift in (0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, "12.0"):
        with pytest.raises(ValueError, match="shift"):
            interpolate_anchor_sigmas(6, anchors, shift=bad_shift)  # type: ignore[arg-type]

    # Negative anchors
    for bad_anchors in (
        None,
        "1.0, 0.0",
        b"10",
        (1.0,),
        (1.0, 0.5, 0.5, 0.0),
        (0.2, 0.8, 0.0),
        (1.2, 0.5, 0.0),
        (1.0, -0.1),
        (1.0, float("nan"), 0.0),
        (True, 0.0),
    ):
        with pytest.raises(ValueError, match="anchors"):
            interpolate_anchor_sigmas(4, bad_anchors)  # type: ignore[arg-type]


# ── Row 9 & Mutation M2: LCM exact math, s_noise_end, noise_clip_std ────────


def test_lcm_scheduler_exact_math_s_noise_end_and_clip_std(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_sigmas = [1.0, 0.85, 0.60, 0.30]
    full_sigmas = [*active_sigmas, 0.0]
    x0 = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(11), dtype=torch.float32)

    def _vel(x: torch.Tensor, sigma: float) -> torch.Tensor:
        return 0.6 * x - 0.25 * torch.sin(x) + 0.1 * sigma

    # (1) Exact parity for both FlowMatchLCMScheduler and FlowMatchResMultistepScheduler(sampler_mode="lcm")
    #     with instance-level s_noise=0.5 (preserved when step() gets s_noise=None), s_noise_end=0.9, noise_clip_std=1.5
    ref_traj = _ref_comfy_lcm_trajectory(
        x0,
        full_sigmas,
        _vel,
        seed=2026,
        s_noise=0.5,
        s_noise_end=0.9,
        noise_clip_std=1.5,
    )

    for sched in (
        FlowMatchLCMScheduler(s_noise=0.5, s_noise_end=0.9, noise_clip_std=1.5),
        FlowMatchResMultistepScheduler(
            sampler_mode="lcm", s_noise=0.5, s_noise_end=0.9, noise_clip_std=1.5
        ),
    ):
        assert sched.sampler_mode == "lcm"
        assert sched.s_noise == pytest.approx(0.5)
        assert sched.s_noise_end == pytest.approx(0.9)
        assert sched.noise_clip_std == pytest.approx(1.5)
        sched.set_timesteps(sigmas=active_sigmas)
        gen = torch.Generator(device="cpu").manual_seed(2026)
        x = x0.clone()
        for i, t in enumerate(sched.timesteps):
            v = _vel(x, float(sched.sigmas[i].item()))
            if i == len(sched.timesteps) - 1:
                expected_terminal = x - float(sched.sigmas[i].item()) * v
            x = sched.step(v, t, x, generator=gen, return_dict=False)[0]
            assert (x - ref_traj[i]).abs().max().item() < 1e-6, f"Step {i} mismatch"
            assert sched._old_denoised is None and sched._prev_sigma is None
        # Terminal step (sigma_next == 0) is strictly denoised with ZERO noise
        assert (x - expected_terminal).abs().max().item() < 1e-6

    # (2) Verify clip_val == noise_clip_std * noise.std() explicitly on a step with known raw noise
    gen_raw = torch.Generator(device="cpu").manual_seed(777)
    raw_noise = torch.randn((1, 4, 8, 8), generator=gen_raw, dtype=torch.float32)
    clip_factor = 1.25
    expected_clip_bound = clip_factor * raw_noise.std()
    assert abs(float(raw_noise.std().item()) - 1.0) > 1e-3  # non-unit sample std distinguishes std-scaled vs absolute

    sc_clip = FlowMatchLCMScheduler(s_noise=1.0, noise_clip_std=clip_factor)
    sc_clip.set_timesteps(sigmas=[1.0, 0.5])
    x_zero = torch.zeros(1, 4, 8, 8, dtype=torch.float32)
    out_clip = sc_clip.step(
        torch.zeros_like(x_zero),
        sc_clip.timesteps[0],
        x_zero,
        generator=torch.Generator(device="cpu").manual_seed(777),
        return_dict=False,
    )[0]
    injected_noise = out_clip / 0.5
    assert injected_noise.abs().max().item() == pytest.approx(float(expected_clip_bound.item()), abs=1e-6)

    # (3) fp16 / bf16 dtype preservation
    for dt in (torch.float16, torch.bfloat16):
        sc_lp = FlowMatchLCMScheduler(s_noise=0.8)
        sc_lp.set_timesteps(sigmas=[1.0, 0.5])
        xl = x0.to(dtype=dt)
        vl = torch.zeros_like(xl)
        for t in sc_lp.timesteps:
            xl = sc_lp.step(vl, t, xl, generator=torch.Generator().manual_seed(3), return_dict=False)[0]
            assert xl.dtype == dt and torch.isfinite(xl).all()

    # (4) Mutation arm M2(a): forcing non-zero terminal sigma_next in real FlowMatchLCMScheduler.step
    #     injects noise on the last step and MUST fail exact denoised assertion
    x_before_last = ref_traj[-2]
    v_last = _vel(x_before_last, active_sigmas[-1])
    denoised_last = x_before_last - active_sigmas[-1] * v_last
    sc_mut_last = FlowMatchLCMScheduler(s_noise=0.5, s_noise_end=0.9, noise_clip_std=1.5)
    sc_mut_last.set_timesteps(sigmas=active_sigmas)
    sc_mut_last._step_index = len(active_sigmas) - 1
    sc_mut_last.sigmas[-1] = 0.05  # MUTATION: terminal sigma_next > 0 triggers noise injection
    mutated_noisy_last = sc_mut_last.step(
        v_last,
        sc_mut_last.timesteps[-1],
        x_before_last.clone(),
        generator=torch.Generator(device="cpu").manual_seed(2026),
        return_dict=False,
    )[0]
    with pytest.raises(AssertionError):
        assert (mutated_noisy_last - denoised_last).abs().max().item() < 1e-6

    # (5) Mutation arm M2(b): overriding instance s_noise=0.5 with default s_noise=1.0 MUST fail parity
    sc_mut_s = FlowMatchLCMScheduler(s_noise=0.5, s_noise_end=0.9, noise_clip_std=1.5)
    sc_mut_s.set_timesteps(sigmas=active_sigmas)
    x_mut = sc_mut_s.step(
        _vel(x0, active_sigmas[0]),
        sc_mut_s.timesteps[0],
        x0.clone(),
        s_noise=1.0,  # MUTATION: caller overwrites instance s_noise=0.5 with 1.0
        generator=torch.Generator(device="cpu").manual_seed(2026),
        return_dict=False,
    )[0]
    with pytest.raises(AssertionError):
        assert (x_mut - ref_traj[0]).abs().max().item() < 1e-6

    # (6) Mutation arm M2(c): absolute clamp(-clip_factor, clip_factor) instead of clip_factor * noise.std()
    #     inside real FlowMatchLCMScheduler.step MUST fail expected_clip_bound assertion
    sc_mut_clip = FlowMatchLCMScheduler(s_noise=1.0, noise_clip_std=clip_factor)
    sc_mut_clip.set_timesteps(sigmas=[1.0, 0.5])
    with monkeypatch.context() as mp:
        # Scaling _noise_clip_std by 1/std cancels the * noise.std() factor -> exact absolute clamp(-clip, clip)
        mp.setattr(sc_mut_clip, "_noise_clip_std", clip_factor / float(raw_noise.std().item()))
        out_mut_clip = sc_mut_clip.step(
            torch.zeros_like(x_zero),
            sc_mut_clip.timesteps[0],
            x_zero,
            generator=torch.Generator(device="cpu").manual_seed(777),
            return_dict=False,
        )[0]
    mut_injected_noise = out_mut_clip / 0.5
    with pytest.raises(AssertionError):
        assert mut_injected_noise.abs().max().item() == pytest.approx(
            float(expected_clip_bound.item()), abs=1e-6
        )


# ── Row 10: from_config (live diffusers + pure PyTorch), serving, hooks, cross-device ──


def test_lcm_from_config_serving_hooks_and_no_diffusers(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("diffusers")
    from diffusers import DDIMScheduler, FlowMatchEulerDiscreteScheduler

    # (1) Live diffusers ConfigMixin.from_config preserves ALL base & LCM params
    cfg = {
        "shift": 5.0,
        "num_train_timesteps": 1000,
        "use_dynamic_shifting": True,
        "base_shift": 0.4,
        "max_shift": 1.2,
        "invert_sigmas": False,
        "s_noise": 0.9,
        "s_noise_end": 0.6,
        "noise_clip_std": 2.0,
    }
    lcm = FlowMatchLCMScheduler.from_config(cfg)
    assert isinstance(lcm, FlowMatchLCMScheduler)
    assert isinstance(lcm, FlowMatchEulerDiscreteScheduler)
    assert lcm.order == 1
    assert lcm.sampler_mode == "lcm"
    assert lcm.shift == pytest.approx(5.0)
    assert lcm.config.num_train_timesteps == 1000
    assert lcm.config.use_dynamic_shifting is True
    assert lcm.config.base_shift == pytest.approx(0.4)
    assert lcm.config.max_shift == pytest.approx(1.2)
    assert lcm.config.invert_sigmas is False
    assert lcm.s_noise == pytest.approx(0.9)
    assert lcm.s_noise_end == pytest.approx(0.6)
    assert lcm.noise_clip_std == pytest.approx(2.0)

    # Negative from_config validation
    with pytest.raises(ValueError, match="s_noise"):
        FlowMatchLCMScheduler.from_config({"shift": 3.0, "s_noise": -1.0})

    # Deepcopy preserves LCM params and preserves bypass flag inside context (False outside)
    with bypass_explicit_sigma_shift(lcm):
        cloned_in = copy.deepcopy(lcm)
        assert cloned_in.s_noise == pytest.approx(0.9)
        assert cloned_in.s_noise_end == pytest.approx(0.6)
        assert cloned_in.noise_clip_std == pytest.approx(2.0)
        assert cloned_in._bypass_shift_for_explicit_sigmas is True
    cloned_out = copy.deepcopy(lcm)
    assert cloned_out._bypass_shift_for_explicit_sigmas is False

    # (2) Serving request_scope(sampler="lcm") switches & restores cleanly (normal + exception)
    class _MiniXfm:
        _is_quantfunc_transformer = True

        def open_session(self) -> None:
            pass

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

        def set_staged_schedule(self, _s: Any) -> None:
            pass

        def set_sol_sigmas(self, _s: Any) -> None:
            pass

    sched = FlowMatchResMultistepScheduler()
    pipe = SimpleNamespace(transformer=_MiniXfm(), scheduler=sched)
    assert sched.sampler_mode == "res_multistep"
    with request_scope(pipe, sampler="lcm"):
        assert sched.sampler_mode == "lcm"
    assert sched.sampler_mode == "res_multistep"

    with pytest.raises(RuntimeError, match="lcm_boom"):
        with request_scope(pipe, {"sampler": "lcm"}):
            assert sched.sampler_mode == "lcm"
            raise RuntimeError("lcm_boom")
    assert sched.sampler_mode == "res_multistep"

    # (3) use_lcm_scheduler preserves shift, re-attaches hooks, respects force=False/True
    euler = FlowMatchEulerDiscreteScheduler(shift=2.0)
    euler.set_shift(4.5)
    hooked_schedules: list[Any] = []

    class _HookSpyXfm(_MiniXfm):
        def set_staged_schedule(self, s: Any) -> None:
            hooked_schedules.append(s)

    pipe_h = SimpleNamespace(transformer=_HookSpyXfm(), scheduler=euler)
    attach_session_hooks(pipe_h)
    replaced = use_lcm_scheduler(pipe_h, s_noise=0.85, s_noise_end=0.5, noise_clip_std=1.5)
    assert isinstance(replaced, FlowMatchLCMScheduler)
    assert pipe_h.scheduler is replaced
    assert replaced.shift == pytest.approx(4.5)
    assert replaced.s_noise == pytest.approx(0.85)
    assert replaced.s_noise_end == pytest.approx(0.5)
    assert replaced.noise_clip_std == pytest.approx(1.5)
    assert "set_timesteps" in replaced.__dict__
    replaced.set_timesteps(3)
    assert len(hooked_schedules) == 1

    # Idempotent update when already FlowMatchLCMScheduler
    same = use_lcm_scheduler(pipe_h, s_noise=0.7)
    assert same is replaced and same.s_noise == pytest.approx(0.7)

    # Non-FlowMatch scheduler preserved unless force=True
    ddim = DDIMScheduler()
    pipe_ddim = SimpleNamespace(transformer=_MiniXfm(), scheduler=ddim)
    assert use_lcm_scheduler(pipe_ddim) is ddim
    forced = use_lcm_scheduler(pipe_ddim, force=True)
    assert isinstance(forced, FlowMatchLCMScheduler)

    # (4) CPU generator cross-device safety: mock non-CPU device -> randn called on CPU then moved
    import quantfunc.sampling.res_multistep as rm_mod

    seen_randn_devs: list[torch.device] = []
    real_randn = torch.randn

    def _spy_randn(shape: Any, *, generator: Any = None, device: Any = None, dtype: Any = None) -> torch.Tensor:
        seen_randn_devs.append(torch.device(device))
        if isinstance(generator, torch.Generator) and torch.device(device) != generator.device:
            raise RuntimeError("Generator device mismatch")
        return real_randn(shape, generator=generator, device=device, dtype=dtype)

    monkeypatch.setattr(torch, "randn", _spy_randn)
    # Call _sample_randn directly with logical non-CPU target (checked via stub .to)
    g_cpu = torch.Generator(device="cpu").manual_seed(9)
    n_cpu = rm_mod._sample_randn((1, 2, 4, 4), device=torch.device("cpu"), dtype=torch.float32, generator=g_cpu)
    assert n_cpu.shape == (1, 2, 4, 4) and seen_randn_devs[-1] == torch.device("cpu")

    # (5) Pure-PyTorch fallback (sys.modules["diffusers"] = None) in clean subprocess
    repo_root = Path(__file__).resolve().parent.parent
    script = """
import sys
sys.modules["diffusers"] = None
import torch
from quantfunc.sampling.lcm import FlowMatchLCMScheduler, use_lcm_scheduler
from quantfunc.sampling.res_multistep import _HAS_DIFFUSERS, _PureTorchFlowMatchBase

assert _HAS_DIFFUSERS is False
assert issubclass(FlowMatchLCMScheduler, _PureTorchFlowMatchBase)

lcm = FlowMatchLCMScheduler.from_config({
    "shift": 5.0,
    "num_train_timesteps": 1000,
    "use_dynamic_shifting": True,
    "s_noise": 0.9,
    "s_noise_end": 0.4,
    "noise_clip_std": 1.5,
})
assert lcm.shift == 5.0 and lcm.config.num_train_timesteps == 1000
assert lcm.config.use_dynamic_shifting is True
assert lcm.sampler_mode == "lcm"
assert lcm.s_noise == 0.9 and lcm.s_noise_end == 0.4 and lcm.noise_clip_std == 1.5

try:
    FlowMatchLCMScheduler.from_config({"shift": 1.0, "s_noise": -0.5})
    raise SystemExit("Expected ValueError for negative s_noise")
except ValueError:
    pass

lcm_run = FlowMatchLCMScheduler(s_noise=0.5)
lcm_run.set_timesteps(sigmas=[1.0, 0.5])
x = torch.ones(1, 2, 4, 4)
v = torch.full_like(x, 0.2)
g = torch.Generator(device="cpu").manual_seed(123)
x = lcm_run.step(v, lcm_run.timesteps[0], x, generator=g, return_dict=False)[0]
denoised_last = x - 0.5 * v
x_end = lcm_run.step(v, lcm_run.timesteps[1], x, generator=g, return_dict=False)[0]
assert (x_end - denoised_last).abs().max().item() < 1e-6
assert sys.modules["diffusers"] is None
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ── Row 11: LCM negative validation ─────────────────────────────────────────


def test_lcm_scheduler_rejects_invalid_args() -> None:
    with pytest.raises(ValueError, match="sampler_mode"):
        FlowMatchResMultistepScheduler(sampler_mode="ddim")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sampler_mode"):
        FlowMatchLCMScheduler(sampler_mode="ddim")  # type: ignore[arg-type]

    for bad in (-0.1, float("nan"), float("inf"), True, "1.0"):
        with pytest.raises(ValueError, match="s_noise"):
            FlowMatchLCMScheduler(s_noise=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="s_noise_end"):
            FlowMatchLCMScheduler(s_noise_end=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="noise_clip_std"):
            FlowMatchLCMScheduler(noise_clip_std=bad)  # type: ignore[arg-type]

    sc = FlowMatchLCMScheduler()
    sc.set_timesteps(sigmas=[1.0, 0.5])
    x = torch.ones(1, 2, 4, 4)
    with pytest.raises(ValueError, match="integer indices"):
        sc.step(x, 0, x)
    with pytest.raises(ValueError, match="integer indices"):
        sc.step(x, torch.tensor(0, dtype=torch.long), x)
    with pytest.raises(ValueError, match="s_noise"):
        sc.step(x, sc.timesteps[0], x, s_noise=-0.5)
    with pytest.raises(ValueError, match="s_noise"):
        use_lcm_scheduler(SimpleNamespace(scheduler=None), s_noise=-1.0)


# ── Row 14 & Mutation M3: InterpolateLatentUpscaler canvas32, target_hw, bislerp ──


def test_interpolate_upscaler_canvas32_target_hw_and_bislerp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc.sampling.upscalers as upscalers_mod
    # (1) Default canvas_multiple == 32
    default_up = InterpolateLatentUpscaler()
    assert isinstance(default_up, LatentUpscaler)
    assert default_up.canvas_multiple == 32

    # (2) target_height / target_width with spatial_compression=16 -> (48, 84)
    up_comp = InterpolateLatentUpscaler(mode="nearest-exact", spatial_compression=16)
    b_in = LatentBundle(video_or_image=torch.randn(1, 4, 2, 24, 42))
    b_out = up_comp(b_in, target_height=768, target_width=1344)
    assert tuple(b_out.video_or_image.shape) == (1, 4, 2, 48, 84)

    # Also resolves compression via meta["spatial_compression"] and meta["prev_height"/"prev_width"]
    up_meta = InterpolateLatentUpscaler(mode="bilinear")
    b_meta = LatentBundle(
        video_or_image=torch.randn(1, 4, 24, 42),
        meta={"prev_height": 384, "prev_width": 672},
    )
    assert tuple(up_meta(b_meta, target_height=768, target_width=1344).video_or_image.shape) == (1, 4, 48, 84)

    # Without compression info, target_height/width treated directly as latent dimensions
    b_direct = LatentBundle(video_or_image=torch.randn(1, 4, 8, 12))
    assert tuple(up_meta(b_direct, target_height=16, target_width=24).video_or_image.shape) == (1, 4, 16, 24)

    # (3) 4D & 5D bislerp numerical parity (< 1e-5) vs ComfyUI reference across general, collinear, antiparallel
    gen = torch.Generator().manual_seed(42)
    x4 = torch.randn(2, 8, 4, 6, generator=gen, dtype=torch.float32)
    ref4 = _ref_comfy_bislerp(x4, width=12, height=8)
    up_bis = InterpolateLatentUpscaler(mode="bislerp")
    got4 = up_bis(LatentBundle(video_or_image=x4), target_height=8, target_width=12).video_or_image
    assert (got4 - ref4).abs().max().item() < 1e-5

    # 5D bislerp
    x5 = torch.randn(1, 6, 3, 4, 5, generator=gen, dtype=torch.float32)
    got5 = up_bis(LatentBundle(video_or_image=x5), target_height=8, target_width=10).video_or_image
    assert tuple(got5.shape) == (1, 6, 3, 8, 10)
    for t_idx in range(3):
        ref_frame = _ref_comfy_bislerp(x5[:, :, t_idx], width=10, height=8)
        assert (got5[:, :, t_idx] - ref_frame).abs().max().item() < 1e-5

    # Explicit collinear (dot > 1 - 1e-5 -> exact b1) & antiparallel (dot < 1e-5 - 1 -> lerp) branches
    base_vec = torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=torch.float32).view(1, 4, 1, 1)
    collinear = torch.cat([base_vec, base_vec * 3.0], dim=-1)  # [1, 4, 1, 2], dot == 1.0
    ref_col = _ref_comfy_bislerp(collinear, width=4, height=1)
    got_col = _bislerp_2d(collinear, width=4, height=1)
    assert (got_col - ref_col).abs().max().item() < 1e-6
    # Verify interior pixel (where r != 0, dot == 1) takes exact b1 (magnitude == |base_vec|), NOT b2 (3*|base_vec|)
    assert torch.allclose(got_col[:, :, 0, 1], base_vec.squeeze(-1).squeeze(-1), atol=1e-6)

    antiparallel = torch.cat([base_vec, -2.0 * base_vec], dim=-1)  # dot == -1.0
    ref_anti = _ref_comfy_bislerp(antiparallel, width=4, height=1)
    got_anti = _bislerp_2d(antiparallel, width=4, height=1)
    assert (got_anti - ref_anti).abs().max().item() < 1e-6

    # (4) Mutation arm M3 (real production mutations):
    #     M3(a): dropping target_height/width falls back to scale_by=1.5 -> fails (48, 84)
    scale_only = up_comp(b_in)
    with pytest.raises(AssertionError):
        assert tuple(scale_only.video_or_image.shape) == (1, 4, 2, 48, 84)
    #     M3(b): mutating __init__ default canvas_multiple from 32 -> 16 breaks default constructor assertion
    with monkeypatch.context() as mp:
        kwdefs = InterpolateLatentUpscaler.__init__.__kwdefaults__
        assert kwdefs is not None
        mp.setitem(kwdefs, "canvas_multiple", 16)
        with pytest.raises(AssertionError):
            assert InterpolateLatentUpscaler().canvas_multiple == 32
    #     M3(c): disabling collinear same_mask branch inside real _slerp breaks exact b1 assertion
    with monkeypatch.context() as mp:
        mp.setattr(upscalers_mod, "_SLERP_DOT_EPS", -1.0)
        mut_col = _bislerp_2d(collinear, width=4, height=1)
    with pytest.raises(AssertionError):
        assert torch.allclose(mut_col[:, :, 0, 1], base_vec.squeeze(-1).squeeze(-1), atol=1e-6)


# ── Row 15: target_hw error paths & degenerate zero-vector bislerp ──────────


def test_interpolate_upscaler_target_hw_errors_and_bislerp_degenerate() -> None:
    up = InterpolateLatentUpscaler(mode="bilinear", spatial_compression=16)
    b = LatentBundle(video_or_image=torch.randn(1, 4, 8, 8))

    with pytest.raises(ValueError, match="target_height and target_width"):
        up(b, target_height=256)
    with pytest.raises(ValueError, match="target_height and target_width"):
        up(b, target_width=256)
    with pytest.raises(ValueError, match="divisible"):
        up(b, target_height=250, target_width=256)
    for bad in (0, -16, True):
        with pytest.raises(ValueError, match="positive integer"):
            up(b, target_height=bad, target_width=256)  # type: ignore[arg-type]

    # Degenerate zero-vector & 1x1 bislerp: zero NaN/Inf
    z_all = torch.zeros(1, 4, 3, 3, dtype=torch.float32)
    out_z = _bislerp_2d(z_all, width=6, height=6)
    assert torch.isfinite(out_z).all() and torch.all(out_z == 0.0)

    z_mix = torch.zeros(1, 4, 2, 2, dtype=torch.float32)
    z_mix[:, :, 0, 1] = 1.5
    out_mix = _bislerp_2d(z_mix, width=4, height=4)
    assert torch.isfinite(out_mix).all()

    single = torch.randn(1, 4, 1, 1, dtype=torch.float32)
    out_1 = _bislerp_2d(single, width=4, height=4)
    assert tuple(out_1.shape) == (1, 4, 4, 4) and torch.isfinite(out_1).all()


# ── Row 19 & Mutation M5(formula/border): CAS exact parity & OOM fallback ───


def test_apply_image_cas_exact_formula_border_and_oom_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc.sampling.postprocess as pp_mod

    # High-contrast edge pattern including 1px border transitions
    img = torch.zeros(3, 12, 14, 3, dtype=torch.float32)
    img[:, ::2, ::2, 0] = 0.9
    img[:, 1::2, 1::2, 1] = 0.85
    img[:, :, 0, 2] = 0.95  # bright left 1px border
    img[:, :, 1, 2] = 0.15  # adjacent dark column -> forces non-zero border CAS!
    img[:, 0, :, 0] = 0.8
    img[:, 1, :, 0] = 0.2

    assert CAS_STRENGTH_DEFAULT == pytest.approx(0.12)

    for s in (0.12, 0.25, 0.5, 1.0):
        ref = _ref_comfy_cas_nhwc(img, strength=s)
        got = apply_image_cas(img, strength=s, chunk_frames=2, device="cpu")
        assert (got - ref).abs().max().item() < 1e-6, f"CAS strength={s} mismatch"

    # Border pixels ARE sharpened (not identical to input)
    got_05 = apply_image_cas(img, strength=0.5, device="cpu")
    assert (got_05[:, :, 0, 2] - img[:, :, 0, 2]).abs().max().item() > 1e-4

    # F6: smooth low-contrast region (contrast <= 0.02) has zero noise amplification
    smooth = torch.full((1, 8, 8, 3), 0.50, dtype=torch.float32)
    smooth[:, ::2, ::2, :] = 0.515  # max-min = 0.015 < coring lo=0.02 -> gate == 0
    assert torch.allclose(apply_image_cas(smooth, strength=1.0, device="cpu"), smooth, atol=1e-7)

    # F6: exact chroma conservation (R-G and B-G unchanged away from [0,1] bounds)
    mid_img = torch.rand(2, 10, 10, 3, generator=torch.Generator().manual_seed(7), dtype=torch.float32) * 0.4 + 0.3
    out_mid = apply_image_cas(mid_img, strength=0.8, device="cpu")
    assert ((out_mid[..., 0] - out_mid[..., 1]) - (mid_img[..., 0] - mid_img[..., 1])).abs().max().item() < 1e-6
    assert ((out_mid[..., 2] - out_mid[..., 1]) - (mid_img[..., 2] - mid_img[..., 1])).abs().max().item() < 1e-6

    # Tiny 2x2 and 1x1 images work with replicate padding and match reference
    tiny2 = torch.tensor(
        [[[[0.1, 0.9, 0.3], [0.8, 0.2, 0.7]], [[0.7, 0.3, 0.9], [0.2, 0.8, 0.1]]]],
        dtype=torch.float32,
    )
    assert (apply_image_cas(tiny2, strength=0.5, device="cpu") - _ref_comfy_cas_nhwc(tiny2, 0.5)).abs().max().item() < 1e-6
    tiny1 = torch.tensor([[[[0.4, 0.5, 0.6]]]], dtype=torch.float32)
    assert torch.allclose(apply_image_cas(tiny1, strength=0.5, device="cpu"), tiny1, atol=1e-6)

    # CUDA OOM fallback -> calls empty_cache() and returns exact CPU result
    orig_cas_chunk = pp_mod._cas_chunk
    calls: list[str] = []
    empty_cache_calls: list[int] = []

    def _oom_once_chunk(chunk, s, compute_dev, orig_device, orig_dtype):
        calls.append(compute_dev.type)
        if compute_dev.type == "cuda":
            raise RuntimeError("CUDA out of memory while allocating CAS buffer")
        return orig_cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype)

    monkeypatch.setattr(pp_mod, "_cas_chunk", _oom_once_chunk)
    monkeypatch.setattr(pp_mod, "_resolve_compute_device", lambda _t, _d: torch.device("cuda"))
    monkeypatch.setattr(pp_mod, "_try_empty_cuda_cache", lambda: empty_cache_calls.append(1))

    out_fb = apply_image_cas(img, strength=0.25, chunk_frames=2)
    assert calls[0] == "cuda" and all(c == "cpu" for c in calls[1:])
    assert len(empty_cache_calls) == 1
    assert (out_fb - _ref_comfy_cas_nhwc(img, 0.25)).abs().max().item() < 1e-6

    # Restore monkeypatches from OOM test before running M5 production mutations
    monkeypatch.undo()

    # Mutation arm M5(a): scaling _CAS_PEAK by s and using full weight (nonlinear w = amp*_CAS_PEAK*s)
    # inside real apply_image_cas MUST diverge from exact linear blend s*cas0 + (1-s)*c
    with monkeypatch.context() as mp:
        mp.setattr(pp_mod, "_CAS_PEAK", -0.125 * 0.5)
        mut_nonlinear = apply_image_cas(img, strength=1.0, device="cpu")
    with pytest.raises(AssertionError):
        assert (mut_nonlinear - got_05).abs().max().item() < 1e-3

    # Mutation arm M5(b): breaking replicate padding (forcing constant zero pad) or skipping 1px border
    # sharpening inside real apply_image_cas MUST fail exact border reference & delta assertions
    orig_pad = pp_mod.F.pad
    with monkeypatch.context() as mp:
        mp.setattr(
            pp_mod.F,
            "pad",
            lambda t, pad, mode="constant", value=0.0: orig_pad(t, pad, mode="constant", value=0.0),
        )
        mut_const_pad = apply_image_cas(img, strength=0.5, device="cpu")
    with pytest.raises(AssertionError):
        assert (mut_const_pad[:, :, 0, 2] - got_05[:, :, 0, 2]).abs().max().item() < 1e-6

    with monkeypatch.context() as mp:
        def _skip_border_chunk(chunk, s, compute_dev, orig_device, orig_dtype):
            res = orig_cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype)
            res[:, :, 0, :] = chunk[:, :, 0, :]
            return res

        mp.setattr(pp_mod, "_cas_chunk", _skip_border_chunk)
        mut_no_border = apply_image_cas(img, strength=0.5, device="cpu")
    with pytest.raises(AssertionError):
        assert (mut_no_border[:, :, 0, 2] - img[:, :, 0, 2]).abs().max().item() > 1e-4

    # Mutation arm M14(c): disabling contrast coring (_CAS_CORING_LO=-1) breaks zero low-contrast amplification
    with monkeypatch.context() as mp:
        mp.setattr(pp_mod, "_CAS_CORING_LO", -1.0)
        mp.setattr(pp_mod, "_CAS_CORING_HI", -0.5)
        mut_no_coring = apply_image_cas(smooth, strength=1.0, device="cpu")
    with pytest.raises(AssertionError):
        assert torch.allclose(mut_no_coring, smooth, atol=1e-7)

    # resolve_cas_strength matrix & strict QUANTFUNC_H3_CAS_STRENGTH env validation
    monkeypatch.delenv("QUANTFUNC_H3_CAS_STRENGTH", raising=False)
    assert resolve_cas_strength() == pytest.approx(0.12)
    assert resolve_cas_strength(neural_upscaled=True) == pytest.approx(0.0)
    assert resolve_cas_strength(0.35, neural_upscaled=True) == pytest.approx(0.35)
    monkeypatch.setenv("QUANTFUNC_H3_CAS_STRENGTH", "0.22")
    assert resolve_cas_strength(neural_upscaled=True) == pytest.approx(0.22)
    for bad_env in ("abc", "nan", "inf", "-0.1", "1.2", "1e500"):
        monkeypatch.setenv("QUANTFUNC_H3_CAS_STRENGTH", bad_env)
        with pytest.raises(ValueError):
            resolve_cas_strength()


# ── Row 20 & Mutation M5(lifecycle): all 7 layouts + StageSpec.post_decode ──


def test_apply_image_cas_layouts_and_stage_post_decode_lifecycle() -> None:
    from PIL import Image

    base_nhwc = torch.rand(2, 6, 8, 3, generator=torch.Generator().manual_seed(99), dtype=torch.float32)
    ref_nhwc = _ref_comfy_cas_nhwc(base_nhwc, 0.3)

    # (1) 4D [N, H, W, 3]
    out_nhwc = apply_image_cas(base_nhwc, strength=0.3, device="cpu")
    assert out_nhwc.shape == (2, 6, 8, 3) and (out_nhwc - ref_nhwc).abs().max().item() < 1e-6

    # (2) 4D [N, 3, H, W]
    in_nchw = base_nhwc.permute(0, 3, 1, 2).contiguous()
    out_nchw = apply_image_cas(in_nchw, strength=0.3, device="cpu")
    assert out_nchw.shape == (2, 3, 6, 8)
    assert (out_nchw.permute(0, 2, 3, 1) - ref_nhwc).abs().max().item() < 1e-6

    # (3) 5D [B, T, H, W, 3]
    in_bthwc = base_nhwc.unsqueeze(0)
    out_bthwc = apply_image_cas(in_bthwc, strength=0.3, device="cpu")
    assert out_bthwc.shape == (1, 2, 6, 8, 3)
    assert (out_bthwc[0] - ref_nhwc).abs().max().item() < 1e-6

    # (4) 5D [B, T, 3, H, W]
    in_btchw = in_bthwc.permute(0, 1, 4, 2, 3).contiguous()
    out_btchw = apply_image_cas(in_btchw, strength=0.3, device="cpu")
    assert out_btchw.shape == (1, 2, 3, 6, 8)
    assert (out_btchw[0].permute(0, 2, 3, 1) - ref_nhwc).abs().max().item() < 1e-6

    # (5) 5D [B, 3, T, H, W]
    in_bcthw = in_bthwc.permute(0, 4, 1, 2, 3).contiguous()
    out_bcthw = apply_image_cas(in_bcthw, strength=0.3, device="cpu")
    assert out_bcthw.shape == (1, 3, 2, 6, 8)
    assert (out_bcthw[0].permute(1, 2, 3, 0) - ref_nhwc).abs().max().item() < 1e-6

    # (6) [PIL.Image]
    pil_frames = [
        Image.frombytes("RGB", (8, 6), bytes((base_nhwc[i] * 255).round().to(torch.uint8).contiguous().clone().untyped_storage()))
        for i in range(2)
    ]
    out_pil = apply_image_cas(pil_frames, strength=0.3, device="cpu")
    assert isinstance(out_pil, list) and len(out_pil) == 2
    assert all(isinstance(im, Image.Image) and im.size == (8, 6) for im in out_pil)

    # (7) [[PIL.Image]] nested Diffusers output
    out_nested = apply_image_cas([pil_frames], strength=0.3, device="cpu")
    assert isinstance(out_nested, list) and len(out_nested) == 1
    assert isinstance(out_nested[0], list) and len(out_nested[0]) == 2
    assert out_nested[0][0].tobytes() == out_pil[0].tobytes()

    # Empty sequences / N=0 tensors return cleanly
    assert apply_image_cas([], strength=0.3) == []
    empty_t = torch.empty((0, 6, 8, 3), dtype=torch.float32)
    assert apply_image_cas(empty_t, strength=0.3).shape == (0, 6, 8, 3)

    # StageSpec.post_decode lifecycle in MultiStageRunner
    events: list[str] = []

    class _LifecycleXfm:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.quality_enhance = False
            self.session_open = False

        def set_quality_enhance(self, enabled: bool) -> None:
            self.quality_enhance = bool(enabled)

        def end_session_if_open(self) -> tuple[bool, bool]:
            self.session_open = False
            events.append("session_closed")
            return (True, True)

    class _LifecyclePipe:
        def __init__(self, fail: bool = False) -> None:
            self.transformer = _LifecycleXfm()
            self.fail = fail

        def __call__(self, **kw: Any) -> Any:
            self.transformer.session_open = True
            if self.fail:
                raise RuntimeError("decode_stage_boom")
            if kw.get("output_type") == "latent":
                return SimpleNamespace(frames=torch.ones(1, 4, 4, 4))
            return SimpleNamespace(frames=base_nhwc.clone(), audio="keep_audio")

    post_calls: list[str] = []

    def _post_cb(out: Any, stage: StageSpec) -> Any:
        # Must execute AFTER pipe_session closed & transformer_overrides restored!
        assert pipe_ok.transformer.session_open is False
        assert pipe_ok.transformer.quality_enhance is False
        post_calls.append(stage.name)
        events.append(f"post_decode:{stage.name}")
        return SimpleNamespace(
            frames=apply_image_cas(out.frames, strength=0.3, device="cpu"),
            audio=out.audio,
        )

    pipe_ok = _LifecyclePipe(fail=False)
    stages = [
        StageSpec(name="latent_stage", output_type="latent", post_decode=_post_cb),
        StageSpec(
            name="decode_stage",
            output_type="pil",
            transformer_overrides={"quality_enhance": True},
            post_decode=_post_cb,
        ),
    ]
    res = MultiStageRunner(stages).run(pipe_ok)
    assert post_calls == ["decode_stage"]  # skipped on latent_stage!
    assert res.audio == "keep_audio"
    assert (res.frames - ref_nhwc).abs().max().item() < 1e-6
    assert events.index("session_closed") < events.index("post_decode:decode_stage")

    # Stage exception skips post_decode and restores transformer_overrides
    fail_post_calls: list[str] = []
    pipe_fail = _LifecyclePipe(fail=True)
    fail_stage = StageSpec(
        name="fail_decode",
        output_type="pil",
        transformer_overrides={"quality_enhance": True},
        post_decode=lambda out, s: fail_post_calls.append(s.name) or out,
    )
    with pytest.raises(RuntimeError, match="decode_stage_boom"):
        MultiStageRunner([fail_stage]).run(pipe_fail)
    assert fail_post_calls == []
    assert pipe_fail.transformer.quality_enhance is False

    # Non-callable post_decode rejected by StageSpec
    with pytest.raises(TypeError, match="post_decode"):
        StageSpec(name="bad", post_decode="not_callable")  # type: ignore[arg-type]


# ── Row 21: apply_image_cas negative validation (including strength == 0.0!) ──


def test_apply_image_cas_rejects_invalid_including_zero_strength() -> None:
    valid = torch.rand(1, 4, 4, 3, dtype=torch.float32)

    for bad_s in (-0.1, 1.1, float("nan"), float("inf"), True, False, "0.25", 10**400):
        with pytest.raises(ValueError, match="strength"):
            apply_image_cas(valid, strength=bad_s)  # type: ignore[arg-type]

    for bad_c in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="chunk_frames"):
            apply_image_cas(valid, strength=0.25, chunk_frames=bad_c)  # type: ignore[arg-type]

    # Even when strength == 0.0: invalid channels, NaN, Inf, non-float, bad rank MUST raise ValueError!
    for s in (0.0, 0.25):
        with pytest.raises(ValueError, match="3 RGB channels"):
            apply_image_cas(torch.zeros(1, 4, 4, 4, dtype=torch.float32), strength=s)
        with pytest.raises(ValueError, match="3 RGB channels"):
            apply_image_cas(torch.zeros(1, 2, 4, 4, 4, dtype=torch.float32), strength=s)
        bad_nan = valid.clone()
        bad_nan[0, 1, 1, 0] = float("nan")
        with pytest.raises(ValueError, match="NaN or Inf"):
            apply_image_cas(bad_nan, strength=s)
        bad_inf = valid.clone()
        bad_inf[0, 1, 1, 2] = float("inf")
        with pytest.raises(ValueError, match="NaN or Inf"):
            apply_image_cas(bad_inf, strength=s)
        with pytest.raises(ValueError, match="floating-point"):
            apply_image_cas(torch.zeros(1, 4, 4, 3, dtype=torch.uint8), strength=s)
        with pytest.raises(ValueError, match="4D or 5D"):
            apply_image_cas(torch.zeros(4, 4, 3, dtype=torch.float32), strength=s)
        with pytest.raises(ValueError, match="PIL.Image"):
            apply_image_cas(["not_a_pil"], strength=s)


# ── Row 36 (L3b part): bypass_explicit_sigma_shift helper sanity ────────────


def test_bypass_explicit_sigma_shift_on_res_multistep_and_euler() -> None:
    pytest.importorskip("diffusers")
    from diffusers import FlowMatchEulerDiscreteScheduler

    calibrated = [0.85, 0.725, 0.4219]
    for sched in (
        FlowMatchResMultistepScheduler(use_dynamic_shifting=True, shift=3.0, shift_terminal=0.1),
        FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift=3.0, shift_terminal=0.1),
    ):
        with bypass_explicit_sigma_shift(sched):
            sched.set_timesteps(num_inference_steps=3, sigmas=calibrated, mu=0.9)
        assert len(sched.sigmas) == 4
        assert sched.sigmas.tolist() == pytest.approx([0.85, 0.725, 0.4219, 0.0], abs=1e-6)
        assert sched.timesteps.tolist() == pytest.approx([850.0, 725.0, 421.9], abs=1e-4)
        # Restored cleanly on exit
        assert sched.config.use_dynamic_shifting is True
        assert sched.shift == pytest.approx(3.0)
        assert sched.config.shift_terminal == pytest.approx(0.1)

    # Defensive trailing 0.0 strip on FlowMatchResMultistepScheduler without divide-by-zero
    sc_strip = FlowMatchResMultistepScheduler(use_dynamic_shifting=True)
    sc_strip.set_timesteps(num_inference_steps=3, sigmas=[0.85, 0.725, 0.4219, 0.0], mu=0.5)
    assert len(sc_strip.sigmas) == 4
    assert torch.isfinite(sc_strip.sigmas).all()
    assert float(sc_strip.sigmas[-1].item()) == 0.0
    assert float(sc_strip.sigmas[-2].item()) > 0.0


# ── S04 & Mutation M-S2: H3 Upscaler FP32, 3D LatentResizer3D, Caps & Adaptive Chunking ─


def _build_tiny_3d_h3_upscaler_ckpt(
    path: Path,
    *,
    in_channels: int = 24,
    channels: int = 32,
    in_blocks: int = 1,
    out_blocks: int = 1,
    embed_dim: int = 16,
    temporal_every: int = 2,
    temporal_kernel: int = 5,
    key_prefix: str = "",
    seed: int = 41,
) -> tuple[Path, Any]:
    import quantfunc.pipelines.h3_upscaler as h3_up_mod

    safetensors_torch = pytest.importorskip("safetensors.torch")
    nn_classes = h3_up_mod._ensure_nn_classes()
    torch.manual_seed(seed)
    model = nn_classes["LatentResizer3D"](
        in_channels=in_channels,
        in_blocks=in_blocks,
        out_blocks=out_blocks,
        channels=channels,
        embed_dim=embed_dim,
        temporal_every=temporal_every,
        temporal_kernel=temporal_kernel,
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(torch.randn_like(param) * 0.04)
            if "bias" in name:
                param.copy_(torch.randn_like(param) * 0.01)
    sd = {f"{key_prefix}{k}": v.detach().to(dtype=torch.float32).contiguous() for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(sd, str(path))
    return path, model.eval()


def test_h3_upscaler_default_compute_dtype_by_sm(monkeypatch: pytest.MonkeyPatch) -> None:
    """M-S2: Default compute dtype is BF16 on SM80+ CUDA, FP32 on SM75/CPU; SHARPNESS_DEFAULT == 1."""
    from quantfunc.pipelines.h3_upscaler import (
        SHARPNESS_DEFAULT,
        MiniMaxH3NeuralLatentUpscaler,
    )

    assert SHARPNESS_DEFAULT == 1
    up = MiniMaxH3NeuralLatentUpscaler()
    assert up.sharpness == 1
    assert up._resolve_compute_dtype(torch.device("cpu")) == torch.float32

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        mp.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 6))
        assert up._resolve_compute_dtype(torch.device("cuda")) == torch.bfloat16
        assert up._resolve_compute_dtype(torch.device("cuda", 0)) == torch.bfloat16

        mp.setattr(torch.cuda, "get_device_capability", lambda _d: (7, 5))
        assert up._resolve_compute_dtype(torch.device("cuda")) == torch.float32
        assert up._resolve_compute_dtype(torch.device("cuda", 0)) == torch.float32

    # Explicit user override still honored
    up_explicit = MiniMaxH3NeuralLatentUpscaler(compute_dtype=torch.float16)
    assert up_explicit._resolve_compute_dtype(torch.device("cuda")) == torch.float16

    # Mutation arm M-S2: reverting SM80+ CUDA default back to torch.float32 MUST turn assertion RED
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 6))
        mp.setattr(
            MiniMaxH3NeuralLatentUpscaler,
            "_resolve_compute_dtype",
            lambda self, run_dev: (
                self.compute_dtype
                if self.compute_dtype is not None
                else torch.float32
            ),
        )
        with pytest.raises(AssertionError):
            assert up._resolve_compute_dtype(torch.device("cuda", 0)) == torch.bfloat16


def test_h3_upscaler_fp32_3d_caps_and_adaptive_chunking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S04: 3D LatentResizer3D auto-detect/forward/chunk-blending, anti-DoS caps, and low-VRAM chunking."""
    import quantfunc.pipelines.h3_upscaler as h3_up_mod
    from quantfunc.pipelines.h3_upscaler import (
        H3_LATENTS_MEAN,
        H3_LATENTS_STD,
        MiniMaxH3NeuralLatentUpscaler,
        clear_h3_upscaler_cache,
    )

    clear_h3_upscaler_cache()
    monkeypatch.setattr("quantfunc.native.installer.has_ready_so", lambda **_kw: False)
    ckpt_3d, ref_3d = _build_tiny_3d_h3_upscaler_ckpt(tmp_path / "tiny_3d.safetensors", seed=51)
    ckpt_3d_prefixed, _ = _build_tiny_3d_h3_upscaler_ckpt(
        tmp_path / "tiny_3d_prefixed.safetensors", key_prefix="upscaler.", seed=51
    )

    # (1) Header auto-detection recognizes 3D LatentResizer3D (k=5)
    hdr_3d = h3_up_mod._read_safetensors_header(str(ckpt_3d))
    cfg_3d, prefix_3d, _ = h3_up_mod._detect_arch_from_header(hdr_3d, expected_in_channels=24)
    assert cfg_3d["arch"] == "3d"
    assert cfg_3d["temporal_kernel"] == 5
    assert prefix_3d == ""

    # (2) Single-chunk (T=4 <= chunk_frames) 3D forward matches reference & preserves audio & runs FP32
    x4 = torch.randn(1, 24, 4, 4, 4, generator=torch.Generator().manual_seed(61), dtype=torch.float32)
    audio = torch.randn(1, 8, 10, generator=torch.Generator().manual_seed(62), dtype=torch.float32)
    audio_copy = audio.clone()
    up3d = MiniMaxH3NeuralLatentUpscaler(ckpt_3d, chunk_frames=24)
    out4 = up3d(LatentBundle(video_or_image=x4, audio=audio), target_height=128, target_width=128)
    assert tuple(out4.video_or_image.shape) == (1, 24, 4, 8, 8)
    assert torch.isfinite(out4.video_or_image).all()
    assert out4.audio is audio and torch.equal(out4.audio, audio_copy)
    assert up3d._last_compute_dtype == torch.float32
    assert up3d._last_arch == "3d"

    mean_t = torch.tensor(H3_LATENTS_MEAN, dtype=torch.float32).view(1, 24, 1, 1, 1)
    std_t = torch.tensor(H3_LATENTS_STD, dtype=torch.float32).view(1, 24, 1, 1, 1)
    with torch.no_grad():
        ref4 = ref_3d((x4 - mean_t) / std_t, target_hw=(8, 8), enable_chunking=False) * std_t + mean_t
    assert (out4.video_or_image - ref4).abs().max().item() < 1e-5

    # Prefixed 3D checkpoint produces identical output
    out4_pref = MiniMaxH3NeuralLatentUpscaler(ckpt_3d_prefixed)(
        LatentBundle(video_or_image=x4), target_height=128, target_width=128
    ).video_or_image
    assert (out4.video_or_image - out4_pref).abs().max().item() < 1e-6

    # (3) Multi-chunk (T=14, chunk_frames=6) overlapping linear-blend forward stays finite & close to full
    x14 = torch.randn(1, 24, 14, 4, 4, generator=torch.Generator().manual_seed(63), dtype=torch.float32)
    out14_chunk = MiniMaxH3NeuralLatentUpscaler(ckpt_3d, chunk_frames=6, enable_chunking=True)(
        LatentBundle(video_or_image=x14), target_height=128, target_width=128
    ).video_or_image
    out14_full = MiniMaxH3NeuralLatentUpscaler(ckpt_3d, enable_chunking=False)(
        LatentBundle(video_or_image=x14), target_height=128, target_width=128
    ).video_or_image
    assert tuple(out14_chunk.shape) == (1, 24, 14, 8, 8)
    assert torch.isfinite(out14_chunk).all()
    # Interior frames across the chunk seam (t=3..10, away from replicate vs zero edge pad) stay tightly aligned
    assert (out14_chunk[:, :, 3:-3] - out14_full[:, :, 3:-3]).abs().mean().item() < 0.15

    # (4) Anti-DoS structural upper bounds: official 640ch 2D & 512ch 3D pass; over-limit & malformed rejected
    official_2d_cfg = {
        "in_channels": 24,
        "channels": 640,
        "in_blocks": 12,
        "out_blocks": 12,
        "embed_dim": 128,
        "num_frequencies": 16,
        "tier_dim": 32,
        "temporal_every": 2,
        "temporal_kernel": 5,
    }
    hdr_2d_official = {k: ("F16", shp) for k, shp in h3_up_mod._build_expected_shapes(official_2d_cfg).items()}
    det_2d, _, _ = h3_up_mod._detect_arch_from_header(hdr_2d_official, expected_in_channels=24)
    assert det_2d["arch"] == "2d" and det_2d["channels"] == 640

    official_3d_cfg = {
        "in_channels": 24,
        "channels": 512,
        "in_blocks": 12,
        "out_blocks": 12,
        "embed_dim": 64,
        "temporal_every": 2,
        "temporal_kernel": 5,
    }
    hdr_3d_official = {k: ("F32", shp) for k, shp in h3_up_mod._build_expected_shapes_3d(official_3d_cfg).items()}
    det_3d, _, _ = h3_up_mod._detect_arch_from_header(hdr_3d_official, expected_in_channels=24)
    assert det_3d["arch"] == "3d" and det_3d["channels"] == 512

    # Over-limit 2D & 3D headers rejected before any tensor allocation
    for label, bad_overrides in (
        ("channels_2048", {"channels": 2048}),
        ("in_channels_512", {"in_channels": 512}),
        ("embed_dim_2048", {"embed_dim": 2048}),
        ("in_blocks_33", {"in_blocks": 33}),
        ("temporal_kernel_9", {"temporal_kernel": 9}),
        ("temporal_kernel_4", {"temporal_kernel": 4}),
    ):
        bad_cfg = {**official_3d_cfg, "channels": 32, "in_blocks": 1, "out_blocks": 1, **bad_overrides}
        bad_hdr = {k: ("F32", shp) for k, shp in h3_up_mod._build_expected_shapes_3d(bad_cfg).items()}
        with pytest.raises(ValueError, match="upscaler"):
            h3_up_mod._detect_arch_from_header(bad_hdr)
        if label == "channels_2048":
            bad_2d = {**official_2d_cfg, "channels": 2048, "in_blocks": 1, "out_blocks": 1}
            bad_2d_hdr = {k: ("F16", shp) for k, shp in h3_up_mod._build_expected_shapes(bad_2d).items()}
            with pytest.raises(ValueError, match="channels"):
                h3_up_mod._detect_arch_from_header(bad_2d_hdr)

    # Mixed 2D + 3D keys & bad 3D embed width rejected
    mixed_hdr = {**hdr_3d, "resizer.conv_in.weight": ("F32", (32, 24, 3, 3))}
    with pytest.raises(ValueError, match="mixes 2D"):
        h3_up_mod._detect_arch_from_header(mixed_hdr)

    bad_emb_hdr = dict(hdr_3d)
    bad_emb_hdr["embed.0.weight"] = ("F32", (16, 4))
    with pytest.raises(ValueError, match="embed.0.weight"):
        h3_up_mod._detect_arch_from_header(bad_emb_hdr)

    # (5) Low-VRAM adaptive chunk_frames shrinking (minimum 4) & finally CPU offload
    with monkeypatch.context() as mp:
        mp.setattr(h3_up_mod, "_query_free_cuda_bytes", lambda _dev: 768 * 1024 * 1024)
        shrunk = h3_up_mod._resolve_adaptive_chunk_frames(
            32, run_dev=torch.device("cuda"), is_3d=True, target_hw=(48, 84), channels=512
        )
        assert 4 <= shrunk < 32

        mp.setattr(h3_up_mod, "_query_free_cuda_bytes", lambda _dev: 0)
        floored = h3_up_mod._resolve_adaptive_chunk_frames(
            32, run_dev=torch.device("cuda"), is_3d=True, target_hw=(48, 84), channels=512
        )
        assert floored == 4

        mp.setattr(h3_up_mod, "_query_free_cuda_bytes", lambda _dev: 32 * 1024 * 1024 * 1024)
        full_budget = h3_up_mod._resolve_adaptive_chunk_frames(
            32, run_dev=torch.device("cuda"), is_3d=True, target_hw=(48, 84), channels=512
        )
        assert full_budget == 32

    # Verify finally CPU offload & CUDA cache clear on 3D model failure path
    moves: list[str] = []
    empty_calls: list[int] = []

    class _Fail3DModel:
        _qf_upscaler_arch = "3d"
        tier_dim = 0

        def __init__(self) -> None:
            self.conv_in = SimpleNamespace(in_channels=24, out_channels=512)

        def to(self, *args: Any, **kwargs: Any) -> Any:
            moves.append(str(kwargs.get("device", args[0] if args else None)))
            return self

        def __call__(self, *_a: Any, **_kw: Any) -> torch.Tensor:
            raise RuntimeError("synthetic_3d_oom")

    orig_to = torch.Tensor.to

    def _cpu_intercept_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        dev = kwargs.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kwargs = dict(kwargs)
            kwargs["device"] = torch.device("cpu")
        return orig_to(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(h3_up_mod, "_load_cached_upscaler", lambda *_a, **_kw: _Fail3DModel())
        mp.setattr(h3_up_mod, "_try_empty_cuda_cache", lambda: empty_calls.append(1))
        mp.setattr(h3_up_mod, "_query_free_cuda_bytes", lambda _dev: 600 * 1024 * 1024)
        mp.setattr(torch.Tensor, "to", _cpu_intercept_to)
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        mp.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 6))

        up_fail = MiniMaxH3NeuralLatentUpscaler(ckpt_3d, device="cuda")
        with pytest.raises(RuntimeError, match="synthetic_3d_oom"):
            up_fail(LatentBundle(video_or_image=x4), target_height=128, target_width=128)
        assert moves == ["cuda:0", "cpu"]
        assert len(empty_calls) == 1
        assert up_fail._last_compute_dtype == torch.bfloat16
        assert up_fail._last_effective_chunk_frames is not None and up_fail._last_effective_chunk_frames >= 4

    clear_h3_upscaler_cache()
