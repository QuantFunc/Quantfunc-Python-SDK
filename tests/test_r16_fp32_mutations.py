"""In-suite runnable in-memory mutation tests for R16 FP32 inter-step latent parity (M-S1..M-S4).

Compiles mutated class/function ASTs into isolated copies of module globals via monkeypatch —
zero disk mutations, safe under parallel pytest.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.pipelines import fibo2 as fibo2_mod
from quantfunc.pipelines import flux2 as flux2_mod
from quantfunc.pipelines import flux3 as flux3_mod
from quantfunc.pipelines import ideogram46 as ideo_mod
from quantfunc.pipelines import moss_image as moss_mod
from quantfunc.pipelines import qwen_image as qi_mod
from quantfunc.pipelines import wan as wan_mod
from quantfunc.pipelines import zimage as zimg_mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def _compile_mutated_attr(mod: Any, cls_or_fn: Any, target: str, repl: str, label: str) -> Any:
    src = textwrap.dedent(inspect.getsource(cls_or_fn))
    count = src.count(target)
    assert count == 1, f"{label}: expected 1 match for {target!r}, found {count}"
    mut_src = src.replace(target, repl, 1)
    ns = dict(mod.__dict__)
    exec(compile(mut_src, f"<mut_{label}>", "exec"), ns)
    return ns[cls_or_fn.__name__]


def _make_mock_pipe(mod: Any, pipe_cls: type[Any], *, x_dtype: torch.dtype, ch: int, scale: int, is_5d: bool = False, batch_cfg: bool = False, no_step: bool = False, use_diffusers: bool = False, seen: list[dict[str, Any]] | None = None) -> Any:
    def _fwd(hidden_states: torch.Tensor, *args: Any, **kw: Any) -> Any:
        if seen is not None:
            seen.append({"x_dtype": hidden_states.dtype, "b": int(hidden_states.shape[0])})
        pred = torch.full_like(hidden_states, 1e-3, dtype=torch.bfloat16)
        return SimpleNamespace(sample=pred) if is_5d else (pred,)

    class _MockXfm:
        def __init__(self) -> None:
            self.dtype = x_dtype
            self.device = torch.device("cpu")
            self.latent_channels = ch
            self.out_channels = ch
            self.target_text_len = 8
            self.guidance_embed = False
            self.flow_map = False
            self._preset = None

        def cache_context(self, _name: str) -> Any:
            return contextlib.nullcontext()

        def _spatial_scale(self) -> int:
            return scale

        def effective_condition_select(self) -> Any:
            return None

        def reset_request_state(self) -> None:
            return None

        def end_session_if_open(self) -> None:
            return None

        def _end_session_if_open(self) -> None:
            return None

        def set_bound_scheduler(self, _s: Any) -> None:
            return None

        def set_staged_schedule(self, _s: Any) -> None:
            return None

        def set_sol_sigmas(self, _s: Any) -> None:
            return None

        def can_batch_cfg_pair(self, *_a: Any, **_kw: Any) -> bool:
            return batch_cfg

        def forward(self, hidden_states: torch.Tensor, *args: Any, **kw: Any) -> Any:
            return _fwd(hidden_states, *args, **kw)

        def __call__(self, hidden_states: torch.Tensor, *args: Any, **kw: Any) -> Any:
            return _fwd(hidden_states, *args, **kw)

    xfm = _MockXfm()
    if no_step:
        sched: Any = SimpleNamespace()
    elif use_diffusers:
        diffusers_mod = pytest.importorskip("diffusers")
        sched = diffusers_mod.FlowMatchEulerDiscreteScheduler()
    else:
        from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler

        sched = FlowMatchResMultistepScheduler(sampler_mode="euler")
    return pipe_cls(transformer=xfm, scheduler=sched)


def _run_case(pipe: Any, *, ch: int, h: int, w: int, is_5d: bool = False, cfg: float = 1.0, lat_dtype: torch.dtype = torch.float32, pass_neg: bool = False) -> torch.Tensor:
    sigs_8 = [1.0 - i / 8.0 for i in range(9)]
    if is_5d:
        lat = torch.ones((1, ch, 1, h, w), dtype=lat_dtype)
        kw: dict[str, Any] = {
            "prompt_embeds": torch.randn(1, 4, 8, dtype=torch.bfloat16),
            "latents": lat,
            "width": w * 8,
            "height": h * 8,
            "sigmas": sigs_8,
            "guidance_scale": cfg,
            "output_type": "latent",
        }
        if pass_neg:
            kw["negative_prompt_embeds"] = torch.randn(1, 4, 8, dtype=torch.bfloat16)
        if "num_frames" in inspect.signature(pipe.__call__).parameters:
            kw["num_frames"] = 1
        out = pipe(**kw)
        return out.frames if hasattr(out, "frames") else out.images
    lat = torch.ones((1, ch, h, w), dtype=lat_dtype)
    kw = {
        "prompt_embeds": torch.randn(1, 4, 8, dtype=torch.bfloat16),
        "latents": lat,
        "width": w * 16,
        "height": h * 16,
        "sigmas": sigs_8,
        "output_type": "latent",
    }
    if "guidance_scale" in inspect.signature(pipe.__call__).parameters:
        kw["guidance_scale"] = cfg
    if pass_neg:
        kw["negative_prompt_embeds"] = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    return pipe(**kw).images


def test_fp32_interstep_mutations() -> None:
    """Runnable in-memory mutation suite covering M-S1, M-S2a..g (+ f2/g2), 6x pred.float(), Wan lat_b2, M-S3, M-S4."""
    # 1. M-S1, M-S2a, M-S2b, M-S2c, M-S2f2: reverting sample_latents dtype=torch.float32 -> dtype=exec_dtype
    for label, mod, pipe_cls, ch, scale in (
        ("M-S1", zimg_mod, zimg_mod.QuantFuncZImagePipeline, 16, 16),
        ("M-S2a", flux2_mod, flux2_mod.QuantFuncFlux2Pipeline, 128, 16),
        ("M-S2b", flux3_mod, flux3_mod.QuantFuncFlux3Pipeline, 128, 16),
        ("M-S2c", ideo_mod, ideo_mod.QuantFuncIdeogram46Pipeline, 128, 16),
        ("M-S2f2", moss_mod, moss_mod.QuantFuncMOSSImagePipeline, 128, 16),
    ):
        mut_cls = _compile_mutated_attr(
            mod,
            pipe_cls,
            "sample_latents = latents.to(device=exec_dev, dtype=torch.float32)",
            "sample_latents = latents.to(device=exec_dev, dtype=exec_dtype)",
            label,
        )
        out = _run_case(_make_mock_pipe(mod, mut_cls, x_dtype=torch.bfloat16, ch=ch, scale=scale), ch=ch, h=2, w=2)
        assert out.dtype == torch.bfloat16, f"{label} survived: output stayed {out.dtype}"

    # 2. M-S2d, M-S2e: restoring .to(dtype=act_dtype) in Qwen-Image and Wan manual Euler loops
    for label, mod, pipe_cls, ch in (
        ("M-S2d", qi_mod, qi_mod.QuantFuncQwenImagePipeline, 16),
        ("M-S2e", wan_mod, wan_mod.QuantFuncWanPipeline, 16),
    ):
        mut_cls = _compile_mutated_attr(
            mod,
            pipe_cls,
            "latents = latents.float() + (float(sig_next) - float(sig_val)) * pred.float()",
            "latents = (latents.float() + (float(sig_next) - float(sig_val)) * pred.float()).to(dtype=act_dtype)",
            label,
        )
        out = _run_case(
            _make_mock_pipe(mod, mut_cls, x_dtype=torch.bfloat16, ch=ch, scale=8, is_5d=True),
            ch=ch,
            h=2,
            w=2,
            is_5d=True,
        )
        assert out.dtype == torch.bfloat16, f"{label} survived: output stayed {out.dtype}"

    # 3. M-S2f: MOSS-Image removing boundary cast leaks FP32 into transformer
    seen_moss: list[dict[str, Any]] = []
    mut_moss = _compile_mutated_attr(
        moss_mod,
        moss_mod.QuantFuncMOSSImagePipeline,
        "model_latents = sample_latents.to(dtype=exec_dtype)",
        "model_latents = sample_latents",
        "M-S2f",
    )
    _run_case(
        _make_mock_pipe(moss_mod, mut_moss, x_dtype=torch.bfloat16, ch=128, scale=16, seen=seen_moss),
        ch=128,
        h=2,
        w=2,
    )
    assert any(c["x_dtype"] == torch.float32 for c in seen_moss), "M-S2f survived"

    # 4. M-S2g: FIBO 2.0 removing model_latents cast on lat_b2 leaks FP32 into batched CFG transformer
    seen_fibo: list[dict[str, Any]] = []
    mut_fibo_b2 = _compile_mutated_attr(
        fibo2_mod,
        fibo2_mod.QuantFuncFibo2Pipeline,
        "lat_b2 = torch.cat([model_latents, model_latents], dim=0)",
        "lat_b2 = torch.cat([sample_latents, sample_latents], dim=0)",
        "M-S2g",
    )
    _run_case(
        _make_mock_pipe(fibo2_mod, mut_fibo_b2, x_dtype=torch.bfloat16, ch=128, scale=16, batch_cfg=True, seen=seen_fibo),
        ch=128,
        h=2,
        w=2,
        cfg=3.0,
        pass_neg=True,
    )
    assert any(c["b"] == 2 and c["x_dtype"] == torch.float32 for c in seen_fibo), "M-S2g survived"

    # 5. M-S2g2: FIBO 2.0 manual Euler fallback restoring BF16 truncation
    mut_fibo_eul = _compile_mutated_attr(
        fibo2_mod,
        fibo2_mod.QuantFuncFibo2Pipeline,
        "sample_latents = sample_latents.float() + dt * noise_pred.float()",
        "sample_latents = (sample_latents.float() + dt * noise_pred.float()).to(dtype=exec_dtype)",
        "M-S2g2",
    )
    out_fibo_eul = _run_case(
        _make_mock_pipe(fibo2_mod, mut_fibo_eul, x_dtype=torch.bfloat16, ch=128, scale=16, no_step=True),
        ch=128,
        h=2,
        w=2,
    )
    assert out_fibo_eul.dtype == torch.bfloat16, "M-S2g2 survived"

    # 6. 6x pred.float() mutations against real diffusers.FlowMatchEulerDiscreteScheduler
    for label, mod, pipe_cls, ch, target, repl in (
        ("M-DF-zimage", zimg_mod, zimg_mod.QuantFuncZImagePipeline, 16, "sched.step(pred.float(),", "sched.step(pred,"),
        ("M-DF-flux2", flux2_mod, flux2_mod.QuantFuncFlux2Pipeline, 128, "sched.step(pred.float(),", "sched.step(pred,"),
        ("M-DF-flux3", flux3_mod, flux3_mod.QuantFuncFlux3Pipeline, 128, "sched.step(pred.float(),", "sched.step(pred,"),
        ("M-DF-ideo46", ideo_mod, ideo_mod.QuantFuncIdeogram46Pipeline, 128, "sched.step(pred.float(),", "sched.step(pred,"),
        ("M-DF-moss", moss_mod, moss_mod.QuantFuncMOSSImagePipeline, 128, "sched.step(pred.float(),", "sched.step(pred,"),
        ("M-DF-fibo2", fibo2_mod, fibo2_mod.QuantFuncFibo2Pipeline, 128, "step_fn(noise_pred.float(),", "step_fn(noise_pred,"),
    ):
        mut_df = _compile_mutated_attr(mod, pipe_cls, target, repl, label)
        out_df = _run_case(
            _make_mock_pipe(mod, mut_df, x_dtype=torch.bfloat16, ch=ch, scale=16, use_diffusers=True),
            ch=ch,
            h=2,
            w=2,
        )
        assert out_df.dtype == torch.bfloat16, f"{label} survived: diffusers output stayed {out_df.dtype}"

    # 7. Wan lat_b2 downcast mutation (transient FP32 B=2 regression)
    seen_wan: list[dict[str, Any]] = []
    mut_wan_b2 = _compile_mutated_attr(
        wan_mod,
        wan_mod.QuantFuncWanPipeline,
        "lat_model = latents.to(dtype=act_dtype)\n                        lat_b2 = torch.cat([lat_model, lat_model], dim=0)",
        "lat_b2 = torch.cat([latents, latents], dim=0)",
        "M-WAN-B2",
    )
    _run_case(
        _make_mock_pipe(wan_mod, mut_wan_b2, x_dtype=torch.bfloat16, ch=16, scale=8, is_5d=True, batch_cfg=True, seen=seen_wan),
        ch=16,
        h=2,
        w=2,
        is_5d=True,
        cfg=5.0,
        pass_neg=True,
    )
    assert any(c["b"] == 2 and c["x_dtype"] == torch.float32 for c in seen_wan), "M-WAN-B2 survived"

    # 8. M-S3: removing is_floating_point() check lets int64 latents slip through
    mut_ms3 = _compile_mutated_attr(
        zimg_mod,
        zimg_mod.QuantFuncZImagePipeline,
        'if not latents.is_floating_point():\n                    raise ValueError(f"Z-Image latents must be floating-point, got {latents.dtype}")\n                ',
        "",
        "M-S3",
    )
    out_ms3 = _run_case(
        _make_mock_pipe(zimg_mod, mut_ms3, x_dtype=torch.bfloat16, ch=16, scale=16),
        ch=16,
        h=2,
        w=2,
        lat_dtype=torch.int64,
    )
    assert out_ms3.dtype == torch.float32, "M-S3 survived"

    # 9. M-S4: mutating load_zimage_pipeline default scheduler="res_multistep" violates api lock
    lock = json.loads((REPO_ROOT / "tests" / "sdk_public_api_lock_v0111.json").read_text(encoding="utf-8"))
    locked_default = lock["callables"]["load_zimage_pipeline"]["literal_defaults"]["scheduler"]
    assert locked_default == "euler"
    mut_loader = _compile_mutated_attr(
        zimg_mod,
        zimg_mod.load_zimage_pipeline,
        'scheduler: str | None = "euler",',
        'scheduler: str | None = "res_multistep",',
        "M-S4",
    )
    assert inspect.signature(mut_loader).parameters["scheduler"].default != locked_default
