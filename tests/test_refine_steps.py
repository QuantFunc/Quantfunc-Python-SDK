"""Comprehensive unit tests for integer step-count refinement (``refine_steps``)."""

from __future__ import annotations

import inspect
import json
import struct
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from conftest import FakeQFLib

import quantfunc
import quantfunc.cli as cli
import quantfunc.core as qf_core
from quantfunc.core.config import (
    MAX_REFINE_STEPS,
    REFINE_STEP_ANCHORS,
    refine_steps_to_pct,
    validate_refine_options,
)
from quantfunc.core.session import SamplingSession, StagedSchedule
from quantfunc.models.fibo2 import QuantFuncFibo2Transformer
from quantfunc.models.flux2 import QuantFuncFlux2Transformer2DModel
from quantfunc.models.flux3 import QuantFuncFlux3Transformer2DModel
from quantfunc.models.ideogram46 import QuantFuncIdeogram46Transformer2DModel
from quantfunc.models.krea2 import QuantFuncKrea2Transformer2DModel
from quantfunc.models.ltx25 import QuantFuncLTX25Transformer3DModel
from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel
from quantfunc.models.moss_image import QuantFuncMOSSImageTransformer2DModel
from quantfunc.models.qwen_image import QuantFuncQwenImageTransformer2DModel
from quantfunc.models.qwenimage21 import QuantFuncQwenImage21Transformer2DModel
from quantfunc.models.wan import QuantFuncWanTransformer3DModel, Wan22DualExpertRouter
from quantfunc.models.zimage import QuantFuncZImageTransformer2DModel
from quantfunc.native import handle as qf_handle
from quantfunc.native.errors import InvalidArgError, UnsupportedError
from quantfunc.pipelines import _common as pipe_common
from quantfunc.pipelines import fibo2 as fibo2_pipe
from quantfunc.pipelines import flux2 as flux2_pipe
from quantfunc.pipelines import flux3 as flux3_pipe
from quantfunc.pipelines import ideogram46 as ideo_pipe
from quantfunc.pipelines import krea2 as krea2_pipe
from quantfunc.pipelines import ltx25 as ltx25_pipe
from quantfunc.pipelines import minimax_h3 as h3_pipe
from quantfunc.pipelines import minimax_h3_image as h3_img_pipe
from quantfunc.pipelines import moss_image as moss_pipe
from quantfunc.pipelines import qwen_image as qimg_pipe
from quantfunc.pipelines import qwenimage21 as qi21_pipe
from quantfunc.pipelines import wan as wan_pipe
from quantfunc.pipelines import zimage as zimg_pipe

_DUMMY_KEY = "qf_" + ("c" * 64)


def _engine_step_count_from_pct(pct: float, total_steps: int) -> int:
    """Reference ceiling-quantized step count matching the native engine rule."""
    if total_steps <= 0 or pct <= 0.0:
        return 0
    if pct >= 100.0:
        return total_steps
    scaled = pct * 1e6
    pct_micro = max(1, int(scaled + 0.5) if scaled >= 0.0 else int(scaled - 0.5))
    ceil_steps = (pct_micro * total_steps + 99_999_999) // 100_000_000
    return min(total_steps, ceil_steps)


def _write_mini_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> Path:
    header: dict[str, Any] = {}
    for name, (dtype, shape) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [0, 0]}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return path


def _make_flux2_ckpt(path: Path) -> Path:
    return _write_mini_safetensors(
        path,
        {
            "img_in.weight": ("BF16", [3072, 128]),
            "txt_in.weight": ("BF16", [3072, 7680]),
            "time_in.in_layer.weight": ("BF16", [3072, 256]),
            "double_stream_modulation_img.lin.weight": ("BF16", [18432, 3072]),
            "double_stream_modulation_txt.lin.weight": ("BF16", [18432, 3072]),
            "single_stream_modulation.lin.weight": ("BF16", [9216, 3072]),
            "double_blocks.0.img_attn.qkv.weight": ("I8", [9216, 3072]),
            "single_blocks.0.linear1.weight": ("I8", [27648, 3072]),
        },
    )


def _make_moss_ckpt(path: Path, *, in_channels: int = 128) -> Path:
    return _write_mini_safetensors(
        path,
        {
            "video_embedder.weight": ("BF16", [4096, in_channels]),
            "final_linear_video.weight": ("BF16", [128, 4096]),
        },
    )


def _make_wan_ckpt(path: Path) -> Path:
    return _write_mini_safetensors(
        path,
        {
            "patch_embedding.weight": ("BF16", [5120, 16, 1, 2, 2]),
            "head.modulation": ("BF16", [1, 2, 5120]),
            "head.head.weight": ("BF16", [64, 5120]),
            "blocks.0.self_attn.q.weight": ("BF16", [5120, 5120]),
            "blocks.0.ffn.0.weight": ("BF16", [13824, 5120]),
        },
    )


def _all_13_dit_loaders() -> list[tuple[str, Callable[..., Any], type[Any]]]:
    return [
        ("minimax_h3", h3_pipe.load_minimax_h3_pipeline, QuantFuncMiniMaxH3Transformer3DModel),
        ("ltx25", ltx25_pipe.load_ltx25_pipeline, QuantFuncLTX25Transformer3DModel),
        ("wan", wan_pipe.load_wan_pipeline, QuantFuncWanTransformer3DModel),
        ("moss_image", moss_pipe.load_moss_image_pipeline, QuantFuncMOSSImageTransformer2DModel),
        ("minimax_h3_image", h3_img_pipe.load_minimax_h3_image_pipeline, QuantFuncMiniMaxH3ImageTransformer2DModel),
        ("qwen_image", qimg_pipe.load_qwen_image_pipeline, QuantFuncQwenImageTransformer2DModel),
        ("qwenimage21", qi21_pipe.load_qwenimage21_pipeline, QuantFuncQwenImage21Transformer2DModel),
        ("krea2", krea2_pipe.load_krea2_pipeline, QuantFuncKrea2Transformer2DModel),
        ("flux2", flux2_pipe.load_flux2_pipeline, QuantFuncFlux2Transformer2DModel),
        ("flux3", flux3_pipe.load_flux3_pipeline, QuantFuncFlux3Transformer2DModel),
        ("zimage", zimg_pipe.load_zimage_pipeline, QuantFuncZImageTransformer2DModel),
        ("fibo2", fibo2_pipe.load_fibo2_pipeline, QuantFuncFibo2Transformer),
        ("ideogram46", ideo_pipe.load_ideogram46_pipeline, QuantFuncIdeogram46Transformer2DModel),
    ]


class _SpyRefine3Transformer:
    """Stub supporting 3-field refine state snapshot and set_refine_options."""

    _is_quantfunc_transformer = True

    def __init__(
        self,
        *,
        steps: int | None = None,
        pct: float | None = 20.0,
        anchor: str | None = "last",
    ) -> None:
        self._refine_steps = steps
        self._refine_step_pct = pct
        self._refine_step_anchor = anchor
        self.calls: list[dict[str, Any]] = []

    def _snapshot_refine_state(self) -> tuple[int | None, float | None, str | None]:
        return (self._refine_steps, self._refine_step_pct, self._refine_step_anchor)

    def _snapshot_refine_options(self) -> tuple[float | None, str | None]:
        return (self._refine_step_pct, self._refine_step_anchor)

    def set_refine_options(
        self,
        *,
        refine_steps: int | None = None,
        refine_step_pct: float | None = None,
        refine_step_anchor: str | None = None,
    ) -> None:
        validated = validate_refine_options(
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )
        self._refine_steps = validated.get("refine_steps")
        self._refine_step_pct = validated.get("refine_step_pct")
        self._refine_step_anchor = validated.get("refine_step_anchor")
        self.calls.append(
            {
                "refine_steps": self._refine_steps,
                "refine_step_pct": self._refine_step_pct,
                "refine_step_anchor": self._refine_step_anchor,
            }
        )


def test_refine_steps_to_pct_exact_inversion_matrix_and_mutation() -> None:
    """Full inversion matrix N=1..50, k=0..N+2 (f64 + f32), large N<=1e6, invalid inputs, exports, and mutation."""
    assert MAX_REFINE_STEPS == 64
    assert quantfunc.MAX_REFINE_STEPS == MAX_REFINE_STEPS
    assert quantfunc.refine_steps_to_pct is refine_steps_to_pct
    assert qf_core.refine_steps_to_pct is refine_steps_to_pct

    # Full dense matrix N in 1..50, k in 0..N+2
    for total_steps in range(1, 51):
        for k in range(0, total_steps + 3):
            pct = refine_steps_to_pct(k, total_steps)
            assert 0.0 <= pct <= 100.0
            expected = min(k, total_steps)
            assert _engine_step_count_from_pct(pct, total_steps) == expected, (k, total_steps, pct)
            pct_f32 = struct.unpack("<f", struct.pack("<f", pct))[0]
            assert _engine_step_count_from_pct(pct_f32, total_steps) == expected, (k, total_steps, pct_f32)

    # Large N boundary matrix up to 1_000_000
    for total_steps in (100, 1_000, 10_000, 100_000, 1_000_000):
        for k in (0, 1, 2, 7, 32, 64, total_steps // 2, total_steps - 1, total_steps, total_steps + 1):
            pct = refine_steps_to_pct(k, total_steps)
            expected = min(k, total_steps)
            assert _engine_step_count_from_pct(pct, total_steps) == expected
            pct_f32 = struct.unpack("<f", struct.pack("<f", pct))[0]
            assert _engine_step_count_from_pct(pct_f32, total_steps) == expected

    # Boundary non-positive cases
    assert refine_steps_to_pct(0, 4) == 0.0
    assert refine_steps_to_pct(-3, 4) == 0.0
    assert refine_steps_to_pct(2, 0) == 0.0
    assert refine_steps_to_pct(2, -5) == 0.0
    assert refine_steps_to_pct(4, 4) == 100.0
    assert refine_steps_to_pct(10, 4) == 100.0
    assert refine_steps_to_pct(1, 4) == pytest.approx(12.5)
    assert refine_steps_to_pct(2, 4) == pytest.approx(37.5)

    # Reject non-int / bool inputs fail-closed
    for bad in (True, False, 1.0, 1.5, "1", None):
        with pytest.raises(ValueError, match="refine_steps"):
            refine_steps_to_pct(bad, 4)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="total_steps"):
            refine_steps_to_pct(1, bad)  # type: ignore[arg-type]

    # Mutation arm: replacing midpoint (k - 0.5) with endpoint (k) or (k - 1.0) breaks inversion -> RED!
    def _mut_upper(k: int, n: int) -> float:
        return 0.0 if (k <= 0 or n <= 0) else (100.0 if k >= n else float(k) * 100.0 / float(n))

    def _mut_lower(k: int, n: int) -> float:
        return 0.0 if (k <= 0 or n <= 0) else (100.0 if k >= n else (float(k) - 1.0) * 100.0 / float(n))

    # For (k=2, N=3), upper endpoint 66.66666667 rounds pct_micro to 66_666_667 -> ceil gives 3 != 2!
    assert _engine_step_count_from_pct(_mut_upper(2, 3), 3) != 2
    # For (k=1, N=4), lower endpoint gives 0.0 -> 0 != 1!
    assert _engine_step_count_from_pct(_mut_lower(1, 4), 4) != 1


def test_validate_refine_options_steps_and_conflict_matrix() -> None:
    """Validate refine_steps bounds, strict type checks, mutual exclusion with refine_step_pct, and wire allowlist."""
    assert validate_refine_options(refine_steps=0) == {"refine_steps": 0}
    assert validate_refine_options(refine_steps=1, refine_step_anchor="first") == {
        "refine_steps": 1,
        "refine_step_anchor": "first",
    }
    assert validate_refine_options(refine_steps=MAX_REFINE_STEPS, refine_step_anchor="last") == {
        "refine_steps": MAX_REFINE_STEPS,
        "refine_step_anchor": "last",
    }
    assert validate_refine_options() == {}

    # Conflict: passing both non-None refine_steps and refine_step_pct MUST fail closed
    for steps_val, pct_val in ((0, 0.0), (1, 5.0), (4, 100.0), (0, 25.0)):
        with pytest.raises(ValueError, match="refine_steps.*refine_step_pct"):
            validate_refine_options(refine_steps=steps_val, refine_step_pct=pct_val)

    # Invalid types and out-of-range values MUST fail closed
    for bad_steps in (True, False, 1.0, 1.5, -1, MAX_REFINE_STEPS + 1, 100, "2", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="refine_steps"):
            validate_refine_options(refine_steps=bad_steps)

    # refine_algo remains strictly forbidden
    with pytest.raises(TypeError, match="refine_algo"):
        validate_refine_options(refine_steps=1, refine_algo="int8convrot")  # type: ignore[call-arg]

    # Native wire options_json gates raw integer "refine_steps" on >= 0.0.30 (48-key frozen ABI)
    with pytest.raises(UnsupportedError, match=r"0\.0\.30"):
        qf_handle.validate_session_options({"refine_steps": 1}, engine_version=(0, 0, 29))
    assert qf_handle.validate_session_options({"refine_steps": 1}, engine_version=(0, 0, 30)) is not None


def test_refine_steps_session_begin_options_json_flux2_and_moss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real session_begin options_json conversion across Tier-3, Tier-1, MOSS/non-MOSS, v0.0.28 gate, and setters."""
    flux_ckpt = _make_flux2_ckpt(tmp_path / "flux2_ref.safetensors")
    moss_ckpt = _make_moss_ckpt(tmp_path / "moss_ref.safetensors")
    lib29 = FakeQFLib(engine_version=(0, 0, 29))

    m_flux = QuantFuncFlux2Transformer2DModel.from_pretrained(
        flux_ckpt, lib=lib29, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16, refine_steps=1
    )
    m_moss = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        moss_ckpt, lib=lib29, api_key=_DUMMY_KEY, torch_dtype=torch.float32, refine_steps=1
    )
    try:
        assert m_flux.refine_steps == 1
        assert m_flux.refine_step_pct is None
        assert m_moss.refine_steps == 1
        assert m_moss.refine_step_pct is None

        # 1. Tier-3 SamplingSession emits exact converted refine_step_pct for every (N, k)
        for total_steps in (4, 8, 20):
            for k in (1, 2, 4, 10):
                m_flux.set_refine_options(refine_steps=k)
                with m_flux.sampling_session(width=64, height=64, num_steps=total_steps, max_context_dims=(1, 16, 7680)):
                    pass
                sess = lib29.sessions[-1]
                opts = sess["options"]
                assert "refine_steps" not in opts
                assert sess["num_steps"] == total_steps
                assert opts["refine_step_pct"] == pytest.approx(refine_steps_to_pct(k, total_steps))
                assert "refine_algo" not in opts
                assert opts["refine_step_anchor"] == "auto"
                assert _engine_step_count_from_pct(opts["refine_step_pct"], sess["num_steps"]) == min(k, total_steps)

                m_moss.set_refine_options(refine_steps=k)
                with m_moss.sampling_session(width=64, height=64, num_steps=total_steps, max_context_dims=(1, 16, 4096)):
                    pass
                sess_m = lib29.sessions[-1]
                opts_m = sess_m["options"]
                assert "refine_steps" not in opts_m
                assert sess_m["num_steps"] == total_steps
                assert opts_m["refine_step_pct"] == pytest.approx(refine_steps_to_pct(k, total_steps))
                assert "refine_algo" not in opts_m
                assert opts_m["refine_step_anchor"] == "first"
                assert _engine_step_count_from_pct(opts_m["refine_step_pct"], sess_m["num_steps"]) == min(
                    k, total_steps
                )

        # 2. refine_steps=0 matches refine_step_pct=0.0 semantics (MOSS + non-MOSS + env override)
        monkeypatch.delenv("QF_REFINE_STEP_PCT", raising=False)
        m_flux.set_refine_options(refine_steps=0)
        with m_flux.sampling_session(width=64, height=64, num_steps=4, max_context_dims=(1, 16, 7680)):
            pass
        opts_f0 = lib29.sessions[-1]["options"]
        assert "refine_step_pct" not in opts_f0
        assert "refine_algo" not in opts_f0
        assert "refine_step_anchor" not in opts_f0

        monkeypatch.setenv("QF_REFINE_STEP_PCT", "25")
        with m_flux.sampling_session(width=64, height=64, num_steps=4, max_context_dims=(1, 16, 7680)):
            pass
        opts_f0_env = lib29.sessions[-1]["options"]
        assert opts_f0_env["refine_step_pct"] == pytest.approx(0.0)
        assert "refine_algo" not in opts_f0_env

        monkeypatch.delenv("QF_REFINE_STEP_PCT", raising=False)
        m_moss.set_refine_options(refine_steps=0)
        with m_moss.sampling_session(width=64, height=64, num_steps=4, max_context_dims=(1, 16, 4096)):
            pass
        opts_m0 = lib29.sessions[-1]["options"]
        assert opts_m0["refine_step_pct"] == pytest.approx(0.0)
        assert "refine_algo" not in opts_m0

        # 3. Tier-1 StagedSchedule + real forward() dynamically adapts across step counts
        x_lat = torch.randn((1, 128, 4, 4), dtype=torch.bfloat16)
        ctx = torch.randn((1, 8, 7680), dtype=torch.bfloat16)
        m_flux.set_refine_options(refine_steps=1, refine_step_anchor="last")
        m_flux.set_staged_schedule(StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25, 0.0), num_steps=4))
        m_flux(x_lat, encoder_hidden_states=ctx, timestep=1.0)
        sess_4 = lib29.sessions[-1]
        assert sess_4["num_steps"] == 4
        assert sess_4["options"]["refine_step_pct"] == pytest.approx(12.5)
        assert "refine_algo" not in sess_4["options"]
        assert sess_4["options"]["refine_step_anchor"] == "last"
        assert _engine_step_count_from_pct(sess_4["options"]["refine_step_pct"], 4) == 1

        # Changing staged schedule to 10 steps and refine_steps=2 rotates session with exact 15.0%
        m_flux.set_refine_options(refine_steps=2, refine_step_anchor="first")
        sig10 = tuple(1.0 - i / 10.0 for i in range(11))
        m_flux.set_staged_schedule(StagedSchedule(sigmas=sig10, num_steps=10))
        m_flux(x_lat, encoder_hidden_states=ctx, timestep=1.0)
        sess_10 = lib29.sessions[-1]
        assert sess_10["num_steps"] == 10
        assert sess_10["options"]["refine_step_pct"] == pytest.approx(15.0)
        assert sess_10["options"]["refine_step_anchor"] == "first"
        assert _engine_step_count_from_pct(sess_10["options"]["refine_step_pct"], 10) == 2

        # Decreasing back to 4 steps with refine_steps=4 rotates session cleanly to 100.0%
        m_flux.set_refine_options(refine_steps=4)
        m_flux.set_staged_schedule(StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25, 0.0), num_steps=4))
        m_flux(x_lat, encoder_hidden_states=ctx, timestep=1.0)
        sess_4_all = lib29.sessions[-1]
        assert sess_4_all["num_steps"] == 4
        assert sess_4_all["options"]["refine_step_pct"] == pytest.approx(100.0)
        assert _engine_step_count_from_pct(sess_4_all["options"]["refine_step_pct"], 4) == 4

        # Lazy Tier-3 SamplingSession(sigmas=..., num_steps=None) on MOSS resolves exact step count (4)
        m_moss.reset_request_state()
        m_moss.set_refine_options(refine_steps=1, refine_step_anchor="first")
        xm = torch.randn((1, 128, 4, 4), dtype=torch.float32)
        cm = torch.randn((1, 8, 4096), dtype=torch.float32)
        with SamplingSession(
            handle=m_moss._handle,
            tracker=m_moss._session_tracker,
            sigmas=(1.0, 0.75, 0.5, 0.25, 0.0),
        ):
            m_moss(xm, encoder_hidden_states=cm, timestep=1.0)
        sess_lazy = lib29.sessions[-1]
        assert sess_lazy["num_steps"] == 4
        assert sess_lazy["options"]["refine_step_pct"] == pytest.approx(12.5)
        assert _engine_step_count_from_pct(sess_lazy["options"]["refine_step_pct"], 4) == 1

        # Mutation arm: if _resolve_refine_total_steps ignores staged schedule (returns 256), 4-step check turns RED!
        m_flux.set_refine_options(refine_steps=1)
        m_flux.set_staged_schedule(StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25, 0.0), num_steps=4))
        with monkeypatch.context() as mp:
            mp.setattr(m_flux, "_resolve_refine_total_steps", lambda **_kw: 256)
            mut_opts = m_flux._build_base_session_options()
            with pytest.raises(AssertionError):
                assert mut_opts["refine_step_pct"] == pytest.approx(12.5)

        # 4. Property setters: seamless switching between refine_steps and refine_step_pct without clobbering anchor
        m_flux.set_refine_options(refine_step_pct=20.0, refine_step_anchor="last")
        m_flux.refine_steps = 2
        assert m_flux._snapshot_refine_state() == (2, None, "last")
        m_flux.refine_step_anchor = "first"
        assert m_flux._snapshot_refine_state() == (2, None, "first")
        m_flux.refine_step_pct = 15.0
        assert m_flux._snapshot_refine_state() == (None, 15.0, "first")
        # Invalid setter value leaves prior state intact
        for bad_val in (True, -1, 65, 1.5):
            with pytest.raises(ValueError, match="refine_steps"):
                m_flux.refine_steps = bad_val  # type: ignore[assignment]
            assert m_flux._snapshot_refine_state() == (None, 15.0, "first")
    finally:
        m_flux.close()
        m_moss.close()

    # 5. Version gate on Engine 0.0.27
    lib27 = FakeQFLib(engine_version=(0, 0, 27))
    m_old = QuantFuncFlux2Transformer2DModel.from_pretrained(
        flux_ckpt, lib=lib27, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16, refine_steps=0
    )
    try:
        monkeypatch.setenv("QF_REFINE_STEP_PCT", "25")
        opts_old_0 = m_old._build_base_session_options(total_steps=4)
        assert not (set(opts_old_0) & {"refine_step_pct", "refine_algo", "refine_step_anchor"})

        m_old.set_refine_options(refine_steps=1)
        with pytest.raises(UnsupportedError, match=r"0\.0\.28.*quantfunc update"):
            m_old._build_base_session_options(total_steps=4)
    finally:
        m_old.close()


def test_refine_steps_all_13_pipelines_and_presupplied_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 13 DiT loaders accept, forward, merge, and validate refine_steps (incl. conflict and legacy stub rejection)."""
    assert pipe_common.COMMON_REFINE_KWARGS == frozenset(
        {"refine_steps", "refine_step_pct", "refine_step_anchor"}
    )

    class _FakePipe:
        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            return SimpleNamespace(
                model_id=model_id,
                transformer=kw.get("transformer"),
                transformer_2=kw.get("transformer_2"),
            )

    class _Legacy2ArgSpy:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self._refine_step_pct: float | None = 10.0
            self._refine_step_anchor: str | None = "last"

        def _snapshot_refine_options(self) -> tuple[float | None, str | None]:
            return (self._refine_step_pct, self._refine_step_anchor)

        def set_refine_options(
            self,
            *,
            refine_step_pct: float | None = None,
            refine_step_anchor: str | None = None,
        ) -> None:
            self._refine_step_pct = refine_step_pct
            self._refine_step_anchor = refine_step_anchor

    dummy_path = str(tmp_path / "dummy_steps.safetensors")
    bad_cases: tuple[dict[str, Any], ...] = (
        {"refine_steps": True},
        {"refine_steps": False},
        {"refine_steps": 1.5},
        {"refine_steps": -1},
        {"refine_steps": 65},
        {"refine_steps": 1, "refine_step_pct": 5.0},
        {"refine_steps": 0, "refine_step_pct": 0.0},
    )

    for arch, loader_fn, model_cls in _all_13_dit_loaders():
        sig = inspect.signature(loader_fn)
        assert "refine_steps" in sig.parameters, f"{arch} loader missing refine_steps"

        # New transformer forwarding
        captured: list[dict[str, Any]] = []

        def _cap_fp(
            cls: Any,
            path: Any,
            *,
            _sink: list[dict[str, Any]] = captured,
            **kw: Any,
        ) -> Any:
            _sink.append({"path": str(path), **kw})
            return _SpyRefine3Transformer(
                steps=kw.get("refine_steps"),
                pct=kw.get("refine_step_pct"),
                anchor=kw.get("refine_step_anchor"),
            )

        with monkeypatch.context() as mp:
            mp.setattr(model_cls, "from_pretrained", classmethod(_cap_fp))
            call_kw: dict[str, Any] = {}
            if arch == "wan":
                call_kw["transformer_2_path"] = dummy_path
            if arch != "minimax_h3_image":
                call_kw["pipeline_cls"] = _FakePipe
            pipe = loader_fn(
                dummy_path,
                refine_steps=2,
                refine_step_anchor="last",
                attach_hooks=False,
                scheduler=None,
                **call_kw,
            )
            assert pipe.transformer is not None
            expected_calls = 2 if arch == "wan" else 1
            assert len(captured) == expected_calls, arch
            for rec in captured:
                assert rec["refine_steps"] == 2, arch
                assert rec["refine_step_pct"] is None, arch
                assert rec["refine_step_anchor"] == "last", arch

        # Pre-supplied transformer: switching pct -> steps preserves anchor
        pre_xfm = _SpyRefine3Transformer(steps=None, pct=20.0, anchor="last")
        pre_kw: dict[str, Any] = {"transformer": pre_xfm}
        if arch != "minimax_h3_image":
            pre_kw["pipeline_cls"] = _FakePipe
        pre_xfm2: _SpyRefine3Transformer | None = None
        if arch == "wan":
            pre_xfm2 = _SpyRefine3Transformer(steps=None, pct=25.0, anchor="first")
            pre_kw["transformer_2"] = pre_xfm2
        loader_fn(dummy_path, refine_steps=3, attach_hooks=False, scheduler=None, **pre_kw)
        assert pre_xfm._snapshot_refine_state() == (3, None, "last"), arch
        if pre_xfm2 is not None:
            assert pre_xfm2._snapshot_refine_state() == (3, None, "first")

        # Legacy 2-arg stub lacking refine_steps fails closed with TypeError when refine_steps is set
        legacy_kw: dict[str, Any] = {"transformer": _Legacy2ArgSpy()}
        if arch != "minimax_h3_image":
            legacy_kw["pipeline_cls"] = _FakePipe
        with pytest.raises(TypeError, match="refine_steps"):
            loader_fn(dummy_path, refine_steps=1, attach_hooks=False, scheduler=None, **legacy_kw)

        # Upfront fail-closed rejection on bad/conflicting kwargs before loading weights
        for bad_kw in bad_cases:
            with pytest.raises(ValueError):
                model_cls.from_pretrained(dummy_path, **bad_kw)

        with monkeypatch.context() as mp:
            mp.setattr(
                model_cls,
                "from_pretrained",
                classmethod(
                    lambda *_a, _arch=arch, **_kw: (_ for _ in ()).throw(
                        AssertionError(f"{_arch} must fail before load")
                    )
                ),
            )
            for bad_kw in bad_cases:
                with pytest.raises(ValueError):
                    loader_fn(dummy_path, **bad_kw)


def test_moss_pipeline_call_refine_steps_end_to_end_and_restore(tmp_path: Path) -> None:
    """QuantFuncMOSSImagePipeline.__call__(..., refine_steps=...) converts with exact num_steps & restores atomically."""
    moss_ckpt = _make_moss_ckpt(tmp_path / "moss_steps_e2e.safetensors", in_channels=128)
    for attach_hooks in (False, True):
        lib29 = FakeQFLib(engine_version=(0, 0, 29))
        pipe = moss_pipe.load_moss_image_pipeline(
            moss_ckpt,
            lib=lib29,
            torch_dtype=torch.float32,
            attach_hooks=attach_hooks,
        )
        try:
            pos = torch.randn((1, 8, 4096), dtype=torch.float32)

            # 1. Per-call refine_steps=1 on 4 steps -> num_steps=4, refine_step_pct=12.5
            pipe(
                prompt_embeds=pos,
                width=64,
                height=64,
                num_inference_steps=4,
                guidance_scale=1.0,
                output_type="latent",
                refine_steps=1,
            )
            sess1 = lib29.sessions[-1]
            assert sess1["num_steps"] == 4
            assert sess1["options"]["refine_step_pct"] == pytest.approx(12.5)
            assert "refine_algo" not in sess1["options"]
            assert sess1["options"]["refine_step_anchor"] == "first"
            assert "refine_steps" not in sess1["options"]
            assert pipe.transformer._snapshot_refine_state() == (None, None, None)

            # 2. Pre-configure refine_steps=2, anchor='last'; override per-call with refine_steps=0 & restore on error
            pipe.transformer.set_refine_options(refine_steps=2, refine_step_anchor="last")
            pipe(
                prompt_embeds=pos,
                width=64,
                height=64,
                num_inference_steps=4,
                guidance_scale=1.0,
                output_type="latent",
                refine_steps=0,
            )
            sess0 = lib29.sessions[-1]
            assert sess0["num_steps"] == 4
            assert sess0["options"]["refine_step_pct"] == pytest.approx(0.0)
            assert "refine_algo" not in sess0["options"]
            assert pipe.transformer._snapshot_refine_state() == (2, None, "last")

            # 3. Override with legacy refine_step_pct=25.0 when transformer has refine_steps=2 -> clean switch + restore
            pipe(
                prompt_embeds=pos,
                width=64,
                height=64,
                num_inference_steps=4,
                guidance_scale=1.0,
                output_type="latent",
                refine_step_pct=25.0,
            )
            sess_pct = lib29.sessions[-1]
            assert sess_pct["options"]["refine_step_pct"] == pytest.approx(25.0)
            assert sess_pct["options"]["refine_step_anchor"] == "last"
            assert pipe.transformer._snapshot_refine_state() == (2, None, "last")

            # 4. Exception during call still restores exact 3-tuple state
            def _boom(_pipe: Any, _idx: int, _t: Any, _cb: Any) -> None:
                raise RuntimeError("boom during refine_steps")

            with pytest.raises(RuntimeError, match="boom during refine_steps"):
                pipe(
                    prompt_embeds=pos,
                    width=64,
                    height=64,
                    num_inference_steps=4,
                    guidance_scale=1.0,
                    output_type="latent",
                    refine_steps=3,
                    refine_step_anchor="first",
                    callback_on_step_end=_boom,
                )
            assert pipe.transformer._snapshot_refine_state() == (2, None, "last")

            # 5. Conflict / invalid values rejected upfront
            with pytest.raises(ValueError, match="refine_steps.*refine_step_pct"):
                pipe(prompt_embeds=pos, width=64, height=64, refine_steps=1, refine_step_pct=5.0)
            for bad in (True, 1.5, -1, 65):
                with pytest.raises(ValueError, match="refine_steps"):
                    pipe(prompt_embeds=pos, width=64, height=64, refine_steps=bad)  # type: ignore[arg-type]
        finally:
            pipe.transformer.close()


def test_wan_dual_expert_router_refine_steps_atomic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wan22DualExpertRouter supports refine_steps, preserves siblings, switches modes cleanly, and rolls back atomically."""
    lib29 = FakeQFLib(engine_version=(0, 0, 29))
    p_hi = _make_wan_ckpt(tmp_path / "wan_steps_hi.safetensors")
    p_lo = _make_wan_ckpt(tmp_path / "wan_steps_lo.safetensors")
    hi = QuantFuncWanTransformer3DModel.from_pretrained(p_hi, lib=lib29, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16)
    lo = QuantFuncWanTransformer3DModel.from_pretrained(p_lo, lib=lib29, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16)
    router = Wan22DualExpertRouter(hi, lo, boundary_ratio=0.875)
    try:
        router.set_refine_options(refine_steps=2, refine_step_anchor="last")
        assert hi._snapshot_refine_state() == (2, None, "last")
        assert lo._snapshot_refine_state() == (2, None, "last")
        assert (router.refine_steps, router.refine_step_pct, router.refine_step_anchor) == (2, None, "last")

        # Single-property setter switches steps -> pct -> steps while keeping anchor
        router.refine_step_pct = 15.0
        assert hi._snapshot_refine_state() == (None, 15.0, "last")
        assert lo._snapshot_refine_state() == (None, 15.0, "last")

        router.refine_steps = 3
        assert hi._snapshot_refine_state() == (3, None, "last")
        assert lo._snapshot_refine_state() == (3, None, "last")

        router.refine_step_anchor = "first"
        assert hi._snapshot_refine_state() == (3, None, "first")
        assert lo._snapshot_refine_state() == (3, None, "first")

        # Conflict fails closed without mutating experts
        with pytest.raises(ValueError, match="refine_steps.*refine_step_pct"):
            router.set_refine_options(refine_steps=1, refine_step_pct=10.0)
        assert hi._snapshot_refine_state() == (3, None, "first")
        assert lo._snapshot_refine_state() == (3, None, "first")

        # Atomic 3-field rollback if low expert fails
        with monkeypatch.context() as mp:
            mp.setattr(
                lo,
                "set_refine_options",
                lambda **_kw: (_ for _ in ()).throw(RuntimeError("low expert failure")),
            )
            with pytest.raises(RuntimeError, match="low expert failure"):
                router.set_refine_options(refine_steps=5, refine_step_anchor="last")
        assert hi._snapshot_refine_state() == (3, None, "first")
        assert lo._snapshot_refine_state() == (3, None, "first")
    finally:
        router.close()


def test_cli_refine_steps_parse_forward_and_reject(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI render & serve parse --refine-steps, forward cleanly, and fail closed on conflicts or out-of-range values."""
    parser = cli.build_parser()
    for subcmd in ("render", "serve"):
        ns = parser.parse_args(
            [
                subcmd,
                "--model",
                "moss_image",
                "--model-id",
                "dummy/model",
                "--refine-steps",
                "2",
                "--refine-step-anchor",
                "first",
            ]
        )
        assert ns.refine_steps == 2
        assert ns.refine_step_pct is None
        assert ns.refine_step_anchor == "first"

    # Forward through _load_cli_pipeline
    moss_calls: list[dict[str, Any]] = []
    spy_xfm = _SpyRefine3Transformer(steps=None, pct=None, anchor=None)
    monkeypatch.setattr(
        moss_pipe,
        "load_moss_image_pipeline",
        lambda path, **kw: moss_calls.append({"path": path, **kw}) or SimpleNamespace(transformer=spy_xfm),
    )
    cli._load_cli_pipeline(
        "moss_image",
        model_id="org/moss",
        transformer_path="/tmp/moss.safetensors",
        connectors_path=None,
        attention_backend="auto",
        offload="auto",
        dtype_name="bfloat16",
        sampler="res_multistep",
        sol_profile=None,
        refine_steps=2,
        refine_step_anchor="first",
    )
    assert moss_calls[-1]["refine_steps"] == 2
    assert "refine_step_pct" not in moss_calls[-1]
    assert moss_calls[-1]["refine_step_anchor"] == "first"
    assert spy_xfm._snapshot_refine_state() == (2, None, "first")

    # Conflict and out-of-range CLI guards fail closed (rc=1)
    assert (
        cli.main(
            [
                "render",
                "--model",
                "krea2",
                "--model-id",
                "m",
                "--prompt",
                "hi",
                "--refine-steps",
                "2",
                "--refine-step-pct",
                "10.0",
            ]
        )
        == 1
    )
    assert cli.main(["render", "--model", "krea2", "--model-id", "m", "--prompt", "hi", "--refine-steps", "-1"]) == 1
    assert cli.main(["render", "--model", "krea2", "--model-id", "m", "--prompt", "hi", "--refine-steps", "65"]) == 1
    capsys.readouterr()


def test_runtime_overrides_refine_fields_validation_and_rollback(tmp_path: Path) -> None:
    """RuntimeOverrides & apply/restore_runtime_overrides validate refine fields, rollback atomically, and ignore minimal stubs."""
    from quantfunc.accelerate.serving import (
        apply_runtime_overrides,
        request_scope,
        restore_runtime_overrides,
    )
    from quantfunc.core.overrides import UNSET, RuntimeOverrides

    # 1. Pure-L1 RuntimeOverrides parsing, normalization, UNSET vs None, and roundtrip
    empty = RuntimeOverrides()
    assert empty.refine_steps is UNSET
    assert empty.refine_step_anchor is UNSET
    assert empty.is_empty() is True

    ov = RuntimeOverrides.from_dict({"refine_steps": 3, "refine_step_anchor": "first"})
    assert ov.refine_steps == 3
    assert ov.refine_step_anchor == "first"
    assert ov.is_empty() is False
    assert ov.to_dict() == {"refine_steps": 3, "refine_step_anchor": "first"}
    assert RuntimeOverrides.from_dict(ov.to_dict()) == ov

    ov_zero = RuntimeOverrides.from_dict({"refine_steps": 0})
    assert ov_zero.refine_steps == 0
    assert ov_zero.refine_step_anchor is UNSET
    assert ov_zero.is_empty() is False
    assert ov_zero.to_dict() == {"refine_steps": 0}

    ov_clear = RuntimeOverrides.from_dict({"refine_steps": None, "refine_step_anchor": None})
    assert ov_clear.refine_steps is None
    assert ov_clear.refine_step_anchor is None
    assert ov_clear.is_empty() is False
    assert ov_clear.to_dict() == {"refine_steps": None, "refine_step_anchor": None}
    assert RuntimeOverrides.from_dict(ov_clear.to_dict()) == ov_clear

    for bad_payload in (
        {"refine_steps": True},
        {"refine_steps": False},
        {"refine_steps": -1},
        {"refine_steps": 65},
        {"refine_steps": 1.5},
        {"refine_steps": "3"},
        {"refine_step_anchor": ""},
        {"refine_step_anchor": " FIRST "},
        {"refine_step_anchor": "middle"},
        {"refine_step_anchor": 123},
    ):
        with pytest.raises(ValueError):
            RuntimeOverrides.from_dict(bad_payload)

    # 2. Lossless 3-field apply + restore on real QuantFuncBaseTransformer (switching pct <-> steps)
    flux_ckpt = _make_flux2_ckpt(tmp_path / "flux_override_refine.safetensors")
    lib29 = FakeQFLib(engine_version=(0, 0, 29))
    xfm = QuantFuncFlux2Transformer2DModel.from_pretrained(
        flux_ckpt, lib=lib29, torch_dtype=torch.float32
    )
    try:
        xfm.set_refine_options(refine_step_pct=25.0, refine_step_anchor="last")
        pipe = SimpleNamespace(transformer=xfm)

        saved = apply_runtime_overrides(
            pipe,
            {"refine_steps": 4, "refine_step_anchor": "first"},
            allow_extra_attrs=True,
        )
        assert xfm._snapshot_refine_state() == (4, None, "first")
        restore_runtime_overrides(saved)
        assert xfm._snapshot_refine_state() == (None, 25.0, "last")

        # Stage-2 style refine_steps=0 clears pct while active and restores exact (None, 25.0, "last")
        saved0 = apply_runtime_overrides(pipe, {"refine_steps": 0}, allow_extra_attrs=True)
        assert xfm._snapshot_refine_state() == (0, None, "last")
        restore_runtime_overrides(saved0)
        assert xfm._snapshot_refine_state() == (None, 25.0, "last")

        # Explicit refine_steps=None clears refine_steps without breaking sibling restore
        xfm.set_refine_options(refine_steps=2, refine_step_anchor="first")
        saved_none = apply_runtime_overrides(pipe, {"refine_steps": None})
        assert xfm._snapshot_refine_state() == (None, None, "first")
        restore_runtime_overrides(saved_none)
        assert xfm._snapshot_refine_state() == (2, None, "first")

        # Anchor-only override preserves refine_steps
        saved_anc = apply_runtime_overrides(pipe, {"refine_step_anchor": "last"})
        assert xfm._snapshot_refine_state() == (2, None, "last")
        restore_runtime_overrides(saved_anc)
        assert xfm._snapshot_refine_state() == (2, None, "first")

        # Mid-apply failure rollback: later LoRA security rejection rolls back refine state atomically
        xfm.set_refine_options(refine_step_pct=25.0, refine_step_anchor="last")
        with pytest.raises(PermissionError):
            apply_runtime_overrides(
                pipe,
                {
                    "refine_steps": 5,
                    "refine_step_anchor": "first",
                    "loras": [str(tmp_path / "unregistered.safetensors")],
                },
                lora_registry={},
                strict_lora_registry=True,
            )
        assert xfm._snapshot_refine_state() == (None, 25.0, "last")

        # request_scope mid-body exception restores exact 3-tuple state
        with pytest.raises(RuntimeError, match="mid-request failure"):
            with request_scope(pipe, {"refine_steps": 3, "refine_step_anchor": "first"}):
                assert xfm._snapshot_refine_state() == (3, None, "first")
                raise RuntimeError("mid-request failure")
        assert xfm._snapshot_refine_state() == (None, 25.0, "last")
    finally:
        xfm.close()

    # 3. Lightweight test stubs without set_refine_options (including __slots__) stay smooth & crash-free
    class _SlottedStub:
        __slots__ = ("_is_quantfunc_transformer", "quality_enhance")

        def __init__(self) -> None:
            self._is_quantfunc_transformer = True
            self.quality_enhance = False

    slotted_pipe = SimpleNamespace(transformer=_SlottedStub())
    saved_stub = apply_runtime_overrides(
        slotted_pipe,
        {"quality_enhance": True, "refine_steps": 3, "refine_step_anchor": "first"},
        allow_extra_attrs=True,
    )
    assert slotted_pipe.transformer.quality_enhance is True
    restore_runtime_overrides(saved_stub)
    assert slotted_pipe.transformer.quality_enhance is False

    # Legacy 2-arg set_refine_options stub also stays smooth without TypeError
    class _Legacy2ArgStub:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._refine_step_pct: float | None = None
            self._refine_step_anchor: str | None = None

        def set_refine_options(
            self, *, refine_step_pct: float | None = None, refine_step_anchor: str | None = None
        ) -> None:
            self._refine_step_pct = refine_step_pct
            self._refine_step_anchor = refine_step_anchor
            self.calls.append({"refine_step_pct": refine_step_pct, "refine_step_anchor": refine_step_anchor})

    legacy_pipe = SimpleNamespace(transformer=_Legacy2ArgStub())
    saved_legacy = apply_runtime_overrides(
        legacy_pipe,
        {"refine_steps": 3, "refine_step_anchor": "first"},
        allow_extra_attrs=True,
    )
    assert legacy_pipe.transformer.calls[-1] == {"refine_step_pct": None, "refine_step_anchor": "first"}
    restore_runtime_overrides(saved_legacy)
    assert legacy_pipe.transformer.calls[-1] == {"refine_step_pct": None, "refine_step_anchor": None}


def test_two_stage_builders_keep_default_no_refine_overrides() -> None:
    """Two-stage builders keep default behavior unchanged (zero default Stage-1/Stage-2 refine overrides)."""
    from quantfunc.pipelines.krea2 import make_krea2_two_stage_stages
    from quantfunc.pipelines.ltx25 import make_ltx25_two_stage_stages
    from quantfunc.pipelines.minimax_h3 import make_minimax_h3_two_stage_stages
    from quantfunc.sampling.upscalers import InterpolateLatentUpscaler

    h3_stages = make_minimax_h3_two_stage_stages()
    assert h3_stages[0].transformer_overrides is None
    assert h3_stages[1].transformer_overrides == {"quality_enhance": True}

    krea_stages = make_krea2_two_stage_stages()
    assert krea_stages[0].transformer_overrides is None
    assert krea_stages[1].transformer_overrides == {"quality_enhance": True}

    ltx_stages = make_ltx25_two_stage_stages(upscaler=InterpolateLatentUpscaler(scale_by=2.0))
    assert ltx_stages[0].transformer_overrides is None
    assert ltx_stages[1].transformer_overrides == {"quality_enhance": True}


def test_ends_anchor_v030_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UT-A2-09 / UT-A2-10 / UT-A2-M4: 'ends' gated on >=0.0.30, H3/H3-Image engine default refine, CLI choice."""
    assert "ends" in REFINE_STEP_ANCHORS
    assert "ends" in qf_handle.VALID_REFINE_STEP_ANCHORS
    assert validate_refine_options(refine_steps=2, refine_step_anchor="ends") == {
        "refine_steps": 2,
        "refine_step_anchor": "ends",
    }
    parser = cli.build_parser()
    for subcmd in ("render", "serve"):
        ns = parser.parse_args(
            [
                subcmd,
                "--model",
                "minimax_h3",
                "--model-id",
                "dummy/model",
                "--refine-step-anchor",
                "ends",
            ]
        )
        assert ns.refine_step_anchor == "ends"

    assert QuantFuncMiniMaxH3Transformer3DModel._ENGINE_HAS_DEFAULT_REFINE is True
    assert QuantFuncMiniMaxH3ImageTransformer2DModel._ENGINE_HAS_DEFAULT_REFINE is False

    h3_ckpt = _write_mini_safetensors(
        tmp_path / "minimax-h3-ref-gate.safetensors",
        {"transformer_blocks.0.attn.to_q.weight": ("BF16", [1, 2])},
    )
    moss_ckpt = _make_moss_ckpt(tmp_path / "moss-ends-gate.safetensors")
    flux_ckpt = _make_flux2_ckpt(tmp_path / "flux2-ends-gate.safetensors")
    lib30 = FakeQFLib(engine_version=(0, 0, 30))
    lib29 = FakeQFLib(engine_version=(0, 0, 29))
    lib27 = FakeQFLib(engine_version=(0, 0, 27))

    monkeypatch.delenv("QF_REFINE_STEP_PCT", raising=False)
    m_h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(h3_ckpt, lib=lib30, torch_dtype=torch.float32)
    m_moss = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        moss_ckpt, lib=lib30, api_key=_DUMMY_KEY, torch_dtype=torch.float32
    )
    m_flux = QuantFuncFlux2Transformer2DModel.from_pretrained(
        flux_ckpt, lib=lib30, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    try:
        # H3 default omits refine_* so Engine 0.0.30 applies its default policy
        opts_h3_def = m_h3._build_base_session_options(total_steps=6)
        assert "refine_step_pct" not in opts_h3_def
        assert "refine_algo" not in opts_h3_def
        assert "refine_step_anchor" not in opts_h3_def

        # H3 explicit refine_steps=0 emits native integer 0 on >=0.0.30, 0.0 on 0.0.28..0.0.29, and nothing on 0.0.27
        m_h3.set_refine_options(refine_steps=0)
        opts_h3_zero = m_h3._build_base_session_options(total_steps=6)
        assert opts_h3_zero["refine_steps"] == 0
        assert "refine_step_pct" not in opts_h3_zero
        assert "refine_algo" not in opts_h3_zero
        assert "refine_step_anchor" not in opts_h3_zero
        with monkeypatch.context() as mp:
            mp.setattr(m_h3, "_lib", lib27)
            opts_h3_zero_27 = m_h3._build_base_session_options(total_steps=6)
            assert "refine_step_pct" not in opts_h3_zero_27
            assert "refine_steps" not in opts_h3_zero_27

        # Explicit refine_steps=0 with anchor='ends' on 0.0.29 does not emit 'ends' and still suppresses
        m_h3.set_refine_options(refine_steps=0, refine_step_anchor="ends")
        with monkeypatch.context() as mp:
            mp.setattr(m_h3, "_lib", lib29)
            opts_h3_zero_ends_29 = m_h3._build_base_session_options(total_steps=6)
            assert opts_h3_zero_ends_29["refine_step_pct"] == pytest.approx(0.0)
            assert "refine_step_anchor" not in opts_h3_zero_ends_29

        # P0 #3: On Engine >= 0.0.30, explicit refine_steps=0 unconditionally emits {"refine_steps": 0}
        # even when _ENGINE_HAS_DEFAULT_REFINE is False and QF_REFINE_STEP_PCT is unset
        m_h3.set_refine_options(refine_steps=0)
        with monkeypatch.context() as mp:
            mp.setattr(m_h3, "_ENGINE_HAS_DEFAULT_REFINE", False)
            mp.setattr(m_h3, "_cached_engine_default_refine", None, raising=False)
            opts_h3_v30_no_def = m_h3._build_base_session_options(total_steps=6)
            assert opts_h3_v30_no_def["refine_steps"] == 0
            assert "refine_step_pct" not in opts_h3_v30_no_def

        m_flux.set_refine_options(refine_steps=0)
        opts_flux_v30_zero = m_flux._build_base_session_options(total_steps=6)
        assert opts_flux_v30_zero["refine_steps"] == 0
        assert "refine_step_pct" not in opts_flux_v30_zero
        m_flux.set_refine_options(refine_steps=None)
        opts_flux_v30_none = m_flux._build_base_session_options(total_steps=6)
        assert "refine_steps" not in opts_flux_v30_none
        assert "refine_step_pct" not in opts_flux_v30_none

        # Legacy 0.0.29 Mutation UT-A2-M4: clearing _ENGINE_HAS_DEFAULT_REFINE drops legacy 0.0 suppression -> RED
        m_h3.set_refine_options(refine_steps=0)
        with monkeypatch.context() as mp:
            mp.setattr(m_h3, "_lib", lib29)
            mp.setattr(m_h3, "_ENGINE_HAS_DEFAULT_REFINE", False)
            mp.setattr(m_h3, "_cached_engine_default_refine", None, raising=False)
            mut_h3_opts_29 = m_h3._build_base_session_options(total_steps=6)
            with pytest.raises(AssertionError):
                assert mut_h3_opts_29.get("refine_step_pct") == pytest.approx(0.0)

        # Positive 0.0.30: 'ends' accepted across native integer refine_steps mode, anchor-only, and MOSS default_pair without refine_algo
        m_h3.set_refine_options(refine_steps=2, refine_step_anchor="ends")
        opts_h3_ends = m_h3._build_base_session_options(total_steps=6)
        assert opts_h3_ends["refine_steps"] == 2
        assert "refine_step_pct" not in opts_h3_ends
        assert opts_h3_ends["refine_step_anchor"] == "ends"
        assert "refine_algo" not in opts_h3_ends

        m_flux.set_refine_options(refine_step_anchor="ends")
        opts_flux_ends = m_flux._build_base_session_options(total_steps=6)
        assert opts_flux_ends["refine_step_anchor"] == "ends"
        assert "refine_step_pct" not in opts_flux_ends
        assert "refine_algo" not in opts_flux_ends

        m_moss.set_refine_options(refine_step_anchor="ends")
        opts_moss_ends = m_moss._build_base_session_options(total_steps=6)
        assert opts_moss_ends["refine_step_pct"] == pytest.approx(5.0)
        assert opts_moss_ends["refine_step_anchor"] == "ends"
        assert "refine_algo" not in opts_moss_ends

        # Negative 0.0.29 & 0.0.27: 'ends' fails closed with UnsupportedError requiring >= 0.0.30
        for model_obj in (m_h3, m_flux, m_moss):
            for old_lib in (lib29, lib27):
                with monkeypatch.context() as mp:
                    mp.setattr(model_obj, "_lib", old_lib)
                    with pytest.raises(UnsupportedError, match=r"0\.0\.30"):
                        model_obj._build_base_session_options(total_steps=6)
    finally:
        m_h3.close()
        m_moss.close()
        m_flux.close()
