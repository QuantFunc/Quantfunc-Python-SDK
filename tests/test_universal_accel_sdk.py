"""Pure-CPU unit tests for universal acceleration across all 8 SDK models & pipelines (S01-S04).

Covers:
- S01: All 8 load_*_pipeline() canonical kwargs passthrough + preset.json quality ratio + non-canonical rejection.
- S02: Split CFG cache_context isolation across 5 pipelines + FIBO 2.0 B=2 sigma<=0.9 context switch.
- S03: Wan22DualExpertRouter polymorphic forwarding & atomic dual-expert sync + invalid value rejection.
- S04: All 8 models _effective_quality_ratio guards (quality_enhance, has_refs, batch>1, single_cond_group),
       Ideogram 4.6 head_dim=256 attention_backend auto->fp16 & explicit passthrough, and M10a/M10b mutation arms.
"""

from __future__ import annotations

import ctypes
import inspect
import json
import struct
import textwrap
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from conftest import FakeQFLib

from quantfunc.core.checkpoint import PresetMetadata
from quantfunc.core.config import WIRE_QUALITY_RATIO_KEY
from quantfunc.core.sol import SolConfig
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
from quantfunc.native.errors import UnsupportedError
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

REPO_ROOT = Path(__file__).resolve().parent.parent
_DUMMY_KEY = "qf_" + ("c" * 64)

_EXPECTED_PRESET_RATIOS: dict[str, float] = {
    "wan": 0.8,
    "qwen_image": 0.85,
    "flux2": 0.85,
    "flux3": 0.85,
    "zimage": 0.85,
    "fibo2": 0.85,
    "ideogram46": 0.85,
    "moss_image": 0.85,
}


def _write_mini_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    *,
    u8_bytes: int = 0,
) -> Path:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        nbytes = u8_bytes if dtype == "U8" else 0
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + (b"\x00" * offset))
    return path


def _make_model_checkpoints(tmp_path: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    paths["wan"] = _write_mini_safetensors(
        tmp_path / "wan_ti2v_5b.safetensors",
        {
            "patch_embedding.weight": ("F32", [3072, 48, 1, 2, 2]),
            "head.modulation": ("BF16", [1, 2, 3072]),
            "head.head.weight": ("BF16", [192, 3072]),
            "blocks.0.self_attn.q.weight": ("I8", [3072, 3072]),
            "blocks.0.ffn.0.weight": ("I8", [14336, 3072]),
        },
    )
    paths["qwen_image"] = _write_mini_safetensors(
        tmp_path / "qwen_image_60l.safetensors",
        {
            "img_in.weight": ("BF16", [3072, 64]),
            "txt_norm.weight": ("BF16", [3584]),
            "txt_in.weight": ("BF16", [3072, 3584]),
            "transformer_blocks.0.img_mod.1.weight": ("I8", [18432, 3072]),
            "transformer_blocks.0.attn.to_q.weight": ("I8", [3072, 3072]),
            "norm_out.linear.weight": ("BF16", [6144, 3072]),
            "proj_out.weight": ("BF16", [64, 3072]),
        },
    )
    paths["flux2"] = _write_mini_safetensors(
        tmp_path / "flux2_klein.safetensors",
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
    paths["flux3"] = _write_mini_safetensors(
        tmp_path / "flux3_base.safetensors",
        {
            "img_in.weight": ("BF16", [3072, 128]),
            "txt_in.weight": ("BF16", [3072, 20480]),
            "time_in.in_layer.weight": ("BF16", [3072, 256]),
            "content_mode_blocks.image.0.mlp.w1.weight": ("I8", [9216, 3072]),
            "content_mode_blocks.image_cond.0.mlp.w1.weight": ("I8", [9216, 3072]),
            "txt_mode_blocks.0.mlp.w1.weight": ("I8", [9216, 3072]),
            "single_stream_modulations.txt.lin.weight": ("BF16", [9216, 3072]),
            "single_blocks.0.mlp.w1.weight": ("I8", [9216, 3072]),
            "content_mode_blocks.image.0.attn.q_proj.weight": ("I8", [3072, 3072]),
            "content_mode_blocks.image.0.attn.k_proj.weight": ("I8", [3072, 3072]),
            "content_mode_blocks.image.0.attn.v_proj.weight": ("I8", [3072, 3072]),
            "single_blocks.0.attn.q_proj.weight": ("I8", [3072, 3072]),
        },
    )
    paths["zimage"] = _write_mini_safetensors(
        tmp_path / "zimage_base.safetensors",
        {
            "cap_pad_token": ("F32", [1, 3840]),
            "x_pad_token": ("F32", [1, 3840]),
            "cap_embedder.1.weight": ("F32", [3840, 2560]),
            "t_embedder.mlp.0.weight": ("F32", [1024, 256]),
            "noise_refiner.0.attention.qkv.weight": ("I8", [11520, 3840]),
            "context_refiner.0.attention.qkv.weight": ("I8", [11520, 3840]),
            "layers.0.attention.qkv.weight": ("I8", [11520, 3840]),
        },
    )
    fibo_tensors: dict[str, tuple[str, list[int]]] = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "x_embedder.weight": ("BF16", [3584, 128]),
        "t_embedder.mlp.0.weight": ("BF16", [1024, 256]),
        "layers.0.attention.qkv.weight": ("I8", [10752, 3584]),
        "layers.0.feed_forward.w13.weight": ("I8", [19456, 3584]),
        "layers.0.feed_forward.w2.weight": ("I8", [3584, 9728]),
        "final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    for idx in range(40):
        fibo_tensors[f"layers.{idx}.attention.comfy_attention.config"] = ("U8", [32])
    paths["fibo2"] = _write_mini_safetensors(tmp_path / "fibo2_dev.safetensors", fibo_tensors, u8_bytes=32)
    paths["ideogram46"] = _write_mini_safetensors(
        tmp_path / "ideogram46_dev.safetensors",
        {
            "ref_latent_proj.weight": ("BF16", [4608, 512]),
            "reference_latent_indicator.weight": ("BF16", [2, 4608]),
            "embed_image_indicator.weight": ("BF16", [2, 4608]),
            "input_proj.weight": ("BF16", [4608, 128]),
        },
    )
    paths["moss_image"] = _write_mini_safetensors(
        tmp_path / "moss_image_128.safetensors",
        {
            "video_embedder.weight": ("F32", [16, 128]),
            "final_linear_video.weight": ("F32", [128, 16]),
            "text_embedder.linear_1.weight": ("F32", [8, 4096]),
            "shared_block_modulation.weight": ("F32", [8, 8]),
            "video_head_modulation.weight": ("F32", [8, 8]),
        },
    )
    return paths


def _all_loaders() -> list[tuple[str, Callable[..., Any], type[Any]]]:
    return [
        ("wan", wan_pipe.load_wan_pipeline, QuantFuncWanTransformer3DModel),
        ("qwen_image", qimg_pipe.load_qwen_image_pipeline, QuantFuncQwenImageTransformer2DModel),
        ("flux2", flux2_pipe.load_flux2_pipeline, QuantFuncFlux2Transformer2DModel),
        ("flux3", flux3_pipe.load_flux3_pipeline, QuantFuncFlux3Transformer2DModel),
        ("zimage", zimg_pipe.load_zimage_pipeline, QuantFuncZImageTransformer2DModel),
        ("fibo2", fibo2_pipe.load_fibo2_pipeline, QuantFuncFibo2Transformer),
        ("ideogram46", ideo_pipe.load_ideogram46_pipeline, QuantFuncIdeogram46Transformer2DModel),
        ("moss_image", moss_pipe.load_moss_image_pipeline, QuantFuncMOSSImageTransformer2DModel),
    ]


# ── S01: Presets + All 8 load_*_pipeline() Canonical Kwargs & Negative Rejection ──


def test_s01_all_8_presets_and_pipeline_loader_canonical_kwargs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S01: Verify all 8 preset.json ratios, canonical kwargs forwarding, pre-supplied apply, and alias rejection."""
    assert pipe_common.COMMON_TRANSFORMER_ACCEL_KWARGS == frozenset(
        {"step_cache", "block_cache", "sol_config", "quality_enhance"}
    )

    # 1. Verify all 8 preset.json files on disk (including presets/wan/preset.json, NOT wan22)
    assert not (REPO_ROOT / "quantfunc" / "presets" / "wan22").exists()
    for arch, expected_ratio in _EXPECTED_PRESET_RATIOS.items():
        preset_path = REPO_ROOT / "quantfunc" / "presets" / arch / "preset.json"
        assert preset_path.is_file(), f"Missing preset.json for {arch}"
        raw_doc = json.loads(preset_path.read_text(encoding="utf-8"))
        assert raw_doc["default_quality_ratio"] == pytest.approx(expected_ratio)
        meta = PresetMetadata.from_arch(arch)
        assert meta.default_quality_ratio == pytest.approx(expected_ratio)

    ckpts = _make_model_checkpoints(tmp_path)

    class _FakeDiffusersPipe:
        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            return SimpleNamespace(
                model_id=model_id,
                transformer=kw.get("transformer"),
                transformer_2=kw.get("transformer_2"),
            )

    # 2. All 8 loaders expose canonical parameters only (zero non-canonical parameter names)
    for arch, loader_fn, model_cls in _all_loaders():
        sig = inspect.signature(loader_fn)
        for canon in ("step_cache", "block_cache", "sol_config", "quality_enhance", "attention_backend"):
            assert canon in sig.parameters, f"{arch} loader missing canonical parameter {canon!r}"
        for forbidden in ("step_cache_thresh", "block_cache_thresh", "sparse_attn", WIRE_QUALITY_RATIO_KEY):
            assert forbidden not in sig.parameters, f"{arch} loader exposed forbidden parameter {forbidden!r}"

        # 2a. Newly loaded path: verify exact canonical kwargs passed to model_cls.from_pretrained()
        captured_calls: list[dict[str, Any]] = []
        orig_fp = model_cls.from_pretrained

        def _capture_fp(
            cls: Any,
            path: Any,
            *,
            _sink: list[dict[str, Any]] = captured_calls,
            **kw: Any,
        ) -> Any:
            _sink.append({"path": str(path), **kw})
            return SimpleNamespace(
                _is_quantfunc_transformer=True,
                step_cache=kw.get("step_cache", 0.0),
                block_cache=kw.get("block_cache", 0.0),
                sol_config=kw.get("sol_config"),
                quality_enhance=kw.get("quality_enhance", False),
                attention_backend=kw.get("attention_backend", "auto"),
            )

        monkeypatch.setattr(model_cls, "from_pretrained", classmethod(_capture_fp))
        extra_load_kw: dict[str, Any] = {}
        if arch == "wan":
            extra_load_kw["transformer_2_path"] = str(ckpts[arch])
        pipe = loader_fn(
            str(ckpts[arch]),
            step_cache=0.04,
            block_cache=0.03,
            sol_config="balanced",
            quality_enhance=True,
            attention_backend="int8",
            pipeline_cls=_FakeDiffusersPipe,
            attach_hooks=False,
            scheduler=None,
            **extra_load_kw,
        )
        monkeypatch.setattr(model_cls, "from_pretrained", orig_fp)

        expected_n = 2 if arch == "wan" else 1
        assert len(captured_calls) == expected_n
        for call in captured_calls:
            assert call["step_cache"] == pytest.approx(0.04)
            assert call["block_cache"] == pytest.approx(0.03)
            assert call["sol_config"] == "balanced"
            assert call["quality_enhance"] is True
            assert call["attention_backend"] == "int8"
        assert pipe.transformer.step_cache == pytest.approx(0.04)
        if arch == "wan":
            assert pipe.transformer_2 is not None
            assert pipe.transformer_2.step_cache == pytest.approx(0.04)

        # 2b. Pre-supplied transformer path: applies explicit options via canonical setters without clobbering defaults
        lib = FakeQFLib(engine_version=(0, 0, 27))
        load_dt = torch.float32 if arch == "moss_image" else torch.bfloat16
        pre = model_cls.from_pretrained(ckpts[arch], lib=lib, api_key=_DUMMY_KEY, torch_dtype=load_dt)
        pre_2 = (
            model_cls.from_pretrained(ckpts[arch], lib=lib, api_key=_DUMMY_KEY, torch_dtype=load_dt)
            if arch == "wan"
            else None
        )
        try:
            pre_kw: dict[str, Any] = {
                "transformer": pre,
                "step_cache": 0.05,
                "block_cache": 0.02,
                "sol_config": "quality",
                "quality_enhance": True,
                "attention_backend": "fp16",
                "pipeline_cls": _FakeDiffusersPipe,
                "attach_hooks": False,
                "scheduler": None,
            }
            if pre_2 is not None:
                pre_kw["transformer_2"] = pre_2
            loader_fn(str(ckpts[arch]), **pre_kw)
            targets = [pre, pre_2] if pre_2 is not None else [pre]
            for tgt in targets:
                assert tgt.step_cache == pytest.approx(0.05)
                assert tgt.block_cache == pytest.approx(0.02)
                assert isinstance(tgt.sol_config, SolConfig) and tgt.sol_config.enabled is True
                assert tgt.quality_enhance is True
                assert tgt.attention_backend == "fp16"

            # Default call on already-configured transformer does NOT clobber its existing values
            default_kw: dict[str, Any] = {
                "transformer": pre,
                "pipeline_cls": _FakeDiffusersPipe,
                "attach_hooks": False,
                "scheduler": None,
            }
            if pre_2 is not None:
                default_kw["transformer_2"] = pre_2
            loader_fn(str(ckpts[arch]), **default_kw)
            assert pre.step_cache == pytest.approx(0.05)
            assert pre.block_cache == pytest.approx(0.02)
            assert pre.quality_enhance is True
            assert pre.attention_backend == "fp16"
        finally:
            pre.close()
            if pre_2 is not None:
                pre_2.close()

        # 2c. Negative: reject non-canonical kwargs AND invalid canonical values fail-closed
        for bad_kw, bad_val in (
            ("step_cache_thresh", 0.04),
            ("block_cache_thresh", 0.03),
            ("sparse_attn", "balanced"),
            (WIRE_QUALITY_RATIO_KEY, 0.85),
        ):
            with pytest.raises(ValueError, match=bad_kw):
                loader_fn(
                    str(ckpts[arch]),
                    pipeline_cls=_FakeDiffusersPipe,
                    attach_hooks=False,
                    scheduler=None,
                    **{bad_kw: bad_val},
                )
        with pytest.raises(ValueError):
            loader_fn(str(ckpts[arch]), step_cache=-0.01, pipeline_cls=_FakeDiffusersPipe, attach_hooks=False, scheduler=None)
        with pytest.raises(ValueError):
            loader_fn(str(ckpts[arch]), block_cache=float("inf"), pipeline_cls=_FakeDiffusersPipe, attach_hooks=False, scheduler=None)
        with pytest.raises(ValueError):
            loader_fn(str(ckpts[arch]), sol_config="unknown_profile", pipeline_cls=_FakeDiffusersPipe, attach_hooks=False, scheduler=None)
        with pytest.raises(ValueError):
            loader_fn(str(ckpts[arch]), quality_enhance="yes", pipeline_cls=_FakeDiffusersPipe, attach_hooks=False, scheduler=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            loader_fn(str(ckpts[arch]), attention_backend="bogus", pipeline_cls=_FakeDiffusersPipe, attach_hooks=False, scheduler=None)


# ── S02: Split CFG Isolation Across 5 Pipelines + FIBO 2.0 Batched Switch ──


def test_s02_split_and_batched_cfg_cache_context_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S02: Verify wan/qwen_image/zimage/moss_image split CFG and fibo2 B=2 & B=1 CFG cache_context isolation."""
    ckpts = _make_model_checkpoints(tmp_path)

    # 1. Wan 2.2 split CFG (vram_budget_mb=6144 forces split B=1x2): identical pos/neg tensor still gets distinct keys!
    lib_wan = FakeQFLib(engine_version=(0, 0, 27))
    m_wan = QuantFuncWanTransformer3DModel.from_pretrained(
        ckpts["wan"], lib=lib_wan, api_key=_DUMMY_KEY, vram_budget_mb=6144, torch_dtype=torch.bfloat16
    )
    pipe_wan = wan_pipe.QuantFuncWanPipeline(transformer=m_wan)
    try:
        shared_wan = torch.randn(1, 16, 4096, dtype=torch.bfloat16)
        pipe_wan(
            prompt_embeds=shared_wan,
            negative_prompt_embeds=shared_wan,
            width=160,
            height=128,
            num_frames=9,
            num_inference_steps=2,
            guidance_scale=5.0,
            output_type="latent",
        )
        wan_keys = [s["cfg_context_key"] for s in lib_wan.steps]
        assert len(wan_keys) == 4
        assert wan_keys[0] != wan_keys[1]
        assert wan_keys[0] == wan_keys[2]
        assert wan_keys[1] == wan_keys[3]
    finally:
        pipe_wan.close()

    # 2. Qwen-Image split CFG
    lib_qi = FakeQFLib(engine_version=(0, 0, 27))
    m_qi = QuantFuncQwenImageTransformer2DModel.from_pretrained(
        ckpts["qwen_image"], lib=lib_qi, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe_qi = qimg_pipe.QuantFuncQwenImagePipeline(transformer=m_qi)
    try:
        shared_qi = torch.randn(1, 6, 3584, dtype=torch.bfloat16)
        pipe_qi(
            prompt_embeds=shared_qi,
            negative_prompt_embeds=shared_qi,
            width=128,
            height=128,
            num_inference_steps=2,
            guidance_scale=4.0,
            output_type="latent",
        )
        qi_keys = [s["cfg_context_key"] for s in lib_qi.steps]
        assert len(qi_keys) == 4
        assert qi_keys[0] != qi_keys[1]
        assert qi_keys[0] == qi_keys[2]
        assert qi_keys[1] == qi_keys[3]
    finally:
        pipe_qi.close()

    # 3. Z-Image split CFG
    lib_z = FakeQFLib(engine_version=(0, 0, 27))
    m_z = QuantFuncZImageTransformer2DModel.from_pretrained(
        ckpts["zimage"], lib=lib_z, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe_z = zimg_pipe.QuantFuncZImagePipeline(transformer=m_z)
    try:
        shared_z = torch.randn(1, 10, 2560, dtype=torch.bfloat16)
        pipe_z(
            prompt_embeds=shared_z,
            negative_prompt_embeds=shared_z,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=3.0,
            output_type="latent",
        )
        z_keys = [s["cfg_context_key"] for s in lib_z.steps]
        assert len(z_keys) == 4
        assert z_keys[0] != z_keys[1]
        assert z_keys[0] == z_keys[2]
        assert z_keys[1] == z_keys[3]
    finally:
        pipe_z.close()

    # 4. MOSS-Image split CFG
    lib_m = FakeQFLib(engine_version=(0, 0, 27))
    m_moss = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        ckpts["moss_image"], lib=lib_m, torch_dtype=torch.float32
    )
    pipe_m = moss_pipe.QuantFuncMOSSImagePipeline(transformer=m_moss)
    try:
        shared_m = torch.randn(1, 10, 4096, dtype=torch.float32)
        pipe_m(
            prompt_embeds=shared_m,
            negative_prompt_embeds=shared_m,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=3.0,
            output_type="latent",
        )
        m_keys = [s["cfg_context_key"] for s in lib_m.steps]
        assert len(m_keys) == 4
        assert m_keys[0] != m_keys[1]
        assert m_keys[0] == m_keys[2]
        assert m_keys[1] == m_keys[3]
    finally:
        m_moss.close()

    # 5. FIBO 2.0 B=2 batched CFG sigma<=0.9 switch + M10b mutation arm
    lib_f = FakeQFLib(engine_version=(0, 0, 27))
    m_f = QuantFuncFibo2Transformer.from_pretrained(
        ckpts["fibo2"], lib=lib_f, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe_f = fibo2_pipe.QuantFuncFibo2Pipeline(transformer=m_f, variant="dev")
    try:
        emb_a = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
        emb_b = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
        shared_pair = torch.cat([emb_a, emb_b], dim=0).contiguous()
        monkeypatch.setattr(fibo2_pipe, "_build_cfg_pair_inputs", lambda _p, _n: (shared_pair, None))

        pipe_f(
            prompt_embeds=emb_a,
            text_render_prompt_embeds=emb_a,
            negative_prompt_embeds=emb_b,
            width=64,
            height=64,
            num_inference_steps=4,
            guidance_scale=fibo2_pipe.FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
            output_type="latent",
        )
        f_keys = [s["cfg_context_key"] for s in lib_f.steps]
        assert len(f_keys) == 4
        assert f_keys[0] == f_keys[1] and f_keys[2] == f_keys[3] and f_keys[0] != f_keys[2]

        # Mutation arm M10b: removing B=2 cache_context switch causes key collision across sigma<=0.9
        monkeypatch.setattr(m_f, "cache_context", lambda _name: nullcontext())
        lib_f.steps.clear()
        pipe_f(
            prompt_embeds=emb_a,
            text_render_prompt_embeds=emb_a,
            negative_prompt_embeds=emb_b,
            width=64,
            height=64,
            num_inference_steps=4,
            guidance_scale=fibo2_pipe.FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
            output_type="latent",
        )
        mut_f_keys = [s["cfg_context_key"] for s in lib_f.steps]
        with pytest.raises(AssertionError):
            assert mut_f_keys[0] != mut_f_keys[2]
    finally:
        pipe_f.close()


# ── S03: Wan22DualExpertRouter Atomic Polymorphic Forwarding ──


def test_s03_wan22_dual_expert_router_atomic_sync_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S03: Router syncs canonical dials to both experts and rolls back high expert if low expert fails."""
    ckpts = _make_model_checkpoints(tmp_path)
    lib = FakeQFLib(engine_version=(0, 0, 27))
    hi = QuantFuncWanTransformer3DModel.from_pretrained(ckpts["wan"], lib=lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16)
    lo = QuantFuncWanTransformer3DModel.from_pretrained(ckpts["wan"], lib=lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16)
    router = Wan22DualExpertRouter(hi, lo, boundary_ratio=0.875)
    try:
        router.set_cache(block_cache=0.04, step_cache=0.06)
        router.set_sol("balanced")
        router.set_attention_backend("int8")
        router.set_quality_enhance(True)

        assert (router.block_cache, router.step_cache) == pytest.approx((0.04, 0.06))
        assert (hi.block_cache, lo.block_cache) == pytest.approx((0.04, 0.04))
        assert (hi.step_cache, lo.step_cache) == pytest.approx((0.06, 0.06))
        assert hi.sol_config == lo.sol_config == router.sol_config
        assert hi.attention_backend == lo.attention_backend == router.attention_backend == "int8"
        assert hi.quality_enhance is True and lo.quality_enhance is True

        # Atomic rollback: if low_noise_transformer fails, high_noise_transformer is restored
        def _boom(*_a: Any, **_kw: Any) -> None:
            raise RuntimeError("low expert failure")

        monkeypatch.setattr(lo, "set_cache", _boom)
        with pytest.raises(RuntimeError, match="low expert failure"):
            router.set_cache(block_cache=0.09, step_cache=0.08)
        assert (hi.block_cache, hi.step_cache) == pytest.approx((0.04, 0.06))

        monkeypatch.setattr(lo, "set_sol", _boom)
        with pytest.raises(RuntimeError, match="low expert failure"):
            router.set_sol(SolConfig.from_profile("off"))
        assert hi.sol_config is not None and hi.sol_config.enabled is True

        monkeypatch.setattr(lo, "set_attention_backend", _boom)
        with pytest.raises(RuntimeError, match="low expert failure"):
            router.set_attention_backend("fp16")
        assert hi.attention_backend == "int8"

        monkeypatch.setattr(lo, "set_quality_enhance", _boom)
        with pytest.raises(RuntimeError, match="low expert failure"):
            router.set_quality_enhance(False)
        assert hi.quality_enhance is True
    finally:
        router.close()


# ── S04: All 8 Models _effective_quality_ratio, Ideogram46 D=256 & M10a Mutation ──


def test_s04_all_8_models_quality_ratio_guards_ideogram46_d256_and_m10a(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S04 + M10a: Verify all 8 models quality ratio guards, B>1/ref protection, Ideogram46 D=256, and M10a."""
    ckpts = _make_model_checkpoints(tmp_path)

    model_specs: list[tuple[str, type[Any], float, Callable[[int], tuple[torch.Tensor, torch.Tensor]], Callable[[], torch.Tensor] | None]] = [
        (
            "wan",
            QuantFuncWanTransformer3DModel,
            0.80,
            lambda b: (torch.randn(b, 48, 3, 8, 10, dtype=torch.bfloat16), torch.randn(b, 16, 4096, dtype=torch.bfloat16)),
            None,
        ),
        (
            "qwen_image",
            QuantFuncQwenImageTransformer2DModel,
            0.85,
            lambda b: (torch.randn(b, 16, 16, 16, dtype=torch.bfloat16), torch.randn(b, 6, 3584, dtype=torch.bfloat16)),
            lambda: torch.randn(1, 16, 1, 12, 12, dtype=torch.bfloat16),
        ),
        (
            "flux2",
            QuantFuncFlux2Transformer2DModel,
            0.85,
            lambda b: (torch.randn(b, 128, 4, 4, dtype=torch.bfloat16), torch.randn(b, 12, 7680, dtype=torch.bfloat16)),
            lambda: torch.randn(1, 128, 4, 4, dtype=torch.bfloat16),
        ),
        (
            "flux3",
            QuantFuncFlux3Transformer2DModel,
            0.85,
            lambda b: (torch.randn(b, 128, 4, 4, dtype=torch.bfloat16), torch.randn(b, 12, 20480, dtype=torch.bfloat16)),
            lambda: torch.randn(1, 128, 4, 4, dtype=torch.bfloat16),
        ),
        (
            "zimage",
            QuantFuncZImageTransformer2DModel,
            0.85,
            lambda b: (torch.randn(b, 16, 8, 8, dtype=torch.bfloat16), torch.randn(b, 10, 2560, dtype=torch.bfloat16)),
            lambda: torch.randn(1, 16, 8, 8, dtype=torch.bfloat16),
        ),
        (
            "fibo2",
            QuantFuncFibo2Transformer,
            0.85,
            lambda b: (torch.randn(b, 128, 4, 4, dtype=torch.bfloat16), torch.randn(b, 24, 46080, dtype=torch.bfloat16)),
            lambda: torch.randn(1, 128, 4, 4, dtype=torch.bfloat16),
        ),
        (
            "ideogram46",
            QuantFuncIdeogram46Transformer2DModel,
            0.85,
            lambda b: (torch.randn(b, 128, 4, 4, dtype=torch.bfloat16), torch.randn(b, 8, 53248, dtype=torch.bfloat16)),
            lambda: torch.randn(1, 128, 4, 4, dtype=torch.bfloat16),
        ),
        (
            "moss_image",
            QuantFuncMOSSImageTransformer2DModel,
            0.85,
            lambda b: (torch.randn(b, 128, 8, 8, dtype=torch.float32), torch.randn(b, 10, 4096, dtype=torch.float32)),
            lambda: torch.randn(1, 128, 8, 8, dtype=torch.float32),
        ),
    ]

    for arch, model_cls, exp_ratio, make_inputs, make_ref in model_specs:
        lib = FakeQFLib(engine_version=(0, 0, 27))
        load_dt = torch.float32 if arch == "moss_image" else torch.bfloat16
        model = model_cls.from_pretrained(
            ckpts[arch],
            lib=lib,
            api_key=_DUMMY_KEY,
            torch_dtype=load_dt,
            step_cache=0.04,
            block_cache=0.03,
            sol_config="balanced",
        )
        try:
            # 1. Single-pass T2I default (quality_enhance=False) -> preset ratio (0.80 wan / 0.85 image)
            x1, c1 = make_inputs(1)
            model(x1, encoder_hidden_states=c1, timestep=0.8)
            opts_t2i = lib.sessions[-1]["options"]
            assert opts_t2i[WIRE_QUALITY_RATIO_KEY] == pytest.approx(exp_ratio), arch
            assert opts_t2i["step_cache_thresh"] == pytest.approx(0.04), arch
            assert opts_t2i["block_cache_thresh"] == pytest.approx(0.03), arch
            assert "sparse" in opts_t2i, arch
            if arch == "ideogram46":
                assert opts_t2i["attention_backend"] == "fp16"

            # 2. quality_enhance=True -> forces 1.0
            model.set_quality_enhance(True)
            model.reset_request_state()
            model(x1, encoder_hidden_states=c1, timestep=0.8)
            assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0), arch
            model.set_quality_enhance(False)

            # 3. B > 1 -> forces 1.0 (including FIBO 2.0 & MOSS-Image serial fallback!)
            x2, c2 = make_inputs(2)
            model.reset_request_state()
            model(x2, encoder_hidden_states=c2, timestep=0.8)
            assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0), arch

            # 4. ref_latents (Edit) -> forces 1.0
            if make_ref is not None:
                model.reset_request_state()
                model(x1, encoder_hidden_states=c1, timestep=0.8, ref_latents=[make_ref()])
                assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0), arch

            # 5. Direct unit check of _effective_quality_ratio guard matrix
            assert model._effective_quality_ratio(has_refs=False, batch=1, single_cond_group=True) == pytest.approx(exp_ratio)
            assert model._effective_quality_ratio(has_refs=True, batch=1, single_cond_group=True) == pytest.approx(1.0)
            assert model._effective_quality_ratio(has_refs=False, batch=2, single_cond_group=True) == pytest.approx(1.0)
            assert model._effective_quality_ratio(has_refs=False, batch=1, single_cond_group=False) == pytest.approx(1.0)

            # 6. Ideogram 4.6 extra checks: explicit quantized backends forwarded verbatim + image_only cache_context
            if arch == "ideogram46":
                for explicit_ab in ("fp16", "int8", "i4xi8", "int4"):
                    model.set_attention_backend(explicit_ab)
                    assert model._build_base_session_options()["attention_backend"] == explicit_ab
                model.set_attention_backend("auto")
                assert model._build_base_session_options()["attention_backend"] == "fp16"

                lib.steps.clear()
                model.reset_request_state()
                with model.cache_context("cond"):
                    model(x1, None, timestep=0.8)
                with model.cache_context("uncond"):
                    model(x1, None, timestep=0.8)
                assert len(lib.steps) == 2 and lib.steps[0]["cfg_context_key"] != lib.steps[1]["cfg_context_key"]

            # 7. FIBO 2.0 serial B=2 fallback (vram_budget_mb=6144) also forces 1.0
            if arch == "fibo2":
                lib_fb = FakeQFLib(engine_version=(0, 0, 27))
                m_fb = QuantFuncFibo2Transformer.from_pretrained(
                    ckpts["fibo2"], lib=lib_fb, api_key=_DUMMY_KEY, vram_budget_mb=6144, torch_dtype=torch.bfloat16
                )
                try:
                    m_fb(x2, encoder_hidden_states=c2, timestep=0.8)
                    assert len(lib_fb.steps) == 2 and all(s["dims"][0] == 1 for s in lib_fb.steps)
                    assert lib_fb.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
                finally:
                    m_fb.close()
        finally:
            model.close()

    # Mutation arm M10a: legacy override ignoring self._quality_enhance fails quality_enhance=True -> 1.0 check!
    lib_m10a = FakeQFLib(engine_version=(0, 0, 27))
    m_mut = QuantFuncFlux2Transformer2DModel.from_pretrained(
        ckpts["flux2"], lib=lib_m10a, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    try:
        monkeypatch.setattr(
            m_mut,
            "_effective_quality_ratio",
            lambda has_refs=False, batch=1, single_cond_group=True: float(m_mut._preset.default_quality_ratio),
        )
        m_mut.set_quality_enhance(True)
        xm = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
        cm = torch.randn(1, 12, 7680, dtype=torch.bfloat16)
        m_mut(xm, encoder_hidden_states=cm, timestep=0.8)
        with pytest.raises(AssertionError):
            assert lib_m10a.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
    finally:
        m_mut.close()


# ── S01/S02/S04/S05: All 13 DiT Loaders Step-Level Refine Options, Pre-Supplied Merge & Version Gates ──


def _all_13_dit_loaders() -> list[tuple[str, Callable[..., Any], type[Any], dict[str, Any]]]:
    return [
        ("minimax_h3", h3_pipe.load_minimax_h3_pipeline, QuantFuncMiniMaxH3Transformer3DModel, {}),
        ("ltx25", ltx25_pipe.load_ltx25_pipeline, QuantFuncLTX25Transformer3DModel, {}),
        ("wan", wan_pipe.load_wan_pipeline, QuantFuncWanTransformer3DModel, {}),
        ("moss_image", moss_pipe.load_moss_image_pipeline, QuantFuncMOSSImageTransformer2DModel, {}),
        ("minimax_h3_image", h3_img_pipe.load_minimax_h3_image_pipeline, QuantFuncMiniMaxH3ImageTransformer2DModel, {}),
        ("qwen_image", qimg_pipe.load_qwen_image_pipeline, QuantFuncQwenImageTransformer2DModel, {}),
        ("qwenimage21", qi21_pipe.load_qwenimage21_pipeline, QuantFuncQwenImage21Transformer2DModel, {}),
        ("krea2", krea2_pipe.load_krea2_pipeline, QuantFuncKrea2Transformer2DModel, {}),
        ("flux2", flux2_pipe.load_flux2_pipeline, QuantFuncFlux2Transformer2DModel, {}),
        ("flux3", flux3_pipe.load_flux3_pipeline, QuantFuncFlux3Transformer2DModel, {}),
        ("zimage", zimg_pipe.load_zimage_pipeline, QuantFuncZImageTransformer2DModel, {}),
        ("fibo2", fibo2_pipe.load_fibo2_pipeline, QuantFuncFibo2Transformer, {}),
        ("ideogram46", ideo_pipe.load_ideogram46_pipeline, QuantFuncIdeogram46Transformer2DModel, {}),
    ]


class _SpyRefineTransformer:
    """Minimal QuantFunc-like transformer stub supporting snapshot + 2-field set_refine_options."""

    _is_quantfunc_transformer = True

    def __init__(
        self,
        pct: float | None = 20.0,
        anchor: str | None = "last",
    ) -> None:
        self._refine_step_pct = pct
        self._refine_step_anchor = anchor
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "refine_step_pct": refine_step_pct,
                "refine_step_anchor": refine_step_anchor,
            }
        )


def test_all_13_pipelines_forward_refine_options_new_transformer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S01: COMMON_TRANSFORMER_ACCEL_KWARGS intact, COMMON_REFINE_KWARGS has no refine_algo, all 13 loaders forward, no refine_algo emitted."""
    assert pipe_common.COMMON_TRANSFORMER_ACCEL_KWARGS == frozenset(
        {"step_cache", "block_cache", "sol_config", "quality_enhance"}
    )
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

    dummy_path = str(tmp_path / "dummy.safetensors")
    for arch, loader_fn, model_cls, extra_kw in _all_13_dit_loaders():
        sig = inspect.signature(loader_fn)
        assert "refine_algo" not in sig.parameters, f"{arch} loader must NOT expose refine_algo"
        for key in pipe_common.COMMON_REFINE_KWARGS:
            assert key in sig.parameters, f"{arch} loader missing {key!r}"

        captured: list[dict[str, Any]] = []

        def _cap_fp(
            cls: Any,
            path: Any,
            *,
            _sink: list[dict[str, Any]] = captured,
            **kw: Any,
        ) -> Any:
            _sink.append({"path": str(path), **kw})
            return _SpyRefineTransformer(
                pct=kw.get("refine_step_pct"),
                anchor=kw.get("refine_step_anchor"),
            )

        with monkeypatch.context() as mp:
            mp.setattr(model_cls, "from_pretrained", classmethod(_cap_fp))
            call_kw: dict[str, Any] = dict(extra_kw)
            if arch == "wan":
                call_kw["transformer_2_path"] = dummy_path
            # For minimax_h3_image test default pipeline_cls=None too so unsupported-kwargs guard is exercised!
            if arch != "minimax_h3_image":
                call_kw["pipeline_cls"] = _FakePipe
            pipe = loader_fn(
                dummy_path,
                refine_step_pct=15.0,
                refine_step_anchor="last",
                attach_hooks=False,
                scheduler=None,
                **call_kw,
            )
            assert pipe.transformer is not None
            expected_calls = 2 if arch == "wan" else 1
            assert len(captured) == expected_calls, arch
            for rec in captured:
                assert rec["refine_step_pct"] == pytest.approx(15.0), arch
                assert "refine_algo" not in rec, arch
                assert rec["refine_step_anchor"] == "last", arch

    # Non-MOSS explicit 0.0 + QF_REFINE_STEP_PCT / QF_REFINE_ALGO env matrix on >=0.0.28
    ckpts = _make_model_checkpoints(tmp_path)
    lib28 = FakeQFLib(engine_version=(0, 0, 28))
    m28 = QuantFuncFlux2Transformer2DModel.from_pretrained(
        ckpts["flux2"],
        lib=lib28,
        api_key=_DUMMY_KEY,
        torch_dtype=torch.bfloat16,
        refine_step_pct=0.0,
    )
    try:
        monkeypatch.delenv("QF_REFINE_STEP_PCT", raising=False)
        monkeypatch.setenv("QF_REFINE_ALGO", "2xq4")
        opts_no_env = m28._build_base_session_options()
        assert "refine_step_pct" not in opts_no_env
        assert "refine_algo" not in opts_no_env
        assert "refine_step_anchor" not in opts_no_env

        monkeypatch.setenv("QF_REFINE_STEP_PCT", "25")
        opts_with_env = m28._build_base_session_options()
        assert opts_with_env["refine_step_pct"] == pytest.approx(0.0)
        assert "refine_algo" not in opts_with_env

        # Positive pct > 0 omits refine_algo so Engine 0.0.30 chooses per weight format (even when QF_REFINE_ALGO is set)
        m28.set_refine_options(refine_step_pct=15.0, refine_step_anchor="first")
        opts_pos = m28._build_base_session_options()
        assert opts_pos["refine_step_pct"] == pytest.approx(15.0)
        assert "refine_algo" not in opts_pos
        assert opts_pos["refine_step_anchor"] == "first"

        # Mutation arm M-RA1 (inverted): re-inserting refine_algo emission turns check RED!
        import quantfunc.models.base as base_mod

        res_src = textwrap.dedent(inspect.getsource(base_mod.QuantFuncBaseTransformer._resolve_refine_session_options))
        mut_src = res_src.replace(
            'out["refine_step_pct"] = eff_pct',
            'out["refine_step_pct"] = eff_pct; out["refine_algo"] = "int8convrot"',
            1,
        )
        assert mut_src != res_src
        ns_mut: dict[str, Any] = {}
        exec(mut_src, base_mod.__dict__, ns_mut)
        with monkeypatch.context() as mp:
            mp.setattr(base_mod.QuantFuncBaseTransformer, "_resolve_refine_session_options", ns_mut["_resolve_refine_session_options"])
            mut_opts = m28._build_base_session_options()
            with pytest.raises(AssertionError):
                assert "refine_algo" not in mut_opts
    finally:
        m28.close()


def test_all_13_pipelines_presupplied_transformer_refine_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S02 + M-S1: Pre-supplied transformer single-field merge, third-party all-None no-op, explicit non-None fail-closed."""

    class _FakePipe:
        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            return SimpleNamespace(
                model_id=model_id,
                transformer=kw.get("transformer"),
                transformer_2=kw.get("transformer_2"),
            )

    class _ThirdPartyTransformer:
        _is_quantfunc_transformer = False

    dummy_path = str(tmp_path / "dummy_pre.safetensors")
    for arch, loader_fn, _model_cls, extra_kw in _all_13_dit_loaders():
        pre_xfm = _SpyRefineTransformer(pct=20.0, anchor="last")
        call_kw: dict[str, Any] = dict(extra_kw)
        call_kw["transformer"] = pre_xfm
        if arch != "minimax_h3_image":
            call_kw["pipeline_cls"] = _FakePipe
        pre_xfm2: _SpyRefineTransformer | None = None
        if arch == "wan":
            pre_xfm2 = _SpyRefineTransformer(pct=25.0, anchor="first")
            call_kw["transformer_2"] = pre_xfm2

        loader_fn(
            dummy_path,
            refine_step_pct=15.0,
            attach_hooks=False,
            scheduler=None,
            **call_kw,
        )
        assert pre_xfm._snapshot_refine_options() == (15.0, "last"), arch
        if pre_xfm2 is not None:
            assert pre_xfm2._snapshot_refine_options() == (15.0, "first")

        # All-None on third-party transformer lacking set_refine_options -> strict no-op
        third_party = _ThirdPartyTransformer()
        tp_kw: dict[str, Any] = dict(extra_kw)
        tp_kw["transformer"] = third_party
        if arch != "minimax_h3_image":
            tp_kw["pipeline_cls"] = _FakePipe
        pipe_tp = loader_fn(dummy_path, attach_hooks=False, scheduler=None, **tp_kw)
        assert pipe_tp.transformer is third_party

        # Explicit non-None on third-party transformer lacking set_refine_options -> Fail-Closed TypeError
        with pytest.raises(TypeError, match="set_refine_options"):
            loader_fn(
                dummy_path,
                refine_step_pct=10.0,
                attach_hooks=False,
                scheduler=None,
                **tp_kw,
            )

    # Mutation arm M-S1: bypassing apply_loader_refine_options turns pre-supplied check RED!
    pre_m = _SpyRefineTransformer(pct=20.0, anchor="last")
    with monkeypatch.context() as mp:
        mp.setattr(flux2_pipe, "apply_loader_refine_options", lambda *_a, **_kw: None)
        flux2_pipe.load_flux2_pipeline(
            dummy_path,
            transformer=pre_m,
            refine_step_pct=15.0,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_FakePipe,
        )
    with pytest.raises(AssertionError):
        assert pre_m._snapshot_refine_options() == (15.0, "last")


def test_refine_v028_version_gate_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S04: <0.0.28 omits implicit/0.0 refine keys (even with env); explicit pct>0 fails closed on old/legacy/garbage/real CDLL; stub allowed."""
    ckpts = _make_model_checkpoints(tmp_path)
    lib27 = FakeQFLib(engine_version=(0, 0, 27))
    m_flux_27 = QuantFuncFlux2Transformer2DModel.from_pretrained(
        ckpts["flux2"], lib=lib27, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16, refine_step_pct=0.0
    )
    m_moss_27 = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        ckpts["moss_image"], lib=lib27, api_key=_DUMMY_KEY, torch_dtype=torch.float32
    )
    try:
        # Non-MOSS 0.0 + QF_REFINE_STEP_PCT=25 on 0.0.27 -> omits refine_* keys (no CA_OPT_KEY)
        monkeypatch.setenv("QF_REFINE_STEP_PCT", "25")
        opts_f27 = m_flux_27._build_base_session_options()
        assert not (set(opts_f27) & (pipe_common.COMMON_REFINE_KWARGS | {"refine_algo"}))

        # MOSS implicit default on 0.0.27 -> omits refine_* keys
        opts_m27_def = m_moss_27._build_base_session_options()
        assert not (set(opts_m27_def) & (pipe_common.COMMON_REFINE_KWARGS | {"refine_algo"}))

        # MOSS explicit 0.0 on 0.0.27 -> omits refine_* keys
        m_moss_27.set_refine_options(refine_step_pct=0.0)
        opts_m27_zero = m_moss_27._build_base_session_options()
        assert not (set(opts_m27_zero) & (pipe_common.COMMON_REFINE_KWARGS | {"refine_algo"}))

        # Explicit pct > 0.0 on 0.0.27 -> UnsupportedError mentioning 0.0.28 and quantfunc update
        m_moss_27.set_refine_options(refine_step_pct=5.0)
        with pytest.raises(UnsupportedError, match=r"0\.0\.28.*quantfunc update"):
            m_moss_27._build_base_session_options()
        m_flux_27.set_refine_options(refine_step_pct=5.0)
        with pytest.raises(UnsupportedError, match=r"0\.0\.28.*quantfunc update"):
            m_flux_27._build_base_session_options()

        # raw_pct=None with explicit refine_step_anchor on 0.0.27 -> UnsupportedError on both MOSS & non-MOSS
        for m_old in (m_moss_27, m_flux_27):
            m_old.set_refine_options(refine_step_pct=None, refine_step_anchor="last")
            with pytest.raises(UnsupportedError, match=r"refine_step_anchor.*0\.0\.28"):
                m_old._build_base_session_options()
    finally:
        m_flux_27.close()
        m_moss_27.close()

    # Positive 0.0.28: raw_pct=None + explicit refine_step_anchor on MOSS & non-MOSS omits refine_algo, plus 100.0 upper bound
    lib28 = FakeQFLib(engine_version=(0, 0, 28))
    m_flux_28 = QuantFuncFlux2Transformer2DModel.from_pretrained(
        ckpts["flux2"], lib=lib28, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    m_moss_28 = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        ckpts["moss_image"], lib=lib28, api_key=_DUMMY_KEY, torch_dtype=torch.float32
    )
    try:
        m_flux_28.set_refine_options(refine_step_pct=None, refine_step_anchor="last")
        opts_f28_aa = m_flux_28._build_base_session_options()
        assert "refine_step_pct" not in opts_f28_aa
        assert "refine_algo" not in opts_f28_aa
        assert opts_f28_aa["refine_step_anchor"] == "last"

        m_moss_28.set_refine_options(refine_step_pct=None, refine_step_anchor="last")
        opts_m28_aa = m_moss_28._build_base_session_options()
        assert opts_m28_aa["refine_step_pct"] == pytest.approx(5.0)
        assert "refine_algo" not in opts_m28_aa
        assert opts_m28_aa["refine_step_anchor"] == "last"

        for m_ub in (m_flux_28, m_moss_28):
            m_ub.set_refine_options(refine_step_pct=100.0)
            opts_ub = m_ub._build_base_session_options()
            assert opts_ub["refine_step_pct"] == pytest.approx(100.0)
            assert "refine_algo" not in opts_ub
    finally:
        m_flux_28.close()
        m_moss_28.close()

    # Legacy (0,0,0), garbage qf_version, real ctypes.CDLL without qf_version -> all fail closed; minimal non-CDLL stub -> passes!
    class _FakeRealCDLL(ctypes.CDLL):
        def __init__(self) -> None:
            self._name = "<fake>"
            self._handle = 0

    lib_ok = FakeQFLib(engine_version=(0, 0, 28))
    m_gate = QuantFuncFlux2Transformer2DModel.from_pretrained(
        ckpts["flux2"], lib=lib_ok, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16, refine_step_pct=5.0
    )
    try:
        for bad_lib in (
            SimpleNamespace(qf_version=lambda: b"1.0.0-pc"),
            SimpleNamespace(qf_version=lambda: b"garbage-ver"),
            _FakeRealCDLL(),
        ):
            m_gate._lib = bad_lib
            with pytest.raises(UnsupportedError, match=r"0\.0\.28"):
                m_gate._build_base_session_options()

        # Minimal pure-Python non-CDLL stub (no qf_version / version markers) -> allowed
        m_gate._lib = SimpleNamespace()
        stub_opts = m_gate._build_base_session_options()
        assert stub_opts["refine_step_pct"] == pytest.approx(5.0)
        assert "refine_algo" not in stub_opts
    finally:
        m_gate._lib = lib_ok
        m_gate.close()


def test_invalid_refine_options_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S05: Invalid refine_* args rejected upfront (ValueError) and removed refine_algo rejected fail-closed (TypeError) across all 13 loaders, from_pretrained, set_refine_options, and MOSSPipeline.__call__."""
    dummy_path = str(tmp_path / "never_opened.safetensors")
    bad_value_cases: tuple[dict[str, Any], ...] = (
        {"refine_steps": True},
        {"refine_steps": False},
        {"refine_steps": 1.5},
        {"refine_steps": -1},
        {"refine_steps": 65},
        {"refine_steps": 1, "refine_step_pct": 5.0},
        {"refine_step_pct": True},
        {"refine_step_pct": float("nan")},
        {"refine_step_pct": float("inf")},
        {"refine_step_pct": -1.0},
        {"refine_step_pct": 101.0},
        {"refine_step_anchor": "middle"},
    )
    forbidden_algo_cases: tuple[dict[str, Any], ...] = (
        {"refine_algo": "int8convrot"},
        {"refine_algo": "2xq4"},
        {"refine_algo": "bad_algo"},
    )
    for arch, loader_fn, model_cls, extra_kw in _all_13_dit_loaders():
        # Model.from_pretrained rejects refine_algo fail-closed with TypeError before opening weights
        for algo_kw in forbidden_algo_cases:
            with pytest.raises(TypeError, match="refine_algo"):
                model_cls.from_pretrained(dummy_path, **algo_kw)

        with monkeypatch.context() as mp:
            mp.setattr(
                model_cls,
                "from_pretrained",
                classmethod(
                    lambda *_a, _arch=arch, **_kw: (_ for _ in ()).throw(AssertionError(f"{_arch} should fail before load"))
                ),
            )
            for bad_kw in bad_value_cases:
                with pytest.raises(ValueError):
                    loader_fn(dummy_path, **extra_kw, **bad_kw)
            for algo_kw in forbidden_algo_cases:
                with pytest.raises(TypeError, match="refine_algo"):
                    loader_fn(dummy_path, **extra_kw, **algo_kw)

    # MOSSPipeline.__call__ also fails closed before calling transformer
    pipe_stub = moss_pipe.QuantFuncMOSSImagePipeline(
        transformer=SimpleNamespace(
            _spatial_scale=lambda: 16,
            reset_request_state=lambda: None,
        )  # type: ignore[arg-type]
    )
    for bad_kw in bad_value_cases:
        with pytest.raises(ValueError):
            pipe_stub(prompt="a cat", **bad_kw)
    for algo_kw in forbidden_algo_cases:
        with pytest.raises(TypeError, match="refine_algo"):
            pipe_stub(prompt="a cat", **algo_kw)
